"""
STEP 3 - Convert your manual annotations into YOLO segmentation datasets
========================================================================
Input : the COCO JSON exported from CVAT (or Roboflow) + the images in data/raw_images
Output: data/yolo_dataset/defects/   classes: 0 hole, 1 stain   (the main model)
        data/yolo_dataset/garment/   class:   0 garment         (optional garment model)
        data/yolo_dataset/split_manifest.csv

What it does:
  1. Reads every annotated image; skips those listed in data/annotations/skip_images.txt.
  2. Splits by GARMENT ID (front + back of one garment always land in the same split),
     ~70/20/10 train/val/test, stratified so holes, stains and clean garments are spread
     across all splits.
  3. Resizes images to the working resolution (1280 px long side) - the same size the
     pipeline uses at inference time - and writes YOLO polygon labels
     ("class x1 y1 x2 y2 ..." with coordinates normalised to 0-1).
  4. Adds photometric augmentation (contrast/brightness + slight blur) as extra copies of
     TRAINING images only. Flips and small rotations are applied on-the-fly during
     training (step 4), also to the training set only. Val/test are never augmented.

Run:
    python step3_prepare_yolo_dataset.py
    python step3_prepare_yolo_dataset.py --coco data/annotations/instances_default.json
    python step3_prepare_yolo_dataset.py --coco train/_annotations.coco.json valid/_annotations.coco.json test/_annotations.coco.json
"""
import argparse
import collections
import csv
import random
import shutil

import cv2
import numpy as np
import yaml

from garment_ai.annotations import annotation_polygons, load_coco
from garment_ai.config import load_config, project_path
from garment_ai.dataset_source import parse_name
from garment_ai.preprocessing import resize_long_side


def split_garments(garment_strata, fractions, seed):
    """garment_strata: {garment_id: 'hole'|'stain'|'clean'} -> {garment_id: split}"""
    # Garments are grouped by stratum (hole / stain / clean) and shuffled. Walking
    # through them, each garment goes to the split that is furthest below its
    # target share so far. This gives ~70/20/10 overall AND within each stratum.
    rnd = random.Random(seed)
    by_stratum = collections.defaultdict(list)
    for gid, s in sorted(garment_strata.items()):
        by_stratum[s].append(gid)
    order = []
    for s in ("hole", "stain", "clean"):
        gids = by_stratum.get(s, [])
        rnd.shuffle(gids)
        order += gids
    counts = {"train": 0, "val": 0, "test": 0}
    assignment = {}
    for k, gid in enumerate(order):
        split = max(("test", "val", "train"), key=lambda sp: fractions[sp] * (k + 1) - counts[sp])
        assignment[gid] = split
        counts[split] += 1
    return assignment


def photometric_augment(img, aug, rnd):
    """Random contrast/brightness change and (sometimes) a slight Gaussian blur."""
    alpha = rnd.uniform(*aug["contrast_range"])
    beta = rnd.uniform(*aug["brightness_range"])
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if rnd.random() < aug["blur_probability"]:
        k = rnd.choice(aug["blur_kernel_sizes"])
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def to_yolo_line(cls_id, poly, w, h):
    pts = np.clip(poly / [w, h], 0, 1)
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in pts.ravel())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", nargs="+",
                    help="COCO JSON file(s) from CVAT/Roboflow (default: paths.annotations_coco). "
                         "Roboflow exports one file per split - pass all of them.")
    ap.add_argument("--images", help="folder with the original images (default: paths.raw_images_dir)")
    args = ap.parse_args()
    cfg = load_config()
    P, T = cfg["paths"], cfg["training"]
    classes = cfg["classes"]
    coco_paths = [project_path(c) for c in (args.coco or [P["annotations_coco"]])]
    img_dir = project_path(args.images or P["raw_images_dir"])
    out_root = project_path(P["yolo_dataset_dir"])
    long_side = cfg["preprocessing"]["working_long_side"]

    images, cat_names = [], set()
    for cp in coco_paths:
        imgs, cats = load_coco(cp)
        images += imgs
        cat_names |= set(cats)
        print(f"{len(imgs)} images in {cp.name}; labels found: {sorted(cats)}")
    unknown = set(cat_names) - set(classes) - {"garment"}
    if unknown:
        print(f"WARNING: ignoring unknown labels {unknown} (expected {classes} + garment)")
    skip_file = project_path(P["skip_list"])
    skip = set()
    if skip_file.exists():
        skip = {l.strip() for l in skip_file.read_text().splitlines() if l.strip() and not l.startswith("#")}
        print(f"Skipping {len(skip)} images listed in {skip_file.name}")

    # ---- collect per-image info ------------------------------------------------
    records, problems, seen = [], [], set()
    for im in images:
        name = im["file_name"]
        view, gid = parse_name(name)
        if (view, gid) in seen and gid is not None:
            problems.append(f"{name}: same photo appears twice in the annotation files - kept the first")
            continue
        seen.add((view, gid))
        if name in skip or Path_stem(name) in skip:
            continue
        if gid is None:
            problems.append(f"{name}: cannot find a garment ID (timestamp) in the file name - skipped")
            continue
        src = img_dir / name
        if not src.exists():  # Roboflow renames files, e.g. front_2024_..._jpg.rf.abc123.jpg
            src = img_dir / f"{view}_{gid}.jpg"
        if not src.exists():
            problems.append(f"{name}: image file not found in {img_dir} - skipped")
            continue
        counts = collections.Counter(a["category"] for a in im["annotations"])
        if counts["garment"] == 0:
            problems.append(f"{name}: no 'garment' outline - damage % cannot be validated for this image")
        records.append({"im": im, "name": name, "gid": gid, "view": view, "src": src, "counts": counts})
    for p in problems:
        print("  !", p)
    if not records:
        raise SystemExit("No usable annotated images found.")

    # ---- split by garment ------------------------------------------------------
    strata = {}
    for r in records:
        s = "hole" if r["counts"]["hole"] else "stain" if r["counts"]["stain"] else "clean"
        prev = strata.get(r["gid"], "clean")
        strata[r["gid"]] = min((prev, s), key=["hole", "stain", "clean"].index)
    split_of = split_garments(strata, T["split"], T["seed"])

    # ---- write datasets ----------------------------------------------------------
    if out_root.exists():
        shutil.rmtree(out_root)
    tasks = {"defects": classes, "garment": ["garment"]}
    for task in tasks:
        for split in ("train", "val", "test"):
            (out_root / task / "images" / split).mkdir(parents=True, exist_ok=True)
            (out_root / task / "labels" / split).mkdir(parents=True, exist_ok=True)

    rnd = random.Random(T["seed"])
    aug = T["offline_augmentation"]
    stats = collections.defaultdict(collections.Counter)
    manifest = []
    for r in records:
        split = split_of[r["gid"]]
        im = r["im"]
        img = cv2.imread(str(r["src"]))
        h0, w0 = img.shape[:2]
        if (w0, h0) != (im["width"], im["height"]):
            print(f"  ! {r['name']}: size {w0}x{h0} differs from annotation {im['width']}x{im['height']}")
        img = resize_long_side(img, long_side)
        stem = r["src"].stem
        lines = {"defects": [], "garment": []}
        for a in im["annotations"]:
            c = a["category"]
            for poly in annotation_polygons(a, im["height"], im["width"]):
                if c in classes:
                    lines["defects"].append(to_yolo_line(classes.index(c), poly, im["width"], im["height"]))
                    stats[split][c] += 1
                elif c == "garment":
                    lines["garment"].append(to_yolo_line(0, poly, im["width"], im["height"]))
        for task in tasks:
            if task == "garment" and not lines["garment"]:
                continue  # no outline drawn -> would wrongly teach the garment model "no garment here"
            cv2.imwrite(str(out_root / task / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out_root / task / "labels" / split / f"{stem}.txt").write_text("\n".join(lines[task]))
        stats[split]["images"] += 1
        # extra augmented copies - TRAINING split, defect task only
        if split == "train":
            for k in range(aug["copies_per_image"]):
                cv2.imwrite(str(out_root / "defects" / "images" / "train" / f"{stem}_aug{k + 1}.jpg"),
                            photometric_augment(img, aug, rnd), [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out_root / "defects" / "labels" / "train" / f"{stem}_aug{k + 1}.txt").write_text(
                    "\n".join(lines["defects"]))
                stats[split]["augmented copies"] += 1
        manifest.append({"image": f"{stem}.jpg", "garment_id": r["gid"], "view": r["view"], "split": split,
                         "holes": r["counts"]["hole"], "stains": r["counts"]["stain"],
                         "garment_outline": r["counts"]["garment"] > 0})

    for task, names in tasks.items():
        (out_root / task / "data.yaml").write_text(yaml.safe_dump({
            "path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
            "names": {i: n for i, n in enumerate(names)}}, sort_keys=False))
    with open(out_root / "split_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    # ---- leakage check + summary -------------------------------------------------
    splits_per_garment = collections.defaultdict(set)
    for m in manifest:
        splits_per_garment[m["garment_id"]].add(m["split"])
    leaks = [g for g, s in splits_per_garment.items() if len(s) > 1]
    assert not leaks, f"Garments in more than one split: {leaks}"
    garments = collections.Counter(split_of[g] for g in strata)
    print("\nSplit summary (garment-level split, no garment appears in two splits):")
    print(f"{'split':6} {'garments':>8} {'images':>7} {'holes':>6} {'stains':>7} {'aug copies':>10}")
    for s in ("train", "val", "test"):
        st = stats[s]
        print(f"{s:6} {garments[s]:8} {st['images']:7} {st['hole']:6} {st['stain']:7} {st['augmented copies']:10}")
    for task in tasks:
        print(f"Dataset ready: {out_root / task / 'data.yaml'}")
    print("Next: python pack_for_colab.py   (then train on Google Colab)")


def Path_stem(name):
    return name.rsplit(".", 1)[0]


if __name__ == "__main__":
    main()
