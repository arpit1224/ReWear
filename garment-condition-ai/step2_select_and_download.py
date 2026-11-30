"""
STEP 2 - Choose garments worth annotating and download only their photos
========================================================================
The dataset's labels say WHETHER a garment has holes/stains (and sometimes where),
but not the pixels. We use them to pick a balanced subset for manual annotation:

  * hole garments   : holes = Minor/Major, not intentional ("styleholes")
  * stain garments  : stains = Minor/Major, no holes
  * clean garments  : no stains, no holes, condition >= 4  (teach the model what "no defect" looks like)

Garments with a location hint are preferred. Front AND back photos are downloaded,
so they can be split together (by garment ID) later.

Run:
    python step2_select_and_download.py                       # 150 hole, 150 stain, 60 clean (default)
    python step2_select_and_download.py --holes 40 --stains 40 --clean 15   # quick start
    python step2_select_and_download.py --local path/to/clothing_v3.zip      # if you downloaded the zip

Output:
    data/raw_images/front_<id>.jpg, back_<id>.jpg       -> upload these to CVAT
    data/annotation_candidates.csv                      -> hints for the annotator
Re-running continues where it stopped (label files are cached).
"""
import argparse
import concurrent.futures as cf
import csv
import json
import random

from garment_ai.config import load_config, project_path
from garment_ai.dataset_source import open_source, parse_name, summarise_labels


def category(s):
    if s["holes"] in ("Minor", "Major") and not s["style_holes"]:
        return "hole"
    if s["stains"] in ("Minor", "Major") and s["holes"] == "None":
        return "stain"
    if (s["stains"] == "None" and s["holes"] == "None" and (s["condition"] or 0) >= 4
            and not any(h["note"] for h in s["hints"])):
        return "clean"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holes", type=int, default=150)
    ap.add_argument("--stains", type=int, default=150)
    ap.add_argument("--clean", type=int, default=60)
    ap.add_argument("--local", help="clothing_v3.zip or extracted folder (default: read from Zenodo)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config()
    targets = {"hole": args.holes, "stain": args.stains, "clean": args.clean}

    src = open_source(args.local, cfg["dataset"]["zenodo_url"], cache_dir=project_path("data"))
    names = set(src.names())
    preferred = cfg["dataset"]["preferred_folders"]
    label_files = [n for n in names if parse_name(n)[0] == "labels" and n.rsplit("/", 1)[0] in preferred]
    random.Random(args.seed).shuffle(label_files)
    print(f"{len(label_files):,} label files in the preferred folders.")

    # ---- read labels (cached, so a re-run does not download them again) ------
    cache_path = project_path("data/label_cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[rec["name"]] = rec["label"]
    chosen = {k: [] for k in targets}

    def consider(name, label):
        s = summarise_labels(label)
        cat = category(s)
        if cat and len(chosen[cat]) < targets[cat]:
            gid = parse_name(name)[1]
            folder = name.rsplit("/", 1)[0]
            front, back = f"{folder}/front_{gid}.jpg", f"{folder}/back_{gid}.jpg"
            if front in names and back in names:
                chosen[cat].append({"garment_id": gid, "folder": folder, "category": cat, "summary": s,
                                    "front": front, "back": back})

    def done():
        return all(len(chosen[k]) >= targets[k] for k in targets)

    for name in label_files:  # use cached labels first
        if name in cache:
            consider(name, cache[name])
    todo = [n for n in label_files if n not in cache]
    with open(cache_path, "a", encoding="utf-8") as cache_file, cf.ThreadPoolExecutor(args.workers) as ex:
        for i in range(0, len(todo), 40):
            if done():
                break
            batch = todo[i:i + 40]
            for name, raw in zip(batch, ex.map(src.read, batch)):
                label = json.loads(raw.decode("utf-8", "replace"))
                cache_file.write(json.dumps({"name": name, "label": label}) + "\n")
                consider(name, label)
            print(f"  read {i + len(batch):,} labels -> " +
                  ", ".join(f"{k}: {len(v)}/{targets[k]}" for k, v in chosen.items()))
    for k, v in chosen.items():
        if len(v) < targets[k]:
            print(f"WARNING: only found {len(v)} '{k}' garments (wanted {targets[k]}).")

    # ---- download front + back images --------------------------------------
    out_dir = project_path(cfg["paths"]["raw_images_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(g[v], out_dir / g[v].rsplit("/", 1)[1]) for k in chosen for g in chosen[k] for v in ("front", "back")]
    jobs = [(n, p) for n, p in jobs if not p.exists()]
    print(f"Downloading {len(jobs)} images to {out_dir} ...")

    def fetch(job):
        name, path = job
        path.write_bytes(src.read(name))
        return path

    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(fetch, jobs), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}")

    # ---- annotation hints ----------------------------------------------------
    csv_path = project_path(cfg["paths"]["candidates_csv"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["garment_id", "category", "folder", "type", "colors", "stains", "holes", "condition",
                    "damage_hints (view / position / note)", "front_image", "back_image"])
        for k in chosen:
            for g in chosen[k]:
                s = g["summary"]
                hints = " | ".join(f"{h['view']} / {h['location']} / {h['note_english'] or '-'}" for h in s["hints"])
                w.writerow([g["garment_id"], k, g["folder"], s["type"], s["colors"], s["stains"], s["holes"],
                            s["condition"], hints, g["front"].rsplit("/", 1)[1], g["back"].rsplit("/", 1)[1]])
    total = sum(len(v) for v in chosen.values())
    print(f"\nDone: {total} garments ({2 * total} images) in {out_dir}")
    print(f"Annotation hints: {csv_path}")
    print("Next: annotate the images in CVAT - see docs/ANNOTATION_GUIDE.md")


if __name__ == "__main__":
    main()
