"""
STEP 1 - Inspect the Zenodo dataset BEFORE training anything
============================================================
Answers: what files exist? what labels are in the JSON files? are there any
bounding boxes / segmentation masks? how many garments are labelled with holes
or stains? which ones say WHERE the damage is?

Run (reads directly from Zenodo, no 27 GB download needed):
    python step1_inspect_dataset.py
    python step1_inspect_dataset.py --per-folder 60          # bigger sample = more precise
    python step1_inspect_dataset.py --local path/to/clothing_v3.zip   # all labels, if downloaded

Output: reports/dataset_inspection.md and reports/dataset_inspection.json
"""
import argparse
import collections
import concurrent.futures as cf
import json
import random

from garment_ai.config import load_config, project_path
from garment_ai.dataset_source import open_source, parse_name, summarise_labels

GEOMETRY_KEYS = ("bbox", "box", "boxes", "segmentation", "polygon", "polygons", "mask", "masks", "points")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", help="path to clothing_v3.zip or the extracted folder (default: read from Zenodo)")
    ap.add_argument("--per-folder", type=int, default=30, help="label files sampled per folder in remote mode")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config()
    src = open_source(args.local, cfg["dataset"]["zenodo_url"], cache_dir=project_path("data"))

    # ---- 1. File structure ---------------------------------------------------
    names = src.names()
    by_folder = collections.defaultdict(collections.Counter)
    for n in names:
        kind, gid = parse_name(n)
        folder = n.rsplit("/", 1)[0] if "/" in n else "<root>"
        by_folder[folder][kind or n.rsplit(".", 1)[-1]] += 1
    exts = collections.Counter(n.rsplit(".", 1)[-1].lower() for n in names)
    print(f"{len(names):,} files; types: {dict(exts)}")

    # ---- 2. Read label files (all, or a sample per folder) --------------------
    labels = [n for n in names if parse_name(n)[0] == "labels" and not n.startswith("test100")]
    if not args.local:
        rnd = random.Random(0)
        groups = collections.defaultdict(list)
        for n in labels:
            groups[n.rsplit("/", 1)[0]].append(n)
        labels = [x for g in groups.values() for x in rnd.sample(g, min(args.per_folder, len(g)))]
    print(f"Reading {len(labels):,} label files ...")

    def read(n):
        try:
            return n, json.loads(src.read(n).decode("utf-8", "replace"))
        except Exception as e:  # keep going on a bad file
            return n, {"__error__": str(e)}

    data = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, (n, d) in enumerate(ex.map(read, labels), 1):
            data[n] = d
            if i % 100 == 0:
                print(f"  {i}/{len(labels)}")
    ok = {n: d for n, d in data.items() if "__error__" not in d}

    # ---- 3. Statistics -------------------------------------------------------
    keys = collections.Counter(k for d in ok.values() for k in d)
    geometry = {k: v for k, v in keys.items() if k.lower() in GEOMETRY_KEYS}
    pos = lambda s: s in ("Minor", "Major", "Yes (severity unknown)")
    rows = collections.defaultdict(collections.Counter)
    for n, d in ok.items():
        s = summarise_labels(d)
        f = n.rsplit("/", 1)[0]
        r = rows[f]
        r["n"] += 1
        r["stain"] += pos(s["stains"])
        r["hole"] += pos(s["holes"])
        r["location_hint"] += bool(s["hints"]) and (pos(s["stains"]) or pos(s["holes"]))
        r["style_holes"] += s["style_holes"]
        r[f"stains={s['stains']}"] += 1
        r[f"holes={s['holes']}"] += 1
    total = collections.Counter()
    for r in rows.values():
        total.update(r)
    N = total["n"]

    # ---- 4. Report -------------------------------------------------------------
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    md = ["# Dataset inspection - Clothing Dataset for Second-Hand Fashion (Zenodo 13788681, v3)", "",
          f"Mode: {'local, all label files' if args.local else f'remote sample, {args.per_folder} label files per folder'}",
          f"Label files analysed: {N:,} (errors: {len(data) - len(ok)})", "",
          "## Files", "", f"Total files: {len(names):,}  ", f"By type: {dict(exts)}", "",
          "| folder | front | back | brand | labels |", "|---|---|---|---|---|"]
    for f in sorted(by_folder):
        c = by_folder[f]
        if f != "<root>":
            md.append(f"| {f} | {c['front']} | {c['back']} | {c['brand']} | {c['labels']} |")
    md += ["", "## Geometric annotations (boxes / masks)", "",
           (f"Found keys: {geometry}" if geometry else
            "**None.** No label file contains bounding boxes, polygons or masks. "
            "All damage labels are image-level (garment-level) attributes."), "",
           "## Label fields present (count of files)", "", ", ".join(f"`{k}` ({v})" for k, v in keys.most_common()), "",
           "## Damage labels", "",
           f"* stains Minor/Major/Yes: {total['stain']} ({pct(total['stain'], N)})",
           f"* holes Minor/Major: {total['hole']} ({pct(total['hole'], N)})",
           f"* damaged AND with a location hint (front/back + 3x3 position): {total['location_hint']}",
           f"* `styleholes` = true (intentional holes - must NOT be labelled as damage): {total['style_holes']}",
           "", "| folder | n | stain % | hole % | damaged with location hint |", "|---|---|---|---|---|"]
    for f in sorted(rows):
        r = rows[f]
        md.append(f"| {f} | {r['n']} | {pct(r['stain'], r['n'])} | {pct(r['hole'], r['n'])} | {r['location_hint']} |")
    if not args.local:
        md += ["", f"Extrapolated to 31,638 garments: ~{31638 * total['stain'] // max(N, 1):,} stain-labelled, "
                   f"~{31638 * total['hole'] // max(N, 1):,} hole-labelled (sample estimate)."]
    md += ["", "## Conclusion", "",
           "* The dataset provides garment-level damage labels (None/Minor/Major) and, for station1 from mid-2023 "
           "and station2, a coarse location hint - but NO pixel masks or boxes.",
           "* YOLO segmentation therefore cannot be trained directly. The labels are used to CHOOSE which images to "
           "annotate manually (step 2), and the hints tell the annotator where to look.",
           "* A garment-level label does not guarantee the defect is visible in the 1280x720 photo - annotate only "
           "what is visible."]
    out = project_path(cfg["paths"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_inspection.md").write_text("\n".join(md), encoding="utf-8")
    (out / "dataset_inspection.json").write_text(json.dumps(
        {"files": len(names), "types": exts, "label_keys": keys, "geometry_keys": geometry,
         "per_folder": rows, "total": total}, indent=1, default=dict), encoding="utf-8")
    print("\n".join(md[-12:]))
    print(f"\nFull report: {out / 'dataset_inspection.md'}")


if __name__ == "__main__":
    main()
