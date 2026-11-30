"""
STEP 5 - Evaluate on UNSEEN test garments
=========================================
Part A - Model metrics (Ultralytics, on the test split):
    precision, recall, mAP@0.5 and mAP@0.5:0.95 for boxes AND masks, per class.
Part B - Whole-pipeline validation against your manual annotations:
    * garment segmentation IoU      (predicted garment mask vs. your garment outline)
    * defect segmentation IoU/Dice  (predicted vs. annotated defect pixels, per image)
    * damage % error                (MAE, RMSE, bias, correlation)
    * grade agreement               (grade from predicted vs. from annotated masks),
                                    overall and for results the system marked CONFIDENT
    * image-level detection         (does the system notice a damaged image at all?)

Run:
    python step5_evaluate.py
    python step5_evaluate.py --split val          # e.g. while tuning thresholds (keep test for the end!)

All numbers are computed from your data - nothing is estimated or invented.
Results: reports/evaluation/  (summary.md, metrics.json, per_image.csv, per_garment.csv, plots)
"""
import argparse
import collections
import csv
import json

import cv2
import numpy as np

from garment_ai.annotations import yolo_polygons_to_mask
from garment_ai.config import fix_data_yaml, load_config, pick_device, project_path
from garment_ai.damage import ViewDamage, Defect, combine_views
from garment_ai.dataset_source import parse_name
from garment_ai.grading import assess_grade, grade_from_measurements
from garment_ai.pipeline import GarmentAssessor
from garment_ai.preprocessing import segment_garment


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def part_a(cfg, weights, data_yaml, split, out_dir):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    fix_data_yaml(data_yaml)
    m = model.val(data=str(data_yaml), split=split, imgsz=cfg["detection"]["imgsz"],
                  batch=4, device=pick_device(cfg["detection"]["device"]), plots=True,
                  project=str(out_dir), name=f"yolo_{split}", exist_ok=True, verbose=False)
    res = {"overall": {
        "box": {"precision": m.box.mp, "recall": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map},
        "mask": {"precision": m.seg.mp, "recall": m.seg.mr, "mAP50": m.seg.map50, "mAP50-95": m.seg.map},
    }, "per_class": {}}
    for i, c in enumerate(m.ap_class_index):
        bp, br, b50, b5095 = m.box.class_result(i)
        sp, sr, s50, s5095 = m.seg.class_result(i)
        res["per_class"][model.names[int(c)]] = {
            "box": {"precision": bp, "recall": br, "mAP50": b50, "mAP50-95": b5095},
            "mask": {"precision": sp, "recall": sr, "mAP50": s50, "mAP50-95": s5095}}
    return json.loads(json.dumps(res, default=float))


def part_b(cfg, weights, ds_root, split, out_dir):
    classes = cfg["classes"]
    assessor = GarmentAssessor(cfg, weights=weights)
    img_dir = ds_root / "defects" / "images" / split
    rows, per_garment = [], collections.defaultdict(list)
    for img_path in sorted(img_dir.glob("*.jpg")):
        stem = img_path.stem
        view, gid = parse_name(stem)
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        def_lines = (ds_root / "defects" / "labels" / split / f"{stem}.txt").read_text().splitlines()
        gar_file = ds_root / "garment" / "labels" / split / f"{stem}.txt"
        gar_lines = gar_file.read_text().splitlines() if gar_file.exists() else []

        # ---- ground truth from YOUR annotations ----
        gt_garment = np.zeros((h, w), bool)
        for _, m in yolo_polygons_to_mask(gar_lines, h, w):
            gt_garment |= m
        gt_defects = [(classes[c], m) for c, m in yolo_polygons_to_mask(def_lines, h, w)]
        has_outline = gt_garment.any()
        for c, m in gt_defects:
            if c == "hole":
                gt_garment |= m
        gt_defects = [(c, m & gt_garment) for c, m in gt_defects] if has_outline else gt_defects
        gt_union = np.zeros((h, w), bool)
        for _, m in gt_defects:
            gt_union |= m
        gt_px = int(gt_garment.sum())
        gt_pct = 100 * gt_union.sum() / gt_px if gt_px else float("nan")
        gt_inst = [(c, 100 * m.sum() / gt_px) for c, m in gt_defects] if gt_px else []
        gt_grade = grade_from_measurements(gt_inst, gt_pct, cfg["grading"])[0] if has_outline else ""

        # ---- prediction from the full pipeline ----
        r = assessor.analyse_view(img, view or "view")
        d = r["damage"]
        pred_garment = d.garment_mask.astype(bool)
        pred_union = d.union_mask()
        pred_pct = d.damage_pct()
        g = assess_grade([d], cfg, [f"{w_}" for w_ in r["pre"].garment.warnings])
        opencv_garment = segment_garment(img, cfg["preprocessing"]["garment_segmentation"]).mask.astype(bool)

        row = {
            "image": img_path.name, "garment_id": gid, "view": view,
            "gt_holes": sum(c == "hole" for c, _ in gt_defects), "gt_stains": sum(c == "stain" for c, _ in gt_defects),
            "pred_holes": sum(x.cls == "hole" for x in d.defects), "pred_stains": sum(x.cls == "stain" for x in d.defects),
            "garment_outline_annotated": has_outline,
            "garment_iou_pipeline": iou(pred_garment, gt_garment) if has_outline else float("nan"),
            "garment_iou_opencv": iou(opencv_garment, gt_garment) if has_outline else float("nan"),
            "garment_method": r["pre"].garment.method,
            "defect_iou": iou(pred_union, gt_union), "defect_dice": dice(pred_union, gt_union),
            "gt_damage_pct": gt_pct, "pred_damage_pct": pred_pct,
            "abs_error_pct_points": abs(pred_pct - gt_pct) if has_outline else float("nan"),
            "gt_grade": gt_grade, "pred_grade": g["grade"], "pred_status": g["status"],
            "possible_grades": "/".join(g["possible_grades"]),
            "review_reasons": " | ".join(g["review_reasons"]),
        }
        rows.append(row)
        if has_outline:
            per_garment[gid].append({"pred": d, "gt_px": gt_px, "gt_def_px": int(gt_union.sum()), "gt_inst": gt_inst,
                                     "warnings": r["pre"].garment.warnings, "view": view})
        print(f"  {img_path.name}: GT {gt_pct:.2f}%  pred {pred_pct:.2f}%  grade GT {gt_grade} / pred {g['grade']} "
              f"({g['status']})")

    # ---- garment level (front + back combined) ----
    g_rows = []
    for gid, views in per_garment.items():
        gt_pct = 100 * sum(v["gt_def_px"] for v in views) / sum(v["gt_px"] for v in views)
        if cfg["views"]["combine"] == "worst_view":
            gt_pct = max(100 * v["gt_def_px"] / v["gt_px"] for v in views)
        gt_grade = grade_from_measurements([i for v in views for i in v["gt_inst"]], gt_pct, cfg["grading"])[0]
        preds = [v["pred"] for v in views]
        g = assess_grade(preds, cfg, [w for v in views for w in v["warnings"]])
        g_rows.append({"garment_id": gid, "views": "+".join(v["view"] for v in views),
                       "gt_damage_pct": gt_pct, "pred_damage_pct": combine_views(preds, cfg["views"]),
                       "gt_grade": gt_grade, "pred_grade": g["grade"], "pred_status": g["status"],
                       "possible_grades": "/".join(g["possible_grades"])})
    return rows, g_rows


def summarise(rows, g_rows):
    s = {}
    valid = [r for r in rows if r["garment_outline_annotated"]]
    s["images_evaluated"] = len(rows)
    s["images_with_garment_outline"] = len(valid)
    if valid:
        e = np.array([r["pred_damage_pct"] - r["gt_damage_pct"] for r in valid])
        gt = np.array([r["gt_damage_pct"] for r in valid])
        pr = np.array([r["pred_damage_pct"] for r in valid])
        s["damage_pct"] = {
            "MAE_pct_points": float(np.mean(np.abs(e))), "RMSE_pct_points": float(np.sqrt(np.mean(e ** 2))),
            "median_abs_error": float(np.median(np.abs(e))), "max_abs_error": float(np.max(np.abs(e))),
            "bias_mean_pred_minus_gt": float(np.mean(e)),
            "pearson_r": float(np.corrcoef(gt, pr)[0, 1]) if len(valid) > 2 and gt.std() > 0 and pr.std() > 0 else None,
        }
        s["garment_segmentation_mean_IoU"] = {
            "pipeline": float(np.nanmean([r["garment_iou_pipeline"] for r in valid])),
            "opencv_baseline": float(np.nanmean([r["garment_iou_opencv"] for r in valid])),
        }
    ious = [r["defect_iou"] for r in rows if not np.isnan(r["defect_iou"])]
    dices = [r["defect_dice"] for r in rows if not np.isnan(r["defect_dice"])]
    s["defect_pixel_segmentation"] = {"mean_IoU": float(np.mean(ious)) if ious else None,
                                      "mean_Dice": float(np.mean(dices)) if dices else None,
                                      "images_with_gt_or_pred_defects": len(ious)}
    gt_pos = [r["gt_holes"] + r["gt_stains"] > 0 for r in rows]
    pr_pos = [r["pred_holes"] + r["pred_stains"] > 0 for r in rows]
    tp = sum(a and b for a, b in zip(gt_pos, pr_pos))
    fn = sum(a and not b for a, b in zip(gt_pos, pr_pos))
    tn = sum(not a and not b for a, b in zip(gt_pos, pr_pos))
    fp = sum(not a and b for a, b in zip(gt_pos, pr_pos))
    s["image_level_detection"] = {"TP": tp, "FN": fn, "TN": tn, "FP": fp,
                                  "sensitivity": tp / (tp + fn) if tp + fn else None,
                                  "specificity": tn / (tn + fp) if tn + fp else None}
    for name, rr in (("grade_per_image", [r for r in valid]), ("grade_per_garment", g_rows)):
        if not rr:
            continue
        conf = [r for r in rr if r["pred_status"] == "CONFIDENT"]
        cm = collections.Counter((r["gt_grade"], r["pred_grade"]) for r in rr)
        s[name] = {
            "n": len(rr), "accuracy": sum(r["gt_grade"] == r["pred_grade"] for r in rr) / len(rr),
            "within_one_grade": sum(abs("ABCD".index(r["gt_grade"]) - "ABCD".index(r["pred_grade"])) <= 1
                                    for r in rr) / len(rr),
            "flagged_for_review": sum(r["pred_status"] != "CONFIDENT" for r in rr),
            "accuracy_when_CONFIDENT": (sum(r["gt_grade"] == r["pred_grade"] for r in conf) / len(conf)) if conf else None,
            "true_grade_in_possible_grades": sum(r["gt_grade"] in r["possible_grades"].split("/") for r in rr) / len(rr),
            "confusion_matrix_rows_GT_cols_pred": {g: {p: cm[(g, p)] for p in "ABCD"} for g in "ABCD"},
        }
    return s


def write_outputs(out_dir, metrics, rows, g_rows):
    for name, data in (("per_image.csv", rows), ("per_garment.csv", g_rows)):
        if data:
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    valid = [r for r in rows if r["garment_outline_annotated"]]
    if valid:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gt = [r["gt_damage_pct"] for r in valid]
        pr = [r["pred_damage_pct"] for r in valid]
        top = max(max(gt), max(pr), 1) * 1.1
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(gt, pr, s=22, alpha=0.75)
        ax.plot([0, top], [0, top], "k--", lw=1, label="perfect agreement")
        for t in (2, 8):
            ax.axvline(t, color="grey", lw=0.6, ls=":")
            ax.axhline(t, color="grey", lw=0.6, ls=":")
        ax.set_xlabel("Damage % from manual annotation")
        ax.set_ylabel("Damage % predicted by pipeline")
        ax.set_title(f"Damage estimation on {len(valid)} test images")
        ax.set_xlim(0, top), ax.set_ylim(0, top), ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "damage_pct_scatter.png", dpi=150)

    A, B = metrics.get("A_model_metrics"), metrics["B_pipeline_validation"]
    L = ["# Evaluation results", "", f"Split: **{metrics['split']}** (garments never seen during training)", ""]
    if A:
        L += ["## A. Model metrics (Ultralytics validation on the test split)", "",
              "| class | box P | box R | box mAP50 | box mAP50-95 | mask P | mask R | mask mAP50 | mask mAP50-95 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c, v in list(A["per_class"].items()) + [("all", A["overall"])]:
            b, m = v["box"], v["mask"]
            L.append(f"| {c} | {b['precision']:.3f} | {b['recall']:.3f} | {b['mAP50']:.3f} | {b['mAP50-95']:.3f} | "
                     f"{m['precision']:.3f} | {m['recall']:.3f} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f} |")
    f = lambda x, p=3: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (
        f"{x:.{p}f}" if isinstance(x, float) else str(x))
    L += ["", "## B. Pipeline validation against manual annotations", "",
          f"Images evaluated: {B['images_evaluated']} (with a garment outline: {B['images_with_garment_outline']})", ""]
    if "damage_pct" in B:
        d, gs = B["damage_pct"], B["garment_segmentation_mean_IoU"]
        L += ["### Damage % estimation error (percentage points)", "", "| MAE | RMSE | median | max | bias (pred-GT) | Pearson r |",
              "|---|---|---|---|---|---|",
              f"| {f(d['MAE_pct_points'])} | {f(d['RMSE_pct_points'])} | {f(d['median_abs_error'])} | "
              f"{f(d['max_abs_error'])} | {f(d['bias_mean_pred_minus_gt'])} | {f(d['pearson_r'])} |", "",
              "### Garment segmentation (mean IoU vs. your garment outlines)", "",
              f"* pipeline (method used): {f(gs['pipeline'])}", f"* OpenCV baseline: {f(gs['opencv_baseline'])}", ""]
    ds, det = B["defect_pixel_segmentation"], B["image_level_detection"]
    L += ["### Defect pixel segmentation", "",
          f"Mean IoU {f(ds['mean_IoU'])}, mean Dice {f(ds['mean_Dice'])} over {ds['images_with_gt_or_pred_defects']} "
          "images that have annotated or predicted defects.", "",
          "### Image-level detection (is any defect found?)", "",
          f"TP {det['TP']}, FN {det['FN']}, TN {det['TN']}, FP {det['FP']} -> sensitivity {f(det['sensitivity'])}, "
          f"specificity {f(det['specificity'])}", ""]
    for key, title in (("grade_per_image", "Grade agreement - per image"),
                       ("grade_per_garment", "Grade agreement - per garment (front+back)")):
        if key not in B:
            continue
        gg = B[key]
        L += [f"### {title}", "", f"n = {gg['n']}; accuracy {f(gg['accuracy'])}; within one grade "
              f"{f(gg['within_one_grade'])}; flagged for review {gg['flagged_for_review']}; accuracy of CONFIDENT "
              f"results {f(gg['accuracy_when_CONFIDENT'])}; true grade among possible grades "
              f"{f(gg['true_grade_in_possible_grades'])}", "",
              "| GT \\ predicted | A | B | C | D |", "|---|---|---|---|---|"]
        for gt_g, row in gg["confusion_matrix_rows_GT_cols_pred"].items():
            L.append(f"| **{gt_g}** | " + " | ".join(str(row[p]) for p in "ABCD") + " |")
        L.append("")
    L += ["Files: metrics.json, per_image.csv, per_garment.csv, damage_pct_scatter.png, "
          "yolo_*/ (PR curves, confusion matrix, example predictions)"]
    (out_dir / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--weights", help="defect model weights (default: paths.weights)")
    ap.add_argument("--garment-method", choices=["auto", "opencv", "yolo"],
                    help="override preprocessing.garment_segmentation.method")
    ap.add_argument("--skip-ultralytics", action="store_true", help="only run part B")
    args = ap.parse_args()
    cfg = load_config()
    if args.garment_method:
        cfg["preprocessing"]["garment_segmentation"]["method"] = args.garment_method
    weights = project_path(args.weights or cfg["paths"]["weights"])
    ds_root = project_path(cfg["paths"]["yolo_dataset_dir"])
    out_dir = project_path(cfg["paths"]["reports_dir"]) / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {"split": args.split, "weights": str(weights)}
    if not args.skip_ultralytics:
        print("Part A: Ultralytics metrics ...")
        metrics["A_model_metrics"] = part_a(cfg, weights, ds_root / "defects" / "data.yaml", args.split, out_dir)
    print("Part B: running the full pipeline on every test image ...")
    rows, g_rows = part_b(cfg, weights, ds_root, args.split, out_dir)
    metrics["B_pipeline_validation"] = summarise(rows, g_rows)
    write_outputs(out_dir, metrics, rows, g_rows)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
