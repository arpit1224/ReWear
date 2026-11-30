"""
ASSESS A GARMENT - the final working pipeline
=============================================
    python assess_garment.py --front photos/front.jpg --back photos/back.jpg --base-price 2000 --brand-tier mid-range
    python assess_garment.py --front photos/front.jpg --base-price 1500 --brand-tier premium
    python assess_garment.py --front photos/front.jpg                 # no price, just condition

Brand tiers: budget, mid-range, premium. Prices are in rupees (change in config.yaml).

Prints the assessment and saves into outputs/<name>/:
    <view>_1_original.jpg          original uploaded image
    <view>_2_processed_garment.jpg garment isolated from the background
    <view>_3_annotated.jpg         defects highlighted with class + confidence
    <view>_garment_mask.png, <view>_defect_mask.png
    assessment_sheet.jpg           everything on one page
    report.txt / report.json       all numbers, the grade, the price calculation and review flags
"""
import argparse
from pathlib import Path

from garment_ai.config import load_config
from garment_ai.pipeline import GarmentAssessor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", help="front photo of the garment")
    ap.add_argument("--back", help="back photo of the garment")
    ap.add_argument("--base-price", type=float, help="original / base price, e.g. 2000")
    ap.add_argument("--brand-tier", default="mid-range", help="budget | mid-range | premium")
    ap.add_argument("--weights", help="defect model (default: models/defect_seg_best.pt)")
    ap.add_argument("--garment-method", choices=["auto", "opencv", "yolo"], help="how to isolate the garment")
    ap.add_argument("--out", help="output folder (default: outputs/assessment_<time>)")
    ap.add_argument("--config", help="alternative config.yaml")
    args = ap.parse_args()
    if not args.front and not args.back:
        ap.error("give at least --front or --back")

    config = load_config(args.config)
    if args.garment_method:
        config["preprocessing"]["garment_segmentation"]["method"] = args.garment_method
    assessor = GarmentAssessor(config, weights=args.weights)
    report = assessor.assess(front=args.front, back=args.back, base_price=args.base_price,
                             brand_tier=args.brand_tier, out_dir=args.out)
    print(report["summary_text"])
    print(f"\nSaved: {Path(report['output_files']['assessment_sheet']).parent}")


if __name__ == "__main__":
    main()
