"""
STEP 4 - Train the YOLO segmentation model (run on Google Colab with a GPU)
==========================================================================
    python step4_train.py                    # hole/stain defect model  -> models/defect_seg_best.pt
    python step4_train.py --task garment     # optional garment model   -> models/garment_seg_best.pt
    python step4_train.py --epochs 5 --batch 4   # quick test run

Starts from a YOLO model pre-trained on COCO (transfer learning), then fine-tunes it
on your annotated garments. Ultralytics applies the online augmentation listed in
config.yaml (flips, small rotations, brightness) to the TRAINING images only; the
validation images are used unchanged to pick the best epoch.

Outputs (Ultralytics):
  runs/<task>/weights/best.pt   - weights with the best validation mask mAP
  runs/<task>/results.csv       - loss, precision, recall, mAP for every epoch
  runs/<task>/*.png             - training curves, confusion matrix, example predictions
"""
import argparse
import shutil

from garment_ai.config import fix_data_yaml, load_config, pick_device, project_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["defects", "garment"], default="defects")
    ap.add_argument("--model", help="pretrained starting weights (default: training.model in config)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--device", help="0 = first CUDA GPU, mps = Apple GPU, cpu")
    args = ap.parse_args()

    cfg = load_config()
    T = cfg["training"]
    from ultralytics import YOLO

    data_yaml = project_path(cfg["paths"]["yolo_dataset_dir"]) / args.task / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"{data_yaml} not found - run step3_prepare_yolo_dataset.py first.")
    fix_data_yaml(data_yaml)
    device = args.device if args.device is not None else pick_device("auto")
    if device == "cpu":
        print("WARNING: no GPU found - training on CPU will be very slow. Use Google Colab (Runtime > GPU).")

    is_garment = args.task == "garment"
    imgsz = args.imgsz or (640 if is_garment else T["imgsz"])   # garments are large: 640 is enough
    model = YOLO(args.model or T["model"])
    aug = T["online_augmentation"]
    model.train(
        data=str(data_yaml),
        epochs=args.epochs or (60 if is_garment else T["epochs"]),
        patience=T["patience"],
        imgsz=imgsz,
        batch=args.batch or T["batch"],
        device=device,
        seed=T["seed"],
        deterministic=True,
        project=str(project_path("runs")),
        name=args.task,
        exist_ok=True,
        plots=True,
        **aug,
    )

    best = project_path("runs") / args.task / "weights" / "best.pt"
    target = project_path(cfg["paths"]["garment_weights" if is_garment else "weights"])
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, target)
    print(f"\nBest weights copied to: {target}")
    print(f"Training curves and plots: {best.parent.parent}")
    print("Next: python step5_evaluate.py")


if __name__ == "__main__":
    main()
