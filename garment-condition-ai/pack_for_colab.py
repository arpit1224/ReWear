"""
Pack the project for Google Colab
=================================
    python pack_for_colab.py

Creates two files in colab_upload/ :
    garment-condition-ai-code.zip   - the code, config and notebook (small)
    yolo_dataset.zip                - the dataset made by step 3

Upload BOTH to a Google Drive folder called  garment-condition-ai  and open
colab/train_on_colab.ipynb in Colab.
"""
import zipfile
from pathlib import Path

from garment_ai.config import PROJECT_ROOT, load_config, project_path

CODE_PATTERNS = ["*.py", "config.yaml", "requirements.txt", "README.md", "garment_ai/*.py", "colab/*.ipynb", "docs/*.md"]


def main():
    cfg = load_config()
    out = PROJECT_ROOT / "colab_upload"
    out.mkdir(exist_ok=True)

    code_zip = out / "garment-condition-ai-code.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in CODE_PATTERNS:
            for p in PROJECT_ROOT.glob(pattern):
                z.write(p, Path("garment-condition-ai") / p.relative_to(PROJECT_ROOT))
    print(f"{code_zip}  ({code_zip.stat().st_size / 1e3:.0f} KB)")

    ds = project_path(cfg["paths"]["yolo_dataset_dir"])
    if not (ds / "defects" / "data.yaml").exists():
        print("No dataset yet - run step3_prepare_yolo_dataset.py first, then run this again.")
        return
    ds_zip = out / "yolo_dataset.zip"
    with zipfile.ZipFile(ds_zip, "w", zipfile.ZIP_STORED) as z:   # JPEGs are already compressed
        for p in ds.rglob("*"):
            if p.is_file() and not p.name.endswith(".cache"):
                z.write(p, p.relative_to(ds.parent))
    print(f"{ds_zip}  ({ds_zip.stat().st_size / 1e6:.0f} MB)")
    print("\nUpload both files to Google Drive -> My Drive/garment-condition-ai/, "
          "then open colab/train_on_colab.ipynb in Google Colab.")


if __name__ == "__main__":
    main()
