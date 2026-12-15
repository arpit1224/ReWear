# Garment Condition Assessment & Resale Pricing (AI pipeline)

Give it a photo of the front and/or back of a second-hand garment. It will:

1. isolate the garment from the background;
2. find **holes** and **stains** with a YOLO instance-segmentation model, with a mask, location and confidence for each;
3. measure the damaged area in pixels and as a **% of the garment**;
4. assign a **condition grade A–D**, and flag uncertain results for human review;
5. suggest a **resale price** from a transparent formula;
6. save an annotated image and a full report.

The assessment pipeline can be run from the command line or through the local Flask website (`python app.py`).

> **Note:** the website now inspects photos with Google Gemini instead of the YOLO model below, because the
> YOLO model has not been trained on real annotations yet. The YOLO steps further down are kept for the
> training route. For the project overview, see the [main README](../README.md).

```
photo(s) ─► preprocessing ─► garment mask ─► YOLO hole/stain masks ─► damage % ─► grade ─► price ─► report + images
            (resize, Lab     (OpenCV GrabCut   (trained on your         (union of     (rules +   (base × condition
             normalisation)   or trained YOLO)  annotations)             masks)        review)     × brand)
```

---

## Current status

| Part | Status |
|---|---|
| Dataset inspection | **Done.** See [docs/DATASET_FINDINGS.md](docs/DATASET_FINDINGS.md). The dataset has **no pixel or box annotations**, so manual annotation is required. |
| Selecting/downloading the images to annotate (from Zenodo, no 27 GB download) | Code done and tested against Zenodo |
| Garment isolation (OpenCV) | Done and tested on 18 real dataset photos |
| Dataset preparation, training, evaluation, inference, grading and pricing code | Done and tested end-to-end with a **synthetic** smoke test (fake labels, used only to check that the code runs) |
| **Manual annotation of holes/stains** | **Your next step:** see [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md) |
| **Training the real model and measuring its accuracy** | Needs your annotations; then run on Google Colab |

No performance numbers exist yet. Precision, recall, mAP and damage-% error are produced by `step5_evaluate.py`
from your test data **after** you train the model. Do not quote any numbers before then.

The local website stores assessment history in SQLite (`data/web_assessments.sqlite3`). Its suggested price
uses the configured reference-price, condition and brand multipliers; it is not a market-price prediction
trained on resale sales. The current model weights are a synthetic smoke-test model and are not suitable for
real appraisal or pricing.

## Run the local website (Windows)

The website uses Google Gemini to inspect photos, so it needs a Gemini API key. Create a file named `.env`
in this folder:

```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
```

If that model is overloaded (error 503) or out of free quota (429), the app automatically tries
`gemini-3.1-flash-lite`, then `gemini-2.5-flash`. To change that list, set
`GEMINI_FALLBACK_MODELS` to comma-separated model names, or leave it empty (`GEMINI_FALLBACK_MODELS=`)
to turn fallback off.

Then install the website requirements and start the app:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Upload a front photo (back is optional), enter the original or
reference price, and choose a brand tier. The website displays the condition estimate, visible-damage
percentage, annotated views and configured price calculation. Assessments are saved locally and shown in
the inventory. Keep the server running in the terminal while using the site.

Every new assessment starts as **Needs your check**. On the result, the seller confirms or corrects the A–D
grade and can set their own price (left empty, the formula price for the chosen grade is used). Checked
pieces count as **Ready to list**. The inventory, the listing copy and `/inventory.csv` use the seller's
final grade and price, and the CSV keeps the AI's original grade and price next to them, so you can
compare the two when you calibrate the factors in `config.yaml`.

This is a prototype, not a production service: it has no staff accounts or multi-user access controls.
Gemini's damage percentages are visual estimates, and the pricing factors need resale-sales validation
before commercial use.

## Deploy the website to Vercel

Vercel uses [vercel.json](vercel.json) and installs [requirements.txt](requirements.txt), which has no
PyTorch/Ultralytics, so the bundle stays small.

1. Import the repository. Set **Root Directory** to this folder (`garment-condition-ai`), and leave
   **Framework Preset** as *Other*.
2. Under **Environment Variables**, add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`). Paste only the key
   itself.
3. Deploy, then open `/api/health`. It should show `"inference_ready": true`. Its `key_check` fingerprint
   lets you compare the deployed key with your local one without revealing either.

On the free plan:

- **Photo size:** requests over 4.5 MB are rejected, so the browser shrinks large photos before upload.
- **Storage:** files and the SQLite database live in temporary storage, so the inventory is not permanent.
  Each result keeps its own photo in the database, so new results always display.

## Deploy on Render (permanent storage)

[Dockerfile](Dockerfile) and [render.yaml](render.yaml) define a Render Blueprint with a 1 GB disk for the
database and images:

1. Open Render and choose **New → Blueprint**, then select the repository.
2. When asked, enter `GEMINI_API_KEY`.
3. Open the public URL. `/api/health` should report `inference_ready: true`.

Render's persistent disk needs a paid instance; on the free plan, storage is temporary as on Vercel.

---

## 0. One-time setup (Mac)

A Python 3.11 environment called `garment` has already been created on this Mac with all the libraries.
If you ever need to recreate it:

```bash
conda create -n garment python=3.11 -y
conda activate garment
pip install -r requirements-training.txt
```

**VS Code:**
1. **File → Open Folder…** and choose `garment-condition-ai`.
2. **Cmd+Shift+P → "Python: Select Interpreter"** and choose `garment` (`/opt/anaconda3/envs/garment/bin/python`).
3. Open a terminal (**Terminal → New Terminal**) and run `conda activate garment`.

Run every command below **from the `garment-condition-ai` folder**.

---

## Step 1: Inspect the dataset (≈5 min)

```bash
python step1_inspect_dataset.py
```
This reads a random sample of label files directly from Zenodo and writes `reports/dataset_inspection.md`:
file structure, label fields, how many garments have holes/stains, and whether any boxes or masks exist (they don't).

## Step 2: Choose garments and download their photos (≈10–30 min)

Start with a **pilot** batch so you can test everything end-to-end quickly:
```bash
python step2_select_and_download.py --holes 40 --stains 40 --clean 15
```
* The script picks garments labelled with holes, garments labelled with stains, and clean garments (condition ≥ 4).
* It downloads **only their front and back photos** into `data/raw_images/`.
* `data/annotation_candidates.csv` lists hints for each garment: type, which view is damaged, a rough position, and the sorter's note translated from Swedish.
* Later, run it again with larger numbers (default `150 / 150 / 60`). The earlier garments are kept.

## Step 3: Annotate in CVAT (the manual part)

Follow [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md). In short:
* draw `garment`, `hole` and `stain` polygons;
* annotate only what is visible;
* list unusable photos in `data/annotations/skip_images.txt`;
* export as **COCO 1.0** to `data/annotations/instances_default.json`.

## Step 4: Build the YOLO datasets (≈1 min)

```bash
python step3_prepare_yolo_dataset.py
```
This:
* converts your polygons to YOLO segmentation format;
* splits **by garment ID** (front and back always in the same split), about **70% train / 20% val / 10% test**, with holes, stains and clean garments spread across all splits;
* resizes to 1280 px;
* adds contrast/brightness/blur copies **of training images only**.

It prints a table of garments, images, holes and stains per split, and checks that no garment appears in two splits.

## Step 5: Train on Google Colab (GPU)

```bash
python pack_for_colab.py
```
1. Upload the two files from `colab_upload/` to Google Drive → **My Drive/garment-condition-ai/**.
2. Open [colab/train_on_colab.ipynb](colab/train_on_colab.ipynb) in Google Colab (**File → Upload notebook**).
3. Set **Runtime → Change runtime type → T4 GPU**.
4. Run all cells.

The notebook:
* trains the hole/stain model, and optionally the garment model;
* evaluates on the test garments;
* copies everything to `My Drive/garment-condition-ai/results/`.

Then copy `results/models/defect_seg_best.pt` (and `garment_seg_best.pt`) into this project's `models/` folder.

You can also train locally on the Mac's GPU: `python step4_train.py`. It is much slower than Colab.

## Step 6: Evaluate (on Colab or locally)

```bash
python step5_evaluate.py
```
Writes `reports/evaluation/summary.md`, which you can use directly in your report:

| Metric | What it tells you |
|---|---|
| Precision, recall, mAP@0.5, mAP@0.5:0.95 (boxes **and masks**, per class) | Standard YOLO detection/segmentation quality on unseen garments |
| Garment IoU (pipeline vs. OpenCV baseline) | How well the garment area (the denominator) is found |
| Defect pixel IoU / Dice | How well the damaged pixels match your annotation |
| Damage-% MAE, RMSE, bias, Pearson r, scatter plot | How close the estimated damage % is to the annotated damage % |
| Grade accuracy, confusion matrix, accuracy of CONFIDENT results, number flagged for review | Whether the final grade is right, and whether the review flag catches the risky cases |
| Image-level sensitivity / specificity | Whether a damaged photo is noticed at all, and how many clean photos raise false alarms |

## Step 7: Assess a garment

```bash
python assess_garment.py --front sample_images/front_2023_12_28_10_34_50.jpg \
                         --back  sample_images/back_2023_12_28_10_34_50.jpg \
                         --base-price 2000 --brand-tier mid-range
```
* Brand tiers are `budget`, `mid-range` and `premium`.
* `--front` or `--back` alone also works.
* Leave out `--base-price` to get the condition only.

It prints the report and saves these files to `outputs/assessment_<date_time>/`:

| File | Content |
|---|---|
| `front_1_original.jpg` | 1. original uploaded image |
| `front_2_processed_garment.jpg` | 2. processed garment (background removed) |
| `front_3_annotated.jpg` | 3. defects highlighted: mask, `#id class confidence`, **LOW CONF** label |
| `assessment_sheet.jpg` | all images plus the summary on one page |
| `report.txt` / `report.json` | 4–10: defect types, confidence scores, garment pixel area, defect pixel area, damage %, grade, price calculation, review flags |
| `*_garment_mask.png`, `*_defect_mask.png` | the binary masks used for the area calculation |

Example terminal output (the format; your numbers will come from your trained model):
```
[FRONT] garment area: 102,596 px | defect area: 634 px | damage: 0.62%
    #1 hole  confidence 0.91 | middle left    | 317 px (0.309% of garment)
    #2 hole  confidence 0.42 | middle center  | 317 px (0.309% of garment)  LOW CONFIDENCE
COMBINED (area_weighted): 1,268 / 201,520 px = 0.63%   [front 0.62% | back 0.64%]
GRADE: D  (4 holes (>= 2 counts as multiple holes))  - status: CONFIDENT
PRICE: ₹2,000 x 0.10 (Grade D) x 1.00 (mid-range) = ₹200
```

---

## How each requirement is implemented

| Requirement | Where | How |
|---|---|---|
| Resizing, consistent formatting | `garment_ai/preprocessing.py` | Load as 8-bit BGR with EXIF rotation applied; longest side resized to 1280 px. All areas are measured at this one resolution. |
| Normalisation | `preprocessing.py` | For garment isolation, Lab colour space with the background colour estimated per image (compensates for lighting). YOLO normalises pixels to 0–1 internally. |
| Background separation and garment segmentation | `preprocessing.py` | OpenCV GrabCut seeded by colour difference from the table **and the visible 10 cm grid lines** (the garment hides the grid); morphological clean-up; small interior gaps (fabric holes) filled. Optional trained YOLO garment model. Unreliable masks raise a review flag. |
| Hole/stain segmentation | `garment_ai/detection.py` | YOLO26-seg instance segmentation, full-resolution masks. Refuses to run weights that weren't trained on `hole`/`stain`. |
| Damage % without double counting | `garment_ai/damage.py` | Defect masks clipped to the garment; total = **union** of masks, so overlaps count once; per-defect and per-class areas also reported. |
| Front + back | `damage.py → combine_views` | Area-weighted: Σ defect px / Σ garment px (or `worst_view`). Per-view % always reported too. |
| Grading A–D + review | `garment_ai/grading.py` | Rules below. Grade recomputed under 4 scenarios; disagreement → **NEEDS HUMAN REVIEW** with all possible grades. |
| Pricing | `garment_ai/pricing.py` | Base × condition factor × brand factor; full calculation shown; price range when the grade is uncertain. |
| Split by garment, 70/20/10, train-only augmentation | `step3_prepare_yolo_dataset.py`, `step4_train.py` | See steps 4–5. Online augmentation: flips, ±5° rotation, brightness. Offline: contrast/brightness, slight blur. |
| Validation against manual annotation | `step5_evaluate.py` | See step 6. |
| Configurable everything | `config.yaml` | All thresholds, factors, paths and training settings. |

### Grading rules (`config.yaml → grading`, all preliminary)

| Grade | Rule (checked in the order D → A → B → C) |
|---|---|
| **D** | total damage > 8%, **or** ≥ 2 holes ("multiple holes"), **or** any single hole ≥ 1% of the garment (severe even when the total is small) |
| **A** | no defects, **or** exactly one stain ≤ 0.10% of the garment ("one very small spot") |
| **B** | total damage < 2% |
| **C** | 2% – 8% |

**When is a result uncertain?** The grade is recomputed four ways:
1. with all detections;
2. with only high-confidence detections (≥ 0.50);
3. with all mask areas 25% smaller;
4. with all mask areas 25% larger.

If these disagree, the result is near a grading boundary or depends on an uncertain detection. The status
becomes **NEEDS HUMAN REVIEW**, and all possible grades plus the price range are reported. The status also
becomes NEEDS HUMAN REVIEW when:
* garment segmentation looks wrong;
* the front and back garment areas differ by more than ×1.4.

Detections with confidence below 0.50 are always listed as **LOW CONFIDENCE**.

### Pricing (`config.yaml → pricing`, preliminary, not validated against sales data)

`Suggested price = Base price × Condition factor (A 0.60, B 0.45, C 0.25, D 0.10) × Brand factor (budget 0.90, mid-range 1.00, premium 1.20)`

Example: ₹2,000 × 0.45 (B) × 1.00 (mid-range) = **₹900**.

### Why front + back can be added together

The front photo shows the front panel and the back photo shows the back panel. They are **different
fabric**, so a defect in one photo is never the same pixels as a defect in the other. Summing them does not
double-count. Within each photo, overlapping masks (e.g. a stain around a hole) are counted once.

Limitations of combining the two views:
* A hole that goes through both layers appears in both photos. This is correct, because both layers are damaged.
* The sum assumes both photos have the same scale. The dataset uses a fixed camera, and the pipeline flags pairs whose garment areas differ by more than ×1.4.
* The per-view percentages are always reported as well.

---

## Limitations (state these in your report)

* **Pixel area, not cm².** Folds, perspective and garment size affect pixel counts. The damage % (a ratio) is more robust than the absolute areas. The table's 10 cm grid could later be used for a cm² conversion; this is not implemented.
* **Two classes only.** The model is not trained or tested for pilling, fading, worn areas, broken zips, smell, etc.
* **Resolution.** In 1280×720 photos a 1 cm hole is ~8 px wide. Very small defects, and some defects that sorters noted on the physical garment, are not visible in the photos at all.
* **Label noise.** Dataset labels describe the physical garment, not the photo. Your manual masks are the ground truth.
* **Garment isolation.** The OpenCV method can still fail on garments the same colour as the table (e.g. grey/beige on the 2022 grey table). Such cases raise a review flag. Training the garment model is recommended.
* **Thresholds and price factors** are design assumptions until validated with real resale data.

---

## Project structure

```
garment-condition-ai/
├── config.yaml                    all settings (thresholds, factors, paths, training)
├── requirements.txt
├── step1_inspect_dataset.py       1. dataset inspection report
├── step2_select_and_download.py   2. choose garments to annotate + download their photos
├── step3_prepare_yolo_dataset.py  3. COCO annotations → YOLO-seg, garment-ID split, train-only augmentation
├── pack_for_colab.py                 zip code + dataset for Google Drive
├── step4_train.py                 4. train (Colab GPU)
├── step5_evaluate.py              5. metrics on the unseen test split
├── assess_garment.py              6. FINAL PIPELINE: photo(s) → grade + price + images
├── garment_ai/
│   ├── config.py                  loads config.yaml, picks GPU/CPU
│   ├── dataset_source.py          reads the Zenodo zip remotely or locally; label parsing; Swedish glossary
│   ├── annotations.py             reads CVAT/Roboflow COCO (polygons and brush masks)
│   ├── preprocessing.py           resize, normalise, garment segmentation (OpenCV / YOLO)
│   ├── detection.py               YOLO hole/stain detector
│   ├── damage.py                  areas, union of masks, front+back combination
│   ├── grading.py                 A–D rules + uncertainty/review logic
│   ├── pricing.py                 price formula
│   ├── visualize.py               annotated images and assessment sheet
│   └── pipeline.py                ties everything together
├── colab/train_on_colab.ipynb     Google Colab notebook
├── docs/DATASET_FINDINGS.md       what the dataset does and doesn't contain
├── docs/ANNOTATION_GUIDE.md       how to annotate in CVAT/Roboflow
├── sample_images/                 4 dataset photos (2 garments) for trying the pipeline
├── data/                          (created) downloaded images, annotations, YOLO datasets
├── models/                        (created) trained weights
├── runs/                          (created) training logs and curves
├── reports/                       (created) inspection and evaluation reports
└── outputs/                       (created) assessment results
```

## Dataset citation

Clothing Dataset for Second-Hand Fashion (v3). RISE Research Institutes of Sweden, Wargön Innovation AB, Myrorna AB.
Zenodo, 2024. https://zenodo.org/records/13788681 (CC BY 4.0). The images in `sample_images/` come from this dataset.
