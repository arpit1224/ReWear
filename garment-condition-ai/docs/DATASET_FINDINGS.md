# Dataset inspection findings

**Dataset:** Clothing Dataset for Second-Hand Fashion, version 3 (Zenodo record 13788681, published 19 Sep 2024),
RISE Research Institutes of Sweden, Wargön Innovation AB and Myrorna AB. Licence: **CC BY 4.0**.

This inspection was done before writing any training code, by reading the zip's table of contents and a
stratified random sample of label files directly from Zenodo. You can reproduce it with
`python step1_inspect_dataset.py`.

## 1. Structure

* One file, `clothing_v3.zip`, **26.8 GB**, with 122,657 files: 90,618 JPG images and 32,036 JSON label files, plus `README.md`, `labels.py` and `LICENSE`.
* Folders: `station1/<month>`, `station2/<month>`, `station3/<month>`, plus `test100/` (a "gold" set annotated several times to measure agreement between annotators).
* **Each garment has up to four files that share one timestamp ID**, for example:

  ```
  station1/jan2024/front_2024_01_15_09_12_33.jpg
  station1/jan2024/back_2024_01_15_09_12_33.jpg
  station1/jan2024/brand_2024_01_15_09_12_33.jpg   (missing for ~4-5k garments)
  station1/jan2024/labels_2024_01_15_09_12_33.json
  ```

  The timestamp is the **garment ID**. The project uses it to keep front and back of a garment in the same split.
* All 18 photos examined were 1280×720 (the dataset README says 1280×720 or 1920×1080). The garment lies flat on a table and is often rotated 90°.
* Backgrounds:
  * before 2023: a grey table with yellow measuring tapes;
  * from 2023: white tiles with a **dark 10 × 10 cm grid**.
  * In both, there is a lighting glare spot and a camera stand at the bottom edge.

## 2. Annotations

| What | Available? |
|---|---|
| Bounding boxes | **No** (the authors mention "a few hundred" box annotations, not yet released) |
| Segmentation masks / polygons | **No** |
| `stains` | `None` / `Minor` / `Major` (before Nov 2022: `Yes` / `No`) |
| `holes` | `None` / `Minor` / `Major` (only after 17 Nov 2022) |
| `styleholes` | `true` marks intentional holes (e.g. ripped jeans), which are not damage |
| Damage location | `damageimage` (front/back) + `damageloc` on a 3×3 grid (e.g. "bottom left") + free-text `damage` (often Swedish: *hål* = hole, *fläck* = stain, *smuts* = dirt). Up to 3 per garment. |
| `condition` | 1–5 overall (5 = best); also covers wear, pilling etc. |
| `price` | Price band, suggestive only for station1/2. |

**Conclusion:** every damage label is a garment-level attribute. **No pixel-level labels exist**, so a YOLO
segmentation model cannot be trained on this dataset as it stands.

## 3. How many garments have hole/stain labels?

A stratified random sample was taken from every folder: 1,613 label files were requested and **1,453 were
analysed** (160 failed with HTTP 429 rate limiting).

| | count in sample | share | estimate for all 31,638 garments |
|---|---|---|---|
| stain = Minor/Major/Yes | 317 | 21.8% | ~6,900 |
| hole = Minor/Major | 82 | 5.6% | ~1,800 |
| either | 375 | 25.8% | |
| damaged **and** with a location hint | 201 | 54% of damaged | |

* **station1** from Jul 2023 and all of **station2** have location fields. **station3** (Myrorna) has none and very few holes.
* **station2** has the highest hole rate (7–33% per month). These folders are listed in `config.yaml → dataset.preferred_folders`, which step 2 uses.
* Garments with stains or holes are mostly condition 2–3; clean garments are mostly 4–5.

## 4. Visual check: is the labelled damage visible in the photo?

Nine labelled garments were downloaded and inspected at full resolution.

* **Visible:** grey dirt marks on the hems of light-blue jeans (labelled "stain Major").
* **Not visible:** a "Major hole" on a black T-shirt (not visible even with brightness boosted ×5), a "hole in seam" on a navy T-shirt, and "stained" on a black shirt.
* **Decorative eyelet holes** on the navy T-shirt look like holes but are part of the design.

**Scale:** a 10 cm grid square is about 85 px wide, so roughly 8.5 px per cm. A 1 cm hole is only about
8 px across (about 50 px of area), which is why the model is trained at 1280 px, not the default 640.

Sorters labelled the physical garment, so a label does not guarantee the defect is visible in the photo.
The annotation rule is therefore: **annotate only what you can see; skip images where you can't**.

## 5. Garment isolation (background removal) tests

Garment isolation was tested on 18 real images (9 garments, front and back):

| Method | Result |
|---|---|
| OpenCV GrabCut, colour cue only | Good on dark/coloured garments. **Failed** on light-blue jeans (0.2% of image found), light-blue dress (included table tiles), beige shirt on grey table. |
| OpenCV GrabCut + **grid-line cue** (the garment hides the 10 cm grid) | Fixed the jeans and dress. Remaining errors: grey jeans hems partly missed, table gap between trouser legs included, and the back of the 2022 beige shirt on grey table still mostly missed. This is the **default** (`preprocessing.py`). |
| Zero-shot YOLOE ("garment" text prompt) | **Rejected:** found nothing in 8 of 18 images and had low confidence on most others. |
| YOLO garment model trained on your garment outlines | Supported (`step4_train.py --task garment`). Recommended; its IoU against the OpenCV baseline is measured in step 5. |

## 6. Gaps that require manual annotation

1. **Pixel masks for holes and stains.** These must be drawn by hand on a subset (see `ANNOTATION_GUIDE.md`).
2. **Garment outlines.** They are needed to validate damage % and to train the garment model. This is quick with CVAT's Segment Anything tool.
3. **Visibility.** Labelled defects that are not visible must be skipped, not guessed.
4. **No physical scale.** Areas are reported in pixels. The 10 cm grid could later be used to convert to cm², but this is not implemented.
