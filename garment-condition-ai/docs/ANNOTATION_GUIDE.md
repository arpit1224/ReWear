# Manual annotation guide (CVAT)

The dataset has no pixel masks, so you need to draw them for a subset. Step 2 has already chosen the
garments and downloaded their photos into `data/raw_images/`.

**Tool:** CVAT (free, browser-based, at https://app.cvat.ai). Its *Segment Anything* tool outlines a
garment in one or two clicks. Roboflow works too (see the end of this guide).

## Labels

| Label | Shape | What to draw |
|---|---|---|
| `garment` | polygon | The whole garment outline. **Every image.** |
| `hole` | polygon | Missing fabric: holes, tears, open seams, wherever you see the table or lining through the fabric. |
| `stain` | polygon | Discoloured patches: stains, dirt marks, sweat marks, yellowing, local colour irregularities. |

The names must be exactly `garment`, `hole` and `stain`, in lowercase.

## Setting up CVAT (one time)

1. Create an account at https://app.cvat.ai.
2. **Projects → + → Create a new project**, named `garment-defects`.
   * Add the labels `garment`, `hole` and `stain` (type *Polygon*, or *Any*). Click **Submit & Open**.
3. Inside the project, **+ → Create a new task**. Use one task per ~100 images, e.g. `batch-01`.
   * Under **Select files**, drag in images from `data/raw_images/`.
   * Free-plan limits on tasks and storage change over time. If you hit one, use fewer, larger tasks or delete finished tasks after exporting.
4. Open the task, then open the **job** to start annotating.

## Annotating an image (2–5 minutes each)

Keep `data/annotation_candidates.csv` open beside CVAT. For each garment it gives the type, which view
(front/back) is damaged, a rough position, and the sorter's note translated from Swedish. The position is
approximate, so **search the whole garment**.

1. **Garment outline.** Open **AI Tools → Interactors → Segment Anything**, choose the label `garment`,
   click 2–3 points on the garment, and press **N** to finish. Check the edges, and fix any tag or table that
   got included. Or use the polygon tool (**N**, click around the edge, **N** again).
2. **Zoom in** with the mouse wheel. Defects are small: a 1 cm hole is only about 8 pixels wide.
3. **Holes.** Use the polygon tool with label `hole` and trace the opening closely.
4. **Stains.** Use label `stain` and follow the edge of the discolouration. A diffuse dirty hem is one polygon covering the visibly darker area.
5. Annotate **every** visible hole and stain, not only the one mentioned in the CSV. A missed defect teaches the model to ignore that kind of defect.
6. Press **Ctrl+S** often.

**Do NOT label** any of these:
* decorative holes (eyelets, lace, mesh, ripped-jeans styling);
* prints, patterns and logos;
* shadows, creases and folds;
* care labels and price tags;
* pilling or fading (not trained classes);
* anything on the table.

**Can't see the labelled defect?** If you are not sure you can outline it, don't guess. Add the image's
file name (e.g. `front_2024_02_07_07_10_43.jpg`) to `data/annotations/skip_images.txt`, one per line. Blurry
or badly lit photos go in the same file. Clean garments get only the garment outline.

## Exporting

1. **Projects → garment-defects → ⋮ → Export dataset**.
2. Format: **COCO 1.0**. Leave **Save images** unticked.
3. Unzip the download and copy `annotations/instances_default.json` to
   `garment-condition-ai/data/annotations/instances_default.json`.
4. Run `python step3_prepare_yolo_dataset.py`.

## How much to annotate?

| Phase | Garments (hole / stain / clean) | Images | Time |
|---|---|---|---|
| Pilot (test the whole pipeline end-to-end) | 40 / 40 / 15 | ~190 | 6–10 h |
| Full | 150 / 150 / 60 (step 2 default) | ~720 | 25–40 h |

Start with the pilot:
```
python step2_select_and_download.py --holes 40 --stains 40 --clean 15
```
Train, evaluate and look at the errors, then annotate more. Step 2 keeps the earlier garments and adds new
ones, because the selection is seeded.

**Annotation quality (good for your report):** ask a second person to annotate ~20 of the test images
independently. Then compare the two sets with the same IoU and damage-% measures. Human-vs-human agreement is a
realistic upper limit for the model.

## Using Roboflow instead

1. Create an **Instance Segmentation** project with the classes `garment`, `hole` and `stain`, and upload `data/raw_images/`.
2. Annotate with **Smart Polygon**.
3. Generate a version **without resize or augmentation**. The project does its own preprocessing and augmentation, training set only.
4. Export in **COCO Segmentation** format. Roboflow gives one file per split; pass them all:
   ```
   python step3_prepare_yolo_dataset.py --coco path/train/_annotations.coco.json path/valid/_annotations.coco.json path/test/_annotations.coco.json
   ```
   Roboflow's own split is ignored. Step 3 re-splits by garment ID.

Note: the Roboflow free plan makes projects public. The dataset is CC BY 4.0, so this is permitted.
