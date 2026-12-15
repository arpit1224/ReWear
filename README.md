# ReWear: price pre-loved clothing from a photo

ReWear is a pricing tool for thrift and resale sellers. The seller uploads a photo of a second-hand
garment and enters what it cost new. ReWear then:

1. **Inspects the photo with AI (Google Gemini).** It names the garment, colour, brand and category, and
   lists visible defects such as stains, holes and fading, with an estimate of how much of the garment
   each one covers.
2. **Grades the condition from A to D** using fixed, published rules, not the AI's opinion.
3. **Suggests a resale price** with a transparent formula:
   `original price × condition factor × brand factor`.
4. **Asks the seller to check.** The seller confirms or corrects the grade and price before the piece
   counts as *ready to list*.
5. **Writes the listing.** It produces a ready-to-paste title and description, keeps an inventory, and
   exports everything to CSV.

> The AI looks, the rules decide, the person confirms.

## Grading and pricing

| Grade | Rule (visible damage as % of the garment) | Condition factor |
|---|---|---|
| A | No defects, or one tiny stain (≤ 0.10%) | × 0.60 |
| B | Under 2% | × 0.45 |
| C | 2% to 8% | × 0.25 |
| D | Over 8%, two or more holes, or one hole of 1% or more | × 0.10 |

Brand factor: budget × 0.90, mid-range × 1.00, premium × 1.20.

**Example:** jeans that cost ₹2,400 new, mid-range brand, Grade A:
₹2,400 × 0.60 × 1.00 = **₹1,440**.

The rules and factors live in [`config.yaml`](garment-condition-ai/config.yaml). They are first estimates
and have not yet been checked against real resale prices.

## Run it on your computer

You need **Python 3.12** and a free **Gemini API key** from
[Google AI Studio](https://aistudio.google.com/apikey).

### 1. Get the code

```bash
git clone https://github.com/arpit1224/ReWear.git
cd ReWear/garment-condition-ai
```

(Or download the ZIP from GitHub, unzip it, and open the `garment-condition-ai` folder in a terminal.)

### 2. Add your API key

Create a file named `.env` inside `garment-condition-ai` containing:

```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env`. It is listed in `.gitignore` so it stays on your computer.

### 3a. Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

If PowerShell says *running scripts is disabled*, skip the activate line and use
`.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.venv\Scripts\python.exe app.py`.

### 3b. Mac (Terminal)

**Easiest:** open Terminal in the `garment-condition-ai` folder and run:

```bash
bash start-mac.sh
```

It checks Python, installs everything the first time, asks for the API key if `.env` is missing, picks a free
port and opens the browser. Later runs start in seconds.

**Or step by step:**

Check your Python version with `python3 --version`. If it is older than 3.12 or missing, install it from
[python.org](https://www.python.org/downloads/macos/) or with Homebrew (`brew install python@3.12`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PORT=5001 python app.py
```

Open http://127.0.0.1:5001.

On a Mac, port 5000 is usually taken by **AirPlay Receiver**, which is why the commands above use 5001. If
you see *Address already in use*, pick another number, such as `PORT=5050`.

Next time, only the last two steps are needed: `source .venv/bin/activate`, then `PORT=5001 python app.py`.

### Stopping and restarting

Press **Ctrl+C** in the terminal to stop the site. Restart it after changing `.env` or the page templates.
If the page looks old after an update, hard-refresh with **Ctrl+F5** (Windows) or **Cmd+Shift+R** (Mac).

## Put it online (Vercel)

1. Import this repository on Vercel.
2. Set **Root Directory** to `garment-condition-ai`, and leave **Framework Preset** as *Other*.
3. Under **Environment Variables**, add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`).
4. Deploy. Open `/api/health` on your site: it should show `"inference_ready": true`.

Notes for the free plan:

- **Large phone photos:** these are shrunk in the browser before upload, to stay under Vercel's 4.5 MB
  request limit.
- **Temporary storage:** saved pieces and photos are kept only for a while. Each result keeps its own
  photo, so a fresh result always shows correctly. For a permanent inventory, use a host with a disk, such
  as Render (see [`render.yaml`](garment-condition-ai/render.yaml)), or a hosted database.

## Project layout

```
garment-condition-ai/
├── app.py                  the website (Flask): upload, result, seller check, inventory, CSV
├── templates/index.html    the page layout
├── static/                 styles (style.css) and browser behaviour (app.js)
├── garment_ai/
│   ├── gemini_assessor.py  sends the photo to Gemini and reads its answer
│   ├── gemini_pipeline.py  turns Gemini's answer into damage %, grade and price
│   ├── grading.py          the A–D rules, including the "what if" checks
│   └── pricing.py          the price formula
├── config.yaml             grading thresholds and price factors
├── tests/test_app.py       14 automated tests
└── step1_…step5_*.py       earlier approach: training a YOLO detector (see below)
```

Run the tests from the `garment-condition-ai` folder, with the virtual environment active (Windows or Mac):

```bash
python -m unittest tests.test_app
```

## Two approaches

The project first trained its own detector (YOLO) on the RISE second-hand clothing dataset (Zenodo record
13788681, about 31,600 garments). That dataset has no pixel-level stain or hole labels, so a real model
would need hand-annotated images first. The scripts for that route are kept in `garment-condition-ai`, and
[its README](garment-condition-ai/README.md) explains them step by step.

The website now uses Gemini instead. It works without training data, but its damage percentages are
visual estimates, not measurements. That is why every result is checked by the seller.

## Limits

- No accuracy figures yet. Measuring them needs garments graded by an expert to compare against.
- Price factors are preliminary and not yet validated against real sales.
- Gemini can only judge what is visible in the photo. It cannot detect smell, hidden damage or fabric
  strength.
- No user accounts. This is a single-seller prototype.
