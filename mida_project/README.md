# MIDA — Multimodal Intelligent Document Auditor

An end-to-end pipeline that reads scanned invoices/receipts, extracts key
fields (Vendor, Date, Total Amount), and flags financially anomalous
transactions using unsupervised ML.

```
Image/PDF upload
      │
      ▼
[1] OCR (EasyOCR)            -> raw text + coordinates
      │
      ▼
[2] Entity Extraction        -> Vendor, Date, Total Amount
    (spaCy NER + regex heuristics)
      │
      ▼
[3] Anomaly Detection        -> Risk Score (0-100), verdict
    (Isolation Forest on vendor/category baselines)
      │
      ▼
[4] Streamlit UI             -> image + entities + risk score
```

## Project structure

```
mida_project/
├── app.py                      # Streamlit UI (entry point)
├── train_anomaly_model.py      # Generates mock data + trains Isolation Forest
├── requirements.txt
├── modules/
│   ├── ocr_extractor.py        # Step 1: EasyOCR wrapper
│   ├── entity_extractor.py     # Step 2: NER (spaCy + regex)
│   └── anomaly_detector.py     # Step 3: Isolation Forest inference
├── models/                     # Saved model + stats (created by training script)
└── sample_data/                # Mock transaction CSV (created by training script)
```

## Setup

```bash
# 1. Create environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. (PDF support only) install poppler
#    Mac:    brew install poppler
#    Ubuntu: sudo apt-get install poppler-utils
#    Windows: download poppler binaries and add to PATH

# 4. Train the anomaly detection model (one-time; generates mock data)
python train_anomaly_model.py

# 5. Launch the app
streamlit run app.py
```

## How each step works

### Step 1 — OCR (`modules/ocr_extractor.py`)
Uses **EasyOCR** to detect and read text regions in the uploaded image,
returning each text block with its bounding box and confidence score.
PDFs are converted to an image (first page) via `pdf2image` before OCR.

*Swap-in upgrade:* replace `OCRExtractor` internals with a Hugging Face
`LayoutLM` pipeline if you want layout-aware extraction — the rest of
the pipeline doesn't need to change since it only depends on the
returned text.

### Step 2 — Entity Extraction (`modules/entity_extractor.py`)
A **hybrid** approach:
- spaCy's pretrained NER model tags candidate ORG entities near the top
  of the document (likely vendor names).
- Regex handles dates and monetary values, since generic NER models
  aren't trained to know *which* number is the actual total vs. a
  line-item price. A `TOTAL_KEYWORDS` heuristic (scanning bottom-up,
  explicitly skipping "Subtotal") resolves that ambiguity.

This is a defensible, realistic design choice — most production invoice
systems combine a general NER model with domain-specific rules rather
than relying on NER alone.

### Step 3 — Anomaly Detection (`modules/anomaly_detector.py` + `train_anomaly_model.py`)
- `train_anomaly_model.py` builds a synthetic dataset of transactions
  across 10 vendors/categories (with a small number of injected outliers
  to sanity-check the model), computes per-vendor/category average
  spend, and fits a **scikit-learn `IsolationForest`**.
- At inference time, the extracted `(vendor, amount, category)` is
  converted into 6 features (amount, log-amount, vendor average,
  ratio-to-vendor-average, category average, day-of-week) and scored.
- The `ratio_to_vendor_avg` feature is the strongest fraud signal — e.g.
  a "Local Cafe" receipt for $5,000 has a ratio of ~700x, and is flagged
  immediately.

**To use this for real:** replace `train_anomaly_model.py`'s synthetic
data generator with a CSV/SQL export of your actual historical expense
data (same columns: vendor, category, amount, day_of_week), then rerun
the script.

### Step 4 — Streamlit UI (`app.py`)
Two-column layout: uploaded document image on the left, and on the
right — raw OCR text (collapsible), a structured entity table, and the
final Risk Score with human-readable reasons for the verdict.

## Getting a real dataset (optional, for a stronger portfolio piece)
Search Kaggle for **"SROIE Dataset"** (Scanned Receipts OCR and
Information Extraction) — thousands of receipt images with ground-truth
text, useful for evaluating OCR/NER accuracy quantitatively (e.g.
Character Error Rate, field-level F1) rather than only qualitatively.

## Known limitations (worth mentioning in an interview — shows maturity)
- The anomaly model is trained on **synthetic** data; real fraud
  patterns are more subtle (e.g. duplicate invoices, split transactions
  to stay under approval thresholds — features not modeled here).
- Rule-based total/date extraction can fail on non-English or highly
  irregular receipt layouts; a fine-tuned LayoutLM/Donut model would
  generalize better.
- EasyOCR accuracy drops on blurry photos/low-light scans — worth adding
  an image-quality pre-check (blur detection, deskewing) as a future step.
