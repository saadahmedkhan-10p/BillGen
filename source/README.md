# Utility Bill Decoder — Challenge 001

An AI-powered application and batch pipeline that extracts structured billing details (Level 1) from **K-Electric (KE)**, **LESCO**, and **IESCO** electricity bills (including tilted photos, Urdu notes, and redacted PII) and answers customer questions in plain English (Level 2) using extracted data plus deterministic Python calculations.

## Runtime & Dependencies

- **Runtime:** Python 3.12 (`3.12.6`)
- **Dependencies:** Pinned in [`requirements.txt`](./requirements.txt)

## Setup

From the `source/` directory:

```powershell
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create your environment file from `.env.example` and add your Google Gemini API key:

```powershell
Copy-Item .env.example .env
# Edit .env and set API_KEY=<your-google-ai-studio-key>
```

## Run the App

From the `source/` directory:

```powershell
streamlit run app.py
```

The app lets you:
1. Upload a bill image (`.png`, `.jpg`, `.jpeg`, `.webp`) or pick a sample training bill and view it on screen.
2. Extract and inspect Level 1 fields (summary metrics, dates, meter readings, itemized charges & taxes, consumption history chart, and translated Urdu notes).
3. Ask custom or sample Level 2 questions and receive grounded plain-English answers.
4. Run batch CSV generation on the test dataset from the **Batch Generate CSVs** tab.

## Generate `level1.csv` and `level2.csv` (CLI)

From the `source/` directory:

```powershell
python generate_csv.py --bills-dir ..\data\test\bills --level1-template ..\data\test\csv\level1.csv --level2-template ..\data\test\csv\level2.csv --output-dir ..\output
```

This writes `../output/level1.csv` (10 rows) and `../output/level2.csv` (120 rows) preserving the exact template column names and row order.

## Validate Submission CSVs

After generating the CSV files, run:

```powershell
python verify_submission.py
```

The validator checks headers, exact template row order, row counts, all 18 required Level 1 keys, valid single-line JSON, non-empty Level 2 answers, and basic PII patterns.

## AI Usage Disclosure

- **Model & API used in solution:** Google Gemini API (`google-genai` SDK) with `gemini-3.5-flash` (configured via `MODEL_PROVIDER=google` and `MODEL_NAME=gemini-3.5-flash` in `.env`).
- **Prohibited services:** None. No prebuilt invoice/receipt extraction services (Azure prebuilt-invoice, Textract AnalyzeExpense, Mindee) are used.
- **AI coding assistants used to write the code:** Antigravity (Google DeepMind coding agent).

## Key Design Decisions & Known Limitations

- **Single-pass structured extraction + rich context:** `bill_decoder/extractor.py` extracts the strict Level 1 JSON schema (validated with Pydantic) alongside supporting bill context (12/13-month history table, FPA/FCA month & Urdu notes, net-metering indicators, and late payment surcharges) in one vision call per bill.
- **Deterministic Python analytics:** `bill_decoder/analyzer.py` computes averages, summer (Jun–Aug) vs. winter (Dec–Feb) totals/averages, 3-month trends, linear-trend next-month estimates, and payment comparisons in Python before `bill_decoder/qa.py` synthesizes the final plain-English answer.
- **Limitations:**
  - K-Electric bills print 13 months of unit consumption in the bar chart but only 3 months of payment amounts in the Billing & Payment History table; questions about 12-month payment history on KE bills explicitly note this limitation rather than guessing.
  - Heavily blurred or low-resolution meter/table cells may result in `null` fields as required by the no-guessing rule.
