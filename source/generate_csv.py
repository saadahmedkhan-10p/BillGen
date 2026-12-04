"""CLI batch runner to generate output/level1.csv and output/level2.csv from test templates."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from bill_decoder.analyzer import compute_bill_analytics
from bill_decoder.config import ConfigError, load_settings
from bill_decoder.extractor import extract_bill, format_level1_json_line
from bill_decoder.llm_client import GeminiClient, LLMClientError
from bill_decoder.qa import answer_questions_batch


def find_bill_image(bills_dir: Path, bill_id: str) -> Path:
    """Locate the bill image matching bill_id (.png, .jpg, .jpeg)."""
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = bills_dir / f"{bill_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No image found for bill_id '{bill_id}' in {bills_dir}")


def run_batch(
    bills_dir: Path,
    level1_template: Path,
    level2_template: Path,
    output_dir: Path,
    api_key_override: str | None = None,
    progress_callback=None,
) -> tuple[Path, Path]:
    """Run extraction + Q&A on all bills in templates and write output CSVs."""
    settings = load_settings(api_key_override=api_key_override)
    client = GeminiClient(settings)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_level1 = output_dir / "level1.csv"
    out_level2 = output_dir / "level2.csv"

    with level1_template.open("r", encoding="utf-8", newline="") as f:
        l1_rows = list(csv.DictReader(f))

    with level2_template.open("r", encoding="utf-8", newline="") as f:
        l2_rows = list(csv.DictReader(f))

    # Group Level 2 questions by bill_id while preserving original row order
    questions_by_bill: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in l2_rows:
        questions_by_bill[row["bill_id"]].append(
            {"question_id": row["question_id"], "question": row["question"]}
        )

    extractions = {}
    total = len(l1_rows)
    for idx, row in enumerate(l1_rows, start=1):
        bill_id = row["bill_id"].strip()
        if progress_callback:
            progress_callback(idx, total, f"Processing {bill_id} ({idx}/{total})...")
        else:
            print(f"[{idx}/{total}] Processing {bill_id}...")

        img_path = find_bill_image(bills_dir, bill_id)
        extraction = None
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                extraction = extract_bill(client, img_path)
                break
            except (ValueError, LLMClientError) as exc:
                last_error = exc
                if progress_callback:
                    progress_callback(idx, total, f"Retrying {bill_id} ({attempt + 2}/3)...")
                else:
                    print(f"Retrying {bill_id} ({attempt + 2}/3)...")
        if extraction is None:
            raise RuntimeError(
                f"Bill {bill_id} extraction failed after 3 attempts: {last_error}"
            ) from last_error
        analytics = compute_bill_analytics(extraction)
        extractions[bill_id] = (extraction, analytics, img_path)
        row["json"] = format_level1_json_line(extraction.level1)

    # Answer Level 2 questions per bill
    answers_map: dict[tuple[str, str], str] = {}
    for idx, (bill_id, (extraction, analytics, img_path)) in enumerate(extractions.items(), start=1):
        bill_qs = questions_by_bill.get(bill_id, [])
        if not bill_qs:
            continue
        if progress_callback:
            progress_callback(idx, total, f"Answering Q1-Q{len(bill_qs)} for {bill_id}...")
        else:
            print(f"[{idx}/{total}] Answering {len(bill_qs)} questions for {bill_id}...")

        batch_ans = answer_questions_batch(
            client=client,
            extraction=extraction,
            analytics=analytics,
            questions=bill_qs,
            image_source=img_path,
        )
        for qid, ans in batch_ans.items():
            answers_map[(bill_id, qid)] = ans

    for row in l2_rows:
        key = (row["bill_id"].strip(), row["question_id"].strip())
        row["answer"] = answers_map.get(key, "")

    with out_level1.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bill_id", "json"])
        writer.writeheader()
        writer.writerows(l1_rows)

    with out_level2.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bill_id", "question_id", "question", "answer"])
        writer.writeheader()
        writer.writerows(l2_rows)

    return out_level1, out_level2


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate level1.csv and level2.csv for utility bills.")
    parser.add_argument("--bills-dir", type=Path, default=repo_root / "data" / "test" / "bills")
    parser.add_argument("--level1-template", type=Path, default=repo_root / "data" / "test" / "csv" / "level1.csv")
    parser.add_argument("--level2-template", type=Path, default=repo_root / "data" / "test" / "csv" / "level2.csv")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "output")
    args = parser.parse_args()

    try:
        out1, out2 = run_batch(
            bills_dir=args.bills_dir,
            level1_template=args.level1_template,
            level2_template=args.level2_template,
            output_dir=args.output_dir,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Batch generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Done!\n- {out1}\n- {out2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
