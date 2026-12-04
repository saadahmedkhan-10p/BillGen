"""Validate generated submission CSV files against the challenge templates."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


REQUIRED_LEVEL1_KEYS = {
    "provider", "tariff", "sanctioned_load_kw", "bill_month", "reading_date",
    "issue_date", "due_date", "previous_reading", "current_reading",
    "units_consumed", "charges", "total_charges", "taxes", "total_taxes",
    "current_bill", "arrears", "payable_within_due_date", "payable_after_due_date",
}

PII_PATTERNS = [
    re.compile(r"\b\d{5}-\d{7}-\d\b"),
    re.compile(r"\b(?:account|consumer|reference|meter)\s*(?:number|no\.?|#)?\s*[:#]?\s*[A-Za-z0-9-]{5,}", re.I),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_level1(template_path: Path, output_path: Path) -> list[str]:
    errors: list[str] = []
    with template_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["bill_id", "json"]:
            errors.append("level1 header must be exactly: bill_id,json")
        template_rows = list(reader)

    if not output_path.exists():
        return ["level1.csv is missing"] + errors

    rows = read_rows(output_path)
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["bill_id", "json"]:
            errors.append("level1.csv header must be exactly: bill_id,json")

    if len(rows) != len(template_rows):
        errors.append(f"level1.csv has {len(rows)} data rows; expected {len(template_rows)}")

    for index, (template_row, output_row) in enumerate(zip(template_rows, rows), start=1):
        if output_row.get("bill_id") != template_row["bill_id"]:
            errors.append(f"level1 row {index}: bill_id mismatch or wrong template order")
        raw_json = (output_row.get("json") or "").strip()
        if not raw_json:
            errors.append(f"level1 row {index}: empty json cell")
            continue
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            errors.append(f"level1 row {index}: invalid JSON ({exc})")
            continue
        if not isinstance(parsed, dict):
            errors.append(f"level1 row {index}: JSON value must be an object")
            continue
        missing = sorted(REQUIRED_LEVEL1_KEYS - set(parsed))
        if missing:
            errors.append(f"level1 row {index}: missing required keys: {', '.join(missing)}")
        if parsed.get("provider") not in {"KE", "LESCO", "IESCO"}:
            errors.append(f"level1 row {index}: invalid provider")
    return errors


def validate_level2(template_path: Path, output_path: Path) -> list[str]:
    errors: list[str] = []
    with template_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["bill_id", "question_id", "question", "answer"]:
            errors.append("level2 header must be exactly: bill_id,question_id,question,answer")
        template_rows = list(reader)

    if not output_path.exists():
        return ["level2.csv is missing"] + errors

    rows = read_rows(output_path)
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["bill_id", "question_id", "question", "answer"]:
            errors.append("level2.csv header must be exactly: bill_id,question_id,question,answer")

    if len(rows) != len(template_rows):
        errors.append(f"level2.csv has {len(rows)} data rows; expected {len(template_rows)}")

    for index, (template_row, output_row) in enumerate(zip(template_rows, rows), start=1):
        if (
            output_row.get("bill_id") != template_row["bill_id"]
            or output_row.get("question_id") != template_row["question_id"]
            or output_row.get("question") != template_row["question"]
        ):
            errors.append(f"level2 row {index}: template fields mismatch or wrong template order")
        answer = (output_row.get("answer") or "").strip()
        if not answer:
            errors.append(f"level2 row {index}: empty answer")
            continue
        if any(pattern.search(answer) for pattern in PII_PATTERNS):
            errors.append(f"level2 row {index}: possible PII detected")
    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Validate Utility Bill Decoder submission CSVs.")
    parser.add_argument("--level1-template", type=Path, default=repo_root / "data" / "test" / "csv" / "level1.csv")
    parser.add_argument("--level2-template", type=Path, default=repo_root / "data" / "test" / "csv" / "level2.csv")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "output")
    args = parser.parse_args()

    errors = validate_level1(args.level1_template, args.output_dir / "level1.csv")
    errors += validate_level2(args.level2_template, args.output_dir / "level2.csv")
    if errors:
        print("Validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print("Validation passed:")
    print("- level1.csv: exact template order and valid Level 1 JSON")
    print("- level2.csv: exact template order and non-empty answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
