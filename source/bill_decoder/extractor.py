"""Level 1 extraction and rich bill context extraction using Gemini Vision."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .llm_client import GeminiClient

ChargeType = Literal[
    "energy",
    "fixed",
    "fpa",
    "quarterly_adjustment",
    "surcharge",
    "meter_rent",
    "subsidy",
    "other",
]

TaxType = Literal[
    "gst",
    "electricity_duty",
    "income_tax",
    "municipal_tax",
    "other_tax",
]


class ChargeItem(BaseModel):
    type: ChargeType
    amount: float


class TaxItem(BaseModel):
    type: TaxType
    amount: float


class Level1Bill(BaseModel):
    provider: Literal["KE", "LESCO", "IESCO"]
    tariff: str | None = None
    sanctioned_load_kw: float | None = None
    bill_month: str | None = None
    reading_date: str | None = None
    issue_date: str | None = None
    due_date: str | None = None
    previous_reading: float | None = None
    current_reading: float | None = None
    units_consumed: float | None = None
    charges: list[ChargeItem] = Field(default_factory=list)
    total_charges: float | None = None
    taxes: list[TaxItem] = Field(default_factory=list)
    total_taxes: float | None = None
    current_bill: float | None = None
    arrears: float | None = None
    payable_within_due_date: float | None = None
    payable_after_due_date: float | None = None

    @field_validator("provider", mode="before")
    @classmethod
    def normalize_provider(cls, v: Any) -> str:
        s = str(v or "").strip().upper()
        if s in {"KESC", "K-ELECTRIC", "KELECTRIC", "KE"}:
            return "KE"
        if "LESCO" in s:
            return "LESCO"
        if "IESCO" in s:
            return "IESCO"
        return s


class ExtractionResult(BaseModel):
    level1: Level1Bill
    context: dict[str, Any] = Field(default_factory=dict)


EXTRACTION_PROMPT = """You are an expert Pakistani electricity bill parser for KE (K-Electric), LESCO, and IESCO bills.
Carefully inspect the bill image (including tilted text, small tables, and Urdu notes) and extract BOTH:
1. "level1": exact structured billing fields following the strict schema rules below.
2. "context": supporting details from the bill (12/13-month history, net-metering indicators, FPA/FCA month & amount, late payment surcharges, meter rows, Urdu notes translated to English, and line-item breakdown) for answering customer questions.

STRICT RULES FOR "level1":
- provider: Must be one of "KE", "LESCO", "IESCO". (Note: KESC / K-Electric -> "KE").
- tariff: Exact tariff code as printed (e.g. "A1-R", "A-1a(01)", "A-1A(01)", "A-1b(03)T"). null if unreadable/covered.
- sanctioned_load_kw: Number in kW (labelled Sanc Load, S.Load, or San Load). null if missing.
- bill_month: "YYYY-MM" (e.g. "Apr-26" -> "2026-04", "SEP 26" -> "2026-09", "JUL 2026" -> "2026-07").
- reading_date, issue_date, due_date: "YYYY-MM-DD". Due date is the last date to pay without a late surcharge.
- previous_reading, current_reading, units_consumed: Numbers as printed. If multiple meter rows exist (e.g. net metering or Peak/Off-Peak), use the primary/total energy row or net units as printed in the summary, or null if ambiguous.
- charges: Array of {"type": "...", "amount": number} — one entry per line in the charges section.
  Allowed types: "energy", "fixed", "fpa", "quarterly_adjustment", "surcharge", "meter_rent", "subsidy", "other".
  Rules:
  * Skip blank lines and lines printed as 0.
  * Keep separate entries when the same type appears more than once (e.g., two Variable Upto ... slab lines -> two "energy" entries).
  * Subsidies/reliefs MUST be recorded as negative numbers (e.g. "Subsidies 3332" -> {"type": "subsidy", "amount": -3332}).
  * Credits ending in CR are negative (e.g. "38209CR" -> -38209).
  * On IESCO/LESCO "BILL CHARGES BREAKDOWN", if individual charge lines aren't itemized and only "Total Electricity Charges", "Subsidies", "Total FPA" etc. are shown: include "Total Electricity Charges" (or "Cost of Electricity") as "energy" (or "other" if it's a combined total), "Subsidies" as negative "subsidy", "Total FPA" as "fpa", etc. Do NOT duplicate subtotals like "Net Electricity Charges" if "Total Electricity Charges" and "Subsidies" are already listed.
- total_charges: The printed charges subtotal (e.g. KE "Electricity Charges", IESCO/LESCO "Net Electricity Charges" or "Total Electricity Charges"), or null if none is printed.
- taxes: Array of {"type": "...", "amount": number} — one entry per line in the tax/government section.
  Allowed types: "gst", "electricity_duty", "income_tax", "municipal_tax", "other_tax".
  * Classify by its section, not its name.
  * IMPORTANT: If only a combined tax amount is printed (e.g. IESCO/LESCO "Taxes: 498" or "Taxes: 3,358.23" with no breakdown), return [] for "taxes" and put the amount in "total_taxes".
- total_taxes: The printed tax subtotal (e.g. KE "Taxes and Duties", IESCO/LESCO "Taxes"), or null if none is printed.
- current_bill: Printed amount for this month's bill (e.g. KE "Electricity Charges for current month" / "Current Bill Amount", IESCO/LESCO "Current Bill").
- arrears: Previous dues carried forward. Keep printed sign (e.g. "-0.53", "-75496", "0"). null if blank.
- payable_within_due_date: Amount payable by the due date (negative if ending in CR, e.g. "54770CR" -> -54770).
- payable_after_due_date: Amount payable after due date. If several late amounts are shown, use the HIGHEST. If "NOT TO BE PAID" or blank, use null.
- NEVER recalculate, round, or invent values. Use null for unavailable/covered/unreadable values.
- NEVER include personal identifiers (names, addresses, CNIC, account/reference/consumer/meter numbers).

RULES FOR "context":
Extract all non-identifying details needed to answer customer questions accurately:
- "is_net_metered": true/false
- "net_metering_evidence": short explanation of how you determined net-metered vs standard (e.g. '"NET METERING CONNECTION" printed and export readings shown', or 'Single standard import meter, no export readings or solar tariff').
- "fpa_details": {"amount": number|null, "month": "YYYY-MM or printed month string"|null, "units": number|null, "note": "English summary of any FPA/FCA line or Urdu note"|null}
- "late_payment_surcharges": list of {"label": string, "surcharge_amount": number|null, "payable_amount": number|null}
- "history_months": list of ALL rows from the 12-month or 13-month usage/bill history table, in chronological order from oldest to newest:
  [{"month": "YYYY-MM", "label": "printed label e.g. Sep25", "units": number|null, "bill_amount": number|null, "payment_amount": number|null, "status": string|null}]
  Note: On KE bills, the "13 Month Usage History" bar chart has units for 13 months, and "Billing & Payment History" has the last 3 months' billed & payment amounts — merge or include what is printed, and leave unprinted bill/payment amounts as null!
- "billing_payment_history": list of {"month": string, "billed_amount": number|null, "pay_date": string|null, "payment": number|null} (if a separate payment table is printed, as on KE).
- "meter_readings": list of {"label": string, "previous": number|null, "current": number|null, "units": number|null}
- "urdu_and_board_notes": list of English translations of any Urdu notes or Message Board notices on the bill.
- "line_item_details": list of {"section": "charges|taxes|summary", "name": string, "units": number|null, "rate": number|null, "amount": number|null}

Return a single valid JSON object with top-level keys "level1" and "context". No markdown fences, no commentary."""


def _clean_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _repair_json_text(text: str) -> str:
    """Repair common JSON syntax errors emitted by vision models."""
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"\}\s*\{", "},{", text)
    return text


def _parse_json_object(cleaned: str) -> dict[str, Any]:
    if not isinstance(cleaned, str):
        raise ValueError("Model JSON response must be text.")

    candidates = [cleaned, _repair_json_text(cleaned)]

    start = cleaned.find("{")
    if start >= 0:
        candidates.append(cleaned[start:])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            return data[0]

    raise ValueError(
        "Model did not return valid JSON after syntax cleanup.\n"
        f"Raw: {cleaned[:1000]}"
    )


def extract_bill(client: GeminiClient, image_source: Path | bytes) -> ExtractionResult:
    """Extract Level 1 JSON and rich bill context from a bill image."""
    raw_text = client.generate(
        prompt=EXTRACTION_PROMPT,
        image_source=image_source,
        json_mode=True,
        temperature=0.0,
    )
    cleaned = _clean_json_text(raw_text)
    data = _parse_json_object(cleaned)

    return ExtractionResult.model_validate(data)


def format_level1_json_line(level1: Level1Bill) -> str:
    """Serialize Level1Bill as a compact single-line JSON string."""
    return json.dumps(level1.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
