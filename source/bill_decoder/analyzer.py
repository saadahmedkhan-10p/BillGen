"""Deterministic Python calculations on extracted bill data for Level 2 Q&A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .extractor import ExtractionResult


@dataclass
class BillAnalytics:
    """Pre-computed numeric facts grounded in the extracted bill."""

    summary: dict[str, Any]


def _safe_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _month_num(ym: str | None) -> int | None:
    if not ym or "-" not in ym:
        return None
    parts = ym.split("-")
    if len(parts) != 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def compute_bill_analytics(result: ExtractionResult) -> BillAnalytics:
    """Compute exact averages, comparisons, trends, and totals in Python."""
    l1 = result.level1
    ctx = result.context or {}
    raw_history = ctx.get("history_months") or []

    # Normalize history entries
    history: list[dict[str, Any]] = []
    for row in raw_history:
        if not isinstance(row, dict):
            continue
        ym = str(row.get("month") or "").strip() or None
        label = str(row.get("label") or ym or "").strip()
        units = _safe_num(row.get("units"))
        bill_amt = _safe_num(row.get("bill_amount"))
        pay_amt = _safe_num(row.get("payment_amount"))
        history.append(
            {
                "month": ym,
                "label": label,
                "units": units,
                "bill_amount": bill_amt,
                "payment_amount": pay_amt,
                "status": row.get("status"),
            }
        )

    # Separate previous months from current bill_month if both appear in history (e.g., KE 13-month chart)
    prev_history = [h for h in history if h["month"] != l1.bill_month] if l1.bill_month else list(history)
    if not prev_history and history:
        prev_history = list(history)

    # Units across previous 12 months (or all available history if <= 12)
    units_prev = [h for h in prev_history if h["units"] is not None]
    units_all = [h for h in history if h["units"] is not None]

    # Highest units month
    highest_prev = max(units_prev, key=lambda x: x["units"]) if units_prev else None
    highest_all = max(units_all, key=lambda x: x["units"]) if units_all else None

    # Average monthly units
    avg_units_prev = (
        round(sum(h["units"] for h in units_prev) / len(units_prev), 2) if units_prev else None
    )
    avg_units_all = (
        round(sum(h["units"] for h in units_all) / len(units_all), 2) if units_all else None
    )

    # Same month last year
    same_month_last_year = None
    if l1.bill_month and "-" in l1.bill_month:
        try:
            y_str, m_str = l1.bill_month.split("-")
            target_ym = f"{int(y_str) - 1:04d}-{int(m_str):02d}"
            for h in history:
                if h["month"] == target_ym:
                    same_month_last_year = h
                    break
        except ValueError:
            pass

    # Summer (June=6, July=7, August=8) vs Winter (December=12, January=1, February=2)
    summer_rows = [h for h in prev_history if _month_num(h["month"]) in {6, 7, 8} and h["units"] is not None]
    winter_rows = [h for h in prev_history if _month_num(h["month"]) in {12, 1, 2} and h["units"] is not None]
    summer_total = round(sum(h["units"] for h in summer_rows), 2) if summer_rows else None
    winter_total = round(sum(h["units"] for h in winter_rows), 2) if winter_rows else None
    summer_avg = round(summer_total / len(summer_rows), 2) if summer_rows and summer_total is not None else None
    winter_avg = round(winter_total / len(winter_rows), 2) if winter_rows and winter_total is not None else None

    # Last 3 months trend (among previous months, plus noting current month)
    last_3_prev = units_prev[-3:] if len(units_prev) >= 3 else units_prev
    last_3_with_curr = units_all[-3:] if len(units_all) >= 3 else units_all

    # Linear regression / trend on 12 months for next month estimate
    trend_slope = None
    trend_forecast_next = None
    if len(units_prev) >= 3:
        ys = [h["units"] for h in units_prev]
        xs = list(range(len(ys)))
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom > 0:
            slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
            intercept = y_mean - slope * x_mean
            trend_slope = round(slope, 2)
            trend_forecast_next = round(intercept + slope * len(ys), 1)

    # Bill amounts & payments across history
    bill_rows = [h for h in prev_history if h["bill_amount"] is not None]
    avg_monthly_bill = (
        round(sum(h["bill_amount"] for h in bill_rows) / len(bill_rows), 2) if bill_rows else None
    )
    total_12m_bill = round(sum(h["bill_amount"] for h in bill_rows), 2) if bill_rows else None

    payment_check_rows = [
        {
            "month": h["month"] or h["label"],
            "bill_amount": h["bill_amount"],
            "payment_amount": h["payment_amount"],
            "diff": round((h["payment_amount"] or 0) - (h["bill_amount"] or 0), 2)
            if h["bill_amount"] is not None and h["payment_amount"] is not None
            else None,
        }
        for h in prev_history
        if h["bill_amount"] is not None or h["payment_amount"] is not None
    ]

    # Last month's units & bill for Q12 ("If I consume the same units as last month, what would my bill be roughly?")
    last_month_row = prev_history[-1] if prev_history else None
    effective_rate_per_unit = None
    if l1.current_bill is not None and l1.units_consumed and l1.units_consumed != 0:
        effective_rate_per_unit = round(l1.current_bill / l1.units_consumed, 2)

    # Late payment surcharge calculation
    lps_diff = None
    if l1.payable_within_due_date is not None and l1.payable_after_due_date is not None:
        lps_diff = round(l1.payable_after_due_date - l1.payable_within_due_date, 2)

    # Taxes percentage
    tax_pct_of_current = None
    if l1.total_taxes is not None and l1.current_bill and l1.current_bill != 0:
        tax_pct_of_current = round((l1.total_taxes / l1.current_bill) * 100, 2)

    summary = {
        "bill_month": l1.bill_month,
        "current_units": l1.units_consumed,
        "current_bill": l1.current_bill,
        "payable_within_due_date": l1.payable_within_due_date,
        "payable_after_due_date": l1.payable_after_due_date,
        "late_payment_max_extra": lps_diff,
        "total_taxes": l1.total_taxes,
        "tax_pct_of_current_bill": tax_pct_of_current,
        "previous_history_count": len(prev_history),
        "highest_units_prev_history": highest_prev,
        "highest_units_including_current": highest_all,
        "avg_units_prev_history": avg_units_prev,
        "avg_units_including_current": avg_units_all,
        "same_month_last_year": same_month_last_year,
        "summer_jun_aug_rows": summer_rows,
        "summer_total_units": summer_total,
        "summer_avg_units": summer_avg,
        "winter_dec_feb_rows": winter_rows,
        "winter_total_units": winter_total,
        "winter_avg_units": winter_avg,
        "summer_minus_winter_total": (
            round(summer_total - winter_total, 2)
            if summer_total is not None and winter_total is not None
            else None
        ),
        "summer_minus_winter_avg": (
            round(summer_avg - winter_avg, 2)
            if summer_avg is not None and winter_avg is not None
            else None
        ),
        "last_3_prev_months": last_3_prev,
        "last_3_including_current": last_3_with_curr,
        "trend_slope_units_per_month": trend_slope,
        "linear_trend_next_month_units_estimate": trend_forecast_next,
        "bill_history_count": len(bill_rows),
        "total_bill_amount_in_history": total_12m_bill,
        "avg_monthly_bill_in_history": avg_monthly_bill,
        "last_month_row": last_month_row,
        "current_month_effective_rate_pkr_per_unit": effective_rate_per_unit,
        "payment_check_rows": payment_check_rows,
    }
    return BillAnalytics(summary=summary)
