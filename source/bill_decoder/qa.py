"""Level 2 Q&A engine combining extracted bill data, Python analytics, and Gemini."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .analyzer import BillAnalytics
from .extractor import ExtractionResult
from .llm_client import GeminiClient

QA_RULES = """You are a helpful Pakistani electricity bill assistant answering customer questions in plain English.

STRICT RULES:
1. Ground every answer ONLY in the provided bill image, extracted bill JSON, context, and Python-computed analytics. Never invent numbers or use outside tariff/rate slabs.
2. Trust the Python-computed `analytics` for all sums, averages, percentages, differences, and trend estimates. Double-check any detail against the bill image if needed.
3. If the bill does not show a required value (e.g., KE bills only show 3 months of payment amounts instead of 12, or a net-metered bill has no late surcharge), state clearly what is missing instead of guessing.
4. Clearly label any estimate as an estimate and explain the formula/method used (e.g. 12-month linear trend, average monthly bill, or proportional/effective rate from the bill).
5. If a question has more than one reasonable interpretation (e.g., comparing 3-month totals vs monthly averages for summer vs winter, or including vs excluding the current month), briefly state the interpretation used or give both figures.
6. NEVER include personal identifiers (names, addresses, CNIC, reference, account, consumer, or meter numbers).
7. Always answer in clear, concise English (even if parts of the bill are in Urdu). Use "PKR" for currency amounts."""


def _build_payload(extraction: ExtractionResult, analytics: BillAnalytics) -> str:
    payload = {
        "level1": extraction.level1.model_dump(mode="json"),
        "context": extraction.context,
        "analytics": analytics.summary,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _clean_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def answer_single_question(
    client: GeminiClient,
    extraction: ExtractionResult,
    analytics: BillAnalytics,
    question: str,
    image_source: Path | bytes | None = None,
) -> str:
    """Answer one user question about the bill in plain English."""
    prompt = f"""{QA_RULES}

EXTRACTED BILL DATA & PYTHON ANALYTICS:
{_build_payload(extraction, analytics)}

CUSTOMER QUESTION:
{question}

Provide a clear, accurate, plain-English answer (2-5 sentences)."""

    return client.generate(
        prompt=prompt,
        image_source=image_source,
        json_mode=False,
        temperature=0.1,
    )


def answer_questions_batch(
    client: GeminiClient,
    extraction: ExtractionResult,
    analytics: BillAnalytics,
    questions: list[dict[str, str]],
    image_source: Path | bytes | None = None,
) -> dict[str, str]:
    """Answer a list of {question_id, question} items in a single structured call."""
    q_block = json.dumps(questions, ensure_ascii=False, indent=2)
    prompt = f"""{QA_RULES}

EXTRACTED BILL DATA & PYTHON ANALYTICS:
{_build_payload(extraction, analytics)}

QUESTIONS TO ANSWER:
{q_block}

Return a single valid JSON object mapping each "question_id" (e.g. "Q1", "Q2", ...) to its plain-English answer string.
Every question_id MUST be present with a non-empty string answer. No markdown fences."""

    raw = client.generate(
        prompt=prompt,
        image_source=image_source,
        json_mode=True,
        temperature=0.1,
    )
    cleaned = _clean_json_text(raw)
    parsed_raw: Any = json.loads(cleaned)
    parsed: dict[str, Any] = {}
    if isinstance(parsed_raw, dict):
        parsed = parsed_raw
    elif isinstance(parsed_raw, list):
        for elem in parsed_raw:
            if isinstance(elem, dict):
                if "question_id" in elem and "answer" in elem:
                    parsed[str(elem["question_id"])] = elem["answer"]
                else:
                    parsed.update(elem)

    answers: dict[str, str] = {}
    for item in questions:
        qid = item["question_id"]
        ans = str(parsed.get(qid, "")).strip()
        if not ans:
            ans = answer_single_question(
                client=client,
                extraction=extraction,
                analytics=analytics,
                question=item["question"],
                image_source=image_source,
            )
        answers[qid] = ans
    return answers
