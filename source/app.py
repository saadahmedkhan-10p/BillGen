"""Streamlit UI for Utility Bill Decoder (Challenge 001)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from bill_decoder.analyzer import compute_bill_analytics
from bill_decoder.config import ConfigError, load_settings
from bill_decoder.extractor import extract_bill
from bill_decoder.llm_client import GeminiClient, LLMClientError
from bill_decoder.qa import answer_single_question
from generate_csv import run_batch

REPO_ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="Utility Bill Decoder",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Utility Bill Decoder")
st.caption("Decode KE, LESCO, and IESCO electricity bills into structured data and plain-English answers.")

with st.sidebar:
    st.header("Configuration")
    api_key_input = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="Uses API_KEY from source/.env if blank",
        help="Optional override if API_KEY is not set in source/.env.",
    )
    st.divider()
    st.markdown(
        "**Supported Providers**\n"
        "- K-Electric (`KE`)\n"
        "- `LESCO`\n"
        "- `IESCO`"
    )

tab_decode, tab_batch = st.tabs(["Decode & Ask Questions", "Batch Generate CSVs"])

with tab_decode:
    col_input, col_sample = st.columns([2, 1])
    with col_input:
        uploaded = st.file_uploader(
            "Upload a bill image (PNG, JPG, JPEG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
        )
    with col_sample:
        sample_files = sorted((REPO_ROOT / "data" / "train" / "bills").glob("*")) if (REPO_ROOT / "data" / "train" / "bills").exists() else []
        sample_names = ["(None)"] + [p.name for p in sample_files]
        selected_sample = st.selectbox("Or pick a sample training bill", sample_names)

    image_bytes: bytes | None = None
    image_label: str | None = None

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_label = uploaded.name
    elif selected_sample != "(None)":
        sample_path = REPO_ROOT / "data" / "train" / "bills" / selected_sample
        if sample_path.exists():
            image_bytes = sample_path.read_bytes()
            image_label = selected_sample

    if image_bytes is not None:
        # Reset cached extraction if the image changed
        if st.session_state.get("bill_label") != image_label or st.session_state.get("bill_bytes") != image_bytes:
            st.session_state["bill_label"] = image_label
            st.session_state["bill_bytes"] = image_bytes
            st.session_state.pop("extraction", None)
            st.session_state.pop("analytics", None)
            st.session_state.pop("qa_history", None)

        left_col, right_col = st.columns([1, 1.35], gap="large")

        with left_col:
            st.subheader(f"Bill Image: {image_label}")
            try:
                img = Image.open(Path(REPO_ROOT / "data" / "train" / "bills" / image_label)) if uploaded is None else Image.open(uploaded)
                st.image(img, use_container_width=True)
            except (UnidentifiedImageError, OSError) as exc:
                st.error(f"Could not display image: {exc}")

            if st.button("Extract Bill Details", type="primary", use_container_width=True):
                try:
                    settings = load_settings(api_key_override=api_key_input or None)
                    client = GeminiClient(settings)
                    with st.spinner("Reading bill with Gemini Vision..."):
                        extraction = extract_bill(client, image_bytes)
                        analytics = compute_bill_analytics(extraction)
                    st.session_state["extraction"] = extraction
                    st.session_state["analytics"] = analytics
                    st.session_state["qa_history"] = []
                except ConfigError as exc:
                    st.error(str(exc))
                except (LLMClientError, ValueError) as exc:
                    st.error(f"Extraction failed: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Unexpected error: {exc}")

        with right_col:
            extraction = st.session_state.get("extraction")
            analytics = st.session_state.get("analytics")

            if extraction is None:
                st.info("Click **Extract Bill Details** to parse the bill and ask questions.")
            else:
                l1 = extraction.level1
                ctx = extraction.context or {}

                st.subheader("Extracted Summary (Level 1)")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Provider", l1.provider)
                m2.metric("Bill Month", l1.bill_month or "N/A")
                m3.metric("Units Consumed", f"{l1.units_consumed:g}" if l1.units_consumed is not None else "N/A")
                m4.metric("Current Bill", f"PKR {l1.current_bill:,.2f}" if l1.current_bill is not None else "N/A")

                m5, m6, m7, m8 = st.columns(4)
                m5.metric("Payable (Due Date)", f"PKR {l1.payable_within_due_date:,.2f}" if l1.payable_within_due_date is not None else "N/A")
                m6.metric("Payable (After Due)", f"PKR {l1.payable_after_due_date:,.2f}" if l1.payable_after_due_date is not None else "N/A")
                m7.metric("Arrears", f"PKR {l1.arrears:,.2f}" if l1.arrears is not None else "N/A")
                m8.metric("Tariff / S.Load", f"{l1.tariff or 'N/A'} / {l1.sanctioned_load_kw or 'N/A'} kW")

                st.markdown(
                    f"**Dates:** Reading `{l1.reading_date or 'N/A'}` · "
                    f"Issue `{l1.issue_date or 'N/A'}` · "
                    f"Due `{l1.due_date or 'N/A'}`  \n"
                    f"**Readings:** Previous `{l1.previous_reading if l1.previous_reading is not None else 'N/A'}` → "
                    f"Current `{l1.current_reading if l1.current_reading is not None else 'N/A'}`"
                )

                c_col, t_col = st.columns(2)
                with c_col:
                    st.markdown("**Charges**")
                    if l1.charges:
                        st.dataframe(
                            pd.DataFrame([c.model_dump() for c in l1.charges]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.caption("No itemized charges extracted.")
                    st.caption(f"Total Charges: {l1.total_charges if l1.total_charges is not None else 'N/A'}")

                with t_col:
                    st.markdown("**Taxes**")
                    if l1.taxes:
                        st.dataframe(
                            pd.DataFrame([t.model_dump() for t in l1.taxes]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.caption("No itemized taxes (combined total only).")
                    st.caption(f"Total Taxes: {l1.total_taxes if l1.total_taxes is not None else 'N/A'}")

                # Consumption History Chart (Stretch Goal)
                history_months = ctx.get("history_months") or []
                chart_rows = [
                    {"Month": h.get("label") or h.get("month"), "Units": h.get("units")}
                    for h in history_months
                    if h.get("units") is not None
                ]
                if chart_rows:
                    st.markdown("**Consumption History (Units)**")
                    df_chart = pd.DataFrame(chart_rows).set_index("Month")
                    st.bar_chart(df_chart)

                # Urdu / Board Notes & Raw JSON
                notes = ctx.get("urdu_and_board_notes") or []
                if notes:
                    with st.expander("Translated Urdu & Message Board Notes"):
                        for note in notes:
                            st.write(f"- {note}")

                with st.expander("View Raw Level 1 JSON"):
                    st.code(json.dumps(l1.model_dump(mode="json"), indent=2), language="json")

                st.divider()
                st.subheader("Ask Questions About This Bill (Level 2)")

                quick_qs = [
                    "How much of my bill is taxes?",
                    "Is this a net-metered (solar) connection or a standard connection? How did you tell?",
                    "Which month in the last 12 months had the highest units consumed?",
                    "If I don't pay on time, what late payment surcharges will be added?",
                ]
                chosen_quick = st.selectbox("Quick sample questions (optional)", ["(Type your own below)"] + quick_qs)
                default_q = "" if chosen_quick == "(Type your own below)" else chosen_quick
                user_q = st.text_input("Your question", value=default_q, placeholder="e.g. How much fuel adjustment am I being charged?")

                if st.button("Get Answer", use_container_width=True):
                    if not user_q.strip():
                        st.warning("Please enter a question first.")
                    else:
                        try:
                            settings = load_settings(api_key_override=api_key_input or None)
                            client = GeminiClient(settings)
                            with st.spinner("Analyzing bill and calculating answer..."):
                                ans = answer_single_question(
                                    client=client,
                                    extraction=extraction,
                                    analytics=analytics,
                                    question=user_q.strip(),
                                    image_source=image_bytes,
                                )
                            st.session_state.setdefault("qa_history", []).insert(0, (user_q.strip(), ans))
                        except ConfigError as exc:
                            st.error(str(exc))
                        except (LLMClientError, ValueError) as exc:
                            st.error(f"Could not answer question: {exc}")

                for q_text, a_text in st.session_state.get("qa_history", []):
                    with st.chat_message("user"):
                        st.write(q_text)
                    with st.chat_message("assistant"):
                        st.write(a_text)

with tab_batch:
    st.subheader("Generate Submission CSVs (`level1.csv` & `level2.csv`)")
    st.write("Runs the exact same extraction and Q&A pipeline across all test bills.")

    bills_dir_str = st.text_input("Test bills folder", value=str(REPO_ROOT / "data" / "test" / "bills"))
    l1_tpl_str = st.text_input("Level 1 CSV template", value=str(REPO_ROOT / "data" / "test" / "csv" / "level1.csv"))
    l2_tpl_str = st.text_input("Level 2 CSV template", value=str(REPO_ROOT / "data" / "test" / "csv" / "level2.csv"))
    out_dir_str = st.text_input("Output folder", value=str(REPO_ROOT / "output"))

    if st.button("Run Batch Generation", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        def on_progress(idx: int, total: int, msg: str) -> None:
            progress_bar.progress(min(idx / max(total, 1), 1.0))
            status_text.text(msg)

        try:
            out1, out2 = run_batch(
                bills_dir=Path(bills_dir_str),
                level1_template=Path(l1_tpl_str),
                level2_template=Path(l2_tpl_str),
                output_dir=Path(out_dir_str),
                api_key_override=api_key_input or None,
                progress_callback=on_progress,
            )
            st.success(f"Generated:\n- `{out1}`\n- `{out2}`")
            col_d1, col_d2 = st.columns(2)
            col_d1.download_button("Download level1.csv", data=out1.read_bytes(), file_name="level1.csv", mime="text/csv")
            col_d2.download_button("Download level2.csv", data=out2.read_bytes(), file_name="level2.csv", mime="text/csv")
        except ConfigError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Batch run failed: {exc}")
