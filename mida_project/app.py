"""
app.py
------
Step 4 of MIDA: Streamlit UI Presentation

Layout:
    Left column  -> uploaded document image
    Right column -> extracted raw OCR text, structured entities table,
                    and the Risk/Anomaly Score with a verdict.

Run with:
    streamlit run app.py
"""

import io
import datetime
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from modules.ocr_extractor import OCRExtractor, load_pdf_first_page_as_array
from modules.entity_extractor import EntityExtractor
from modules.anomaly_detector import AnomalyDetector

st.set_page_config(page_title="MIDA — Multimodal Intelligent Document Auditor", layout="wide")


# ---------------------------------------------------------------------
# Cache heavy objects so they load ONCE per session, not on every rerun.
# ---------------------------------------------------------------------
@st.cache_resource
def load_ocr_engine():
    return OCRExtractor(languages=["en"], gpu=False)


@st.cache_resource
def load_entity_extractor():
    return EntityExtractor(use_spacy=True)


@st.cache_resource
def load_anomaly_detector():
    return AnomalyDetector()


def guess_category(vendor: str, known_vendors: dict) -> str:
    """Best-effort category lookup; falls back to 'General' for unseen vendors."""
    return known_vendors.get(vendor, "General")


def main():
    st.title("🧾 MIDA — Multimodal Intelligent Document Auditor")
    st.caption(
        "Upload a scanned invoice / receipt / prescription. MIDA runs OCR → "
        "Entity Extraction → Anomaly Detection end-to-end."
    )

    with st.sidebar:
        st.header("About this pipeline")
        st.markdown(
            "- **Step 1 — OCR:** EasyOCR reads text + coordinates from the image.\n"
            "- **Step 2 — NER:** spaCy + regex heuristics extract Vendor, Date, Total.\n"
            "- **Step 3 — Anomaly Detection:** Isolation Forest scores the transaction "
            "against historical vendor/category baselines.\n"
        )
        st.divider()
        category_override = st.selectbox(
            "Category (optional override)",
            ["Auto-detect", "Coffee/Food", "Travel", "Lodging", "Office Supplies",
             "Electronics", "Retail", "Software", "General"],
        )
        st.caption(
            "If OCR/NER can't infer category confidently, choose it manually so "
            "the anomaly model compares against the right baseline."
        )

    uploaded_file = st.file_uploader(
        "Upload invoice / receipt (JPG, PNG, or PDF)",
        type=["jpg", "jpeg", "png", "pdf"],
    )

    if uploaded_file is None:
        st.info("👆 Upload a document to begin the audit.")
        return

    file_bytes = uploaded_file.read()

    # --- Load image into a numpy array (handle PDF vs image) ---
    if uploaded_file.type == "application/pdf":
        tmp_path = "temp_uploaded.pdf"
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)
        image_array = load_pdf_first_page_as_array(tmp_path)
    else:
        image_array = np.array(Image.open(io.BytesIO(file_bytes)).convert("RGB"))

    col_left, col_right = st.columns([1, 1.3])

    with col_left:
        st.subheader("📄 Uploaded Document")
        st.image(image_array, use_container_width=True)

    # --- Step 1: OCR ---
    with st.spinner("Running OCR..."):
        ocr_engine = load_ocr_engine()
        ocr_results = ocr_engine.extract_text_from_image(image_array)
        full_text = ocr_engine.join_text(ocr_results)

    # --- Step 2: Entity Extraction ---
    with st.spinner("Extracting entities..."):
        entity_extractor = load_entity_extractor()
        entities = entity_extractor.extract(full_text)

    # --- Step 3: Anomaly Detection ---
    known_vendor_categories = {
        "Starbucks": "Coffee/Food", "Local Cafe": "Coffee/Food",
        "Uber": "Travel", "Delta Airlines": "Travel",
        "Marriott Hotels": "Lodging", "Staples": "Office Supplies",
        "Best Buy": "Electronics", "Target": "Retail",
        "AWS": "Software", "Zoom": "Software",
    }
    vendor_name = entities.vendor_name or "Unknown Vendor"
    category = (
        category_override if category_override != "Auto-detect"
        else guess_category(vendor_name, known_vendor_categories)
    )
    day_of_week = datetime.datetime.now().weekday()

    anomaly_result = None
    detector_error = None
    try:
        detector = load_anomaly_detector()
        anomaly_result = detector.predict(
            vendor=vendor_name,
            amount=entities.total_amount,
            category=category,
            day_of_week=day_of_week,
        )
    except RuntimeError as e:
        detector_error = str(e)

    with col_right:
        st.subheader("🔎 Extracted Text (raw OCR)")
        with st.expander("Show raw OCR output", expanded=False):
            st.text(full_text if full_text.strip() else "No text detected.")

        st.subheader("🏷️ Structured Entities")
        entity_df = pd.DataFrame(
            {
                "Field": ["Vendor Name", "Date", "Total Amount", "Category (used)"],
                "Extracted Value": [
                    entities.vendor_name or "—",
                    entities.date or "—",
                    f"{entities.total_amount:,.2f}" if entities.total_amount is not None else "—",
                    category,
                ],
            }
        )
        st.table(entity_df)

        if entities.all_amounts_found:
            st.caption(f"All monetary values detected on the document: {entities.all_amounts_found}")

        st.subheader("🚨 Risk / Anomaly Assessment")
        if detector_error:
            st.warning(
                f"Anomaly model not available yet: {detector_error}\n\n"
                "Run `python train_anomaly_model.py` first to generate the model."
            )
        elif anomaly_result is not None:
            score = anomaly_result.risk_score
            m1, m2 = st.columns(2)
            m1.metric("Risk Score (0-100)", f"{score:.1f}")
            m2.metric("Verdict", "⚠️ ANOMALY" if anomaly_result.is_anomaly else "✅ Normal")

            st.progress(min(int(score), 100) / 100)

            st.markdown("**Why this score:**")
            for reason in anomaly_result.reasons:
                st.markdown(f"- {reason}")

    st.divider()
    st.caption(
        "MIDA is a portfolio/demo project. The anomaly model is trained on a small "
        "synthetic dataset (`train_anomaly_model.py`) — replace with real historical "
        "expense data for production use."
    )


if __name__ == "__main__":
    main()
