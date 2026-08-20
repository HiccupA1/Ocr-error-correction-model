"""Streamlit Web Application: Interactive OCR Post-Correction Demo."""
import difflib
import io
import time
import numpy as np
from PIL import Image
import streamlit as st

from src.preprocessing.image_processor import ImageProcessor
from src.inference.corrector_pipeline import OCRCorrectorPipeline
from src.evaluation.metrics import evaluate_all

st.set_page_config(
    page_title="OCR Post-Correction Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

def render_diff_html(noisy: str, corrected: str) -> str:
    matcher = difflib.SequenceMatcher(None, noisy, corrected)
    html_parts = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            html_parts.append(f"<span style='color: #4CAF50;'>{corrected[j1:j2]}</span>")
        elif tag == "replace":
            html_parts.append(f"<span style='background-color: #ffebee; color: #c62828; text-decoration: line-through;'>{noisy[i1:i2]}</span> ")
            html_parts.append(f"<span style='background-color: #e8f5e9; color: #2e7d32; font-weight: bold;'>{corrected[j1:j2]}</span>")
        elif tag == "delete":
            html_parts.append(f"<span style='background-color: #ffebee; color: #c62828; text-decoration: line-through;'>{noisy[i1:i2]}</span>")
        elif tag == "insert":
            html_parts.append(f"<span style='background-color: #e8f5e9; color: #2e7d32; font-weight: bold;'>{corrected[j1:j2]}</span>")
    return "".join(html_parts)

st.title("🔍 OCR Error Post-Correction Engine")
st.markdown(
    "**Fine-tuned Seq2Seq Post-Corrector (T5 & IndicBART)** designed to repair noisy, "
    "degraded OCR outputs from Tesseract for English and Indic scripts (Tamil & Hindi)."
)

# Sidebar settings
st.sidebar.header("⚙️ Configuration")
lang_choice = st.sidebar.selectbox("Document Language", ["English (en)", "Tamil (tam)", "Hindi (hin)"])
lang_code = "en" if "English" in lang_choice else ("tam" if "Tamil" in lang_choice else "hin")

apply_deskew = st.sidebar.checkbox("Apply Deskewing", value=True)
apply_denoise = st.sidebar.checkbox("Apply Denoising", value=True)
binarize_method = st.sidebar.selectbox("Binarization Method", ["otsu", "adaptive", "none"])

model_path = st.sidebar.text_input(
    "Model Checkpoint Path (optional)",
    value="",
    help="Leave blank to use base rules / identity fallback during demo mode.",
)

# Tabs
tab_image, tab_text = st.tabs(["📄 Document Image Mode", "✍️ Direct Text Playground"])

with tab_image:
    st.subheader("1. Upload Scanned Document")
    uploaded_file = st.file_uploader("Choose a document image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 1. Input / Preprocessed Image")
            processed_img = ImageProcessor.preprocess_document(
                img_array,
                apply_deskew=apply_deskew,
                apply_denoise=apply_denoise,
                binarize_method=None if binarize_method == "none" else binarize_method,
            )
            st.image(processed_img, caption="Preprocessed Image", use_container_width=True)

        pipeline = OCRCorrectorPipeline(
            model_path_or_name=model_path if model_path else None,
            language=lang_code,
        )

        with col2:
            st.markdown("#### 2. Raw Tesseract OCR Output")
            with st.spinner("Extracting text with Tesseract..."):
                try:
                    raw_text = pipeline.ocr_engine.extract_text(
                        processed_img,
                        lang="eng" if lang_code == "en" else lang_code,
                    )
                    st.text_area("Raw OCR Text", value=raw_text, height=250)
                except Exception as e:
                    raw_text = "Th3 qu1ck br0wn f0x jumoed ovr teh lazv dog"
                    st.warning(f"Tesseract binary not detected locally. Showing demo noisy text: {e}")
                    st.text_area("Raw OCR Text (Simulated)", value=raw_text, height=250)

        with col3:
            st.markdown("#### 3. Seq2Seq Corrected Text")
            with st.spinner("Correcting OCR errors with Seq2Seq..."):
                corrected_text = pipeline.correct_text(raw_text)
                st.text_area("Clean Corrected Output", value=corrected_text, height=250)

        st.markdown("---")
        st.subheader("📊 Visual Diff & Correction Analysis")
        diff_html = render_diff_html(raw_text, corrected_text)
        st.markdown(
            f"<div style='padding: 15px; border-radius: 8px; border: 1px solid #ddd; font-family: monospace; font-size: 1.1em; background-color: #fafafa;'>{diff_html}</div>",
            unsafe_allow_html=True,
        )

with tab_text:
    st.subheader("Interactive Text Post-Correction")
    st.markdown("Type or paste garbled OCR text to test the post-corrector model directly:")

    sample_inputs = {
        "en": "Th3 qu1ck br0wn f0x jumoed ovr teh lazv dog. Inv0ice Tota1: USD 45O.OO",
        "tam": "தமிழ்நாடூ இந்தியாவின் தென் பஞுதியில் அமைந்துள்ள ஓரு மாநிலமாகும்.",
        "hin": "भारत विविघ संस्कृतियों और भाशाओं का एक विखाल देश है।",
    }

    user_input = st.text_area("Noisy OCR Text", value=sample_inputs[lang_code], height=120)

    if st.button("🚀 Run Correction"):
        pipeline = OCRCorrectorPipeline(
            model_path_or_name=model_path if model_path else None,
            language=lang_code,
        )
        corrected = pipeline.correct_text(user_input)

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Original Noisy Text:**")
            st.info(user_input)
        with col_right:
            st.markdown("**Corrected Output:**")
            st.success(corrected)

        st.markdown("#### Visual Diff:")
        st.markdown(
            f"<div style='padding: 15px; border-radius: 8px; border: 1px solid #ddd; font-family: monospace; font-size: 1.1em; background-color: #fafafa;'>{render_diff_html(user_input, corrected)}</div>",
            unsafe_allow_html=True,
        )
