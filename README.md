# OCR Error Post-Correction Pipeline (English & Indic)

An end-to-end post-correction pipeline using fine-tuned Seq2Seq models (T5 for English, IndicBART / mT5 for Indic scripts) with custom synthetic noise engines to correct Tesseract errors on degraded documents.

## Architecture
1. **OpenCV Preprocessing**: Deskewing, denoising, and adaptive binarization.
2. **OCR Engine**: Tesseract (Image -> Noisy Text).
3. **Synthetic Corruption Engine**: Custom confusion rules & matra/abugida noise.
4. **Seq2Seq Post-Corrector**: Fine-tuned T5 / IndicBART (Noisy Text -> Clean Text).
5. **Evaluation**: CER (Character Error Rate), WER (Word Error Rate), and Latency.
6. **Streamlit UI**: Side-by-side interactive visual comparison.