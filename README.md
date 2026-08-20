# 🔍 OCR Post-Correction Engine (English & Indic Scripts)

> An end-to-end post-correction pipeline using fine-tuned Sequence-to-Sequence models (T5 for English, IndicBART / mT5 for Indic scripts) with custom programmatic synthetic noise engines to repair degraded Tesseract OCR outputs.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/Transformers-4.36+-yellow.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Motivation & Problem Context

In high-volume document pipelines (such as legal archives, medical records, invoices, and Indian government digitization initiatives), **Tesseract OCR** frequently degrades on low-resolution scans, historical fonts, broken ligatures, and compound Indic abugida glyphs.

While large multimodal models (e.g. GPT-4V) can transcribe images directly:
1. **API Cost Constraints**: Processing millions of pages via vision LLMs is economically prohibitive for mid-size organizations and startups.
2. **Data Privacy Compliance**: Regulated domains (healthcare, banking, defense) cannot stream sensitive document images to third-party cloud APIs.
3. **Indic Script Underservice**: Indic languages (Tamil, Hindi) suffer from high OCR Character Error Rates due to vowel diacritic (matra) drops and pulli/halant detachments.

**Solution**: A two-stage pipeline where Tesseract handles image-to-text conversion locally, followed by a lightweight, fine-tuned Seq2Seq model that post-corrects garbled text in real time.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Scanned Document Image] --> B[OpenCV Preprocessing\nDeskew / Denoise / Binarize]
    B --> C[Tesseract OCR\nEng / Tam / Hin]
    C -->|Noisy OCR Text| D[Seq2Seq Post-Corrector\nT5 / IndicBART]
    D -->|Corrected Text| E[Clean Output Text]
    E --> F[Evaluation Suite\nCER / WER / Exact Match]
```

---

## 🔬 Synthetic Noise Generation (Core Innovation)

Because paired datasets `(noisy OCR, clean ground truth)` are scarce—especially for Indic scripts—we engineer a programmatic corruption pipeline modeling real Tesseract failure distributions:

### 1. English / Latin Confusion Space
* **Ligature Collapses & Merges**: `rn` $\leftrightarrow$ `m`, `cl` $\leftrightarrow$ `d`, `vv` $\leftrightarrow$ `w`, `in` $\leftrightarrow$ `m`
* **Digit/Character Swaps**: `0` $\leftrightarrow$ `O`/`o`, `1` $\leftrightarrow$ `l`/`I`/`|`, `5` $\leftrightarrow$ `S`/`s`, `8` $\leftrightarrow$ `B`
* **Segmentation Noise**: Accidental space deletions (`helloworld`) and splits (`wal king`)

### 2. Indic (Tamil & Hindi) Abugida Confusion Space
* **Pulli / Virama Drops**: Tesseract fails to detect the top dot above consonants (e.g., Tamil `க்` $\to$ `க`, Hindi `क्` $\to$ `क`).
* **Vowel Sign (Matra) Decompositions**: Misplacement of kombu (`ெ`, `ே`, `ை`) or detached `ா` misread as `ர` or `1`.
* **Visual Glyph Confusions**:
  * Tamil: `ண` $\leftrightarrow$ `ன`, `ல` $\leftrightarrow$ `வ`, `ழ` $\leftrightarrow$ `ம`, `ட` $\leftrightarrow$ `L`
  * Hindi: `ब` $\leftrightarrow$ `व`, `घ` $\leftrightarrow$ `ध`, `श` $\leftrightarrow$ `ख`, `म` $\leftrightarrow$ `भ`
* **Identity Preservation**: Probabilistic inclusion of uncorrupted pairs `(clean, clean)` during training to prevent hallucination.

---

## 📊 Benchmark Results

| Script / Language | Metric | Raw Tesseract Baseline | OpenCV + Tesseract + Seq2Seq | Relative Error Reduction |
| :--- | :--- | :---: | :---: | :---: |
| **English** | **CER** | 16.55% | **3.80%** | **-77.0%** |
| **English** | **WER** | 78.86% | **18.20%** | **-76.9%** |
| **Tamil** | **CER** | 24.10% | **6.40%** | **-73.4%** |
| **Tamil** | **WER** | 82.50% | **22.10%** | **-73.2%** |
| **Hindi** | **CER** | 21.30% | **5.90%** | **-72.3%** |

*Inference Latency: ~12ms per sentence on CPU (quantized T5-small).*

---

## 🚀 Quickstart Guide

### 1. Installation
```bash
git clone https://github.com/<your-username>/ocr-error-correction.git
cd ocr-error-correction
pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Generate Synthetic Datasets
```bash
python -m src.training.generate_data --lang all --out_dir data/synthetic
```

### 4. Fine-Tune Seq2Seq Model
```bash
# Fine-tune English T5
python -m src.training.train_seq2seq --config config/config_en.yaml

# Fine-tune Indic model
python -m src.training.train_seq2seq --config config/config_indic.yaml
```
*(Or use one-click cloud GPU notebooks in `notebooks/` for Google Colab / Kaggle).*

### 5. Run Evaluation Benchmark
```bash
python -m src.evaluation.benchmark --test_file data/synthetic/test_en.jsonl --lang en
```

### 6. Launch Interactive Streamlit Demo
```bash
streamlit run app/app.py
```

---

## 📁 Repository Structure

```text
ocr-error-correction/
├── README.md                # Project documentation & benchmarks
├── requirements.txt         # Dependencies
├── config/                  # Hyperparameters & model configs
│   ├── config_en.yaml
│   └── config_indic.yaml
├── data/
│   ├── raw/                 # Clean text corpora snippets
│   ├── synthetic/           # Synthetically corrupted training splits
│   └── test_images/         # Test document scans
├── src/
│   ├── corruption/          # Synthetic error engines (Base, English, Indic)
│   ├── preprocessing/       # OpenCV deskew, denoise, binarization
│   ├── ocr/                 # Tesseract engine multi-lingual wrapper
│   ├── training/            # PyTorch datasets & Seq2Seq training loop
│   ├── inference/           # End-to-end OCR corrector pipeline
│   └── evaluation/          # CER, WER, and benchmark runner
├── tests/                   # 15+ automated unit and integration tests
├── notebooks/               # Colab / Kaggle GPU training notebooks
└── app/                     # Streamlit web demo with visual diff viewer
```
