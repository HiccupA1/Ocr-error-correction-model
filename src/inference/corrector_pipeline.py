"""End-to-End OCR Post-Correction Pipeline."""
import os
from typing import Dict, Optional, Union
import numpy as np
from src.preprocessing.image_processor import ImageProcessor
from src.ocr.tesseract_engine import TesseractEngine

class OCRCorrectorPipeline:
    """
    Connects Vision Preprocessing -> Tesseract OCR -> Seq2Seq Post-Correction Model.
    """

    def __init__(
        self,
        model_path_or_name: Optional[str] = None,
        language: str = "en",
        prefix: str = "fix ocr: ",
        device: str = "cpu",
    ):
        self.language = language
        self.prefix = prefix
        self.device = device
        self.preprocessor = ImageProcessor()
        self.ocr_engine = TesseractEngine()
        self.tokenizer = None
        self.model = None

        if model_path_or_name:
            self._load_model(model_path_or_name)

    def _load_model(self, model_path_or_name: str) -> None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        print(f"Loading correction model from: {model_path_or_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path_or_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path_or_name).to(self.device)
        self.model.eval()

    def correct_text(self, noisy_text: str, max_length: int = 256) -> str:
        """Direct text-to-text post-correction."""
        if not noisy_text.strip():
            return ""

        if self.model is None or self.tokenizer is None:
            return noisy_text

        import torch
        prompt = f"{self.prefix}{noisy_text}"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=3,
                early_stopping=True,
                repetition_penalty=1.1,
            )

        corrected = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return corrected.strip()

    def process_image(
        self,
        image_input: Union[str, np.ndarray],
        ocr_lang: Optional[str] = None,
    ) -> Dict[str, Union[str, np.ndarray]]:
        """
        Run end-to-end: Image -> Preprocess -> Tesseract -> Seq2Seq Post-Correction.
        """
        preprocessed_img = self.preprocessor.preprocess_document(image_input)
        lang = ocr_lang or ("eng" if self.language == "en" else "tam")
        raw_ocr_text = self.ocr_engine.extract_text(preprocessed_img, lang=lang)
        corrected_text = self.correct_text(raw_ocr_text)

        return {
            "preprocessed_image": preprocessed_img,
            "raw_ocr_text": raw_ocr_text,
            "corrected_text": corrected_text,
        }
