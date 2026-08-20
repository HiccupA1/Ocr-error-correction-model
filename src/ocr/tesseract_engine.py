"""Tesseract OCR wrapper with multi-language support and fallback handling."""
import os
from typing import Dict, List, Optional, Union
import numpy as np

try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None
    Image = None

class TesseractEngine:
    """Wrapper around PyTesseract for robust document text extraction."""

    def __init__(self, tesseract_cmd: Optional[str] = None):
        self.tesseract_cmd = tesseract_cmd
        if pytesseract is not None and tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def extract_text(
        self,
        image_input: Union[str, np.ndarray],
        lang: str = "eng",
        psm: int = 3,
        oem: int = 1,
    ) -> str:
        """Extract text from an image with specified language and page segmentation mode."""
        if pytesseract is None:
            raise ImportError("pytesseract is not installed. Install via pip install pytesseract.")

        config = f"--oem {oem} --psm {psm}"
        try:
            raw_text = pytesseract.image_to_string(image_input, lang=lang, config=config)
            return raw_text.strip()
        except Exception as e:
            raise RuntimeError(
                f"Tesseract OCR failed. Make sure Tesseract is installed with language '{lang}'. Error: {e}"
            )

    def extract_data(
        self,
        image_input: Union[str, np.ndarray],
        lang: str = "eng",
    ) -> Dict[str, List]:
        """Extract detailed word-level bounding boxes and confidences."""
        if pytesseract is None:
            raise ImportError("pytesseract is not installed.")
        return pytesseract.image_to_data(image_input, lang=lang, output_type=pytesseract.Output.DICT)
