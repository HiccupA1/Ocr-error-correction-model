"""OpenCV image preprocessing pipeline for scanned document enhancement."""
import math
from typing import Tuple, Optional, Union
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

class ImageProcessor:
    """Document image enhancer applying deskewing, denoising, and binarization."""

    @staticmethod
    def is_available() -> bool:
        return cv2 is not None

    @classmethod
    def load_image(cls, image_input: Union[str, np.ndarray]) -> np.ndarray:
        """Load image from filepath or return ndarray."""
        if isinstance(image_input, str):
            if cv2 is None:
                raise ImportError("OpenCV (cv2) is required to load images from file path.")
            img = cv2.imread(image_input)
            if img is None:
                raise FileNotFoundError(f"Could not load image from: {image_input}")
            return img
        return image_input

    @classmethod
    def convert_to_grayscale(cls, img: np.ndarray) -> np.ndarray:
        if cv2 is None or len(img.shape) == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @classmethod
    def deskew(cls, gray: np.ndarray) -> np.ndarray:
        """Detect document skew angle and rotate to 0 degrees."""
        if cv2 is None:
            return gray

        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))

        if len(coords) < 50:
            return gray

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle

        if abs(angle) < 0.5:
            return gray

        (h, w) = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated

    @classmethod
    def denoise(cls, gray: np.ndarray) -> np.ndarray:
        """Remove salt-and-pepper noise via median blur."""
        if cv2 is None:
            return gray
        return cv2.medianBlur(gray, 3)

    @classmethod
    def binarize(cls, gray: np.ndarray, method: str = "otsu") -> np.ndarray:
        """Binarize document image using Otsu or Adaptive Gaussian threshold."""
        if cv2 is None:
            return gray

        if method == "adaptive":
            return cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    @classmethod
    def preprocess_document(
        cls,
        image_input: Union[str, np.ndarray],
        apply_deskew: bool = True,
        apply_denoise: bool = True,
        binarize_method: str = "otsu",
    ) -> np.ndarray:
        """Run full preprocessing pipeline on a document image."""
        img = cls.load_image(image_input)
        gray = cls.convert_to_grayscale(img)

        if apply_deskew:
            gray = cls.deskew(gray)
        if apply_denoise:
            gray = cls.denoise(gray)
        if binarize_method:
            gray = cls.binarize(gray, method=binarize_method)

        return gray
