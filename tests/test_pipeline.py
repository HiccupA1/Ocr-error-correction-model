"""Unit and integration tests for OpenCV preprocessor and Corrector Pipeline."""
import unittest
import numpy as np
from src.preprocessing.image_processor import ImageProcessor
from src.inference.corrector_pipeline import OCRCorrectorPipeline

class TestPipeline(unittest.TestCase):

    def test_image_processor_dummy_array(self):
        dummy_img = np.ones((100, 100), dtype=np.uint8) * 255
        dummy_img[30:70, 30:70] = 0

        processed = ImageProcessor.preprocess_document(
            dummy_img,
            apply_deskew=False,
            apply_denoise=False,
            binarize_method="otsu"
        )
        self.assertEqual(processed.shape, (100, 100))

    def test_corrector_pipeline_fallback(self):
        pipeline = OCRCorrectorPipeline(model_path_or_name=None, language="en")
        test_text = "Th3 qu1ck br0wn f0x"
        corrected = pipeline.correct_text(test_text)
        self.assertEqual(corrected, test_text)

if __name__ == "__main__":
    unittest.main()
