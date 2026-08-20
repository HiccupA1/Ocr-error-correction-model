"""Unit tests for OCRCorrectionDataset and dataset synthesis pipeline."""
import os
import tempfile
import unittest
from src.corruption.english_corruptor import EnglishCorruptor
from src.training.dataset import OCRCorrectionDataset, generate_synthetic_split

class TestOCRDataset(unittest.TestCase):

    def setUp(self):
        self.corruptor = EnglishCorruptor(seed=42)
        self.sample_lines = [
            "Quick brown fox.",
            "Invoice amount is USD 100.",
        ]

    def test_generate_synthetic_split(self):
        split = generate_synthetic_split(self.sample_lines, self.corruptor, identity_prob=0.0)
        self.assertEqual(len(split), 2)
        self.assertIn("noisy", split[0])
        self.assertIn("clean", split[0])
        self.assertEqual(split[0]["clean"], "Quick brown fox.")

    def test_dataset_indexing_and_prefix(self):
        split = [{"noisy": "Qu1ck fox", "clean": "Quick fox"}]
        dataset = OCRCorrectionDataset(split, prefix="fix ocr: ")
        self.assertEqual(len(dataset), 1)
        item = dataset[0]
        self.assertEqual(item["source"], "fix ocr: Qu1ck fox")
        self.assertEqual(item["target"], "Quick fox")
        self.assertEqual(item["noisy_raw"], "Qu1ck fox")

    def test_save_and_load_jsonl(self):
        split = [
            {"noisy": "Qu1ck fox", "clean": "Quick fox"},
            {"noisy": "Tot4l USD 100", "clean": "Total USD 100"},
        ]
        dataset = OCRCorrectionDataset(split)
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = os.path.join(tmp_dir, "test.jsonl")
            dataset.save_jsonl(file_path)
            self.assertTrue(os.path.exists(file_path))

            loaded = OCRCorrectionDataset.from_jsonl(file_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1]["target"], "Total USD 100")

if __name__ == "__main__":
    unittest.main()
