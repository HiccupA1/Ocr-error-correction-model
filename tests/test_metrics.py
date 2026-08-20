"""Unit tests for CER, WER, and exact match evaluation metrics."""
import unittest
from src.evaluation.metrics import compute_cer, compute_wer, compute_exact_match, evaluate_all

class TestMetrics(unittest.TestCase):

    def test_perfect_match(self):
        refs = ["The quick brown fox", "Invoice total is 100"]
        preds = ["The quick brown fox", "Invoice total is 100"]

        self.assertEqual(compute_cer(preds, refs), 0.0)
        self.assertEqual(compute_wer(preds, refs), 0.0)
        self.assertEqual(compute_exact_match(preds, refs), 1.0)

    def test_cer_single_char_error(self):
        refs = ["book"]
        preds = ["bock"]
        self.assertEqual(compute_cer(preds, refs), 0.25)

    def test_wer_single_word_error(self):
        refs = ["The quick brown fox"]
        preds = ["The fast brown fox"]
        self.assertEqual(compute_wer(preds, refs), 0.25)

    def test_evaluate_all_summary(self):
        refs = ["hello world"]
        preds = ["helo world"]
        metrics = evaluate_all(preds, refs)
        self.assertIn("cer", metrics)
        self.assertIn("wer", metrics)
        self.assertIn("exact_match", metrics)
        self.assertGreater(metrics["cer"], 0.0)

if __name__ == "__main__":
    unittest.main()
