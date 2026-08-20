"""Unit tests for English and Indic synthetic corruption engines."""
import unittest
from src.corruption.english_corruptor import EnglishCorruptor
from src.corruption.indic_corruptor import IndicCorruptor, TAMIL_VIRAMA, HINDI_VIRAMA

class TestCorruptors(unittest.TestCase):

    def test_english_corruptor_basic(self):
        corruptor = EnglishCorruptor(seed=42)
        sample_text = "The quick brown fox jumps over the lazy dog."
        corrupted = corruptor.corrupt_text(sample_text)
        self.assertIsInstance(corrupted, str)
        self.assertGreater(len(corrupted), 0)

    def test_english_corruptor_deterministic_seed(self):
        c1 = EnglishCorruptor(seed=123)
        c2 = EnglishCorruptor(seed=123)
        text = "Machine learning and artificial intelligence in document digitization."
        self.assertEqual(c1.corrupt_text(text), c2.corrupt_text(text))

    def test_english_generate_pairs(self):
        corruptor = EnglishCorruptor(seed=42)
        texts = [
            "Invoice Total: USD 450.00",
            "Payment due on 12-05-2024",
            "Customer Name: John Doe",
        ]
        pairs = corruptor.generate_pairs(texts, identity_prob=0.0)
        self.assertEqual(len(pairs), 3)
        for noisy, clean in pairs:
            self.assertIsInstance(noisy, str)
            self.assertIsInstance(clean, str)
            self.assertGreater(len(noisy), 0)
            self.assertGreater(len(clean), 0)

    def test_indic_corruptor_tamil(self):
        corruptor = IndicCorruptor(lang="tam", seed=42)
        sample_tamil = "தமிழ்நாடு இந்தியாவின் தென் பகுதியில் அமைந்துள்ளது."
        corrupted = corruptor.corrupt_text(sample_tamil)
        self.assertIsInstance(corrupted, str)
        self.assertGreater(len(corrupted), 0)

    def test_indic_corruptor_hindi(self):
        corruptor = IndicCorruptor(lang="hin", seed=42)
        sample_hindi = "भारत दक्षिण एशिया में स्थित एक विशाल देश है।"
        corrupted = corruptor.corrupt_text(sample_hindi)
        self.assertIsInstance(corrupted, str)
        self.assertGreater(len(corrupted), 0)

    def test_identity_preservation(self):
        corruptor = EnglishCorruptor(seed=42)
        texts = ["Valid clean sentence."]
        pairs = corruptor.generate_pairs(texts, identity_prob=1.0)
        self.assertEqual(pairs[0][0], pairs[0][1])

if __name__ == "__main__":
    unittest.main()
