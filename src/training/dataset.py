"""PyTorch Dataset implementation for Seq2Seq OCR error post-correction."""
import json
import os
from typing import Dict, List, Optional, Union
from src.corruption.base_corruptor import BaseCorruptor
from src.corruption.english_corruptor import EnglishCorruptor
from src.corruption.indic_corruptor import IndicCorruptor

class OCRCorrectionDataset:
    """
    Lightweight dataset container managing (noisy_input, clean_target) pairs
    with prefix formatting for sequence-to-sequence fine-tuning.
    """

    def __init__(
        self,
        data: List[Dict[str, str]],
        prefix: str = "fix ocr: ",
    ):
        self.data = data
        self.prefix = prefix

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        item = self.data[idx]
        source_text = f"{self.prefix}{item['noisy']}"
        target_text = item["clean"]
        return {"source": source_text, "target": target_text, "noisy_raw": item["noisy"]}

    @classmethod
    def from_jsonl(cls, file_path: str, prefix: str = "fix ocr: ") -> "OCRCorrectionDataset":
        """Load dataset directly from a JSONL file."""
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return cls(data, prefix=prefix)

    def save_jsonl(self, file_path: str) -> None:
        """Export dataset items to JSONL format."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            for item in self.data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


def generate_synthetic_split(
    clean_lines: List[str],
    corruptor: BaseCorruptor,
    identity_prob: float = 0.10,
) -> List[Dict[str, str]]:
    """
    Generate synthetic (noisy, clean) pairs from clean text lines.
    """
    pairs = corruptor.generate_pairs(clean_lines, identity_prob=identity_prob)
    return [{"noisy": noisy, "clean": clean} for noisy, clean in pairs]
