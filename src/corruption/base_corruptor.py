"""Base class for synthetic OCR text corruptors."""
import abc
import random
from typing import List, Tuple, Dict, Any, Optional

class BaseCorruptor(abc.ABC):
    """Abstract base class defining interface for text corruption."""

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self.rng = random.Random(seed)

    @abc.abstractmethod
    def corrupt_text(self, text: str) -> str:
        """Corrupt a single clean text string into noisy OCR output."""
        raise NotImplementedError

    def generate_pairs(
        self, texts: List[str], identity_prob: float = 0.10
    ) -> List[Tuple[str, str]]:
        """
        Generate (noisy_input, clean_target) pairs.
        identity_prob controls probability of returning uncorrupted (clean, clean)
        to teach seq2seq models identity preservation and reduce hallucination.
        """
        pairs = []
        for text in texts:
            clean = text.strip()
            if not clean:
                continue
            if self.rng.random() < identity_prob:
                pairs.append((clean, clean))
            else:
                noisy = self.corrupt_text(clean)
                pairs.append((noisy, clean))
        return pairs
