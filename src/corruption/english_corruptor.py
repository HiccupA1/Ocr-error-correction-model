"""English OCR synthetic error corruptor simulating Tesseract failure patterns."""
import string
from typing import Dict, List, Optional
from src.corruption.base_corruptor import BaseCorruptor

MULTI_CHAR_CONFUSIONS: Dict[str, List[str]] = {
    "rn": ["m", "rm"],
    "m": ["rn", "nn", "in"],
    "cl": ["d", "ol"],
    "d": ["cl", "ol"],
    "vv": ["w"],
    "w": ["vv", "uu"],
    "in": ["m"],
    "li": ["u", "ll"],
    "ri": ["n"],
    "nn": ["m"],
    "fi": ["fl", "f1", "ti"],
    "fl": ["fi", "f1"],
    "ii": ["u", "ll"],
}

SINGLE_CHAR_CONFUSIONS: Dict[str, List[str]] = {
    "0": ["O", "o", "Q", "D"],
    "O": ["0", "Q", "D", "o"],
    "o": ["0", "c", "e"],
    "1": ["l", "I", "|", "i", "!"],
    "l": ["1", "I", "|", "i", "!"],
    "I": ["1", "l", "|", "i", "T"],
    "i": ["1", "l", "!"],
    "2": ["Z", "z"],
    "Z": ["2", "z"],
    "z": ["2", "s"],
    "5": ["S", "s"],
    "S": ["5", "s", "$"],
    "s": ["5", "z"],
    "8": ["B", "&"],
    "B": ["8", "3", "R"],
    "6": ["b", "G"],
    "b": ["6", "h", "d"],
    "9": ["g", "q"],
    "g": ["9", "q"],
    "q": ["9", "g", "p"],
    "c": ["e", "o", "("],
    "e": ["c", "o"],
    "u": ["v", "n"],
    "v": ["u", "y", "/"],
    "h": ["b", "li"],
    "k": ["lc", "k"],
    "t": ["l", "+", "f"],
    "f": ["t", "r"],
    ",": [".", "'"],
    ".": [",", ":"],
    ";": [":", "!"],
    ":": [";", "."],
    "-": ["_", "--", "~"],
}

class EnglishCorruptor(BaseCorruptor):
    """Corrupts English text using realistic Tesseract OCR failure distributions."""

    def __init__(
        self,
        char_sub_prob: float = 0.08,
        char_delete_prob: float = 0.015,
        char_insert_prob: float = 0.015,
        space_drop_prob: float = 0.03,
        space_insert_prob: float = 0.03,
        case_flip_prob: float = 0.02,
        seed: Optional[int] = None,
    ):
        super().__init__(seed=seed)
        self.char_sub_prob = char_sub_prob
        self.char_delete_prob = char_delete_prob
        self.char_insert_prob = char_insert_prob
        self.space_drop_prob = space_drop_prob
        self.space_insert_prob = space_insert_prob
        self.case_flip_prob = case_flip_prob

    def _corrupt_multi_chars(self, text: str) -> str:
        result = text
        for target, replacements in MULTI_CHAR_CONFUSIONS.items():
            if target in result and self.rng.random() < 0.25:
                replacement = self.rng.choice(replacements)
                result = result.replace(target, replacement, 1)
        return result

    def corrupt_text(self, text: str) -> str:
        if not text:
            return text

        corrupted = self._corrupt_multi_chars(text)
        char_list = list(corrupted)
        output_chars: List[str] = []

        i = 0
        while i < len(char_list):
            ch = char_list[i]

            # Space drop
            if ch == " " and self.rng.random() < self.space_drop_prob:
                i += 1
                continue

            # Space insert
            if ch.isalpha() and self.rng.random() < self.space_insert_prob:
                output_chars.append(ch)
                output_chars.append(" ")
                i += 1
                continue

            # Random char delete
            if self.rng.random() < self.char_delete_prob and len(char_list) > 5:
                i += 1
                continue

            # Char substitution
            if ch in SINGLE_CHAR_CONFUSIONS and self.rng.random() < self.char_sub_prob:
                ch = self.rng.choice(SINGLE_CHAR_CONFUSIONS[ch])
            elif self.rng.random() < (self.char_sub_prob * 0.2):
                if ch.isalpha():
                    ch = self.rng.choice(string.ascii_letters)
                elif ch.isdigit():
                    ch = self.rng.choice(string.digits)

            # Random char insert
            if self.rng.random() < self.char_insert_prob:
                noise_char = self.rng.choice(["`", "'", ".", "-", "1", "l", " "])
                output_chars.append(noise_char)

            # Case flip
            if ch.isalpha() and self.rng.random() < self.case_flip_prob:
                ch = ch.swapcase()

            output_chars.append(ch)
            i += 1

        result_str = "".join(output_chars)
        return result_str if result_str.strip() else text
