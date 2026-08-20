"""Indic OCR synthetic error corruptor simulating Tesseract failures on Tamil and Hindi."""
import unicodedata
from typing import Dict, List, Optional
from src.corruption.base_corruptor import BaseCorruptor

TAMIL_VIRAMA = "\u0BCD"  # Pulli
TAMIL_AA_SIGN = "\u0BBE" # Matra AA
TAMIL_RA = "\u0BB0"

TAMIL_VISUAL_CONFUSIONS: Dict[str, List[str]] = {
    "\u0BA3": ["\u0BA9", "\u0B9F"],  # ண -> ன, ட
    "\u0BA9": ["\u0BA3", "\u0BA9"],  # ன -> ண
    "\u0BB2": ["\u0BB5", "\u0BAA"],  # ல -> வ, ப
    "\u0BB5": ["\u0BB2", "\u0BAA"],  # வ -> ல, ப
    "\u0BA8": ["\u0BA4", "\u0BA8"],  # ந -> த
    "\u0BA4": ["\u0BA8", "\u0B95"],  # த -> ந, க
    "\u0BB4": ["\u0BAE", "\u0B92"],  # ழ -> ம, ஒ
    "\u0BAE": ["\u0BB4", "\u0BAA"],  # ம -> ழ, ப
    "\u0B9F": ["L", "\u0BAA", "1"],  # ட -> L, ப, 1
    "\u0BB0": ["\u0BBE", "J", "r"],  # ர -> ா, J, r
    "\u0BBE": ["\u0BB0", "|", "1"],  # ா -> ர, |, 1
    "\u0BCA": ["\u0BC6\u0BBE", "\u0BC6\u0BB0"], # ொ -> ொ / ெர
    "\u0BCB": ["\u0BC7\u0BBE", "\u0BC7\u0BB0"], # ோ -> ோ / ேர
    "\u0BCC": ["\u0BC6\u0BB3"],                 # ௌ -> ெள
}

HINDI_VIRAMA = "\u094D"   # Halant
HINDI_ANUSVARA = "\u0902" # Bindi
HINDI_CHHOTI_I = "\u093F" # Chhoti I

HINDI_VISUAL_CONFUSIONS: Dict[str, List[str]] = {
    "\u092C": ["\u0935"],          # ब -> व
    "\u0935": ["\u092C"],          # व -> ब
    "\u0918": ["\u0927"],          # घ -> ध
    "\u0927": ["\u0918"],          # ध -> घ
    "\u0936": ["\u0916", "\u0917"],# श -> ख, ग
    "\u0916": ["\u0936", "\u0930\u0935"], # ख -> श, रव
    "\u092E": ["\u092D"],          # म -> भ
    "\u092D": ["\u092E"],          # भ -> म
    "\u0928": ["\u0924"],          # न -> त
    "\u0924": ["\u0928"],          # त -> न
    "\u091F": ["\u0920", "\u0922"],# ट -> ठ, ढ
    "\u0920": ["\u091F", "\u0925"],# ठ -> ट, थ
    "\u092A": ["\u092F", "\u0937"],# प -> य, ष
    "\u092F": ["\u092A", "\u0925"],# य -> प, थ
}

class IndicCorruptor(BaseCorruptor):
    def __init__(
        self,
        lang: str = "tam",
        matra_drop_prob: float = 0.07,
        virama_drop_prob: float = 0.08,
        visual_confuse_prob: float = 0.08,
        space_drop_prob: float = 0.04,
        space_insert_prob: float = 0.03,
        char_delete_prob: float = 0.02,
        seed: Optional[int] = None,
    ):
        super().__init__(seed=seed)
        self.lang = lang.lower()
        self.matra_drop_prob = matra_drop_prob
        self.virama_drop_prob = virama_drop_prob
        self.visual_confuse_prob = visual_confuse_prob
        self.space_drop_prob = space_drop_prob
        self.space_insert_prob = space_insert_prob
        self.char_delete_prob = char_delete_prob

    def _get_confusion_dict(self) -> Dict[str, List[str]]:
        if self.lang.startswith("tam"):
            return TAMIL_VISUAL_CONFUSIONS
        elif self.lang.startswith("hin"):
            return HINDI_VISUAL_CONFUSIONS
        return {}

    def corrupt_text(self, text: str) -> str:
        if not text:
            return text

        text = unicodedata.normalize("NFC", text)
        confusions = self._get_confusion_dict()

        for target, replacements in confusions.items():
            if len(target) > 1 and target in text and self.rng.random() < 0.25:
                text = text.replace(target, self.rng.choice(replacements), 1)

        char_list = list(text)
        output_chars: List[str] = []

        i = 0
        while i < len(char_list):
            ch = char_list[i]

            if ch == " " and self.rng.random() < self.space_drop_prob:
                i += 1
                continue

            if ch != " " and self.rng.random() < self.space_insert_prob:
                output_chars.append(ch)
                output_chars.append(" ")
                i += 1
                continue

            if (ch == TAMIL_VIRAMA or ch == HINDI_VIRAMA) and self.rng.random() < self.virama_drop_prob:
                i += 1
                continue

            category = unicodedata.category(ch)
            if category.startswith("M") and self.rng.random() < self.matra_drop_prob:
                i += 1
                continue

            if ch in confusions and self.rng.random() < self.visual_confuse_prob:
                ch = self.rng.choice(confusions[ch])

            if self.rng.random() < self.char_delete_prob and len(char_list) > 6:
                i += 1
                continue

            output_chars.append(ch)
            i += 1

        result_str = "".join(output_chars)
        return unicodedata.normalize("NFC", result_str) if result_str.strip() else text
