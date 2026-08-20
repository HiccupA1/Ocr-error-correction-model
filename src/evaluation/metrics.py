"""Evaluation metrics: CER (Character Error Rate) and WER (Word Error Rate)."""
from typing import List, Dict, Union, Tuple, Sequence
import time

def levenshtein_distance(s1: Sequence, s2: Sequence) -> int:
    """Compute Levenshtein edit distance between two sequences (chars or words)."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],    # deletion
                    dp[i][j - 1],    # insertion
                    dp[i - 1][j - 1] # substitution
                )
    return dp[m][n]

def compute_cer(predictions: List[str], references: List[str]) -> float:
    """
    Compute Character Error Rate (CER) = Total Character Edits / Total Reference Characters.
    """
    total_edits = 0
    total_chars = 0

    for pred, ref in zip(predictions, references):
        pred_chars = list(pred)
        ref_chars = list(ref)
        edits = levenshtein_distance(pred_chars, ref_chars)
        total_edits += edits
        total_chars += len(ref_chars)

    if total_chars == 0:
        return 0.0
    return total_edits / total_chars

def compute_wer(predictions: List[str], references: List[str]) -> float:
    """
    Compute Word Error Rate (WER) = Total Word Edits / Total Reference Words.
    """
    total_edits = 0
    total_words = 0

    for pred, ref in zip(predictions, references):
        pred_words = pred.strip().split()
        ref_words = ref.strip().split()
        edits = levenshtein_distance(pred_words, ref_words)
        total_edits += edits
        total_words += len(ref_words)

    if total_words == 0:
        return 0.0
    return total_edits / total_words

def compute_exact_match(predictions: List[str], references: List[str]) -> float:
    """Compute exact sentence match accuracy (0.0 to 1.0)."""
    if not references:
        return 0.0
    matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    return matches / len(references)

def evaluate_all(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute complete metric dictionary."""
    return {
        "cer": round(compute_cer(predictions, references), 4),
        "wer": round(compute_wer(predictions, references), 4),
        "exact_match": round(compute_exact_match(predictions, references), 4),
    }
