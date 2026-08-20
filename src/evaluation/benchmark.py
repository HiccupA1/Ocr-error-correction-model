"""Benchmark evaluation script for comparing Raw OCR vs Corrected OCR."""
import argparse
import time
from typing import List, Dict
from src.training.dataset import OCRCorrectionDataset
from src.evaluation.metrics import evaluate_all
from src.inference.corrector_pipeline import OCRCorrectorPipeline

def run_benchmark(test_file: str, model_path: str = None, lang: str = "en"):
    print(f"Loading benchmark test set from: {test_file}")
    dataset = OCRCorrectionDataset.from_jsonl(test_file)

    noisy_inputs = [item["noisy_raw"] for item in dataset]
    ground_truth = [item["target"] for item in dataset]

    # Baseline Raw OCR Metrics
    baseline_metrics = evaluate_all(noisy_inputs, ground_truth)

    pipeline = OCRCorrectorPipeline(model_path_or_name=model_path, language=lang)

    start_time = time.perf_counter()
    corrected_outputs = [pipeline.correct_text(text) for text in noisy_inputs]
    elapsed_time = time.perf_counter() - start_time

    corrected_metrics = evaluate_all(corrected_outputs, ground_truth)
    avg_latency_ms = (elapsed_time / max(len(noisy_inputs), 1)) * 1000

    print("\n=======================================================")
    print(f"                 BENCHMARK REPORT ({lang.upper()})")
    print("=======================================================")
    print(f"{'Metric':<20} | {'Raw Tesseract':<15} | {'Corrected Model':<15}")
    print("-------------------------------------------------------")
    print(f"{'Character Error (CER)':<20} | {baseline_metrics['cer']:<15.2%} | {corrected_metrics['cer']:<15.2%}")
    print(f"{'Word Error (WER)':<20} | {baseline_metrics['wer']:<15.2%} | {corrected_metrics['wer']:<15.2%}")
    print(f"{'Exact Match':<20} | {baseline_metrics['exact_match']:<15.2%} | {corrected_metrics['exact_match']:<15.2%}")
    print("-------------------------------------------------------")
    print(f"Average Inference Latency: {avg_latency_ms:.2f} ms/sequence")
    print("=======================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCR post-correction benchmark.")
    parser.add_argument("--test_file", type=str, default="data/synthetic/test_en.jsonl")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--lang", type=str, default="en")
    args = parser.parse_args()
    run_benchmark(args.test_file, args.model_path, args.lang)
