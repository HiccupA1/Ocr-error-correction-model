"""Seq2Seq fine-tuning script for OCR post-correction using HuggingFace Transformers."""
import argparse
import os
import sys
import yaml
from typing import Dict, Any

def compute_metrics_builder(tokenizer):
    import evaluate
    cer_metric = evaluate.load("cer")
    wer_metric = evaluate.load("wer")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = [[(l if l != -100 else tokenizer.pad_token_id) for l in label] for label in labels]
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]

        cer = cer_metric.compute(predictions=decoded_preds, references=decoded_labels)
        wer = wer_metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"cer": cer, "wer": wer}

    return compute_metrics

def train(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    from transformers import (
        AutoTokenizer,
        AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )
    from datasets import Dataset
    from src.training.dataset import OCRCorrectionDataset

    model_name = config["model"]["name_or_path"]
    prefix = config["model"].get("prefix", "fix ocr: ")
    max_src_len = config["model"].get("max_source_length", 256)
    max_tgt_len = config["model"].get("max_target_length", 256)
    train_cfg = config["training"]
    lang = config.get("language", "en")

    print(f"Loading Tokenizer & Model for: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    data_dir = "data/synthetic"
    train_file = os.path.join(data_dir, f"train_{lang}.jsonl" if lang != "indic" else "train_tam.jsonl")
    val_file = os.path.join(data_dir, f"val_{lang}.jsonl" if lang != "indic" else "val_tam.jsonl")

    train_ds_raw = OCRCorrectionDataset.from_jsonl(train_file, prefix=prefix)
    val_ds_raw = OCRCorrectionDataset.from_jsonl(val_file, prefix=prefix)

    def preprocess_function(examples):
        inputs = [ex["source"] for ex in examples]
        targets = [ex["target"] for ex in examples]

        model_inputs = tokenizer(inputs, max_length=max_src_len, truncation=True, padding="max_length")
        labels = tokenizer(text_target=targets, max_length=max_tgt_len, truncation=True, padding="max_length")

        labels_ids = labels["input_ids"]
        labels_ids = [
            [(l if l != tokenizer.pad_token_id else -100) for l in label]
            for label in labels_ids
        ]
        model_inputs["labels"] = labels_ids
        return model_inputs

    train_dataset = Dataset.from_list([train_ds_raw[i] for i in range(len(train_ds_raw))])
    val_dataset = Dataset.from_list([val_ds_raw[i] for i in range(len(val_ds_raw))])

    train_tokenized = train_dataset.map(lambda batch: preprocess_function(train_dataset), batched=True)
    val_tokenized = val_dataset.map(lambda batch: preprocess_function(val_dataset), batched=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=train_cfg["output_dir"],
        per_device_train_batch_size=train_cfg.get("batch_size", 8),
        per_device_eval_batch_size=train_cfg.get("eval_batch_size", 8),
        learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
        num_train_epochs=train_cfg.get("num_train_epochs", 3),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        fp16=train_cfg.get("fp16", False),
        logging_steps=10,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    compute_metrics_fn = compute_metrics_builder(tokenizer)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_fn,
    )

    print("Starting training loop...")
    trainer.train()

    print(f"Saving fine-tuned model and tokenizer to: {train_cfg['output_dir']}")
    trainer.save_model(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])
    print("Training finished successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Seq2Seq OCR error correction model.")
    parser.add_argument("--config", type=str, default="config/config_en.yaml")
    args = parser.parse_args()
    train(args.config)
