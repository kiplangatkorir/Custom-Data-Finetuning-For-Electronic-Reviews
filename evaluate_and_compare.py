import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def evaluate_model(model_dir: str, df: pd.DataFrame, text_col: str, label_col: str, batch_size: int = 32, max_length: int = 256):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    label2id = model.config.label2id
    id2label = {int(k): v for k, v in model.config.id2label.items()} if isinstance(model.config.id2label, dict) else model.config.id2label
    if not label2id:
        # Build from data if missing
        labels = df[label_col].tolist()
        label_set = sorted(list(set(labels)))
        label2id = {l: i for i, l in enumerate(label_set)}
        id2label = {i: l for l, i in label2id.items()}

    texts = df[text_col].astype(str).tolist()
    y_true = [label2id[l] for l in df[label_col].tolist()]

    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())

    acc = accuracy_score(y_true, preds)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, preds, average=None, labels=list(range(len(label2id))))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, preds, average="macro")
    cm = confusion_matrix(y_true, preds)

    return {
        "accuracy": acc,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": cm.tolist(),
        "id2label": id2label,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model and generate comparison table vs zero-shot")
    parser.add_argument("--data_path", type=str, default="electronics_reviews.csv")
    parser.add_argument("--text_col", type=str, default="review")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--finetuned_dir", type=str, default="artifacts/finetuned")
    parser.add_argument("--zero_shot_metrics", type=str, default="analysis/results/zero_shot_metrics.txt")
    parser.add_argument("--output_dir", type=str, default="analysis/results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.data_path)
    if args.text_col not in df.columns or args.label_col not in df.columns:
        df = pd.read_csv(args.data_path, header=None)
        default_cols = ["review", "label", "product", "aspect", "rating"]
        num_cols = df.shape[1]
        df.columns = default_cols[:num_cols]
        if args.text_col not in df.columns or args.label_col not in df.columns:
            df.rename(columns={df.columns[0]: args.text_col, df.columns[1]: args.label_col}, inplace=True)

    ft_metrics = evaluate_model(args.finetuned_dir, df, args.text_col, args.label_col)
    with open(os.path.join(args.output_dir, "finetuned_metrics.json"), "w") as f:
        json.dump(ft_metrics, f, indent=2)

    # Build comparison table (macro metrics)
    zero_shot_summary = {}
    if os.path.exists(args.zero_shot_metrics):
        # Parse simple txt metrics written by zero_shot_eval
        with open(args.zero_shot_metrics, "r") as f:
            for line in f:
                if ":" in line and "Classification Report" not in line:
                    key, val = line.strip().split(":", 1)
                    key = key.strip().lower().replace(" ", "_")
                    val = val.strip()
                    # Skip non-numeric entries like the 'Model:' line
                    try:
                        zero_shot_summary[key] = float(val)
                    except ValueError:
                        continue

    comparison_rows = []
    if zero_shot_summary:
        comparison_rows.append({
            "model": "zero_shot",
            "accuracy": zero_shot_summary.get("accuracy"),
            "precision_macro": zero_shot_summary.get("macro_precision"),
            "recall_macro": zero_shot_summary.get("macro_recall"),
            "f1_macro": zero_shot_summary.get("macro_f1"),
        })

    comparison_rows.append({
        "model": "fine_tuned",
        "accuracy": ft_metrics["accuracy"],
        "precision_macro": ft_metrics["precision_macro"],
        "recall_macro": ft_metrics["recall_macro"],
        "f1_macro": ft_metrics["f1_macro"],
    })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(args.output_dir, "performance_comparison.csv"), index=False)

    print("Saved fine-tuned metrics and comparison table.")


if __name__ == "__main__":
    main()


