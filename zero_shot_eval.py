import argparse
import os
from typing import List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

# Avoid torchvision import issues on CPU-only or minimal installs
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

from transformers import AutoTokenizer, AutoModelForSequenceClassification


def batched(iterable: List[str], batch_size: int):
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


def main():
    parser = argparse.ArgumentParser(description="Zero-shot evaluation with a pretrained encoder (no fine-tuning)")
    parser.add_argument("--data_path", type=str, default="electronics_reviews.csv", help="Path to CSV dataset")
    parser.add_argument("--text_col", type=str, default="review", help="Name of the text column")
    parser.add_argument("--label_col", type=str, default="label", help="Name of the label column")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", choices=[
        "bert-base-uncased",
        "roberta-base",
        "distilbert-base-uncased",
    ], help="Backbone model to evaluate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for forward passes")
    parser.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--output_dir", type=str, default="analysis/results", help="Where to save metrics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    df = pd.read_csv(args.data_path)
    # Auto-handle CSVs without a header
    if args.text_col not in df.columns or args.label_col not in df.columns:
        # Try reading without header and assign common names
        df = pd.read_csv(args.data_path, header=None)
        # Heuristic default names for first five columns
        default_cols = ["review", "label", "product", "aspect", "rating"]
        num_cols = df.shape[1]
        df.columns = default_cols[:num_cols]
        if args.text_col not in df.columns or args.label_col not in df.columns:
            # If user provided custom names not in defaults, fall back to first two columns
            df.rename(columns={df.columns[0]: args.text_col, df.columns[1]: args.label_col}, inplace=True)

    texts = df[args.text_col].astype(str).tolist()
    labels = df[args.label_col].tolist()
    label_set = sorted(list(set(labels)))
    label2id = {label: i for i, label in enumerate(label_set)}
    id2label = {i: label for label, i in label2id.items()}
    y_true = [label2id[l] for l in labels]

    # Load tokenizer and model (classification head is randomly initialized, encoder is pretrained)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_set),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Forward in batches
    y_pred = []
    with torch.no_grad():
        for batch_texts in batched(texts, args.batch_size):
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            batch_pred = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            y_pred.extend(batch_pred)

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(label_set)))
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )
    cm = confusion_matrix(y_true, y_pred)

    # Save results
    pd.DataFrame(cm, index=label_set, columns=label_set).to_csv(
        os.path.join(args.output_dir, "zero_shot_confusion_matrix.csv")
    )
    with open(os.path.join(args.output_dir, "zero_shot_metrics.txt"), "w") as f:
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Macro Precision: {precision_macro:.4f}\n")
        f.write(f"Macro Recall: {recall_macro:.4f}\n")
        f.write(f"Macro F1: {f1_macro:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_true, y_pred, target_names=label_set))

    print(f"Zero-shot evaluation complete. Accuracy: {acc:.4f}, Macro F1: {f1_macro:.4f}")


if __name__ == "__main__":
    main()