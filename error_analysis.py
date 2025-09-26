import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def main():
    parser = argparse.ArgumentParser(description="Extract failure cases from a model for qualitative analysis")
    parser.add_argument("--data_path", type=str, default="electronics_reviews.csv")
    parser.add_argument("--text_col", type=str, default="review")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--model_dir", type=str, default="artifacts/finetuned")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--output_path", type=str, default="analysis/results/error_cases.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    df = pd.read_csv(args.data_path)
    if args.text_col not in df.columns or args.label_col not in df.columns:
        df = pd.read_csv(args.data_path, header=None)
        default_cols = ["review", "label", "product", "aspect", "rating"]
        num_cols = df.shape[1]
        df.columns = default_cols[:num_cols]
        if args.text_col not in df.columns or args.label_col not in df.columns:
            df.rename(columns={df.columns[0]: args.text_col, df.columns[1]: args.label_col}, inplace=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    label2id = model.config.label2id
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    texts = df[args.text_col].astype(str).tolist()
    labels = df[args.label_col].tolist()
    y_true = [label2id[l] for l in labels]

    records = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch_texts = texts[i : i + 32]
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            confidences, _ = torch.max(probs, dim=-1)
            for j, text in enumerate(batch_texts):
                idx = i + j
                records.append({
                    "index": idx,
                    "text": text,
                    "true_label": id2label[y_true[idx]],
                    "pred_label": id2label[int(preds[j].cpu().item())],
                    "confidence": float(confidences[j].cpu().item()),
                })

    # Filter misclassified and sort by highest confidence wrong predictions
    df_rec = pd.DataFrame(records)
    df_err = df_rec[df_rec.true_label != df_rec.pred_label]
    df_err = df_err.sort_values(by="confidence", ascending=False).head(args.k)
    df_err.to_csv(args.output_path, index=False)

    print(f"Wrote top {len(df_err)} confident failure cases to {args.output_path}")


if __name__ == "__main__":
    main()


