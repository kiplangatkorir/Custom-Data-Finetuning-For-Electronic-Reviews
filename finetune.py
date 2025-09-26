import argparse
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


def load_dataframe(data_path: str, text_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    if text_col not in df.columns or label_col not in df.columns:
        # Try headerless fallback similar to zero-shot script
        df = pd.read_csv(data_path, header=None)
        default_cols = ["review", "label", "product", "aspect", "rating"]
        num_cols = df.shape[1]
        df.columns = default_cols[:num_cols]
        if text_col not in df.columns or label_col not in df.columns:
            df.rename(columns={df.columns[0]: text_col, df.columns[1]: label_col}, inplace=True)
    return df[[text_col, label_col]].dropna()


def build_label_maps(labels):
    label_set = sorted(list(set(labels)))
    label2id = {label: i for i, label in enumerate(label_set)}
    id2label = {i: label for label, i in label2id.items()}
    return label_set, label2id, id2label


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained model on electronics review sentiment")
    parser.add_argument("--data_path", type=str, default="electronics_reviews.csv")
    parser.add_argument("--text_col", type=str, default="review")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", choices=[
        "bert-base-uncased",
        "roberta-base",
        "distilbert-base-uncased",
    ])
    parser.add_argument("--output_dir", type=str, default="artifacts/finetuned")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = load_dataframe(args.data_path, args.text_col, args.label_col)
    label_set, label2id, id2label = build_label_maps(df[args.label_col].tolist())

    # Split with stratify fallback if classes are too small
    try:
        train_df, temp_df = train_test_split(
            df, test_size=0.2, random_state=args.seed, stratify=df[args.label_col]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, random_state=args.seed, stratify=temp_df[args.label_col]
        )
    except ValueError:
        train_df, temp_df = train_test_split(df, test_size=0.2, random_state=args.seed, shuffle=True)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=args.seed, shuffle=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Build tensors
    def tokenize_texts(texts: List[str]):
        return tokenizer(texts, truncation=True, padding=True, max_length=args.max_length, return_tensors="pt")

    train_texts = train_df[args.text_col].astype(str).tolist()
    val_texts = val_df[args.text_col].astype(str).tolist()
    test_texts = test_df[args.text_col].astype(str).tolist()

    train_labels = torch.tensor([label2id[l] for l in train_df[args.label_col].tolist()], dtype=torch.long)
    val_labels = torch.tensor([label2id[l] for l in val_df[args.label_col].tolist()], dtype=torch.long)
    test_labels = torch.tensor([label2id[l] for l in test_df[args.label_col].tolist()], dtype=torch.long)

    enc_train = tokenize_texts(train_texts)
    enc_val = tokenize_texts(val_texts)
    enc_test = tokenize_texts(test_texts)

    train_dataset = TensorDataset(enc_train["input_ids"], enc_train["attention_mask"], train_labels)
    val_dataset = TensorDataset(enc_val["input_ids"], enc_val["attention_mask"], val_labels)
    test_dataset = TensorDataset(enc_test["input_ids"], enc_test["attention_mask"], test_labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_set),
        id2label=id2label,
        label2id=label2id,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * int(args.num_epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    from sklearn.metrics import precision_recall_fscore_support

    def evaluate(loader: DataLoader) -> Dict[str, float]:
        model.eval()
        preds_all: List[int] = []
        labels_all: List[int] = []
        with torch.no_grad():
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=-1)
                preds_all.extend(preds.cpu().tolist())
                labels_all.extend(labels.cpu().tolist())
        acc = float(np.mean(np.array(preds_all) == np.array(labels_all)))
        prec, rec, f1, _ = precision_recall_fscore_support(labels_all, preds_all, average="macro")
        return {"accuracy": acc, "precision_macro": float(prec), "recall_macro": float(rec), "f1_macro": float(f1)}

    best_f1 = -1.0
    patience_left = args.patience
    for epoch in range(int(args.num_epochs)):
        model.train()
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
        val_metrics = evaluate(val_loader)
        print(f"Epoch {epoch+1}: val {val_metrics}")
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            patience_left = args.patience
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            pd.Series(val_metrics).to_json(os.path.join(args.output_dir, "val_metrics.json"))
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping")
                break

    # Test with best model
    model = AutoModelForSequenceClassification.from_pretrained(args.output_dir)
    model.to(device)
    test_metrics = evaluate(test_loader)
    pd.Series({"label2id": label2id, "id2label": id2label}).to_json(os.path.join(args.output_dir, "label_maps.json"))
    pd.Series(test_metrics).to_json(os.path.join(args.output_dir, "test_metrics.json"))
    print("Training complete. Test metrics:", test_metrics)


if __name__ == "__main__":
    main()


