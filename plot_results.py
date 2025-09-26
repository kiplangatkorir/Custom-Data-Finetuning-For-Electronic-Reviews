import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_confusion_matrix(cm: np.ndarray, labels: list, title: str, out_path: str) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_macro_comparison(csv_path: str, out_path: str) -> None:
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    plt.figure(figsize=(7, 4))
    for i, m in enumerate(metrics):
        plt.bar([i - 0.15, i + 0.15], [
            float(df[df["model"] == "zero_shot"][m].values[0]) if "zero_shot" in df["model"].values else np.nan,
            float(df[df["model"] == "fine_tuned"][m].values[0])
        ], width=0.3, label=m if i == 0 else None)
    # Create a clean grouped plot instead
    plt.clf()
    melted = df.melt(id_vars=["model"], value_vars=metrics, var_name="metric", value_name="value")
    sns.barplot(data=melted, x="metric", y="value", hue="model")
    plt.ylim(0, 1)
    plt.title("Macro metrics comparison")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_per_class(metrics_json: str, out_path_prefix: str) -> None:
    if not os.path.exists(metrics_json):
        return
    with open(metrics_json, "r") as f:
        m = json.load(f)
    # Try to fetch id2label and per-class arrays
    id2label = m.get("id2label")
    if isinstance(id2label, dict):
        labels = [id2label[str(i)] if str(i) in id2label else id2label.get(i, str(i)) for i in range(len(m.get("precision_per_class", [])))]
    else:
        labels = [str(i) for i in range(len(m.get("precision_per_class", [])))]

    def _plot(values: list, title: str, out_path: str):
        if not values:
            return
        plt.figure(figsize=(max(6, len(values) * 0.8), 4))
        sns.barplot(x=labels, y=values)
        plt.ylim(0, 1)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    _plot(m.get("precision_per_class", []), "Per-class Precision (fine-tuned)", f"{out_path_prefix}_precision.png")
    _plot(m.get("recall_per_class", []), "Per-class Recall (fine-tuned)", f"{out_path_prefix}_recall.png")
    _plot(m.get("f1_per_class", []), "Per-class F1 (fine-tuned)", f"{out_path_prefix}_f1.png")


def main():
    parser = argparse.ArgumentParser(description="Plot confusion matrices and metric comparisons")
    parser.add_argument("--output_dir", type=str, default="analysis/results")
    parser.add_argument("--zero_shot_cm_csv", type=str, default="analysis/results/zero_shot_confusion_matrix.csv")
    parser.add_argument("--finetuned_metrics", type=str, default="analysis/results/finetuned_metrics.json")
    parser.add_argument("--comparison_csv", type=str, default="analysis/results/performance_comparison.csv")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Zero-shot confusion matrix (labels derived from CSV headers if present)
    if os.path.exists(args.zero_shot_cm_csv):
        cm_df = pd.read_csv(args.zero_shot_cm_csv, index_col=0)
        labels = list(cm_df.index)
        plot_confusion_matrix(cm_df.values, labels, "Zero-shot Confusion Matrix", os.path.join(args.output_dir, "zero_shot_confusion_matrix.png"))

    # Fine-tuned confusion matrix from metrics json
    if os.path.exists(args.finetuned_metrics):
        with open(args.finetuned_metrics, "r") as f:
            ft = json.load(f)
        cm = np.array(ft.get("confusion_matrix", []))
        id2label = ft.get("id2label")
        if isinstance(id2label, dict):
            labels = [id2label[str(i)] if str(i) in id2label else id2label.get(i, str(i)) for i in range(cm.shape[0])]
        else:
            labels = [str(i) for i in range(cm.shape[0])] if cm.size else []
        if cm.size:
            plot_confusion_matrix(cm, labels, "Fine-tuned Confusion Matrix", os.path.join(args.output_dir, "finetuned_confusion_matrix.png"))

    # Macro metrics comparison
    plot_macro_comparison(args.comparison_csv, os.path.join(args.output_dir, "macro_comparison.png"))

    # Per-class bars for fine-tuned
    plot_per_class(args.finetuned_metrics, os.path.join(args.output_dir, "finetuned_per_class"))

    print("Saved plots to", args.output_dir)


if __name__ == "__main__":
    main()


