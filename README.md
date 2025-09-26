## Custom Data Fine-Tuning Challenge: Electronics Review Sentiment

This project evaluates zero-shot performance of a pretrained encoder on electronics reviews and fine-tunes the model to improve domain performance. It includes zero-shot evaluation, training, post-training evaluation and comparison, and qualitative error analysis.

### Dataset
- Expected CSV: `electronics_reviews.csv`
- Required columns:
  - `review`: text of the product review
  - `label`: sentiment class (e.g., `positive`, `negative`, optionally `neutral`)

### Environment
```bash
pip install -r requirements.txt
```

### Zero-shot evaluation
Runs the pretrained backbone with a randomly initialized classifier head (no fine-tuning) to establish a baseline.
```bash
python zero_shot_eval.py --data_path electronics_reviews.csv \
  --text_col review --label_col label \
  --model_name bert-base-uncased --batch_size 32 --max_length 256 \
  --output_dir analysis/results
```
Outputs:
- `analysis/results/zero_shot_metrics.txt`
- `analysis/results/zero_shot_confusion_matrix.csv`

### Fine-tuning
Fine-tunes using HuggingFace `Trainer` with early stopping.
```bash
python finetune.py --data_path electronics_reviews.csv \
  --text_col review --label_col label \
  --model_name bert-base-uncased \
  --output_dir artifacts/finetuned \
  --num_epochs 5 --batch_size 16 --lr 2e-5 --patience 2
```
Artifacts:
- `artifacts/finetuned/` (model, tokenizer, best checkpoint)
- `artifacts/finetuned/test_metrics.json`

### Evaluate fine-tuned model and compare
```bash
python evaluate_and_compare.py --data_path electronics_reviews.csv \
  --text_col review --label_col label \
  --finetuned_dir artifacts/finetuned \
  --zero_shot_metrics analysis/results/zero_shot_metrics.txt \
  --output_dir analysis/results
```
Outputs:
- `analysis/results/finetuned_metrics.json`
- `analysis/results/performance_comparison.csv`

### Plots
Generate confusion matrices, macro metric comparison, and per-class bars.
```bash
python plot_results.py --output_dir analysis/results \
  --zero_shot_cm_csv analysis/results/zero_shot_confusion_matrix.csv \
  --finetuned_metrics analysis/results/finetuned_metrics.json \
  --comparison_csv analysis/results/performance_comparison.csv
```
Outputs:
- `analysis/results/zero_shot_confusion_matrix.png`
- `analysis/results/finetuned_confusion_matrix.png`
- `analysis/results/macro_comparison.png`
- `analysis/results/finetuned_per_class_precision.png`, `..._recall.png`, `..._f1.png`

### Error analysis
Extracts top-K confident errors for qualitative inspection.
```bash
python error_analysis.py --data_path electronics_reviews.csv \
  --text_col review --label_col label \
  --model_dir artifacts/finetuned --k 10 \
  --output_path analysis/results/error_cases.csv
```

### Reporting guidance
- Include a short write-up with:
  - Pretrained vs Fine-tuned macro metrics
  - Per-class precision/recall/F1 changes
  - Confusion matrices (zero-shot and fine-tuned)
  - Brief error analysis on 5–10 cases and observed patterns
  - Notes on which examples improved most and any surprises

### Results (quick view)
- Zero-shot metrics: `analysis/results/zero_shot_metrics.txt`
- Fine-tuned metrics: `analysis/results/finetuned_metrics.json`
- Comparison table: `analysis/results/performance_comparison.csv`
- Error cases: `analysis/results/error_cases.csv`
- Plots: see files under `analysis/results/*.png`

### Reproducing
1. Run zero-shot
2. Run fine-tuning
3. Run evaluation/comparison
4. Run error analysis


