# Uber Review Rating Classification: TF-IDF vs. Fine-Tuned DistilBERT

**STATS 507 — Data Science Analytics using Python** &nbsp;|&nbsp; Final Project
**Author:** Joann Wang (wayifei@umich.edu), Department of Statistics, University of Michigan

## Overview

This project addresses the 1- to 5-star rating prediction task for Uber user
reviews and compares two text-classification approaches under severe class
imbalance:

- **Baseline:** TF-IDF + Logistic Regression (with `class_weight='balanced'`)
- **Advanced:** Fine-tuned **DistilBERT** with a weighted cross-entropy loss

Both models are trained on the public `argilla/uber-reviews` dataset (2,347
reviews, 1-star = 75.7%).

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.7989 | 0.3501 |
| DistilBERT (fine-tuned) | 0.7139 | **0.4256** (+21.6%) |

Per-class F1 improvement is largest on minority classes: 2-star 0.00 → 0.13,
5-star 0.49 → 0.67.

## How to Run

### Option A — Google Colab (recommended)

1. Open `STATS507_Final_Project.ipynb` in Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all.

Total runtime is about 5–10 minutes on a T4 GPU. The notebook auto-downloads the
dataset from HuggingFace, so no manual upload is required.

### Option B — Local

```bash
pip install transformers datasets scikit-learn pandas matplotlib seaborn torch
jupyter notebook STATS507_Final_Project.ipynb
```

A GPU is strongly recommended for DistilBERT fine-tuning; CPU training will
take several hours.

## Repository Contents

| File | Description |
|---|---|
| `STATS507_Final_Project.ipynb` | Main notebook (end-to-end pipeline) |
| `STATS507_IEEE_Paper.pdf` | Final report, IEEE conference format |
| `figures/` | Generated plots (class distribution, confusion matrices, training curves, etc.) |
| `README.md` | This file |

## Method Summary

1. **Text preprocessing** (TF-IDF branch only): lowercasing, URL / email removal,
   punctuation cleanup, contraction expansion, whitespace normalization.
   DistilBERT uses the raw text since its WordPiece tokenizer handles casing
   and punctuation natively.
2. **Stratified split:** 70% / 15% / 15% → 1,642 / 352 / 353 samples.
3. **TF-IDF features:** vocab = 20,000, n-gram = (1, 2), `min_df = 2`,
   sublinear TF scaling.
4. **DistilBERT:** `distilbert-base-uncased`, max length 256, batch 16,
   learning rate 2e-5, 10% linear warmup, weight decay 0.01, up to 5 epochs,
   FP16 mixed precision, early stopping (patience = 2) on validation macro F1.

## Citation

Dataset: Argilla Team, *argilla/uber-reviews*, HuggingFace Datasets, 2022.
https://huggingface.co/datasets/argilla/uber-reviews

Full reference list is in the accompanying IEEE report
(`STATS507_IEEE_Paper.pdf`).
