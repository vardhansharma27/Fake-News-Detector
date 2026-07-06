# Model Evaluation Report

- **Version:** v2
- **Trained at (UTC):** 2026-07-03T18:11:52.919371+00:00
- **Features:** title + text, TF-IDF word/bigram (max 50k)
- **Train samples:** 31428
- **Test samples:** 13470

## Models

- **Logistic Regression** on TF-IDF (word/bigram) — baseline + explanations
- **Linear SVM** (`LinearSVC`) with sigmoid calibration — max-margin classifier
- **Soft-voting ensemble** — average of LR and SVM probabilities
- **Abstain policy** — return Uncertain if models disagree or confidence < 60%

## Cross-validation (Logistic Regression, 5-fold, weighted F1)

- Mean F1: **0.9911** (+/- 0.0014)


## Test-set comparison

| Model | Accuracy | Precision | Recall | F1 | Mean conf. | Latency (ms/sample) |
|-------|----------|-----------|--------|----|------------|---------------------|
| logistic_regression | 0.9927 | 0.9927 | 0.9927 | 0.9927 | 0.9392 | 0.0034 |
| linear_svm | 0.9979 | 0.9979 | 0.9979 | 0.9979 | 0.9960 | 0.0067 |
| ensemble | 0.9969 | 0.9969 | 0.9969 | 0.9969 | 0.9672 | 0.0065 |

## Abstain policy (ensemble)

- Agree rate (LR == SVM): **0.9947**
- Accept rate: **0.9943**
- Abstain rate: **0.0057**
- F1 on accepted predictions only: **0.9981**
- Accuracy on accepted predictions only: **0.9981**

## Style-leakage ablation

Agency/byline cues (e.g. `WASHINGTON (Reuters)`) were stripped from the **test set only**. Models were **not** retrained. A large drop suggests the model partly relies on source style rather than article content.

| Setting | Accuracy | F1 |
|---------|----------|----|
| Original test text | 0.9969 | 0.9969 |
| Source cues stripped | 0.9918 | 0.9918 |

- F1 drop: **0.0051**

## Calibration note

SVM probabilities come from `CalibratedClassifierCV` (sigmoid). Ensemble confidence is the average of LR and calibrated SVM probabilities. Ensemble ECE proxy (mean |confidence - correctness|): **0.0340** (lower is better).

## Interview takeaways

1. Linear models work well on high-dimensional TF-IDF news text.
2. Soft voting reduces single-model errors; disagreement is a useful uncertainty signal.
3. High accuracy alone is insufficient — style ablation checks for source leakage.
4. Abstaining is safer than forcing a low-confidence label in production.
