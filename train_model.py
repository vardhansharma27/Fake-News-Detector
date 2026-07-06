"""Train LR + calibrated Linear SVM ensemble and write evaluation reports."""

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import LinearSVC

from backend.preprocess import combine_title_text, strip_source_cues, wordopt

ROOT = Path(__file__).resolve().parent
MODEL_VERSION = "v2"
MODEL_DIR = ROOT / "models" / MODEL_VERSION
REPORTS_DIR = ROOT / "reports"
ABSTAIN_THRESHOLD = 0.6


def load_dataset(strip_cues=False):
    true = pd.read_csv(ROOT / "true.csv")
    fake = pd.read_csv(ROOT / "fake.csv")

    true["label"] = 1
    fake["label"] = 0

    news = pd.concat([fake, true], axis=0)
    news = news.drop(columns=["subject", "date"], errors="ignore")
    news = news.sample(frac=1, random_state=42).reset_index(drop=True)
    news["content"] = news.apply(
        lambda row: combine_title_text(row["title"], row["text"]), axis=1
    )
    if strip_cues:
        news["content"] = news["content"].apply(strip_source_cues)
    news["content"] = news["content"].apply(wordopt)
    return news


def build_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        max_features=50000,
        sublinear_tf=True,
    )


def build_lr():
    return LogisticRegression(max_iter=1000, random_state=42)



def build_svm():
    # Linear SVM + sigmoid calibration so we get reliable probabilities.
    base = LinearSVC(max_iter=5000, random_state=42)
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def metrics_dict(y_true, y_pred, proba=None, latency_ms=None):
    result = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(
            float(precision_score(y_true, y_pred, average="weighted")), 4
        ),
        "recall": round(float(recall_score(y_true, y_pred, average="weighted")), 4),
        "f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
    }
    if proba is not None:
        confidences = proba.max(axis=1)
        result["mean_confidence"] = round(float(confidences.mean()), 4)
        # Fraction of samples where predicted class probability is well-calibrated-ish:
        # average |confidence - correctness| as a simple calibration error proxy.
        correct = (y_pred == y_true).astype(float)
        result["expected_calibration_error_proxy"] = round(
            float(np.abs(confidences - correct).mean()), 4
        )
    if latency_ms is not None:
        result["latency_ms_per_sample"] = round(float(latency_ms), 4)
    return result


def ensemble_predict_proba(lr_model, svm_model, features):
    return (lr_model.predict_proba(features) + svm_model.predict_proba(features)) / 2.0


def apply_abstain(lr_model, svm_model, features, threshold=ABSTAIN_THRESHOLD):
    lr_proba = lr_model.predict_proba(features)
    svm_proba = svm_model.predict_proba(features)
    ensemble_proba = (lr_proba + svm_proba) / 2.0

    lr_pred = lr_proba.argmax(axis=1)
    svm_pred = svm_proba.argmax(axis=1)
    ensemble_pred = ensemble_proba.argmax(axis=1)
    ensemble_conf = ensemble_proba.max(axis=1)

    agree = lr_pred == svm_pred
    confident = ensemble_conf >= threshold
    accepted_mask = agree & confident

    return {
        "ensemble_pred": ensemble_pred,
        "ensemble_proba": ensemble_proba,
        "accepted_mask": accepted_mask,
        "agree_rate": float(agree.mean()),
        "accept_rate": float(accepted_mask.mean()),
    }


def evaluate_models(lr_model, svm_model, features, y_true):
    results = {}

    start = time.perf_counter()
    lr_proba = lr_model.predict_proba(features)
    lr_pred = lr_proba.argmax(axis=1)
    lr_latency = (time.perf_counter() - start) * 1000 / len(y_true)
    results["logistic_regression"] = metrics_dict(
        y_true, lr_pred, lr_proba, lr_latency
    )

    start = time.perf_counter()
    svm_proba = svm_model.predict_proba(features)
    svm_pred = svm_proba.argmax(axis=1)
    svm_latency = (time.perf_counter() - start) * 1000 / len(y_true)
    results["linear_svm"] = metrics_dict(y_true, svm_pred, svm_proba, svm_latency)

    start = time.perf_counter()
    ens_proba = ensemble_predict_proba(lr_model, svm_model, features)
    ens_pred = ens_proba.argmax(axis=1)
    ens_latency = (time.perf_counter() - start) * 1000 / len(y_true)
    results["ensemble"] = metrics_dict(y_true, ens_pred, ens_proba, ens_latency)

    abstain = apply_abstain(lr_model, svm_model, features)
    accepted = abstain["accepted_mask"]
    if accepted.any():
        abstain_metrics = metrics_dict(
            y_true[accepted],
            abstain["ensemble_pred"][accepted],
            abstain["ensemble_proba"][accepted],
        )
    else:
        abstain_metrics = {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    abstain_metrics["agree_rate"] = round(abstain["agree_rate"], 4)
    abstain_metrics["accept_rate"] = round(abstain["accept_rate"], 4)
    abstain_metrics["abstain_rate"] = round(1.0 - abstain["accept_rate"], 4)
    results["ensemble_with_abstain"] = abstain_metrics

    return results, ens_pred, ens_proba


def style_leakage_eval(lr_model, svm_model, vectorizer, x_test_raw, y_test):
    """Evaluate on test text with agency/byline cues stripped (no retrain)."""
    stripped = x_test_raw.apply(strip_source_cues).apply(wordopt)
    features = vectorizer.transform(stripped)
    proba = ensemble_predict_proba(lr_model, svm_model, features)
    pred = proba.argmax(axis=1)
    return metrics_dict(y_test, pred, proba)


def write_report(metadata, model_metrics, style_metrics, cv_scores, report_path):
    lines = [
        "# Model Evaluation Report",
        "",
        f"- **Version:** {metadata['version']}",
        f"- **Trained at (UTC):** {metadata['trained_at']}",
        f"- **Features:** {metadata['features']}",
        f"- **Train samples:** {metadata['train_samples']}",
        f"- **Test samples:** {metadata['test_samples']}",
        "",
        "## Models",
        "",
        "- **Logistic Regression** on TF-IDF (word/bigram) — baseline + explanations",
        "- **Linear SVM** (`LinearSVC`) with sigmoid calibration — max-margin classifier",
        "- **Soft-voting ensemble** — average of LR and SVM probabilities",
        "- **Abstain policy** — return Uncertain if models disagree or confidence < 60%",
        "",
        "## Cross-validation (Logistic Regression, 5-fold, weighted F1)",
        "",
        f"- Mean F1: **{cv_scores.mean():.4f}** (+/- {cv_scores.std():.4f})",

        "",
        "## Test-set comparison",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | Mean conf. | Latency (ms/sample) |",
        "|-------|----------|-----------|--------|----|------------|---------------------|",
    ]

    for name in ["logistic_regression", "linear_svm", "ensemble"]:
        m = model_metrics[name]
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['mean_confidence']:.4f} | "
            f"{m['latency_ms_per_sample']:.4f} |"
        )

    abstain = model_metrics["ensemble_with_abstain"]
    lines.extend(
        [
            "",
            "## Abstain policy (ensemble)",
            "",
            f"- Agree rate (LR == SVM): **{abstain['agree_rate']:.4f}**",
            f"- Accept rate: **{abstain['accept_rate']:.4f}**",
            f"- Abstain rate: **{abstain['abstain_rate']:.4f}**",
            f"- F1 on accepted predictions only: **{abstain['f1']}**",
            f"- Accuracy on accepted predictions only: **{abstain['accuracy']}**",
            "",
            "## Style-leakage ablation",
            "",
            "Agency/byline cues (e.g. `WASHINGTON (Reuters)`) were stripped from the "
            "**test set only**. Models were **not** retrained. A large drop suggests "
            "the model partly relies on source style rather than article content.",
            "",
            f"| Setting | Accuracy | F1 |",
            f"|---------|----------|----|",
            f"| Original test text | {model_metrics['ensemble']['accuracy']:.4f} | "
            f"{model_metrics['ensemble']['f1']:.4f} |",
            f"| Source cues stripped | {style_metrics['accuracy']:.4f} | "
            f"{style_metrics['f1']:.4f} |",
            "",
            f"- F1 drop: **{model_metrics['ensemble']['f1'] - style_metrics['f1']:.4f}**",
            "",
            "## Calibration note",
            "",
            "SVM probabilities come from `CalibratedClassifierCV` (sigmoid). "
            "Ensemble confidence is the average of LR and calibrated SVM probabilities. "
            f"Ensemble ECE proxy (mean |confidence - correctness|): "
            f"**{model_metrics['ensemble']['expected_calibration_error_proxy']:.4f}** "
            "(lower is better).",
            "",
            "## Interview takeaways",
            "",
            "1. Linear models work well on high-dimensional TF-IDF news text.",
            "2. Soft voting reduces single-model errors; disagreement is a useful uncertainty signal.",
            "3. High accuracy alone is insufficient — style ablation checks for source leakage.",
            "4. Abstaining is safer than forcing a low-confidence label in production.",
            "",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Loading dataset...")
    news = load_dataset(strip_cues=False)

    # Keep a raw copy of content before wordopt for style ablation input path.
    # load_dataset already applies wordopt; for ablation we need original text.
    true = pd.read_csv(ROOT / "true.csv")
    fake = pd.read_csv(ROOT / "fake.csv")
    true["label"] = 1
    fake["label"] = 0
    raw = pd.concat([fake, true], axis=0).sample(frac=1, random_state=42).reset_index(
        drop=True
    )
    raw["content_raw"] = raw.apply(
        lambda row: combine_title_text(row["title"], row["text"]), axis=1
    )

    x_train, x_test, y_train, y_test, raw_train, raw_test = train_test_split(
        news["content"],
        news["label"],
        raw["content_raw"],
        test_size=0.3,
        random_state=42,
        stratify=news["label"],
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = build_vectorizer()
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    print("Training Logistic Regression...")
    lr_model = build_lr()
    lr_model.fit(x_train_vec, y_train)

    print("Running 5-fold CV on Logistic Regression...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        build_lr(),
        x_train_vec,
        y_train,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    print(f"5-fold CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    print("Training calibrated Linear SVM (this may take a few minutes)...")
    svm_model = build_svm()
    svm_model.fit(x_train_vec, y_train)

    print("Evaluating models...")
    model_metrics, ens_pred, ens_proba = evaluate_models(
        lr_model, svm_model, x_test_vec, y_test.to_numpy()
    )
    print(classification_report(y_test, ens_pred, target_names=["Fake", "Genuine"]))

    print("Running style-leakage ablation...")
    style_metrics = style_leakage_eval(
        lr_model, svm_model, vectorizer, raw_test, y_test.to_numpy()
    )
    print(
        f"Style-stripped ensemble F1: {style_metrics['f1']:.4f} "
        f"(original {model_metrics['ensemble']['f1']:.4f})"
    )

    # Optional calibration curve points for metadata.
    fraction_pos, mean_pred = calibration_curve(
        y_test, ens_proba[:, 1], n_bins=10, strategy="quantile"
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(MODEL_DIR / "lr_model.pkl", "wb") as f:
        pickle.dump(lr_model, f)
    with open(MODEL_DIR / "svm_model.pkl", "wb") as f:
        pickle.dump(svm_model, f)
    # Backward-compatible alias used by older code paths / explanations.
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(lr_model, f)

    metadata = {
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": "title + text, TF-IDF word/bigram (max 50k)",
        "models": [
            "logistic_regression",
            "linear_svm_calibrated",
            "soft_voting_ensemble",
        ],
        "abstain_threshold": ABSTAIN_THRESHOLD,
        "cv_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_std": round(float(cv_scores.std()), 4),
        "metrics": model_metrics,
        "style_leakage": style_metrics,
        "calibration_curve": {
            "fraction_of_positives": [round(float(x), 4) for x in fraction_pos],
            "mean_predicted_value": [round(float(x), 4) for x in mean_pred],
        },
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    report_path = REPORTS_DIR / "metrics.md"
    write_report(metadata, model_metrics, style_metrics, cv_scores, report_path)

    print(f"Saved model artifacts to {MODEL_DIR}")
    print(f"Wrote evaluation report to {report_path}")


if __name__ == "__main__":
    main()
