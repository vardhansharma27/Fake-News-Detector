"""Shared prediction logic: LR + calibrated Linear SVM soft-voting with abstain."""

try:
    from explain import get_top_features
    from preprocess import wordopt
except ImportError:
    from backend.explain import get_top_features
    from backend.preprocess import wordopt



LABEL_NAMES = {0: "Fake News", 1: "Genuine News"}


def _label_name(label):
    return LABEL_NAMES.get(int(label), "Unknown")


def predict_text(
    text,
    vectorizer,
    lr_model,
    svm_model,
    abstain_threshold=0.6,
    min_text_length=100,
):
    processed_text = wordopt(text)
    features = vectorizer.transform([processed_text])

    lr_proba = lr_model.predict_proba(features)[0]
    svm_proba = svm_model.predict_proba(features)[0]
    ensemble_proba = (lr_proba + svm_proba) / 2.0

    lr_pred = int(lr_proba.argmax())
    svm_pred = int(svm_proba.argmax())
    ensemble_pred = int(ensemble_proba.argmax())

    lr_confidence = float(lr_proba[lr_pred])
    svm_confidence = float(svm_proba[svm_pred])
    ensemble_confidence = float(ensemble_proba[ensemble_pred])

    models_agree = lr_pred == svm_pred
    abstain_reason = None
    status = "ok"

    if not models_agree:
        status = "uncertain"
        abstain_reason = "models_disagree"
        prediction_label = "Uncertain"
        display_pred = ensemble_pred
    elif ensemble_confidence < abstain_threshold:
        status = "uncertain"
        abstain_reason = "low_confidence"
        prediction_label = "Uncertain"
        display_pred = ensemble_pred
    else:
        prediction_label = _label_name(ensemble_pred)
        display_pred = ensemble_pred

    warnings = []
    if len(text.strip()) < min_text_length:
        warnings.append(
            f"Text is short ({len(text.strip())} chars). "
            f"Predictions are less reliable below {min_text_length} characters."
        )
    if abstain_reason == "models_disagree":
        warnings.append(
            "Logistic Regression and Linear SVM disagree. Returning Uncertain."
        )
    elif abstain_reason == "low_confidence":
        warnings.append(
            f"Ensemble confidence below {abstain_threshold:.0%} abstain threshold."
        )
    warnings.append(
        "Model trained on political news only. Results may be unreliable for other topics."
    )

    explanation = get_top_features(vectorizer, lr_model, processed_text)

    return {
        "prediction": prediction_label,
        "label": None if status == "uncertain" else display_pred,
        "status": status,
        "abstain_reason": abstain_reason,
        "confidence": round(ensemble_confidence * 100, 2),
        "model_votes": {
            "logistic_regression": {
                "prediction": _label_name(lr_pred),
                "label": lr_pred,
                "confidence": round(lr_confidence * 100, 2),
            },
            "linear_svm": {
                "prediction": _label_name(svm_pred),
                "label": svm_pred,
                "confidence": round(svm_confidence * 100, 2),
            },
            "ensemble": {
                "prediction": _label_name(ensemble_pred),
                "label": ensemble_pred,
                "confidence": round(ensemble_confidence * 100, 2),
            },
        },
        "models_agree": models_agree,
        "warnings": warnings,
        "explanation": explanation,
    }
