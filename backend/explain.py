def _get_linear_coefficients(model):
    """Extract coef_ from LR or a calibrated linear model when possible."""
    if hasattr(model, "coef_"):
        return model.coef_[0]

    # CalibratedClassifierCV (sklearn >= 1.0)
    if hasattr(model, "calibrated_classifiers_"):
        base = model.calibrated_classifiers_[0].estimator
        if hasattr(base, "coef_"):
            return base.coef_[0]

    if hasattr(model, "estimators_"):
        base = model.estimators_[0]
        if hasattr(base, "coef_"):
            return base.coef_[0]

    raise AttributeError("Model does not expose linear coefficients for explanation.")


def get_top_features(vectorizer, model, processed_text, top_n=5):
    """Return words that most influenced the prediction (linear model + TF-IDF)."""
    vectorized = vectorizer.transform([processed_text])
    feature_names = vectorizer.get_feature_names_out()
    values = vectorized.toarray()[0]
    coefficients = _get_linear_coefficients(model)
    contributions = values * coefficients
    active_indices = values.nonzero()[0]

    if len(active_indices) == 0:
        return {"supports_fake": [], "supports_genuine": []}

    ranked = sorted(
        ((feature_names[i], float(contributions[i])) for i in active_indices),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    supports_fake = [
        {"word": word, "weight": round(weight, 4)}
        for word, weight in ranked
        if weight < 0
    ][:top_n]
    supports_genuine = [
        {"word": word, "weight": round(weight, 4)}
        for word, weight in ranked
        if weight > 0
    ][:top_n]

    return {
        "supports_fake": supports_fake,
        "supports_genuine": supports_genuine,
    }
