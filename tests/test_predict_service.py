import numpy as np


class FakeModel:
    def __init__(self, proba):
        self._proba = np.array(proba)

    def predict_proba(self, features):
        return np.vstack([self._proba for _ in range(features.shape[0])])


class FakeVectorizer:
    def transform(self, texts):
        return np.zeros((len(texts), 2))


def test_abstain_on_disagreement(monkeypatch):
    import predict_service

    monkeypatch.setattr(predict_service, "wordopt", lambda text: text)

    monkeypatch.setattr(
        predict_service,
        "get_top_features",
        lambda *args, **kwargs: {"supports_fake": [], "supports_genuine": []},
    )

    result = predict_service.predict_text(
        text="Some article text that is long enough for analysis.",
        vectorizer=FakeVectorizer(),
        lr_model=FakeModel([0.2, 0.8]),
        svm_model=FakeModel([0.9, 0.1]),
        abstain_threshold=0.6,
        min_text_length=10,
    )

    assert result["status"] == "uncertain"
    assert result["prediction"] == "Uncertain"
    assert result["abstain_reason"] == "models_disagree"
    assert result["models_agree"] is False


def test_abstain_on_low_confidence(monkeypatch):
    import predict_service

    monkeypatch.setattr(predict_service, "wordopt", lambda text: text)

    monkeypatch.setattr(
        predict_service,
        "get_top_features",
        lambda *args, **kwargs: {"supports_fake": [], "supports_genuine": []},
    )

    result = predict_service.predict_text(
        text="Some article text that is long enough for analysis.",
        vectorizer=FakeVectorizer(),
        lr_model=FakeModel([0.45, 0.55]),
        svm_model=FakeModel([0.48, 0.52]),
        abstain_threshold=0.6,
        min_text_length=10,
    )

    assert result["status"] == "uncertain"
    assert result["prediction"] == "Uncertain"
    assert result["abstain_reason"] == "low_confidence"


def test_confident_agreement(monkeypatch):
    import predict_service

    monkeypatch.setattr(predict_service, "wordopt", lambda text: text)

    monkeypatch.setattr(
        predict_service,
        "get_top_features",
        lambda *args, **kwargs: {"supports_fake": [], "supports_genuine": []},
    )

    result = predict_service.predict_text(
        text="Some article text that is long enough for analysis.",
        vectorizer=FakeVectorizer(),
        lr_model=FakeModel([0.1, 0.9]),
        svm_model=FakeModel([0.2, 0.8]),
        abstain_threshold=0.6,
        min_text_length=10,
    )

    assert result["status"] == "ok"
    assert result["prediction"] == "Genuine News"
    assert result["abstain_reason"] is None
