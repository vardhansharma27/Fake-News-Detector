import pytest
from backend.config import MODEL_DIR


@pytest.fixture
def client():
    required = [
        MODEL_DIR / "vectorizer.pkl",
        MODEL_DIR / "lr_model.pkl",
        MODEL_DIR / "svm_model.pkl",
    ]
    if not all(path.exists() for path in required):
        pytest.skip("Model not trained. Run `python train_model.py` first.")

    from app import app

    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["model_version"] == "v2"
    assert "logistic_regression" in data["models"]


def test_predict_empty_text(client):
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400


def test_predict_missing_field(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400


def test_predict_genuine_sample(client):
    text = (
        "WASHINGTON (Reuters) - Transgender people will be allowed for the first time "
        "to enlist in the U.S. military starting on Monday as ordered by federal courts, "
        "the Pentagon said on Friday."
    )
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    data = response.get_json()
    assert data["prediction"] in {"Genuine News", "Fake News", "Uncertain"}
    assert "confidence" in data
    assert "warnings" in data
    assert "explanation" in data
    assert "model_votes" in data
    assert "logistic_regression" in data["model_votes"]
    assert "linear_svm" in data["model_votes"]
    assert data["status"] in {"ok", "uncertain"}


def test_predict_fake_sample(client):
    text = (
        "Donald Trump just could not wish all Americans a Happy New Year and leave it "
        "at that. Instead, he had to give a shout out to his enemies, haters and the "
        "very dishonest fake news media. What kind of president sends a New Year's "
        "greeting like this despicable, petty, infantile gibberish? Only Trump!"
    )
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    data = response.get_json()
    assert data["prediction"] in {"Genuine News", "Fake News", "Uncertain"}
    assert "model_votes" in data


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Fake News Detector" in response.data
