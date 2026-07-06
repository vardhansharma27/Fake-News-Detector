import json
import pickle

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from config import (
    ABSTAIN_CONFIDENCE_THRESHOLD,
    FRONTEND_DIR,
    MIN_TEXT_LENGTH,
    MODEL_DIR,
    MODEL_VERSION,
)
from predict_service import predict_text

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app, resources={r"/*": {"origins": "*"}})

vectorizer = None
lr_model = None
svm_model = None
metadata = {}


def load_artifacts():
    global vectorizer, lr_model, svm_model, metadata

    vectorizer_path = MODEL_DIR / "vectorizer.pkl"
    lr_path = MODEL_DIR / "lr_model.pkl"
    svm_path = MODEL_DIR / "svm_model.pkl"
    legacy_model_path = MODEL_DIR / "model.pkl"
    metadata_path = MODEL_DIR / "metadata.json"

    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Model files not found in {MODEL_DIR}. Run `python train_model.py` first."
        )

    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)

    if lr_path.exists() and svm_path.exists():
        with open(lr_path, "rb") as f:
            lr_model = pickle.load(f)
        with open(svm_path, "rb") as f:
            svm_model = pickle.load(f)
    elif legacy_model_path.exists():
        # Fallback for older single-model artifacts.
        with open(legacy_model_path, "rb") as f:
            lr_model = pickle.load(f)
        svm_model = lr_model
    else:
        raise FileNotFoundError(
            f"Expected lr_model.pkl and svm_model.pkl in {MODEL_DIR}."
        )

    if metadata_path.exists():
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)


load_artifacts()


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_version": MODEL_VERSION,
            "models": ["logistic_regression", "linear_svm", "soft_voting_ensemble"],
            "abstain_threshold": ABSTAIN_CONFIDENCE_THRESHOLD,
            "metadata": metadata,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Request body must include a 'text' field."}), 400

    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Text cannot be empty."}), 400

    result = predict_text(
        text=text,
        vectorizer=vectorizer,
        lr_model=lr_model,
        svm_model=svm_model,
        abstain_threshold=ABSTAIN_CONFIDENCE_THRESHOLD,
        min_text_length=MIN_TEXT_LENGTH,
    )
    result["model_version"] = MODEL_VERSION
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
