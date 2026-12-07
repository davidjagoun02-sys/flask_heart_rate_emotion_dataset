import logging
import math
import os
import pickle
import re
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


app = Flask(__name__)
app.logger.setLevel(logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("EMOTION_MODELS_DIR", BASE_DIR / "models"))
MODEL_FILES = {
    "three_class": ("emotion_pipeline.pkl", "Modèle 3 classes"),
    "binary": ("emotion_pipeline_binaire.pkl", "Modèle binaire"),
}
LABELS = {
    "calme": "Calme",
    "actif_neg": "Actif négatif",
    "actif_pos": "Actif positif",
    "actif": "Actif",
}


def load_models():
    loaded = {}
    errors = {}
    for model_key, (filename, _) in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if not path.is_file():
            errors[model_key] = f"Fichier manquant : models/{filename}"
            continue

        try:
            pipeline = joblib.load(path)
        except (
            OSError,
            ValueError,
            TypeError,
            EOFError,
            pickle.UnpicklingError,
            ImportError,
            AttributeError,
        ) as exc:
            app.logger.exception("Impossible de charger le modèle %s.", path)
            errors[model_key] = f"Le fichier {filename} n’a pas pu être chargé."
            continue

        classes = getattr(pipeline, "classes_", None)
        if (
            not callable(getattr(pipeline, "predict", None))
            or not callable(getattr(pipeline, "predict_proba", None))
            or classes is None
            or len(classes) == 0
        ):
            errors[model_key] = f"Le fichier {filename} ne contient pas un pipeline de classification valide."
            app.logger.error("Le pipeline du modèle %s est incomplet.", path)
            continue

        loaded[model_key] = pipeline

    return loaded, errors


models, model_errors = load_models()


def validate_payload(payload):
    if not isinstance(payload, dict):
        return None, "Le corps de la requête doit être un objet JSON valide."

    model_key = payload.get("model")
    if model_key not in MODEL_FILES:
        return None, "Choisissez le modèle 3 classes ou le modèle binaire."

    raw_heart_rate = payload.get("heart_rate")
    if isinstance(raw_heart_rate, bool):
        return None, "La fréquence cardiaque doit être un nombre entier en bpm."

    try:
        if isinstance(raw_heart_rate, int):
            heart_rate = raw_heart_rate
        elif isinstance(raw_heart_rate, float):
            if not math.isfinite(raw_heart_rate) or not raw_heart_rate.is_integer():
                raise ValueError
            heart_rate = int(raw_heart_rate)
        elif isinstance(raw_heart_rate, str) and re.fullmatch(r"[0-9]+", raw_heart_rate.strip()):
            heart_rate = int(raw_heart_rate.strip())
        else:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return None, "La fréquence cardiaque doit être un nombre entier en bpm."

    if not 30 <= heart_rate <= 220:
        return None, "La fréquence cardiaque doit être comprise entre 30 et 220 bpm."

    return {"model": model_key, "heart_rate": heart_rate}, None


def predict_emotion(values):
    model_key = values["model"]
    pipeline = models.get(model_key)
    if pipeline is None:
        raise RuntimeError(model_errors.get(model_key, "Le modèle demandé n’est pas disponible."))

    frame = pd.DataFrame({"HeartRate": [values["heart_rate"]]})
    raw_prediction = pipeline.predict(frame)
    raw_probabilities = pipeline.predict_proba(frame)
    classes = [str(label) for label in pipeline.classes_]

    if len(raw_prediction) != 1 or len(raw_probabilities) != 1:
        raise RuntimeError("Le modèle a renvoyé un résultat inattendu.")

    prediction = str(raw_prediction[0])
    probabilities = [float(value) for value in raw_probabilities[0]]
    if (
        prediction not in classes
        or len(probabilities) != len(classes)
        or any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities)
    ):
        raise RuntimeError("Le modèle a renvoyé une prédiction ou des probabilités invalides.")

    return {
        "heart_rate": values["heart_rate"],
        "model": model_key,
        "model_name": MODEL_FILES[model_key][1],
        "prediction": prediction,
        "prediction_label": LABELS.get(prediction, prediction.replace("_", " ").title()),
        "probabilities": [
            {
                "class": label,
                "label": LABELS.get(label, label.replace("_", " ").title()),
                "probability": probability,
            }
            for label, probability in zip(classes, probabilities)
        ],
    }


@app.get("/")
def index():
    return render_template(
        "index.html",
        model_options=[
            {
                "key": key,
                "name": name,
                "available": key in models,
                "error": model_errors.get(key),
            }
            for key, (_, name) in MODEL_FILES.items()
        ],
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    values, error = validate_payload(payload)
    if error:
        return jsonify({"error": error}), 400
    if values["model"] not in models:
        return jsonify({"error": model_errors[values["model"]]}), 503

    try:
        return jsonify(predict_emotion(values))
    except (ValueError, TypeError, RuntimeError, IndexError, OverflowError):
        app.logger.exception("Échec de la prédiction.")
        return jsonify({"error": "La prédiction a échoué. Consultez les journaux du serveur."}), 500


@app.get("/health")
def health():
    if model_errors:
        return jsonify({"status": "indisponible", "models": model_errors}), 503
    return jsonify({"status": "ok", "models": list(models)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
