import numpy as np
import pytest

import app as emotion_app


class FakePipeline:
    classes_ = np.array(["actif_neg", "actif_pos", "calme"])

    def predict(self, frame):
        assert list(frame.columns) == ["HeartRate"]
        assert frame.iloc[0]["HeartRate"] == 78
        return np.array(["calme"])

    def predict_proba(self, frame):
        return np.array([[0.2, 0.1, 0.7]])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(emotion_app, "models", {"three_class": FakePipeline()})
    monkeypatch.setattr(
        emotion_app,
        "model_errors",
        {"binary": "Fichier manquant : models/emotion_pipeline_binaire.pkl"},
    )
    return emotion_app.app.test_client()


def test_prediction_returns_class_probabilities(client):
    response = client.post(
        "/predict",
        json={"heart_rate": 78, "model": "three_class"},
    )

    assert response.status_code == 200
    result = response.get_json()
    assert result["prediction"] == "calme"
    assert result["prediction_label"] == "Calme"
    assert result["heart_rate"] == 78
    assert [item["class"] for item in result["probabilities"]] == [
        "actif_neg",
        "actif_pos",
        "calme",
    ]
    assert result["probabilities"][2]["probability"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"heart_rate": 78}, "Choisissez le modèle"),
        ({"heart_rate": 78, "model": "other"}, "Choisissez le modèle"),
        ({"heart_rate": 78.5, "model": "three_class"}, "nombre entier"),
        ({"heart_rate": True, "model": "three_class"}, "nombre entier"),
        ({"heart_rate": 221, "model": "three_class"}, "30 et 220"),
    ],
)
def test_prediction_rejects_invalid_input(client, payload, message):
    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_prediction_reports_missing_model(client):
    response = client.post(
        "/predict",
        json={"heart_rate": 78, "model": "binary"},
    )

    assert response.status_code == 503
    assert "emotion_pipeline_binaire.pkl" in response.get_json()["error"]


def test_health_reports_missing_model(client):
    response = client.get("/health")

    assert response.status_code == 503
    assert response.get_json()["status"] == "indisponible"


def test_home_page_remains_available_when_models_are_missing(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Historique r\xc3\xa9cent" in response.data
    assert b"emotion_pipeline_binaire.pkl" in response.data
    assert b"heart_rate_emotion_dataset.ipynb" in response.data


def test_bundled_models_are_ready_for_render():
    client = emotion_app.app.test_client()

    health = client.get("/health")
    assert health.status_code == 200

    three_class = client.post(
        "/predict",
        json={"heart_rate": 85, "model": "three_class"},
    )
    binary = client.post(
        "/predict",
        json={"heart_rate": 85, "model": "binary"},
    )

    assert three_class.status_code == 200
    assert three_class.get_json()["prediction"] == "actif_neg"
    assert binary.status_code == 200
    assert binary.get_json()["prediction"] == "actif"
