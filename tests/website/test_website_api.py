from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from website.app.main import app, model_handler

pytestmark = pytest.mark.integration


@pytest.fixture
def client():
    """Create a FastAPI test client instance."""
    return TestClient(app)


def test_website_root_page(client: TestClient):
    """Verify GET / returns 200 and loads HTML template."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert (
        "<title>" in response.text
        or "FNO" in response.text
        or "html" in response.text.lower()
    )


def test_website_models_endpoint(client: TestClient):
    """Verify GET /models returns JSON dictionary of available models."""
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)


def test_website_predict_nonexistent_model(client: TestClient):
    """Verify POST /predict/{nonexistent} with valid schema returns 404 error."""
    payload = {
        "scalar_features": [0.2, 0.01, 0.03, 0.001],
        "field_data_flat": [0.0] * 4411,
    }
    response = client.post("/predict/nonexistent_model", json=payload)
    assert response.status_code == 404
    data = response.json()
    assert "detail" in data
    assert "not found" in data["detail"].lower()


def test_website_predict_success(client: TestClient):
    """Verify POST /predict/{model_key} returns 200 and valid ModelOutput schema when prediction succeeds."""
    mock_prediction = {
        "scalar_predictions": [0.15, 0.01],
        "field_predictions_info": "Predicted H, U, V",
        "field_predictions_shape": [3, 11, 401],
        "field_predictions_flat": {
            "H": [0.15] * 4411,
            "U": [0.45] * 4411,
            "V": [0.0] * 4411,
        },
    }

    payload = {
        "scalar_features": [0.2, 0.01, 0.03, 0.001],
        "field_data_flat": [0.0] * 4411,
    }

    with patch.object(model_handler, "predict", return_value=mock_prediction):
        response = client.post("/predict/test_model_key", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["scalar_predictions"] == [0.15, 0.01]
        assert data["field_predictions_info"] == "Predicted H, U, V"
        assert "H" in data["field_predictions_flat"]
        assert len(data["field_predictions_flat"]["H"]) == 4411


def test_validity_assessment_flags_out_of_envelope_and_mass_imbalance():
    """Verify ModelHandler._assess_validity flags OOD inputs and non-conserving fields."""
    config = {
        "input_scalars": [
            {"name": "H0"},
            {"name": "Q0"},
            {"name": "n"},
            {"name": "nut"},
        ],
        "channel_length": 12.0,
        "channel_width": 0.3,
    }
    ny, nx = 11, 21
    n_pts = ny * nx

    # 1. Valid in-envelope steady uniform flow -> no fallback
    valid_results = {
        "field_predictions_shape": [3, ny, nx],
        "field_predictions_flat": {
            "H": [0.2] * n_pts,
            "U": [0.25] * n_pts,
            "V": [0.0] * n_pts,
        },
    }
    ok_report = model_handler._assess_validity(
        [0.2, 0.015, 0.03, 0.001], valid_results, config
    )
    assert ok_report["within_training_envelope"] is True
    assert ok_report["fallback_recommended"] is False
    assert ok_report["fallback_reasons"] == []
    assert ok_report["mass_balance"]["discharge_cv"] == pytest.approx(0.0, abs=1e-6)

    # 2. Out-of-range Q0 and negative depth -> fallback recommended
    bad_results = {
        "field_predictions_shape": [3, ny, nx],
        "field_predictions_flat": {
            "H": [-0.05] * n_pts,
            "U": [0.25] * n_pts,
            "V": [0.0] * n_pts,
        },
    }
    bad_report = model_handler._assess_validity(
        [0.2, 0.5, 0.03, 0.001], bad_results, config
    )
    assert bad_report["within_training_envelope"] is False
    assert bad_report["fallback_recommended"] is True
    assert any("Q0" in reason for reason in bad_report["fallback_reasons"])
    assert any(
        "negative" in reason.lower() for reason in bad_report["fallback_reasons"]
    )


def test_load_single_model_fails_loudly_without_stats_provenance(tmp_path):
    """Verify _load_single_model raises ValueError instead of silently guessing stats."""
    model_dir = tmp_path / "idb"
    model_dir.mkdir()
    (model_dir / "model.pth").write_bytes(b"placeholder")
    (model_dir / "model_config.json").write_text(
        '{"input_fields": ["U", "V"], "input_scalars": [], "output_fields": ["B"], "output_scalars": []}'
    )

    with pytest.raises(ValueError, match="no silent fallback"):
        model_handler._load_single_model(model_dir)
