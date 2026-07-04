import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from gateway.main import app

client = TestClient(app)

@patch("google.generativeai.GenerativeModel")
def test_mock_gemini_tuning(mock_model):
    # Mocking Gemini text generation pipeline
    mock_instance = MagicMock()
    mock_instance.generate_content.return_value.text = "CREATE PACKAGE BODY XX_PKG IS ... END XX_PKG;"
    mock_model.return_value = mock_instance
    
    # Verify gateway handles the mocked generator successfully
    payload = {
        "model_key": "llama3",
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 0.0002,
        "batch_size": 4
    }
    res = client.post("/v1/tuner/optimize", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "success"
    assert "rag_evaluation" in res.json()

def test_mock_procurement_endpoints():
    # Verify local mock data pathways
    res = client.get("/v1/procurement/dataset")
    assert res.status_code == 200
    assert len(res.json()) == 3
    assert res.json()[0]["use_case"] == "Contract Clause Audit"
