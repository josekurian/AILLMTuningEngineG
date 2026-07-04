import pytest
from fastapi.testclient import TestClient
from gateway.main import app

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert "models_supported" in res.json()

def test_list_models():
    res = client.get("/v1/models")
    assert res.status_code == 200
    assert len(res.json()) == 6

def test_get_config():
    res = client.get("/v1/models/config/gemma2")
    assert res.status_code == 200
    assert res.json()["model_name"] == "Gemma-2-9B-It"

def test_optimize_tuner():
    payload = {
        "model_key": "mistral",
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 0.0002,
        "batch_size": 4
    }
    res = client.post("/v1/tuner/optimize", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "success"
    assert "tuning_results" in res.json()
    assert "rag_evaluation" in res.json()

def test_autotune_sweep():
    payload = {
        "model_key": "gemma2"
    }
    res = client.post("/v1/tuner/autotune", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "success"
    assert "sweep" in res.json()
    assert res.json()["sweep"]["total_trials"] == 5
    assert "rag_evaluation" in res.json()

def test_procurement_dataset():
    res = client.get("/v1/procurement/dataset")
    assert res.status_code == 200
    assert len(res.json()) == 3

def test_generate_modelfile():
    payload = {
        "base_model": "llama3",
        "temperature": 0.1,
        "num_ctx": 4096,
        "system_prompt": "Test System Prompt"
    }
    res = client.post("/v1/procurement/modelfile/generate", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "generated"
    assert "modelfile_content" in res.json()
