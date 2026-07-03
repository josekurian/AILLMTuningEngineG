import pytest
from pathlib import Path
from Procurement.scripts.tuner import OllamaProcurementTuner

def test_load_dataset():
    data_path = Path(__file__).parent.parent / "data/procurement_tuning_data.json"
    tuner = OllamaProcurementTuner(str(data_path))
    data = tuner.load_dataset()
    assert len(data) == 3
    assert data[0]["use_case"] == "Contract Clause Audit"

def test_generate_modelfile():
    tuner = OllamaProcurementTuner("")
    mf = tuner.generate_modelfile("llama3", 0.1, 4096, "Procurement Auditor Prompt")
    assert "FROM llama3" in mf
    assert "PARAMETER temperature 0.1" in mf
    assert "PARAMETER num_ctx 4096" in mf

def test_run_tuning_sweep():
    tuner = OllamaProcurementTuner("")
    res = tuner.run_tuning_sweep()
    assert res["status"] == "COMPLETED"
    assert "optimal_config" in res
    assert res["optimal_config"]["temperature"] == 0.1
