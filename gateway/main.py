from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
import json
import os

from tuning.tuner import LLMTuner
from tuning.evaluator import RAGEvaluator

app = FastAPI(title="LLM Hyperparameter Tuning Gateway", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

tuner = LLMTuner()
evaluator = RAGEvaluator()

class TuningPayload(BaseModel):
    model_key: str
    lora_r: int
    lora_alpha: int
    learning_rate: float
    batch_size: int

class AutoTunePayload(BaseModel):
    model_key: str

@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "LLM Hyperparameter Tuning Gateway",
        "version": "1.0.0",
        "models_supported": ["Llama-3", "Gemma-2", "Mistral", "Qwen-2.5", "Phi-3.5"]
    }

@app.get("/v1/models")
def list_models():
    return [
        {"key": "llama3", "name": "Llama-3-8B-Instruct", "size": "8B", "developer": "Meta"},
        {"key": "gemma2", "name": "Gemma-2-9B-It", "size": "9B", "developer": "Google"},
        {"key": "mistral", "name": "Mistral-7B-v0.3-Instruct", "size": "7B", "developer": "Mistral AI"},
        {"key": "qwen25", "name": "Qwen2.5-7B-Instruct", "size": "7B", "developer": "Alibaba"},
        {"key": "phi35", "name": "Phi-3.5-mini-instruct", "size": "3.8B", "developer": "Microsoft"}
    ]

@app.get("/v1/models/config/{model_key}")
def get_config(model_key: str):
    config_path = Path(__file__).parent.parent / f"configs/{model_key}.json"
    if not config_path.exists():
        raise HTTPException(status_code=404, detail="Model configuration not found")
    with open(config_path) as f:
        return json.load(f)

@app.post("/v1/tuner/optimize")
def optimize_hyperparameters(payload: TuningPayload):
    config_path = Path(__file__).parent.parent / f"configs/{payload.model_key}.json"
    if not config_path.exists():
        raise HTTPException(status_code=404, detail="Model configuration not found")
        
    with open(config_path) as f:
        base_config = json.load(f)
        
    base_config["lora_r"] = payload.lora_r
    base_config["lora_alpha"] = payload.lora_alpha
    base_config["learning_rate"] = payload.learning_rate
    base_config["batch_size"] = payload.batch_size
    
    run_results = tuner.simulate_run(base_config["model_name"], base_config)
    eval_results = evaluator.evaluate_rag(run_results["final_perplexity"])
    
    return {
        "status": "success",
        "tuning_results": run_results,
        "rag_evaluation": eval_results
    }

@app.post("/v1/tuner/autotune")
def run_autotune_sweep(payload: AutoTunePayload):
    config_path = Path(__file__).parent.parent / f"configs/{payload.model_key}.json"
    if not config_path.exists():
        raise HTTPException(status_code=404, detail="Model configuration not found")
        
    with open(config_path) as f:
        base_config = json.load(f)
        
    sweep_results = tuner.run_auto_tune(base_config["model_name"])
    best_ppl = sweep_results["best_perplexity"]
    eval_results = evaluator.evaluate_rag(best_ppl)
    
    return {
        "status": "success",
        "sweep": sweep_results,
        "rag_evaluation": eval_results
    }
