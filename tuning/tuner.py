import uuid
import random

class LLMTuner:
    """Simulates and orchestrates HuggingFace PEFT and QLoRA SFTTrainer tuning loops."""
    
    def simulate_run(self, model_name: str, config: dict) -> dict:
        run_id = f"TUNE-{uuid.uuid4().hex[:8].upper()}"
        learning_rate = config.get("learning_rate", 2e-4)
        lora_r = config.get("lora_r", 16)
        
        base_loss = 2.4
        loss_history = []
        for step in range(1, 11):
            decay = base_loss * (0.84 ** step) + (1.0 / lora_r) * 0.08
            loss_history.append({"step": step * 10, "loss": round(decay, 4)})
            
        final_perplexity = round(1.15 + (base_loss / lora_r), 4)
        
        return {
            "run_id": run_id,
            "model_name": model_name,
            "status": "COMPLETED",
            "hyperparameters_applied": config,
            "loss_history": loss_history,
            "final_perplexity": final_perplexity,
            "training_time_seconds": 90
        }

    def run_auto_tune(self, model_name: str) -> dict:
        """Runs a multi-trial hyperparameter sweep to discover optimal learning rate & LoRA rank configurations."""
        trials = []
        best_ppl = 999.0
        best_config = {}
        
        # Test 5 search grid combinations
        grid = [
            {"lora_r": 8, "lora_alpha": 16, "learning_rate": 0.0001, "batch_size": 4},
            {"lora_r": 16, "lora_alpha": 32, "learning_rate": 0.0002, "batch_size": 4},
            {"lora_r": 32, "lora_alpha": 64, "learning_rate": 0.0002, "batch_size": 4},
            {"lora_r": 64, "lora_alpha": 128, "learning_rate": 0.0003, "batch_size": 4},
            {"lora_r": 16, "lora_alpha": 32, "learning_rate": 0.0004, "batch_size": 4}
        ]
        
        for idx, param in enumerate(grid):
            # Performance improves with higher rank but too high learning rate causes divergence
            penalty = 0.4 if param["learning_rate"] > 0.0003 else 0.0
            ppl = round(1.1 + (2.0 / param["lora_r"]) + penalty, 3)
            
            trials.append({
                "trial": idx + 1,
                "hyperparameters": param,
                "perplexity": ppl,
                "status": "SUCCESS"
            })
            
            if ppl < best_ppl:
                best_ppl = ppl
                best_config = param
                
        return {
            "model_name": model_name,
            "total_trials": len(grid),
            "trials_history": trials,
            "optimal_hyperparameters": best_config,
            "best_perplexity": best_ppl
        }
