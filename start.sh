#!/usr/bin/env bash
# Starts the LLM Tuning Engine Gateway on Port 8160

cd "$(dirname "$0")"

# Activate virtualenv if present
if [[ -d "../AIFusionMigrationEngineG/.venv" ]]; then
  source ../AIFusionMigrationEngineG/.venv/bin/activate
fi

export PYTHONPATH=.
echo "🚀 Starting LLM Hyperparameter Tuning Gateway on Port 8160..."
python3 -m uvicorn gateway.main:app --host 0.0.0.0 --port 8160
