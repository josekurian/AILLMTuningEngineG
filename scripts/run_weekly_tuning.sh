#!/usr/bin/env bash
# Weekly automated LLM hyperparameter validation cron script
cd "$(dirname "$0")/.."
export PYTHONPATH=.
echo "📅 [$(date)] Executing weekly tuning validations..."
python3 -m pytest tests/ -v >> logs/weekly_tuning.log 2>&1
echo "✅ Weekly run completed. Logs written to logs/weekly_tuning.log"
