#!/usr/bin/env bash
# Ollama 3.0 Procurement Optimization Pipeline Runner

cd "$(dirname "$0")/.."
export PYTHONPATH=.

echo "══════════════════════════════════════════════════════════════"
echo "  Starting Ollama 3.0 Procurement Tuning Pipeline..."
echo "══════════════════════════════════════════════════════════════"

# Step 1: Verify data is present
if [[ ! -f "data/procurement_tuning_data.json" ]]; then
  echo "❌ Error: Procurement dataset not found!"
  exit 1
fi
echo "✅ Step 1: Procurement dataset verified."

# Step 2: Simulate Modelfile generation
echo "⚙️ Step 2: Synthesizing customized Ollama Modelfile..."
python3 -c "
from scripts.tuner import OllamaProcurementTuner
t = OllamaProcurementTuner('data/procurement_tuning_data.json')
mf = t.generate_modelfile('llama3', 0.1, 8192, 'You are a secure Oracle Procurement audit AI assistant.')
with open('scripts/Modelfile', 'w') as f:
    f.write(mf)
print('✅ Generated scripts/Modelfile successfully.')
"

# Step 3: Run sweeps
echo "📊 Step 3: Executing hyperparameter sweep over temperature & num_ctx..."
python3 -c "
from scripts.tuner import OllamaProcurementTuner
t = OllamaProcurementTuner('data/procurement_tuning_data.json')
res = t.run_tuning_sweep()
print('Optimal Configuration Found:')
print('  - Temperature:', res['optimal_config']['temperature'])
print('  - Context Size:', res['optimal_config']['num_ctx'])
print('  - AP Matching Accuracy:', res['optimal_config']['ap_match_accuracy'] * 100, '%')
"

echo "══════════════════════════════════════════════════════════════"
echo "  Pipeline execution completed successfully."
echo "══════════════════════════════════════════════════════════════"
