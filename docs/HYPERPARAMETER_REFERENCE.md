# Hyperparameter Reference Guide (LoRA & Quantization)

This guide details the hyperparameter search spaces used to optimize enterprise tasks.

---

## 1. LoRA Parameter Presets
*   **Rank (r)**: Determines the dimension of the low-rank updates. A higher rank (e.g., 32 or 64) improves reasoning capacity but increases VRAM requirements.
*   **Alpha (α)**: Scales weight updates. Typically set to double the rank (e.g., alpha 64 for rank 32).
*   **Target Modules**: Attention weight projectors. Fine-tuning q_proj and v_proj yields highest parameter efficiency.

---

## 2. Quantization (QLoRA)
*   **NF4**: Standard 4-bit NormalFloat precision. Reduces memory overhead by 75% with less than 1% perplexity degradation.
*   **Double Quantization**: Compresses quantization constants to save additional GPU memory.
