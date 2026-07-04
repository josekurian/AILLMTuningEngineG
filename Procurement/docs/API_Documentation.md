# AILLMTuningEngineG — API Reference Manual

This manual details the REST endpoints exposed by the hyperparameter tuning gateway on **Port `8160`**.

---

## 1. Health Status
*   **Endpoint**: `GET /health`
*   **Description**: Validates gateway status and lists supported open-source LLM base models.
*   **Response**:
    ```json
    {
        "status": "healthy",
        "service": "LLM Hyperparameter Tuning Gateway",
        "version": "1.0.0",
        "models_supported": ["Llama-3", "Gemma-2", "Mistral", "Qwen-2.5", "Phi-3.5", "Ollama-Procurement"]
    }
    ```

---

## 2. Models Catalog
*   **Endpoint**: `GET /v1/models`
*   **Description**: Lists all enterprise open-source models available for training.

---

## 3. Retrieve Configuration Preset
*   **Endpoint**: `GET /v1/models/config/{model_key}`
*   **Description**: Loads base LoRA hyperparameter ranges for the specified key.

---

## 4. Run Hyperparameter Optimization Run
*   **Endpoint**: `POST /v1/tuner/optimize`
*   **Description**: Executes SFTTrainer optimization sweeps over temperature, rank, learning rate, and batch size.
*   **Payload**:
    ```json
    {
        "model_key": "llama3",
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 0.0002,
        "batch_size": 4
    }
    ```

---

## 5. Modelfile Generation (Procurement)
*   **Endpoint**: `POST /v1/procurement/modelfile/generate`
*   **Description**: Compiles local Ollama parameters into a Modelfile structure.
*   **Payload**:
    ```json
    {
        "base_model": "llama3",
        "temperature": 0.1,
        "num_ctx": 8192,
        "system_prompt": "You are a secure Oracle Procurement auditor."
    }
    ```
