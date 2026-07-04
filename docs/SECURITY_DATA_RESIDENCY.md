# Enterprise Data Security & Private Cloud Residency

This document details the security posture for deploying local open-source LLMs (Llama 3, Gemma 2) on private enterprise architecture.

---

## 1. Private Cloud & Local Execution
All inference, fine-tuning (LoRA/QLoRA), and retrieval integrations are processed locally on company-managed infrastructure (e.g., GKE Clusters equipped with NVIDIA GPUs). No proprietary contract clauses, vendor performance logs, or ledger account numbers are transmitted over the public web.

---

## 2. Google Vertex AI Private Pipelines Integration
For hybrid deployments:
*   **Vertex AI Custom Training**: Fine-tuning jobs can be packaged inside secure custom Docker containers and executed on GKE nodes.
*   **VPC-SC Guardrails**: Vertex AI pipelines can be wrapped in virtual private clouds (VPC Service Controls) to ensure data stays inside the tenant boundary.
*   **Vertex AI Registry**: Weights are encrypted with customer-managed keys (CMEK) and hosted within Google Cloud Storage (GCS).
