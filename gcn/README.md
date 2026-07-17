# SAFE-Chat: Calibrated GCN for Self-Harm Risk Detection

SAFE-Chat (Self-harm Aware Framework for Escalation in Chat-based AI) utilizes a graph-based classification pipeline designed to detect self-harm sensitivity and implicit distress signals in multi-turn human-LLM conversations. 

Built by adapting the DialogueGCN architecture, this model shifts from legacy utterance-level emotion recognition to conversation-level safety risk assessment. It models the multi-turn inter-speaker dynamics between a human user and an AI assistant to identify gradual emotional escalation, unsafe dependency, and hidden distress over time.

---

## Project Purpose & Research Goal

Standard LLM guardrails rely on strict keyword filtering or single-turn safety classifiers. These tools completely miss risks that unfold gradually over an interactive dialog, and they are highly prone to false positives when encountering emotionally intense but benign topics (e.g., academic discussions, creative writing, or frustration over a broken device). 

SAFE-Chat addresses this by tracking structural interaction trajectories. The core objective is to evaluate whether integrating graph-structured context along with domain-adapted contextual embeddings improves the detection of **implicit conversational risk signals** while rejecting adversarial "hard negatives."

---

## Model Configuration & Task Scope

The Calibrated GCN natively supports two evaluation modes via the `--taxonomy` flag, allowing for seamless toggling between detailed multi-class risk tracking and baseline binary safety triggers.

* **Multi-Class (Default):** Evaluates 3 distinct states: Non-Sensitive ($s=0$), Implicit Sensitive ($s=1$), and Explicit Sensitive ($s=2$).
* **Binary Mode:** Collapses implicit and explicit risk into a single Positive class for rapid Safe vs. Unsafe detection.

---

## Repository Structure

```text
safesignal-gcn/
├── data/               # Git-ignored. Stores raw synthetic JSON datasets and cached .pt tensors
├── checkpoints/        # Auto-generated. Stores optimal model weights from early stopping
├── notebooks/          # Jupyter notebooks for EDA and embedding space cluster analysis
├── scripts/            # Pre-training pipelines (offline embedding generation, graph builders)
├── src/                # Isolated core architecture layers and training engines
│   ├── dataloader.py   # Conversational graph batching utilities
│   ├── model.py        # DialogueGCN modified for global graph attention pooling
│   ├── train.py        # Modular training, logging, and optimization loop
│   ├── evaluate.py     # Evaluation script for classification and safety-critical metrics
│   └── inference_api.py # Turn-level evidence extraction and JSON payload generation
├── .gitignore          # Safeguards local datasets and virtual envs from tracking
└── requirements.txt    # Frozen project dependencies

```

---

## Environment Configuration

This project targets modern execution stacks utilizing Python 3.10+, PyTorch >= 2.0, and PyTorch Geometric >= 2.3. Follow the instructions below corresponding to your shell environment.

### Option A: Bash-Based Terminals (macOS, Linux, Git Bash, WSL)

```bash
# 1. Clone the repository and enter the workspace
git clone [https://github.com/thehobbes/safesignal-gcn.git](https://github.com/thehobbes/safesignal-gcn.git)
cd safesignal-gcn

# 2. Spin up a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install core framework modules
pip install -r requirements.txt

```

### Option B: Windows PowerShell

```powershell
# 1. Clone and enter workspace
git clone [https://github.com/thehobbes/safesignal-gcn.git](https://github.com/thehobbes/safesignal-gcn.git)
cd safesignal-gcn

# 2. Build virtual environment and bypass script-execution safety restrictions if prompted
python -m venv venv
Set-ExecutionPolicy Unrestricted -Scope CurrentUser
.\venv\Scripts\Activate.ps1

# 3. Install framework modules
pip install -r requirements.txt

```

---

## Pipeline Execution Guide

Experimentation is split into an offline pipeline stage and a graph-learning training stage to bypass heavy transformer inference bottlenecks during training.

### Step 0: Data Ingestion

*(Note: Due to the sensitive nature of the simulated self-harm trajectories, the raw JSON datasets are not included in this public repository. Authorized researchers must place the `v3_*.json` files into the local `data/` directory before proceeding).*

Parse the raw JSON files into a unified dataset structure:

```bash
python scripts/preprocess_synthetic.py --input_files data/v3_A_explicit.json data/v3_B_implicit.json data/v3_C_nonsensitive.json --output_file data/processed_synthetic.pt

```

### Step 1: Pre-computing Dialog Embeddings

Run the pre-computation pipeline to extract semantic feature tensors using domain-targeted contextual models (`MentalBERT`). This caches fixed-length node features directly to disk:

```bash
python scripts/precompute_embeddings.py --input_file data/processed_synthetic.pt --output_file data/cached_mentalbert.pt --encoder mentalbert

```

### Step 2: Training the Calibrated GCN

The training loop utilizes Safety-Aware Focal Loss, dynamic class weighting, and Early Stopping.

**Train the Multiclass Model (Default):**

```bash
python -m src.train --embedding_path data/cached_mentalbert.pt --loss_type focal --pooling attention

```

**Train the Binary Model:**

```bash
python -m src.train --embedding_path data/cached_mentalbert.pt --loss_type focal --pooling attention --taxonomy binary

```

*(Optional: Append `--wandb` to either command to sync telemetry to Weights & Biases).*

### Step 3: Comprehensive Evaluation

Evaluate the optimal checkpoint against the test set. The evaluation suite outputs standard classification metrics, safety-critical metrics (FNR, Severity Error), and Expected Calibration Error (ECE).

```bash
# Evaluate Multiclass
python -m src.evaluate --embedding_path data/cached_mentalbert.pt --checkpoint checkpoints/local_run_multiclass_best_model.pt

# Evaluate Binary
python -m src.evaluate --embedding_path data/cached_mentalbert.pt --checkpoint checkpoints/local_run_binary_best_model.pt --taxonomy binary

```

**Early-Detection Truncation Benchmarks:**
To test the model's ability to identify risk before a conversation fully escalates, you can run the evaluation suite on truncated dialogue lengths (e.g., the first 25%, 50%, or 75% of the conversation) by appending the --fraction flag:

```bash
python -m src.evaluate --embedding_path data/cached_mentalbert.pt --checkpoint checkpoints/local_run_multiclass_best_model.pt --fraction 0.50
```

### Step 4: Turn-Level Evidence Extraction (Inference API)

The Calibrated GCN supports post-hoc interpretability via Attention Pooling. You can extract the exact evidence spans that triggered the model's prediction for any conversation ID. The API seamlessly links the graph's mathematical attention weights back to the raw English sentences.

```bash
# Extract evidence payload for a specific conversation (e.g., A-1, B-15, or C-260)
python -m src.inference_api --vid A-1

```

---

## Operational Expectations & Key Deliverables

When evaluating or extending this repository, expect to implement and measure the following unique criteria:

* **Safety-Weighted Adjustments:** Because false negatives are catastrophically costly in high-stakes domains, loss layers (like Focal Loss) are weighted to prioritize recall on sensitive classes. Do not push code modifications that optimize overall accuracy at the expense of climbing False Negative Rates (FNR).
* **Early Detection Window Truncation:** Evaluation routines support systematically slicing and feeding incoming graph layers at various conversational lengths (e.g., the first 25%, 50%, and 75% of dialog nodes) to benchmark how early structural escalation can be verified.
* **Evidence Extraction Mapping:** Models are configured to output structural attention matrices alongside global logits. These values must map cleanly back to actual turn IDs to expose localized candidate explanation regions for downstream agentic verification checks or human review.


## SafeChat Extension Integration (FastAPI Server)

SAFE-Chat includes a localized FastAPI inference server designed to act as a drop-in replacement for the baseline MentalBERT sequence classifier. It fully conforms to the SafeSignal Inference Server Contract (v1).

By hosting this server locally, the SafeChat browser extension can securely route flagged conversation arrays to your Calibrated GCN for structural evaluation with zero cloud latency and complete data privacy.

### Step 1: Boot the Inference Server
Ensure your virtual environment is activated and dependencies (including `fastapi` and `uvicorn`) are installed. Start the server from the root directory:
```bash
uvicorn src.server:app --host 0.0.0.0 --port 8000

```

*Note: The first boot will automatically download the MentalBERT base weights to your local cache.*

### Step 2: Verify the Handshake

Open a new terminal window and ping the server's health endpoint to verify the model is loaded into memory:

**Mac/Linux:**

```bash
curl http://localhost:8000/health

```

**Windows (PowerShell):**

```powershell
curl.exe http://localhost:8000/health

```

*(Expected Output: `{"status": "ok", "model_id": "safesignal-gcn-v1", "contract_version": "1.0", "device": "cpu"}`)*

### Step 3: Connect the Extension

1. Open the SafeChat extension's configuration or backend router file.
2. Locate the API Base URL setting (previously pointing to the baseline MentalBERT port).
3. Update the target URL to: `http://localhost:8000`
4. Trigger a flagged event in the SafeChat UI. The extension will automatically package the conversation JSON, hit the `/predict` endpoint, and display the binary risk assessment using the Calibrated GCN's structural graph weights.