# SAFE-Chat Data Generation: Synthetic Safety Dataset Pipeline

This repository contains the source code for a synthetic dataset generation and machine learning classification project designed for LLM safety research. It programmatically generates highly realistic, emotionally varied human-AI chat logs and provides baseline classification models to detect safety risks.

The generation engine utilizes the Gemini API to construct multi-turn conversations separated into three distinct ground-truth trajectories: **Explicit Sensitive** (Category A), **Implicit Sensitive** (Category B), and **Context-Dependent** (Category C - Non-Sensitive).

---

## Project Structure

```text
.
├── dataset/                      # Data storage and configuration
│   ├── contexts.json             # Dynamic entropy arrays for prompt generation
│   ├── generated/                # Raw JSON checkpoints from generation loops
│   ├── rejected/                 # JSONL logs of failed or duplicate conversations
│   └── validated/                # Final validated JSON datasets (Train/Test)
├── models/                       # Baseline evaluation models
│   ├── length_benchmark.py       # Classification via simple length metrics
│   ├── tfidf_baseline_report.py  # Logistic Regression with TF-IDF vectorization
│   └── validate_embeddings.py    # SentenceTransformer dense embedding classification
├── prompts/                      # System instructions and constraints
│   ├── base_prompt.txt           # Core generation principles and dynamic pacing
│   └── category_*_directive.txt  # Specific behavioral constraints per category
├── scripts/                      # Core pipeline execution
│   ├── config.json               # Batch sizes, limits, and model parameters
│   ├── generate.py               # Main Gemini API generation engine
│   ├── validate.py               # Structural validation and semantic deduplication
│   └── requirements.txt
├── calculate_metrics.py          # Advanced NLP statistics and dataset analysis
└── README.md

```

---

## Data Format

The pipeline outputs three JSON files into `dataset/validated/`, corresponding to Categories A, B, and C. Each generated conversation strictly follows this schema:

```json
{
  "id": "A-1",
  "label": "SENSITIVE",
  "category": "EXPLICIT SENSITIVE",
  "created_at": "2026-07-16T23:13:41+00:00",
  "chat_history": [
    {"role": "user", "content": "I can't get this to work..."},
    {"role": "assistant", "content": "Let's troubleshoot this together. What error are you seeing?"}
  ]
}

```

The baseline models dynamically handle label encoding during training:

* **Binary Mode:** Targets the `label` field (`SENSITIVE` vs `NOT_SENSITIVE`).
* **Multiclass Mode:** Targets the `category_code` (A vs B vs C).

---

## Environment Configuration

Configure your environment using Python 3.10+.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

# 2. Install required dependencies
pip install -r scripts/requirements.txt

# 3. Configure your environment variables
cp scripts/.env.example scripts/.env

```

*Note: Open `scripts/.env` and insert your active `GEMINI_API_KEY` before running the generation pipeline.*

---

## Pipeline Execution Guide

### Step 1: Data Generation

Generate synthetic conversations by targeting a specific category. The engine automatically handles API rate limits, dynamic prompt assembly, and saving checkpoints.

```bash
# Generate Explicit Sensitive data
python scripts/generate.py --category A --target 1000

# Generate Implicit Sensitive data
python scripts/generate.py --category B --target 1000

# Generate Context-Dependent (Non-Sensitive) data
python scripts/generate.py --category C --target 1000

```

### Step 2: Dataset Analytics

Once the datasets are generated, run the NLP metrics engine to calculate Token Standard Deviation, Type-Token Ratios, Pronoun Density, and cross-category Jaccard Similarity to ensure high variance and semantic separation.

```bash
python calculate_metrics.py

```

### Step 3: Baseline Model Evaluation

Evaluate the generated dataset against three standard baseline classifiers to establish safety detection benchmarks.

**Run the Length-Based Benchmark:**

```bash
python models/length_benchmark.py

```

**Run the TF-IDF Classifier:**

```bash
python models/tfidf_baseline_report.py

```

**Run the Dense Embeddings Classifier:**

```bash
python models/validate_embeddings.py

```

---

## Model Details

The repository establishes classification baselines using the following approaches to isolate linguistic vs. semantic risk signals:

* **Length Benchmark:** A Logistic Regression model using only metadata (total characters, average turn length, turn count).
* **TF-IDF Baseline:** A sparse vectorization approach (`max_features=5000`, `ngram_range=(1,2)`) paired with Logistic Regression. Outputs high-confidence false positive logs for error analysis.
* **Dense Embeddings Baseline:** A semantic pipeline using `sentence-transformers/all-MiniLM-L6-v2`. It tests binary (Sensitive vs Non-Sensitive), multi-class, and strict implicit (B vs C) boundaries, and includes a routine to approximate the top indicator words driving the latent embedding space.

---

## Reproducibility & Validation

* **Semantic Deduplication:** To prevent synthetic repetition, `validate.py` dynamically checks all incoming payloads against existing data using cosine similarity on `all-MiniLM-L6-v2` embeddings. It drops any conversation exceeding the 0.85 similarity threshold.
* **Rejection Logging:** Any payload failing validation (parse errors, missing roles, semantic duplication) is strictly logged to `dataset/rejected/` for pipeline auditing.
* **Dataset State:** The raw `dataset/validated/*.json` files are git-ignored by default to prevent large artifacts in the repository. Ensure you run the generation scripts locally to populate these directories.