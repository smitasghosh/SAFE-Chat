# Crisis Sensitivity Conversation Classification

This repository contains code for conversation-level sensitivity classification experiments used in our paper submission.

## Project Structure

```text
.
├── data/                         # Place JSON datasets here; raw data is not committed by default
├── models/                       # Saved model checkpoints
├── results/                      # CSV outputs from experiments
├── src/
│   ├── data.py                   # JSON loading, preprocessing, train/val/test splitting
│   ├── embeddings.py             # SentenceTransformer embedding helpers
│   ├── graph.py                  # Conversation-to-graph construction
│   ├── metrics.py                # Accuracy, precision, recall, Macro-F1, AUROC, AUPRC, FNR/FPR, ECE
│   ├── models.py                 # GAT graph classifier
│   ├── train_utils.py            # GAT training/evaluation loops
│   └── utils.py                  # Reproducibility helpers
├── train_embedding_baselines.py  # Logistic Regression, Linear SVM, XGBoost baselines
├── train_gat.py                  # Binary and multiclass GAT training
├── requirements.txt
└── README.md
```

## Data Format

The scripts expect three JSON files, one for each category:

- explicit sensitive conversations
- implicit sensitive conversations
- nonsensitive conversations

Each JSON file should contain a top-level `conversations` field. Each conversation should include fields such as:

```json
{
  "id": "example_id",
  "label": "SENSITIVE",
  "category": "EXPLICIT_SENSITIVE",
  "chat_history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

For binary classification, `label_binary` is created automatically using:

```python
label_binary = 1 if label == "SENSITIVE" else 0
```

For multiclass classification, the `category` column is label-encoded.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

PyTorch Geometric installation can vary by CUDA/PyTorch version. If `pip install -r requirements.txt` fails on `torch-geometric`, follow the official PyTorch Geometric install command for your environment.

## Running Experiments

### Binary frozen-embedding baselines

```bash
python train_embedding_baselines.py \
  --explicit data/v3_A_explicit.json \
  --implicit data/v3_B_implicit.json \
  --nonsensitive data/v3_C_nonsensitive.json \
  --task binary
```

### Multiclass frozen-embedding baselines

```bash
python train_embedding_baselines.py \
  --explicit data/v3_A_explicit.json \
  --implicit data/v3_B_implicit.json \
  --nonsensitive data/v3_C_nonsensitive.json \
  --task multiclass
```

### Binary GAT

```bash
python train_gat.py \
  --explicit data/v3_A_explicit.json \
  --implicit data/v3_B_implicit.json \
  --nonsensitive data/v3_C_nonsensitive.json \
  --task binary
```

### Multiclass GAT

```bash
python train_gat.py \
  --explicit data/v3_A_explicit.json \
  --implicit data/v3_B_implicit.json \
  --nonsensitive data/v3_C_nonsensitive.json \
  --task multiclass
```

## Model Details

### Frozen Embedding Baselines

Each conversation is converted to a single vector by embedding each message with `sentence-transformers/all-MiniLM-L6-v2` and mean-pooling the message embeddings. The baseline classifiers are:

- Logistic Regression
- Linear SVM
- XGBoost

### GAT Conversation Model

Each conversation is represented as a graph:

- Node = one message in the conversation
- Node features = MiniLM sentence embedding + user/assistant flag + normalized turn position
- Edges = bidirectional edges between consecutive messages
- Optional extra edges = bidirectional edges between all user-authored messages
- Classifier = two-layer Graph Attention Network with mean pooling and max pooling

## Reproducibility

The default split is stratified 70/15/15 train/validation/test with random seed `42`, matching the original notebook setup.

## Outputs

Experiment outputs are saved to `results/`:

- `embedding_baselines_binary.csv`
- `embedding_baselines_multiclass.csv`
- `gat_binary_results.csv`
- `gat_multiclass_results.csv`
- confusion matrices for GAT runs

GAT model weights are saved to `models/`.

## Notes

The raw dataset files are not included in this repository by default. Place them in `data/` locally or update the command-line paths to point to their location.
