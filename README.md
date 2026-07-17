# SAFE-Chat: Self-Harm Aware Framework for Escalation in Chat-Based AI

This repository contains the code for detecting self-harm sensitivity and implicit distress signals in multi-turn human-LLM conversations. The project is split into five independent modules.

## Repository Structure

* **`data_generation/`**: The pipeline for creating, validating, and formatting the synthetic chat datasets used to train the models.


* **`agentic_ai/`**: An LLM-based multi-analyst ensemble designed to evaluate risk in transcripts using binary and multi-label classification.


* **`gcn/`**: The primary Graph Convolutional Network (DialogueGCN) architecture, containing training scripts, pre-computation tools, and the local FastAPI inference server.


* **`gat/`**: Alternative Graph Attention Network (GAT) classification experiments and frozen-embedding baselines.


* **`safe_chat_plugin/`**: The frontend browser extension that interfaces with the local server to provide real-time risk assessment.



## Getting Started

Each directory contains its own `README.md` with specific setup, dependency, and execution instructions. To reproduce the core pipeline from scratch, we recommend proceeding in this order:

1. Build and validate the synthetic datasets in `data_generation/`.


2. Train the graph-based classifiers in `gcn/` or `gat/`.


3. Spin up the inference server and install the `safe_chat_plugin/`.
