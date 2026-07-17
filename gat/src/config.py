"""Shared configuration values for the crisis sensitivity experiments."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentConfig:
    explicit_path: Path
    implicit_path: Path
    nonsensitive_path: Path
    output_dir: Path = Path("results")
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    random_seed: int = 42
    test_size: float = 0.15
    val_size: float = 0.15
    batch_size: int = 32
    num_epochs: int = 30
    hidden_channels: int = 64
    heads: int = 4
    dropout: float = 0.4
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    add_user_user_edges: bool = True
