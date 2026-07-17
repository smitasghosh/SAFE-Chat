"""Data loading and conversation preprocessing."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split


def _load_conversation_json(path: str | Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data["conversations"])


def load_conversation_data(
    explicit_path: str | Path,
    implicit_path: str | Path,
    nonsensitive_path: str | Path,
) -> pd.DataFrame:
    """Load and combine explicit, implicit, and nonsensitive conversation files."""
    df_explicit = _load_conversation_json(explicit_path)
    df_implicit = _load_conversation_json(implicit_path)
    df_nonsensitive = _load_conversation_json(nonsensitive_path)

    df = pd.concat([df_explicit, df_implicit, df_nonsensitive], ignore_index=True)
    df["label_binary"] = (df["label"] == "SENSITIVE").astype(int)
    return df


def parse_chat_history(chat_history):
    if isinstance(chat_history, str):
        return ast.literal_eval(chat_history)
    return chat_history


def chat_history_to_messages(chat_history) -> list[str]:
    chat_history = parse_chat_history(chat_history)
    messages = []
    for turn in chat_history:
        role = turn.get("role", "")
        content = turn.get("content", "")
        messages.append(f"{role}: {content}")
    return messages


def split_dataframe(
    df: pd.DataFrame,
    label_col: str,
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
):
    """Return stratified train/validation/test dataframes using 70/15/15 by default."""
    temp_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_size,
        stratify=df[label_col],
        random_state=seed,
    )

    relative_test_size = test_size / temp_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[label_col],
        random_state=seed,
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
