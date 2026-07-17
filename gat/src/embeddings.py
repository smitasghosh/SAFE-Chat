"""Sentence embedding helpers."""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .data import chat_history_to_messages


EMBEDDING_DIM = 384


def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding device: {device}")
    return SentenceTransformer(model_name, device=device)


def embed_utterances(text_list: list[str], model: SentenceTransformer, batch_size: int = 32) -> np.ndarray:
    if len(text_list) == 0:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    embeddings = model.encode(
        text_list,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def conversation_to_mean_embedding(chat_history, embedder: SentenceTransformer) -> np.ndarray:
    messages = chat_history_to_messages(chat_history)
    if len(messages) == 0:
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)

    message_embeddings = embed_utterances(messages, embedder)
    return message_embeddings.mean(axis=0).astype(np.float32)
