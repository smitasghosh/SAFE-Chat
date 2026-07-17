"""Graph construction for conversation-level GAT models."""

import numpy as np
import torch
from torch_geometric.data import Data

from .data import parse_chat_history
from .embeddings import embed_utterances


def chat_to_graph(chat_history, graph_label, embedder, add_user_user_edges: bool = True) -> Data:
    """
    Convert a conversation into a PyTorch Geometric graph.

    Nodes:
        one chat message = one node

    Node features:
        [sentence embedding..., user_flag, normalized_turn_position]

    Edges:
        bidirectional edges between consecutive messages, plus optional
        bidirectional edges between all user-authored messages.
    """
    chat_history = parse_chat_history(chat_history)
    num_turns = len(chat_history)

    texts = [turn.get("content", "") for turn in chat_history]
    text_embeds = embed_utterances(texts, embedder)

    node_features = []
    for i, turn in enumerate(chat_history):
        role = turn.get("role", "")
        user_flag = 1.0 if role == "user" else 0.0
        turn_position = i / (num_turns - 1) if num_turns > 1 else 0.0
        extra_features = np.array([user_flag, turn_position], dtype=np.float32)
        node_features.append(np.concatenate([text_embeds[i], extra_features], axis=0))

    x = torch.tensor(np.stack(node_features), dtype=torch.float)

    edge_list = []
    for i in range(num_turns - 1):
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])

    if add_user_user_edges:
        user_indices = [
            i for i, turn in enumerate(chat_history)
            if turn.get("role", "") == "user"
        ]
        for i in range(len(user_indices)):
            for j in range(i + 1, len(user_indices)):
                u, v = user_indices[i], user_indices[j]
                edge_list.append([u, v])
                edge_list.append([v, u])

    edge_index = (
        torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        if edge_list
        else torch.empty((2, 0), dtype=torch.long)
    )

    y = torch.tensor([int(graph_label)], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def build_graph_dataset(df, label_col: str, embedder, add_user_user_edges: bool = True) -> list[Data]:
    return [
        chat_to_graph(
            chat_history=row["chat_history"],
            graph_label=row[label_col],
            embedder=embedder,
            add_user_user_edges=add_user_user_edges,
        )
        for _, row in df.iterrows()
    ]
