"""Train a conversation-level GAT classifier.

Example:
    python train_gat.py \
        --explicit data/v3_A_explicit.json \
        --implicit data/v3_B_implicit.json \
        --nonsensitive data/v3_C_nonsensitive.json \
        --task binary
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch_geometric.loader import DataLoader

from src.data import load_conversation_data
from src.embeddings import get_embedder
from src.graph import build_graph_dataset
from src.models import GATGraphClassifier
from src.train_utils import evaluate_graph_model, make_class_weights, train_with_best_validation_f1
from src.utils import ensure_dir, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a GAT graph classifier.")
    parser.add_argument("--explicit", required=True, help="Path to explicit sensitive JSON file.")
    parser.add_argument("--implicit", required=True, help="Path to implicit sensitive JSON file.")
    parser.add_argument("--nonsensitive", required=True, help="Path to nonsensitive JSON file.")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-user-user-edges", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)
    model_dir = ensure_dir(args.model_dir)

    df = load_conversation_data(args.explicit, args.implicit, args.nonsensitive)

    if args.task == "binary":
        label_col = "label_binary"
        num_classes = 2
        class_names = ["NOT_SENSITIVE", "SENSITIVE"]
    else:
        encoder = LabelEncoder()
        df["category_encoded"] = encoder.fit_transform(df["category"])
        label_col = "category_encoded"
        num_classes = len(encoder.classes_)
        class_names = list(encoder.classes_)
        pd.Series(class_names, name="class_name").to_csv(output_dir / "class_names.csv", index_label="class_id")

    print("Class mapping:")
    for i, name in enumerate(class_names):
        print(i, "=", name)

    embedder = get_embedder(args.model_name)
    graph_dataset = build_graph_dataset(
        df,
        label_col=label_col,
        embedder=embedder,
        add_user_user_edges=not args.no_user_user_edges,
    )

    labels = [int(g.y.item()) for g in graph_dataset]
    train_graphs, temp_graphs, y_train, y_temp = train_test_split(
        graph_dataset,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=args.seed,
    )
    val_graphs, test_graphs, y_val, y_test = train_test_split(
        temp_graphs,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=args.seed,
    )

    print("Train size:", len(train_graphs))
    print("Val size:", len(val_graphs))
    print("Test size:", len(test_graphs))
    print("Train label counts:", np.bincount(y_train, minlength=num_classes))
    print("Val label counts:", np.bincount(y_val, minlength=num_classes))
    print("Test label counts:", np.bincount(y_test, minlength=num_classes))

    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    in_channels = graph_dataset[0].x.shape[1]
    model = GATGraphClassifier(
        in_channels=in_channels,
        num_classes=num_classes,
        hidden_channels=args.hidden_channels,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)

    class_weights = make_class_weights(y_train, num_classes, device)
    print("Class weights:", class_weights)

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model, best_val_f1 = train_with_best_validation_f1(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        device,
        task=args.task,
        num_classes=num_classes,
        num_epochs=args.epochs,
    )

    test_metrics, y_true, y_pred, y_prob = evaluate_graph_model(
        model,
        test_loader,
        criterion,
        device,
        task=args.task,
        num_classes=num_classes,
        full_metrics=True,
    )

    print(f"\nBest Validation F1: {best_val_f1:.4f}")
    print("Test Results:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    print("\nConfusion Matrix:")
    print(cm)

    results_df = pd.DataFrame([{ "Model": "GAT", "Best Validation F1": best_val_f1, **test_metrics }])
    results_path = output_dir / f"gat_{args.task}_results.csv"
    results_df.to_csv(results_path, index=False)

    cm_path = output_dir / f"gat_{args.task}_confusion_matrix.csv"
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(cm_path)

    model_path = model_dir / f"gat_{args.task}.pt"
    torch.save(model.state_dict(), model_path)

    print(f"\nSaved results to {results_path}")
    print(f"Saved confusion matrix to {cm_path}")
    print(f"Saved model weights to {model_path}")


if __name__ == "__main__":
    main()
