"""Training and evaluation helpers for graph models."""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .metrics import calculate_binary_metrics, calculate_multiclass_metrics


def make_class_weights(labels: list[int], num_classes: int, device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes)
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float).to(device)


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate_graph_model(
    model,
    loader,
    criterion,
    device,
    task: str,
    num_classes: int,
    full_metrics: bool = False,
):
    model.eval()
    total_loss = 0.0
    all_preds, all_probs, all_labels = [], [], []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y.view(-1))
        total_loss += loss.item()

        probs = torch.softmax(out, dim=1)
        preds = torch.argmax(out, dim=1)

        if task == "binary":
            all_probs.extend(probs[:, 1].cpu().numpy())
        else:
            all_probs.extend(probs.cpu().numpy())

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch.y.view(-1).cpu().numpy())

    if full_metrics:
        if task == "binary":
            metrics = calculate_binary_metrics(all_labels, all_preds, all_probs)
        else:
            metrics = calculate_multiclass_metrics(
                y_true=all_labels,
                y_pred=all_preds,
                y_prob=np.array(all_probs),
                labels=np.arange(num_classes),
            )
    else:
        avg = "binary" if task == "binary" else "macro"
        metrics = {
            "loss": total_loss / len(loader),
            "accuracy": accuracy_score(all_labels, all_preds),
            "precision": precision_score(all_labels, all_preds, average=avg, zero_division=0),
            "recall": recall_score(all_labels, all_preds, average=avg, zero_division=0),
            "f1": f1_score(all_labels, all_preds, average=avg, zero_division=0),
        }
        return metrics, all_labels, all_preds, all_probs

    metrics["loss"] = total_loss / len(loader)
    return metrics, all_labels, all_preds, all_probs


def train_with_best_validation_f1(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    task: str,
    num_classes: int,
    num_epochs: int = 30,
):
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics, _, _, _ = evaluate_graph_model(
            model, val_loader, criterion, device, task=task, num_classes=num_classes
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Prec: {val_metrics['precision']:.4f} | "
            f"Val Rec: {val_metrics['recall']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, best_val_f1
