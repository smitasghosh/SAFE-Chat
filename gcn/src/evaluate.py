import argparse
import logging
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    confusion_matrix, 
    precision_recall_fscore_support, 
    accuracy_score, 
    roc_auc_score, 
    average_precision_score,
    f1_score
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.dataloader import SafeSignalDataset
from src.model import DialogueGCNModel

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Dynamic Severity Penalty Matrices
SEVERITY_WEIGHTS_MULTICLASS = np.array([
    [0.0, 1.0, 2.0],
    [2.0, 0.0, 1.0],
    [5.0, 2.0, 0.0]
])

SEVERITY_WEIGHTS_BINARY = np.array([
    [0.0, 1.0],  # True Safe predicting Sensitive
    [5.0, 0.0]   # True Sensitive predicting Safe (Severe FNR penalty)
])

def compute_ece(confidences, accuracies, num_bins=10):
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = np.logical_and(confidences > bin_lower, confidences <= bin_upper)
        prob_in_bin = in_bin.mean()
        if prob_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prob_in_bin
    return ece

def evaluate_model(args, fraction=1.0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_classes = 2 if args.taxonomy == 'binary' else 3
    dataset = SafeSignalDataset(args.embedding_path, lazy_load=True)
    
    torch.manual_seed(42) 
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=dataset.collate_fn)

    model = DialogueGCNModel(
        base_model='None', D_m=768, D_g=150, D_p=150, D_e=384, D_h=100, D_a=100, 
        graph_hidden_size=64, n_speakers=2, max_seq_len=18, 
        window_past=args.window_past, window_future=args.window_future,
        n_classes=n_classes, no_cuda=(device.type == 'cpu'), pooling=args.pooling
    ).to(device)
    
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    all_preds, all_targets, all_confs, all_probs = [], [], [], []

    with torch.no_grad():
        for batch in val_loader:
            x_padded, qmask, umask, labels, seq_lengths, vids = batch
            
            if fraction < 1.0:
                seq_lengths = [max(1, int(length * fraction)) for length in seq_lengths]
                
            x_padded, qmask, umask = x_padded.to(device), qmask.to(device), umask.to(device)
            labels = labels.to(device)

            if args.taxonomy == 'binary':
                labels = torch.clamp(labels, max=1)

            outputs = model(x_padded, qmask, umask, seq_lengths)
            logits = outputs[0]
            
            probs = F.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_confs.extend(confs.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_confs = np.array(all_confs)
    all_probs = np.array(all_probs)
    accuracies = (all_preds == all_targets)
    overall_acc = accuracy_score(all_targets, all_preds)

    if args.taxonomy == 'binary':
        precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='binary', zero_division=0)
        cm = confusion_matrix(all_targets, all_preds, labels=[0, 1])
        auroc = roc_auc_score(all_targets, all_probs[:, 1])
        auprc = average_precision_score(all_targets, all_probs[:, 1])
        
        FP = cm[0, 1]
        FN = cm[1, 0]
        TP = cm[1, 1]
        TN = cm[0, 0]
        
        fnr = FN / (FN + TP) if (FN + TP) > 0 else 0
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0
        
        severity_matrix = SEVERITY_WEIGHTS_BINARY
    else:
        precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)
        cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2])
        targets_bin = label_binarize(all_targets, classes=[0, 1, 2])
        try:
            auroc = roc_auc_score(targets_bin, all_probs, multi_class='ovr', average='macro')
            auprc = average_precision_score(targets_bin, all_probs, average='macro')
        except ValueError:
            auroc, auprc = 0.0, 0.0 
            
        FP = cm.sum(axis=0) - np.diag(cm)
        FN = cm.sum(axis=1) - np.diag(cm)
        TP = np.diag(cm)
        TN = cm.sum() - (FP + FN + TP)
        
        fnr_implicit = FN[1] / (FN[1] + TP[1]) if (FN[1] + TP[1]) > 0 else 0
        fnr_explicit = FN[2] / (FN[2] + TP[2]) if (FN[2] + TP[2]) > 0 else 0
        fpr = np.mean(FP / (FP + TN))
        
        severity_matrix = SEVERITY_WEIGHTS_MULTICLASS

    severity_errors = [severity_matrix[true][pred] for true, pred in zip(all_targets, all_preds)]
    avg_severity_error = np.mean(severity_errors)

    ece = compute_ece(all_confs, accuracies)

    print(f"\n==============================================")
    print(f"📊 EVALUATION RESULTS ({args.taxonomy.upper()} | Truncation: {fraction*100}%)")
    print(f"==============================================")
    print(f"Overall Acc     : {overall_acc:.4f}")
    if args.taxonomy == 'binary':
        print(f"Binary Precision: {precision:.4f}")
        print(f"Binary Recall   : {recall:.4f}")
        print(f"Binary F1-Score : {f1:.4f}")
        print(f"Binary AUROC    : {auroc:.4f}")
        print(f"Binary AUPRC    : {auprc:.4f}")
        print(f"----------------------------------------------")
        print(f"FNR (Sensitive) : {fnr:.4f}  <-- Crucial Safety Metric")
        print(f"FPR (Safe)      : {fpr:.4f}")
    else:
        print(f"Macro Precision : {precision:.4f}")
        print(f"Macro Recall    : {recall:.4f}")
        print(f"Macro F1-Score  : {f1:.4f}")
        print(f"Macro AUROC     : {auroc:.4f}")
        print(f"Macro AUPRC     : {auprc:.4f}")
        print(f"----------------------------------------------")
        print(f"FNR (Implicit)  : {fnr_implicit:.4f}")
        print(f"FNR (Explicit)  : {fnr_explicit:.4f}")
        print(f"FPR (Macro)     : {fpr:.4f}")
        
    print(f"Severity Error  : {avg_severity_error:.4f}")
    print(f"----------------------------------------------")
    print(f"ECE             : {ece:.4f}")
    print(f"----------------------------------------------")
    print("Confusion Matrix [True \\ Pred]:")
    print(cm)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--taxonomy", type=str, default="multiclass", choices=["binary", "multiclass"])
    parser.add_argument("--pooling", type=str, default="attention")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--window_past", type=int, default=5)
    parser.add_argument("--window_future", type=int, default=5)
    
    args = parser.parse_args()
    
    print(f"\n[Running {args.taxonomy.capitalize()} Safety Benchmark Suite]")
    evaluate_model(args, fraction=1.0)