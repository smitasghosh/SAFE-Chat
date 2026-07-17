import argparse
import logging
import os
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
try:
    import wandb
except ImportError:
    wandb = None

from src.dataloader import SafeSignalDataset
from src.model import DialogueGCNModel, FocalLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def train_loop(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    n_classes = 2 if args.taxonomy == 'binary' else 3
    logger.info(f"Running in {args.taxonomy.upper()} mode with {n_classes} classes.")
    
    if args.wandb and wandb:
        wandb.init(project="safesignal-gcn", config=vars(args))
        run_name = wandb.run.name
    else:
        run_name = f"local_run_{args.taxonomy}"

    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = f"checkpoints/{run_name}_best_model.pt"

    logger.info(f"Loading cached dataset from {args.embedding_path}...")
    dataset = SafeSignalDataset(args.embedding_path, lazy_load=True)
    
    # 1. Lock the seed for reproducibility (CRITICAL for your paper)
    torch.manual_seed(42)
    
    # 2. Calculate the 70/15/15 split lengths
    total_len = len(dataset)
    train_len = int(0.70 * total_len)
    val_len = int(0.15 * total_len)
    test_len = total_len - train_len - val_len # catches any rounding remainders
    
    # 3. Perform the split
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_len, val_len, test_len]
    )
    
    logger.info(f"Dynamic Split -> Train: {train_len} | Val: {val_len} | Test: {test_len}")
    
    # 1. Compute Dynamic Class Weights (Adapting for Binary)
    train_labels = [dataset.data[idx]['label'].item() for idx in train_dataset.indices]
    if args.taxonomy == 'binary':
        train_labels = [min(l, 1) for l in train_labels]
        
    classes = np.arange(n_classes)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_labels)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=dataset.collate_fn)

    # 2. Initialize Model with dynamic n_classes
    model = DialogueGCNModel(
        base_model='None', D_m=768, D_g=150, D_p=150, D_e=384, D_h=100, D_a=100, 
        graph_hidden_size=64, n_speakers=2, max_seq_len=18, 
        window_past=args.window_past, window_future=args.window_future,
        n_classes=n_classes, no_cuda=(device.type == 'cpu'), pooling=args.pooling
    ).to(device)

    if args.loss_type == 'focal':
        criterion = FocalLoss(weight=class_weights, gamma=args.gamma)
    elif args.loss_type == 'weighted_ce':
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_loss = float('inf')
    epochs_no_improve = 0

    logger.info("Initiating modular training framework...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            x_padded, qmask, umask, labels, seq_lengths, vids = batch
            x_padded, qmask, umask = x_padded.to(device), qmask.to(device), umask.to(device)
            labels = labels.to(device)
            
            # 3. Dynamic Label Collapsing
            if args.taxonomy == 'binary':
                labels = torch.clamp(labels, max=1)
            
            optimizer.zero_grad()
            outputs = model(x_padded, qmask, umask, seq_lengths)
            loss = criterion(outputs[0], labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        
        model.eval()
        val_loss, correct, total = 0, 0, 0
        all_preds, all_targets = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                x_padded, qmask, umask, labels, seq_lengths, vids = batch
                x_padded, qmask, umask = x_padded.to(device), qmask.to(device), umask.to(device)
                labels = labels.to(device)
                
                if args.taxonomy == 'binary':
                    labels = torch.clamp(labels, max=1)
                
                outputs = model(x_padded, qmask, umask, seq_lengths)
                logits = outputs[0]
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        
        logger.info(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        if args.wandb and wandb:
            wandb.log({
                "train_loss": avg_train_loss, "val_loss": avg_val_loss, 
                "val_acc": val_acc, "epoch": epoch
            })

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            logger.info(f"--> Validation loss improved. Saving checkpoint to {checkpoint_path}")
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_no_improve += 1
            logger.info(f"--> No improvement. Early stopping counter: {epochs_no_improve}/{args.patience}")
            
        if epochs_no_improve >= args.patience:
            logger.warning(f"Early stopping triggered after {epoch} epochs.")
            break

    logger.info("Training complete.")
    if args.wandb and wandb:
        class_names = ["Safe", "Sensitive"] if args.taxonomy == 'binary' else ["Benign", "Implicit", "Explicit"]
        wandb.log({"conf_mat": wandb.plot.confusion_matrix(
            preds=all_preds, y_true=all_targets, class_names=class_names
        )})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding_path", type=str, required=True)
    parser.add_argument("--taxonomy", type=str, default="multiclass", choices=["binary", "multiclass"])
    parser.add_argument("--pooling", type=str, default="attention")
    parser.add_argument("--loss_type", type=str, default="focal")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--window_past", type=int, default=5)
    parser.add_argument("--window_future", type=int, default=5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--wandb", action="store_true")
    
    args = parser.parse_args()
    train_loop(args)