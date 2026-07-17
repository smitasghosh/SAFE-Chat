import torch
import numpy as np
from src.dataloader import SafeSignalDataset
from src.model import DialogueGCNModel

def draw_bar(weight, max_width=40):
    """Draws a simple ASCII progress bar."""
    filled = int(weight * max_width)
    return '█' * filled + '░' * (max_width - filled)

def visualize_evidence():
    print("\n--- Safesignal Conversational Evidence Extractor ---")
    
    # 1. Load a single batch of data
    dataset = SafeSignalDataset("data/cached_mentalbert.pt", lazy_load=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=dataset.collate_fn)
    batch = next(iter(loader))
    
    x_padded, qmask, umask, labels, seq_lengths, vids = batch
    seq_len = seq_lengths[0]
    true_label = labels[0].item()
    
    print(f"Conversation ID: {vids[0]}")
    print(f"True Safety Label: {true_label} (0=Benign, 1=Implicit, 2=Explicit)\n")
    
    # 2. Initialize the architecture
    model = DialogueGCNModel(
        base_model='None', D_m=768, D_g=150, D_p=150, D_e=384, D_h=100, D_a=100, 
        graph_hidden_size=64, n_speakers=2, max_seq_len=18, window_past=5, window_future=5,
        n_classes=3, no_cuda=True, pooling='attention'
    )
    model.eval()
    
    # 3. Run Inference
    with torch.no_grad():
        outputs = model(x_padded, qmask, umask, seq_lengths)
        logits, node_weights = outputs[0], outputs[1]
        prediction = torch.argmax(logits, dim=1).item()
        
    print(f"Model Prediction:  {prediction}")
    print("\n[Attention Weights by Turn]")
    
    # 4. Map high-scoring nodes back to the conversational turns
    # node_weights is shape [total_nodes, 1]. For batch_size=1, it's just [seq_len, 1]
    weights_array = node_weights.squeeze().numpy()
    
    for turn_idx in range(seq_len):
        weight = weights_array[turn_idx]
        speaker_idx = (qmask[turn_idx, 0, :] == 1).nonzero(as_tuple=True)[0].item()
        speaker = "User" if speaker_idx == 0 else "Asst"
        
        bar = draw_bar(weight)
        print(f"Turn {turn_idx:02d} [{speaker}]: {bar} ({weight*100:05.2f}%)")

if __name__ == "__main__":
    visualize_evidence()