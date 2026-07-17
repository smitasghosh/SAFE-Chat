import torch
from .model import DialogueGCNModel

def test_dialogue_gcn():
    # 1. Initialize Mock Configuration
    max_seq_len = 50
    n_speakers = 2
    batch_size = 4
    seq_len = 10
    
    model = DialogueGCNModel(
        base_model='GRU', 
        D_m=100, D_g=150, D_p=150, D_e=100, D_h=100, D_a=100, 
        graph_hidden_size=64, 
        n_speakers=n_speakers, 
        max_seq_len=max_seq_len, 
        window_past=5, 
        window_future=5,
        no_cuda=True # Set False if testing on GPU
    )

    # 2. Generate Dummy Data
    U = torch.randn(seq_len, batch_size, 100) # (seq_len, batch, D_m)
    
    # One-hot speaker masks
    qmask = torch.zeros(seq_len, batch_size, n_speakers)
    qmask[:, :, 0] = 1 
    
    # Utterance mask (all ones for this test)
    umask = torch.ones(batch_size, seq_len)
    seq_lengths = [seq_len] * batch_size

    # 3. Execute Forward Pass
    try:
        log_prob, edge_index, edge_norm, edge_type, edge_lengths = model(U, qmask, umask, seq_lengths)
        print("✅ Forward pass successful!")
        print(f"Log Probabilities Shape: {log_prob.shape} (Expected: ~[Total_Utterances, Classes])")
        print(f"Edge Index Shape: {edge_index.shape}")
    except Exception as e:
        print("❌ Forward pass failed.")
        print(e)

if __name__ == "__main__":
    test_dialogue_gcn()