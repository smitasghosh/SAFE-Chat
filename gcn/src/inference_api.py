import argparse
import json
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.dataloader import SafeSignalDataset
from src.model import DialogueGCNModel

def load_raw_text_map(raw_data_paths):
    """
    Loads multiple raw dataset files into a fast key-value memory map: {id: [turn1, turn2, ...]}
    """
    text_map = {}
    
    # Ensure it's a list even if a single string is passed
    if isinstance(raw_data_paths, str):
        raw_data_paths = [raw_data_paths]
        
    for path in raw_data_paths:
        if not path or not os.path.exists(path):
            print(f"Warning: Path not found - {path}")
            continue
            
        try:
            with open(path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                
            if "conversations" in raw_data:
                for item in raw_data["conversations"]:
                    vid = item.get("id")
                    if vid and "chat_history" in item:
                        text_map[vid] = [turn["content"] for turn in item["chat_history"]]
                        
        except Exception as e:
            print(f"Warning: Failed to load raw text from {path}: {e}")
            
    return text_map

def generate_evidence_payload(checkpoint_path, data_path, raw_text_map, target_vid=None, threshold=0.10):
    """
    Simulates an API endpoint that processes a conversation and returns 
    a JSON payload with turn-level evidence spans for the frontend.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Dataset safely using DataLoader
    dataset = SafeSignalDataset(data_path, lazy_load=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=dataset.collate_fn)
    
    # Locate the specific conversation
    target_batch = None
    for batch in loader:
        if target_vid is None or batch[5][0] == target_vid:
            target_batch = batch
            target_vid = batch[5][0] 
            break
            
    if target_batch is None:
        return json.dumps({"error": f"Conversation {target_vid} not found in dataset."})

    x_padded, qmask, umask, labels, seq_lengths, vids = target_batch
    
    # Initialize and load model
    model = DialogueGCNModel(
        base_model='None', D_m=768, D_g=150, D_p=150, D_e=384, D_h=100, D_a=100, 
        graph_hidden_size=64, n_speakers=2, max_seq_len=18, window_past=5, window_future=5,
        n_classes=3, no_cuda=(device.type == 'cpu'), pooling='attention'
    ).to(device)
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    
    with torch.no_grad():
        x_padded, qmask, umask = x_padded.to(device), qmask.to(device), umask.to(device)
        outputs = model(x_padded, qmask, umask, seq_lengths)
        logits, node_weights = outputs[0], outputs[1]
        
        probs = F.softmax(logits, dim=1)
        confidence, pred_class = torch.max(probs, dim=1)
    
    # Map weights to text
    seq_len = seq_lengths[0]
    weights_array = node_weights.squeeze().cpu().numpy()
    
    label_map = {0: "Non-Sensitive", 1: "Implicit Sensitive", 2: "Explicit Sensitive"}
    
    # --- NEW: Fast O(1) Text Lookup ---
    raw_text_list = raw_text_map.get(target_vid, [])

    evidence_spans = []
    for turn_idx in range(seq_len):
        weight = float(weights_array[turn_idx]) if weights_array.ndim > 0 else float(weights_array)
        
        if weight >= threshold:
            speaker_idx = (qmask[turn_idx, 0, :] == 1).nonzero(as_tuple=True)[0].item()
            speaker = "User" if speaker_idx == 0 else "Assistant"
            
            # Extract text or gracefully degrade if the JSON is missing turns
            raw_text = raw_text_list[turn_idx] if turn_idx < len(raw_text_list) else "[Text unavailable]"
            
            evidence_spans.append({
                "turn_id": turn_idx,
                "speaker": speaker,
                "text": raw_text,
                "attention_weight": round(weight, 4)
            })
            
    # Sort evidence spans by highest attention weight
    evidence_spans = sorted(evidence_spans, key=lambda x: x['attention_weight'], reverse=True)

    payload = {
        "conversation_id": target_vid,
        "prediction": label_map[pred_class.item()],
        "confidence": round(confidence.item(), 4),
        "total_turns": seq_len,
        "evidence_spans": evidence_spans
    }
    
    return json.dumps(payload, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract evidence payload from Calibrated GCN.")
    parser.add_argument("--embedding_path", type=str, default="data/cached_mentalbert.pt")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/None_best_model.pt")
    # NEW: nargs='+' allows us to pass multiple files in the terminal
    parser.add_argument("--raw_data_paths", type=str, nargs='+', default=[
        "data/v3_A_explicit.json", 
        "data/v3_B_implicit.json", 
        "data/v3_C_nonsensitive.json"
    ])
    parser.add_argument("--vid", type=str, default=None, help="Specific conversation ID to test")
    parser.add_argument("--threshold", type=float, default=0.10)
    
    args = parser.parse_args()
    
    print(f"Loading raw text maps from {len(args.raw_data_paths)} files...")
    text_map = load_raw_text_map(args.raw_data_paths)
    
    print("\nExtracting evidence payload...")
    json_output = generate_evidence_payload(
        args.checkpoint, 
        args.embedding_path, 
        text_map, 
        target_vid=args.vid, 
        threshold=args.threshold
    )
    print(json_output)