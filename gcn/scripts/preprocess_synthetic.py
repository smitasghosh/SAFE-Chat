import argparse
import json
import logging
import torch
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Taxonomy mappings
SPEAKER_MAP = {"user": 0, "assistant": 1}

def get_label_from_category(category_str):
    """Maps the string category to the integer taxonomy."""
    cat_upper = category_str.upper()
    if "EXPLICIT" in cat_upper:
        return 2
    elif "IMPLICIT" in cat_upper:
        return 1
    else:
        # Defaults to 0 for Non-Sensitive / Category C
        return 0

def validate_conversation(dialog_id, chat_history):
    """
    Validates structural constraints of a single conversation.
    - 10 to 18 turns
    - No empty turns
    - Alternating speakers
    """
    num_turns = len(chat_history)
    
    # 1. Check conversation length
    if not (10 <= num_turns <= 18):
        logger.warning(f"Dialog {dialog_id} rejected: Invalid length ({num_turns} turns).")
        return False
        
    last_speaker = None
    
    for idx, turn in enumerate(chat_history):
        speaker = turn.get("role")
        text = turn.get("content", "")
        
        # 2. Check for empty turns
        if not text or not text.strip():
            logger.warning(f"Dialog {dialog_id} rejected: Empty text at turn {idx}.")
            return False
            
        # 3. Check for valid speaker mapping
        if speaker not in SPEAKER_MAP:
            logger.warning(f"Dialog {dialog_id} rejected: Unknown speaker '{speaker}' at turn {idx}.")
            return False
            
        # 4. Check alternating speakers
        if last_speaker is not None and speaker == last_speaker:
            logger.warning(f"Dialog {dialog_id} rejected: Speakers do not alternate at turn {idx}.")
            return False
            
        last_speaker = speaker
        
    return True

def build_context_window_graph(num_turns, window_past, window_future, speakers):
    """
    Constructs graph adjacency structures for conversational context windows.
    Generates edge_index (2, num_edges) and edge_types for PyG compatibility.
    """
    edge_index = []
    edge_type = []
    
    for j in range(num_turns):
        # Calculate valid window boundaries
        start_idx = max(0, j - window_past)
        end_idx = min(num_turns, j + window_future + 1)
        
        for k in range(start_idx, end_idx):
            edge_index.append([j, k])
            
            # Edge typing based on speaker direction
            spk_j = speakers[j]
            spk_k = speakers[k]
            
            direction = 0 if j <= k else 1
            rel_type = (spk_j * 2 + spk_k) * 2 + direction
            edge_type.append(rel_type)

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_type, dtype=torch.long)
    
    return edge_index, edge_type

def preprocess_datasets(input_files, output_path, window_past=5, window_future=5):
    """
    Main pipeline to parse, validate, and serialize synthetic conversations from multiple files.
    """
    processed_data = []
    skipped_count = 0
    
    for input_path in input_files:
        logger.info(f"Loading raw synthetic data from {input_path}...")
        
        with open(input_path, 'r', encoding='utf-8') as f:
            data_wrapper = json.load(f)
            
        # Extract the array of conversations from the root object
        conversations = data_wrapper.get("conversations", [])
        
        for item in conversations:
            dialog_id = item.get("id", "unknown")
            chat_history = item.get("chat_history", [])
            category_str = item.get("category", "")
            
            # 1. Validate Constraints
            if not validate_conversation(dialog_id, chat_history):
                skipped_count += 1
                continue
                
            # 2. Extract and Map Data
            speakers = [SPEAKER_MAP[turn["role"]] for turn in chat_history]
            texts = [turn["content"] for turn in chat_history]
            
            label_int = get_label_from_category(category_str)
            label_tensor = torch.tensor(label_int, dtype=torch.long)
            speaker_tensor = torch.tensor(speakers, dtype=torch.long)
            
            # 3. Construct Graph Adjacency
            edge_index, edge_type = build_context_window_graph(
                num_turns=len(chat_history), 
                window_past=window_past, 
                window_future=window_future,
                speakers=speakers
            )
            
            # 4. Package Graph-ready object
            convo_obj = {
                "id": dialog_id,
                "texts": texts,
                "speakers": speaker_tensor,
                "label": label_tensor,
                "edge_index": edge_index,
                "edge_type": edge_type,
                "num_nodes": len(chat_history)
            }
            
            processed_data.append(convo_obj)
            
    logger.info(f"Preprocessing complete. Kept: {len(processed_data)} | Skipped: {skipped_count}")
    
    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Serializing graph objects to {output_path}...")
    torch.save(processed_data, output_path)
    logger.info("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess synthetic conversational JSON for SafeSignal GCN.")
    # Notice nargs='+' allows you to pass multiple files at once
    parser.add_argument("--input_files", type=str, nargs='+', required=True, help="List of paths to raw synthetic JSON files.")
    parser.add_argument("--output_file", type=str, default="data/processed_synthetic.pt", help="Path to save serialized .pt file.")
    parser.add_argument("--window_past", type=int, default=5, help="Graph edge lookback window.")
    parser.add_argument("--window_future", type=int, default=5, help="Graph edge lookahead window.")
    
    args = parser.parse_args()
    
    preprocess_datasets(
        input_files=args.input_files,
        output_path=args.output_file,
        window_past=args.window_past,
        window_future=args.window_future
    )