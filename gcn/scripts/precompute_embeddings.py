import argparse
import logging
import time
import os
import torch
from transformers import AutoTokenizer, AutoModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

class EmbeddingBackend:
    """Modular interface for loading and extracting pooled embeddings from HuggingFace models."""
    def __init__(self, model_name, pooling_strategy='mean'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Initializing {model_name} on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.pooling_strategy = pooling_strategy
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts):
        # Tokenize the conversation turns
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass
        outputs = self.model(**inputs)
        
        # Apply pooling strategy to standardize into [num_nodes, hidden_dim]
        if self.pooling_strategy == 'cls':
            # Use the [CLS] token representation
            embeddings = outputs.last_hidden_state[:, 0, :]
        elif self.pooling_strategy == 'mean':
            # Average the token embeddings, ignoring padding tokens
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
            
        return embeddings.cpu()

def precompute_pipeline(input_path, output_path, encoder_type):
    start_time = time.time()
    
    # 1. Load Data
    logger.info(f"Loading graph objects from {input_path}...")
    data = torch.load(input_path)
    
    # 2. Configure Encoder
    if encoder_type == 'mentalbert':
        backend = EmbeddingBackend('mental/mental-bert-base-uncased', pooling_strategy='cls')
    elif encoder_type == 'minilm':
        backend = EmbeddingBackend('sentence-transformers/all-MiniLM-L6-v2', pooling_strategy='mean')
    else:
        raise ValueError(f"Unsupported encoder type: {encoder_type}")

    # 3. Process and Cache Embeddings
    logger.info(f"Precomputing embeddings for {len(data)} conversations...")
    for i, convo in enumerate(data):
        texts = convo.get('texts', [])
        
        if not texts:
            logger.warning(f"Conversation {convo['id']} has no text. Skipping embedding.")
            continue
            
        # Generate feature tensor 'x'
        embeddings = backend.encode(texts)
        convo['x'] = embeddings 
        
        # Remove raw text to keep the cached graph object lightweight for training
        del convo['texts']
        
        if (i + 1) % 500 == 0:
            logger.info(f"Processed {i + 1}/{len(data)} conversations...")

    # 4. Serialize
    logger.info(f"Serializing cached embeddings to {output_path}...")
    torch.save(data, output_path)
    end_time = time.time()
    
    # 5. Benchmarks
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    feature_shape = data[0]['x'].shape if 'x' in data[0] else "Unknown"
    
    logger.info("\n--- Benchmark Results ---")
    logger.info(f"Encoder Model:  {encoder_type}")
    logger.info(f"Feature Shape:  {list(feature_shape)} -> [num_turns, hidden_dim]")
    logger.info(f"Total Time:     {end_time - start_time:.2f} seconds")
    logger.info(f"File Size:      {file_size_mb:.2f} MB")
    logger.info("-------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute and cache conversational node embeddings.")
    parser.add_argument("--input_file", type=str, default="data/processed_synthetic.pt", help="Path to parsed .pt dataset.")
    parser.add_argument("--output_file", type=str, default="data/cached_mentalbert.pt", help="Path to save embedded .pt dataset.")
    parser.add_argument("--encoder", type=str, choices=['mentalbert', 'minilm'], default='mentalbert', help="Sentence encoder to use.")
    
    args = parser.parse_args()
    
    precompute_pipeline(
        input_path=args.input_file,
        output_path=args.output_file,
        encoder_type=args.encoder
    )