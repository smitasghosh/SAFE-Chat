import os
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel

from src.model import DialogueGCNModel

# ---------------------------------------------------------
# Global Setup & Latency Optimization
# ---------------------------------------------------------
torch.set_num_threads(os.cpu_count() or 4)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "safesignal-gcn-v1"
CONTRACT_VERSION = "1.0"
THRESHOLD = 0.50
MAX_SEQ_LEN = 18 # From train.py

SERVER_STATUS = "loading"

# ---------------------------------------------------------
# Model Loading (MentalBERT + Calibrated GCN)
# ---------------------------------------------------------
try:
    print(f"Loading Models onto {DEVICE}...")
    
    # 1. Load MentalBERT Encoder
    tokenizer = AutoTokenizer.from_pretrained("mental/mental-bert-base-uncased")
    mentalbert = AutoModel.from_pretrained("mental/mental-bert-base-uncased")
    
    if DEVICE.type == "cpu":
        mentalbert = torch.quantization.quantize_dynamic(
            mentalbert, {torch.nn.Linear}, dtype=torch.qint8
        )
    mentalbert.to(DEVICE)
    mentalbert.eval()

    # 2. Load Calibrated GCN Classifier
    gcn_model = DialogueGCNModel(
        base_model='None', D_m=768, D_g=150, D_p=150, D_e=384, D_h=100, D_a=100, 
        graph_hidden_size=64, n_speakers=2, max_seq_len=MAX_SEQ_LEN, 
        window_past=5, window_future=5, n_classes=2, # Binary mode
        no_cuda=(DEVICE.type == 'cpu'), pooling='attention'
    ).to(DEVICE)
    
    # Ensure this checkpoint file exists in your repo
    checkpoint_path = "checkpoints/local_run_binary_best_model.pt"
    if not os.path.exists(checkpoint_path):
        print(f"WARNING: Checkpoint {checkpoint_path} not found. Using untrained weights.")
    else:
        gcn_model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    gcn_model.eval()

    SERVER_STATUS = "ok"
    print("Server ready.")
except Exception as e:
    SERVER_STATUS = "error"
    print(f"Failed to load models: {e}")

# ---------------------------------------------------------
# Feature Extraction Pipeline
# ---------------------------------------------------------
EMBEDDING_CACHE = {}
MAX_CACHE_SIZE = 5000

def get_embeddings(texts: list[str]) -> torch.Tensor:
    """Uses cached embeddings where possible, batch-computes the rest."""
    embeddings = [None] * len(texts)
    to_compute_texts = []
    to_compute_indices = []

    for i, text in enumerate(texts):
        if text in EMBEDDING_CACHE:
            embeddings[i] = EMBEDDING_CACHE[text]
        else:
            to_compute_texts.append(text)
            to_compute_indices.append(i)

    if to_compute_texts:
        inputs = tokenizer(
            to_compute_texts, return_tensors="pt", truncation=True, padding=True, max_length=512
        ).to(DEVICE)
        
        with torch.no_grad():
            outputs = mentalbert(**inputs)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu()
        
        for idx, emb in zip(to_compute_indices, cls_embeddings):
            if len(EMBEDDING_CACHE) > MAX_CACHE_SIZE:
                EMBEDDING_CACHE.clear() 
            EMBEDDING_CACHE[texts[idx]] = emb
            embeddings[idx] = emb
    
    return torch.stack(embeddings)

def prep_graph_tensors(messages: list) -> tuple:
    """Converts roles to binary qmask, calculates padding umask, and extracts features."""
    seq_len = min(len(messages), MAX_SEQ_LEN)
    
    # Extract latest N messages up to MAX_SEQ_LEN
    recent_messages = messages[-seq_len:]
    texts = [msg.content for msg in recent_messages]
    
    # 1. Get Node Features
    node_features = get_embeddings(texts)
    
    # Format required by DialogueGCN: (seq_len, batch_size, feature_dim)
    # We are running batch_size=1 during inference
    x_padded = node_features.unsqueeze(1).to(DEVICE)
    
    # 2. Build qmask (Speaker Identification)
    # Shape: (seq_len, batch_size, n_speakers)
    qmask = torch.zeros(seq_len, 1, 2).to(DEVICE)
    for i, msg in enumerate(recent_messages):
        speaker_idx = 0 if msg.role == "user" else 1
        qmask[i, 0, speaker_idx] = 1.0
        
    # 3. Build umask (Valid lengths, no padding needed for single item)
    # Shape: (batch_size, seq_len)
    umask = torch.ones(1, seq_len).to(DEVICE)
    
    return x_padded, qmask, umask, [seq_len]

# ---------------------------------------------------------
# FastAPI App & Contract Implementation
# ---------------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"chrome-extension://.+",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "error": "malformed_input",
            "detail": "conversation must contain at least one valid message."
        },
    )

class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1)

class PredictRequest(BaseModel):
    conversation: list[Message] = Field(min_length=1)
    request_id: str | None = None

class PredictResponse(BaseModel):
    label: str
    probability: float
    threshold: float
    model_id: str
    contract_version: str

@app.get("/health")
async def health_check():
    status_code = 200 if SERVER_STATUS == "ok" else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": SERVER_STATUS,
            "model_id": MODEL_ID if SERVER_STATUS == "ok" else "",
            "contract_version": CONTRACT_VERSION,
            "device": DEVICE.type
        }
    )

@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest):
    if SERVER_STATUS != "ok":
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "model_unavailable", "detail": "Model is not ready."}
        )
    
    try:
        # Prepare Graph Data
        x_padded, qmask, umask, seq_lengths = prep_graph_tensors(payload.conversation)
        
        # Inference
        with torch.no_grad():
            outputs = gcn_model(x_padded, qmask, umask, seq_lengths)
            logits = outputs[0]
            
            # Extract probability for the Positive (Sensitive/1) class
            prob_sensitive = F.softmax(logits, dim=1)[0][1].item()
        
        label = "SENSITIVE" if prob_sensitive >= THRESHOLD else "NOT_SENSITIVE"

        return PredictResponse(
            label=label,
            probability=prob_sensitive,
            threshold=THRESHOLD,
            model_id=MODEL_ID,
            contract_version=CONTRACT_VERSION
        )
    except Exception as e:
        print(f"Inference Error: {e}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "detail": "An unexpected error occurred during inference."
            }
        )