import time
import tracemalloc
import torch
from torch.utils.data import DataLoader
from src.dataloader import SafeSignalDataset

def benchmark_lazy_loading(file_path):
    print(f"Starting DataLoader Benchmark for: {file_path}")
    print("Tracking RAM usage with mmap=True (Lazy Loading)...\n")
    
    # Start tracking RAM allocations
    tracemalloc.start()
    start_time = time.time()
    
    # 1. Initialize Dataset
    dataset = SafeSignalDataset(file_path, lazy_load=True)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=dataset.collate_fn)
    
    init_time = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    print(f"[Dataset Init] Time: {init_time:.4f}s")
    print(f"[Dataset Init] RAM : {current / 10**6:.2f} MB (Peak: {peak / 10**6:.2f} MB)\n")
    
    # 2. Benchmark Iteration (Simulating a training epoch)
    print("Simulating training loop for 10 batches...")
    iter_start = time.time()
    batch_count = 0
    
    for batch in loader:
        x, qmask, umask, labels, seq_lengths, vids = batch
        batch_count += 1
        
        # Just benchmark the first 10 batches
        if batch_count == 10:
            break
            
    iter_time = time.time() - iter_start
    current, peak = tracemalloc.get_traced_memory()
    
    print(f"[Batch Eval] Time for 10 batches: {iter_time:.4f}s")
    print(f"[Batch Eval] RAM after iteration: {current / 10**6:.2f} MB (Peak: {peak / 10**6:.2f} MB)")
    print(f"[Shape Check] x Tensor Shape:     {list(x.shape)} -> [seq_len, batch_size, hidden_dim]")
    print(f"[Shape Check] qmask Tensor Shape: {list(qmask.shape)} -> [seq_len, batch_size, n_speakers]")
    
    tracemalloc.stop()

if __name__ == "__main__":
    benchmark_lazy_loading("data/cached_mentalbert.pt")