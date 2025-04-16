import faiss
print(faiss.__version__)
print(hasattr(faiss, "StandardGpuResources"))


import torch
print(torch.cuda.is_available())  # Should print True
print(torch.version.cuda)


print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.current_device()} - {torch.cuda.get_device_name(0)}")
print(f"Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
print(f"Memory Reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")