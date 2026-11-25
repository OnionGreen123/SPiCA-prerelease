import os
import torch
def save_atomic(value,path):
    temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    temporary.replace(path)
