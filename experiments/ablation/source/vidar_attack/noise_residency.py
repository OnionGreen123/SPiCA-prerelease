"""Keep frozen noise-specific payloads on CPU except one active context.

Moves preserve values/dtypes and object identity (callers retain prepared-object
aliases). This module performs no model calls and never handles live gradients.
"""
from dataclasses import fields, is_dataclass
from types import SimpleNamespace
import json
from pathlib import Path
import torch


def move_frozen(value, device, memo=None):
    memo = {} if memo is None else memo
    key = id(value)
    if key in memo:
        return memo[key]
    if isinstance(value, torch.Tensor):
        if value.requires_grad or value.grad_fn is not None:
            raise ValueError('Cannot offload a live optimization graph')
        result = value.to(device=device)
        memo[key] = result
        return result
    memo[key] = value
    if isinstance(value, dict):
        for k, child in list(value.items()):
            value[k] = move_frozen(child, device, memo)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            value[i] = move_frozen(child, device, memo)
    elif isinstance(value, tuple):
        children = tuple(move_frozen(child, device, memo) for child in value)
        result = value if all(a is b for a, b in zip(value, children)) else children
        memo[key] = result
        return result
    elif is_dataclass(value) or isinstance(value, SimpleNamespace):
        names = [f.name for f in fields(value)] if is_dataclass(value) else list(vars(value))
        for name in names:
            child = getattr(value, name)
            changed = move_frozen(child, device, memo)
            if changed is not child:
                setattr(value, name, changed)
    return value


def frozen_tensors(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from frozen_tensors(child, seen)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from frozen_tensors(child, seen)
    elif is_dataclass(value) or isinstance(value, SimpleNamespace):
        names = [f.name for f in fields(value)] if is_dataclass(value) else vars(value)
        for name in names:
            yield from frozen_tensors(getattr(value, name), seen)


def require_cpu(value):
    if any(t.device.type != 'cpu' for t in frozen_tensors(value)):
        raise ValueError('Inactive noise cache retains accelerator tensors')


class SingleNoiseResidency:
    def __init__(self, device, log_path=None, mover=move_frozen):
        self.device = torch.device(device)
        self.payloads = {}
        self.active = None
        self.mover = mover
        self.log_path = Path(log_path) if log_path is not None else None

    def add(self, seed, payload):
        if seed in self.payloads:
            raise ValueError('Duplicate noise residency registration')
        if self.active is not None:
            raise ValueError('Evict active noise before preparing another')
        self.payloads[seed] = self.mover(payload, 'cpu')
        require_cpu(self.payloads)

    def offload(self):
        if self.active is not None:
            self.mover(self.payloads[self.active], 'cpu')
        self.active = None
        require_cpu(self.payloads)

    def activate(self, seed):
        if seed not in self.payloads:
            raise ValueError('Unknown noise residency seed')
        if self.active != seed:
            self.offload()  # Release previous CUDA tensors before allocating next.
            self.mover(self.payloads[seed], self.device)
            self.active = seed
        self.check()

    def check(self):
        for seed, payload in self.payloads.items():
            if seed != self.active:
                require_cpu(payload)
        stores = {}
        for tensor in frozen_tensors(self.payloads):
            if tensor.device.type == 'cuda':
                storage = tensor.untyped_storage()
                stores[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        row = dict(active_seed=self.active, registered_contexts=len(self.payloads),
                   inactive_contexts_CPU_only=True, CUDA_cache_bytes=sum(stores.values()))
        if self.device.type == 'cuda':
            row.update(CUDA_allocated_bytes=torch.cuda.memory_allocated(self.device),
                       CUDA_reserved_bytes=torch.cuda.memory_reserved(self.device),
                       CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                       CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        if self.log_path is not None:
            with self.log_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
        return row
