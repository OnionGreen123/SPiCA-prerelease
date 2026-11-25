"""Non-invasive instrumentation for ViDAR/Wan text cross-attention.

The recorder uses PyTorch hooks, so it works for both ``wan.modules.model`` and
``wan.modules.model_causal`` without changing checkpoint keys.  A session names
the CFG branch, noise cell, and denoising call.  Optional interventions are
added to the visual state entering text cross-attention; the recorded response
is the post-output-projection attention contribution returned by that module.

No-op hooks are required to be bitwise transparent.  Victim-model execution
must still perform a separate native replay check on the provisioned GPU stack.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True, order=True)
class TraceKey:
    branch: str
    noise_id: str
    call_index: int
    module_name: str
    occurrence: int


@dataclass(frozen=True)
class TraceContext:
    branch: str
    noise_id: str
    call_index: int


@dataclass
class CrossAttentionRecord:
    key: TraceKey
    original_state: Tensor
    injected_state: Tensor
    context: Tensor
    response: Tensor
    q: Optional[Tensor] = None
    k: Optional[Tensor] = None
    v: Optional[Tensor] = None


OffsetProvider = Callable[[TraceKey, Tensor], Optional[Tensor]]


def _is_cross_attention(name: str, module: nn.Module) -> bool:
    return name.endswith("cross_attn") or module.__class__.__name__ == "WanCrossAttention"


def _detach(value: Tensor, enabled: bool) -> Tensor:
    return value.detach() if enabled else value


class CrossAttentionRecorder:
    """Record and optionally intervene on every Wan text cross-attention site."""

    def __init__(
        self,
        model: nn.Module,
        *,
        module_filter: Callable[[str, nn.Module], bool] = _is_cross_attention,
        capture_qkv: bool = False,
        detach: bool = False,
        clone_detached: bool = True,
        retain_records: bool = True,
        record_consumer: Optional[Callable[[CrossAttentionRecord], None]] = None,
    ) -> None:
        self.model = model
        self.module_filter = module_filter
        self.capture_qkv = capture_qkv
        self.detach = detach
        self.clone_detached = clone_detached
        self.retain_records = retain_records
        self.record_consumer = record_consumer
        self.records: List[CrossAttentionRecord] = []
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._context: Optional[TraceContext] = None
        self._provider: Optional[OffsetProvider] = None
        self._pending: Dict[str, List[dict]] = {}
        self._occurrences: Dict[tuple, int] = {}
        self._install()

    def _install(self) -> None:
        for name, module in self.model.named_modules():
            if not self.module_filter(name, module):
                continue
            self._pending[name] = []
            self._handles.append(
                module.register_forward_pre_hook(
                    self._make_pre_hook(name), with_kwargs=True
                )
            )
            self._handles.append(
                module.register_forward_hook(
                    self._make_post_hook(name), with_kwargs=True
                )
            )
        if not self._handles:
            raise ValueError("No text cross-attention modules were found")

    @property
    def site_names(self) -> List[str]:
        return list(self._pending)

    def clear(self) -> None:
        self.records.clear()
        self._occurrences.clear()
        for stack in self._pending.values():
            stack.clear()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "CrossAttentionRecorder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    @contextmanager
    def session(
        self,
        *,
        branch: str,
        noise_id: str,
        call_index: int,
        offset_provider: Optional[OffsetProvider] = None,
    ) -> Iterator["CrossAttentionRecorder"]:
        if self._context is not None:
            raise RuntimeError("Nested CrossAttentionRecorder sessions are unsupported")
        self._context = TraceContext(branch, str(noise_id), int(call_index))
        self._provider = offset_provider
        try:
            yield self
        finally:
            self._context = None
            self._provider = None

    def select(
        self,
        *,
        branch: Optional[str] = None,
        noise_id: Optional[str] = None,
        call_index: Optional[int] = None,
        module_name: Optional[str] = None,
    ) -> List[CrossAttentionRecord]:
        result = []
        for record in self.records:
            key = record.key
            if branch is not None and key.branch != branch:
                continue
            if noise_id is not None and key.noise_id != str(noise_id):
                continue
            if call_index is not None and key.call_index != call_index:
                continue
            if module_name is not None and key.module_name != module_name:
                continue
            result.append(record)
        return result

    def _make_pre_hook(self, name: str):
        def hook(module: nn.Module, args: tuple, kwargs: dict):
            if self._context is None:
                return args, kwargs
            if args:
                x = args[0]
                context = args[1] if len(args) > 1 else kwargs.get("context")
            else:
                x = kwargs["x"]
                context = kwargs["context"]

            occurrence_key = (
                self._context.branch,
                self._context.noise_id,
                self._context.call_index,
                name,
            )
            occurrence = self._occurrences.get(occurrence_key, 0)
            self._occurrences[occurrence_key] = occurrence + 1
            key = TraceKey(
                branch=self._context.branch,
                noise_id=self._context.noise_id,
                call_index=self._context.call_index,
                module_name=name,
                occurrence=occurrence,
            )

            injected = x
            if self._provider is not None:
                offset = self._provider(key, x)
                if offset is not None:
                    try:
                        torch.broadcast_shapes(tuple(x.shape), tuple(offset.shape))
                    except RuntimeError as error:
                        raise ValueError(
                            f"Offset for {key} with shape {tuple(offset.shape)} "
                            f"cannot broadcast to visual state {tuple(x.shape)}"
                        ) from error
                    injected = x + offset.to(device=x.device, dtype=x.dtype)

            self._pending[name].append(
                {"key": key, "original": x, "injected": injected, "context": context}
            )
            if args:
                return (injected, *args[1:]), kwargs
            updated = dict(kwargs)
            updated["x"] = injected
            return args, updated

        return hook

    def _make_post_hook(self, name: str):
        def hook(module: nn.Module, args: tuple, kwargs: dict, output: Tensor):
            if self._context is None:
                return output
            pending = self._pending[name].pop()
            original = pending["original"]
            injected = pending["injected"]
            context = pending["context"]
            q = k = v = None
            if self.capture_qkv:
                b, n, d = injected.size(0), module.num_heads, module.head_dim
                q = module.norm_q(module.q(injected)).view(b, -1, n, d)
                k = module.norm_k(module.k(context)).view(b, -1, n, d)
                v = module.v(context).view(b, -1, n, d)

            if not self.retain_records and self.record_consumer is None:
                return output

            values = [original, injected, context, output, q, k, v]
            stored = []
            for value in values:
                if value is None:
                    stored.append(None)
                    continue
                value = _detach(value, self.detach)
                if self.detach and self.clone_detached:
                    value = value.clone()
                stored.append(value)
            record = CrossAttentionRecord(
                key=pending["key"],
                original_state=stored[0],
                injected_state=stored[1],
                context=stored[2],
                response=stored[3],
                q=stored[4],
                k=stored[5],
                v=stored[6],
            )
            if self.record_consumer is not None:
                self.record_consumer(record)
            if self.retain_records:
                self.records.append(record)
            return output

        return hook


def flatten_trace_field(
    records: Iterable[CrossAttentionRecord],
    field: str = "response",
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Concatenate a trace field in deterministic key order."""
    ordered = sorted(records, key=lambda record: record.key)
    if not ordered:
        raise ValueError("Cannot flatten an empty trace")
    tensors = []
    for record in ordered:
        value = getattr(record, field)
        if value is None:
            raise ValueError(f"Trace field {field!r} was not captured for {record.key}")
        tensors.append(value.to(dtype=dtype).reshape(-1))
    return torch.cat(tensors)
