"""Optional no-grad scoring of every H tensor during the native sampler pass.

Uses the same per-call banks and pooling as two-pass scoring. The observer does
not change predictions, sampler state or gradients. Runtime equality gates are
required before using this candidate in any optimizer.
"""
from __future__ import annotations
from typing import Callable, Mapping
import torch
from .instrumentation import CrossAttentionRecord
from .objectives import FeatureTargetBank
from .stochastic import cpu_bank_loss


class StreamingFeatureScorer:
    def __init__(self, banks: Mapping[int, FeatureTargetBank], pool: Callable,
                 *, retain_summaries: bool = False, on_call_complete: Callable | None = None):
        if sorted(banks)!=list(range(len(banks))) or not banks:
            raise ValueError("Contiguous complete denoising-call banks required")
        self.banks=banks;self.pool=pool;self.retain_summaries=retain_summaries
        self.on_call_complete=on_call_complete
        self.call_losses=[];self.record_count=0;self.summaries={};self._current={}

    def consume(self, record: CrossAttentionRecord) -> None:
        if torch.is_grad_enabled():
            raise RuntimeError("Streaming scorer is exclusively a no-grad observer")
        index=record.key.call_index
        if index!=len(self.call_losses):
            raise RuntimeError("Missing, repeated or out-of-order denoising call")
        bank=self.banks[index]
        summary=self.pool([record])
        if len(summary)!=1:raise RuntimeError("Expected one pooled trace per record")
        name,value=next(iter(summary.items()))
        if name not in bank.targets:raise RuntimeError(f"Unexpected trace site {name}")
        if name in self._current:raise RuntimeError(f"Duplicate trace site {name}")
        self._current[name]=value
        self.record_count+=1
        if len(self._current)==len(bank.targets):
            loss=cpu_bank_loss(self._current,bank)
            if not torch.isfinite(loss):raise RuntimeError("Non-finite streamed feature loss")
            self.call_losses.append(float(loss))
            if self.retain_summaries:
                self.summaries[index]={k:v.detach().cpu().clone() for k,v in self._current.items()}
            self._current.clear()
            if self.on_call_complete is not None:self.on_call_complete(index)

    def report(self) -> dict:
        if self._current or len(self.call_losses)!=len(self.banks):
            raise RuntimeError("Incomplete call, CFG-branch or layer coverage")
        expected=sum(len(bank.targets) for bank in self.banks.values())
        if self.record_count!=expected:raise RuntimeError("Unexpected feature-site count")
        losses=self.call_losses
        return {"loss":sum(losses)/len(losses),"denoising_call_count":len(losses),
                "call_losses":losses,"call_loss_max":max(losses),
                "call_loss_std":float(torch.tensor(losses).std(unbiased=False)),
                "feature_record_count":self.record_count,
                "scoring_method":"native_pass_streamed_complete_H_no_grad"}
