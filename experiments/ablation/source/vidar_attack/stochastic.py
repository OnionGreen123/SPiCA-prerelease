"""Memory-bounded stochastic denoising-state objectives for ViDAR.

This module never approximates a sparse set of frames as full temporal
attention.  It samples complete, admissible short clips at registered flow
times and summarizes every recorded cross-attention response with fixed
temporal and coarse-spatial pooling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.nn import functional as dist_nn

from .instrumentation import CrossAttentionRecord
from .objectives import FeatureTargetBank, multi_site_mse
from .offsets import trace_key_name
from .replay import WanI2VPrepared


@dataclass(frozen=True, order=True)
class StochasticCell:
    seed: int
    frame_num: int
    timestep_index: int

    @property
    def name(self) -> str:
        return (
            f"seed={self.seed}/frames={self.frame_num}/"
            f"timestep_index={self.timestep_index:04d}"
        )


def flow_matching_state(
    clean_latent: Tensor,
    noise: Tensor,
    timestep: Tensor | float,
    *,
    num_train_timesteps: int,
) -> Tensor:
    """Construct Wan's linear flow state, with t=1 as noise and t=0 as data."""
    if clean_latent.shape != noise.shape:
        raise ValueError(
            f"clean_latent/noise shape mismatch: {clean_latent.shape} != {noise.shape}"
        )
    sigma = torch.as_tensor(
        timestep, device=clean_latent.device, dtype=torch.float32
    ) / float(num_train_timesteps)
    if bool((sigma < 0).any()) or bool((sigma > 1).any()):
        raise ValueError(f"Normalized flow time must be in [0, 1], got {sigma}")
    sigma = sigma.to(dtype=clean_latent.dtype)
    return clean_latent * (1.0 - sigma) + noise * sigma


def pooled_trace_mapping(
    records: Iterable[CrossAttentionRecord],
    prepared: WanI2VPrepared,
    *,
    patch_height: int,
    patch_width: int,
    spatial_rows: int = 2,
    spatial_columns: int = 2,
    field: str = "response",
) -> Dict[str, Tensor]:
    """Pool traces by latent frame and coarse spatial tile.

    The output retains every branch, denoising cell and layer.  Pooling only
    reduces the token axes; it never selects a sparse subset of RGB frames.
    """
    if spatial_rows < 1 or spatial_columns < 1:
        raise ValueError("spatial tile counts must be positive")
    latent_frames = int(prepared.noise.shape[1])
    grid_height = int(prepared.noise.shape[2]) // int(patch_height)
    grid_width = int(prepared.noise.shape[3]) // int(patch_width)
    if grid_height < spatial_rows or grid_width < spatial_columns:
        raise ValueError("spatial pooling grid is finer than the latent token grid")
    token_count = latent_frames * grid_height * grid_width
    result: Dict[str, Tensor] = {}
    for record in sorted(records, key=lambda item: item.key):
        response = getattr(record, field)
        if response is None:
            raise ValueError(f"Trace field {field!r} is absent for {record.key}")
        if response.ndim != 3 or response.shape[1] < token_count:
            raise ValueError(
                f"Unexpected response shape {tuple(response.shape)} for "
                f"{latent_frames}x{grid_height}x{grid_width} tokens"
            )
        grid = response[:, :token_count].reshape(
            response.shape[0],
            latent_frames,
            grid_height,
            grid_width,
            response.shape[-1],
        )
        rows = torch.tensor_split(grid, spatial_rows, dim=2)
        tiles = []
        for row in rows:
            for tile in torch.tensor_split(row, spatial_columns, dim=3):
                tiles.append(tile.mean(dim=(2, 3), dtype=torch.float32))
        summary = torch.stack(tiles, dim=2)
        name = trace_key_name(record.key)
        if name in result:
            raise ValueError(f"Duplicate pooled trace key: {name}")
        result[name] = summary
    if not result:
        raise ValueError("At least one trace record is required")
    return result


def _pooled_shard_sums(
    response: Tensor,
    *,
    global_token_start: int,
    latent_frames: int,
    grid_height: int,
    grid_width: int,
    spatial_rows: int,
    spatial_columns: int,
    deterministic_no_grad: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return differentiable time/tile sums for one contiguous sequence shard.

    Wan sequence parallelism chunks the padded flattened T/H/W token sequence
    contiguously.  Padding tokens are excluded using the unpadded grid size.
    """
    if response.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, channels], got {response.shape}")
    if min(latent_frames, grid_height, grid_width) < 1:
        raise ValueError("latent and spatial grid dimensions must be positive")
    if spatial_rows < 1 or spatial_columns < 1:
        raise ValueError("spatial tile counts must be positive")
    if grid_height < spatial_rows or grid_width < spatial_columns:
        raise ValueError("spatial pooling grid is finer than the latent token grid")

    device = response.device
    local_positions = torch.arange(response.shape[1], device=device, dtype=torch.long)
    global_positions = local_positions + int(global_token_start)
    token_count = latent_frames * grid_height * grid_width
    valid = global_positions < token_count
    positions = global_positions[valid]
    tokens = response[:, valid].float()

    row_bins = torch.empty(grid_height, device=device, dtype=torch.long)
    for index, values in enumerate(
        torch.tensor_split(torch.arange(grid_height, device=device), spatial_rows)
    ):
        row_bins[values] = index
    column_bins = torch.empty(grid_width, device=device, dtype=torch.long)
    for index, values in enumerate(
        torch.tensor_split(torch.arange(grid_width, device=device), spatial_columns)
    ):
        column_bins[values] = index

    spatial_size = grid_height * grid_width
    time_index = torch.div(positions, spatial_size, rounding_mode="floor")
    spatial_index = positions.remainder(spatial_size)
    height_index = torch.div(spatial_index, grid_width, rounding_mode="floor")
    width_index = spatial_index.remainder(grid_width)
    tile_count = spatial_rows * spatial_columns
    tile_index = row_bins[height_index] * spatial_columns + column_bins[width_index]
    bucket_index = time_index * tile_count + tile_index
    bucket_count = latent_frames * tile_count

    base = torch.zeros(
        response.shape[0], bucket_count, response.shape[-1],
        device=device, dtype=torch.float32,
    )
    if deterministic_no_grad:
        if torch.is_grad_enabled() or response.requires_grad:
            raise RuntimeError("Deterministic pooling option is exclusively no-grad")
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            # Only select the deterministic index_add kernel. Restore before
            # native attention/sampler work; gradient/default paths are intact.
            torch.use_deterministic_algorithms(True, warn_only=False)
            sums = torch.index_add(base, 1, bucket_index, tokens)
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    else:
        sums = torch.index_add(base, 1, bucket_index, tokens)
    counts = torch.bincount(bucket_index, minlength=bucket_count).to(torch.float32)
    return sums, counts


def distributed_pooled_trace_mapping(
    records: Iterable[CrossAttentionRecord],
    prepared: WanI2VPrepared,
    *,
    patch_height: int,
    patch_width: int,
    spatial_rows: int = 2,
    spatial_columns: int = 2,
    field: str = "response",
    deterministic_no_grad: bool = False,
) -> Dict[str, Tensor]:
    """Reconstruct the native temporal/2D-tile summaries across SP ranks.

    Each rank contributes sums and counts from its contiguous sequence shard.
    Sums use autograd-aware collectives, so the result has the same structured
    shape as :func:`pooled_trace_mapping` without gathering full token tensors.
    """
    if not dist.is_initialized():
        raise RuntimeError("distributed_pooled_trace_mapping requires a process group")
    latent_frames = int(prepared.noise.shape[1])
    grid_height = int(prepared.noise.shape[2]) // int(patch_height)
    grid_width = int(prepared.noise.shape[3]) // int(patch_width)
    tile_count = spatial_rows * spatial_columns
    rank = dist.get_rank()
    result: Dict[str, Tensor] = {}
    for record in sorted(records, key=lambda item: item.key):
        response = getattr(record, field)
        if response is None:
            raise ValueError(f"Trace field {field!r} is absent for {record.key}")
        global_start = rank * int(response.shape[1])
        sums, counts = _pooled_shard_sums(
            response,
            global_token_start=global_start,
            latent_frames=latent_frames,
            grid_height=grid_height,
            grid_width=grid_width,
            spatial_rows=spatial_rows,
            spatial_columns=spatial_columns,
            deterministic_no_grad=deterministic_no_grad,
        )
        if torch.is_grad_enabled() and sums.requires_grad:
            sums = dist_nn.all_reduce(sums, op=dist.ReduceOp.SUM)
        else:
            sums = sums.clone()
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        if bool((counts <= 0).any()):
            raise RuntimeError("A temporal/spatial pooling bin received no valid tokens")
        summary = (sums / counts.view(1, -1, 1)).reshape(
            response.shape[0], latent_frames, tile_count, response.shape[-1]
        )
        name = trace_key_name(record.key)
        if name in result:
            raise ValueError(f"Duplicate pooled trace key: {name}")
        result[name] = summary
    if not result:
        raise ValueError("At least one trace record is required")
    return result


def freeze_cpu_bank(
    targets: Mapping[str, Tensor],
    clean_reference: Mapping[str, Tensor],
    *,
    metadata: Mapping[str, object] | None = None,
    normalizer_mode: str = "reference_energy",
) -> FeatureTargetBank:
    """Freeze a compact target bank on CPU so GPU memory is independent of K."""
    bank = FeatureTargetBank.freeze(
        targets,
        clean_reference=clean_reference,
        metadata=metadata,
        normalizer_mode=normalizer_mode,
    )
    return FeatureTargetBank(
        targets={key: value.cpu() for key, value in bank.targets.items()},
        normalizers={key: value.cpu() for key, value in bank.normalizers.items()},
        metadata=bank.metadata,
    )


def cpu_bank_loss(candidate: Mapping[str, Tensor], bank: FeatureTargetBank) -> Tensor:
    """Evaluate a CPU-resident bank on the candidate's current device."""
    if not candidate:
        raise ValueError("At least one candidate feature is required")
    device = next(iter(candidate.values())).device
    targets = {
        key: value.to(device=device, non_blocking=True)
        for key, value in bank.targets.items()
    }
    normalizers = {
        key: value.to(device=device, non_blocking=True)
        for key, value in bank.normalizers.items()
    }
    return multi_site_mse(candidate, targets, normalizers=normalizers)
