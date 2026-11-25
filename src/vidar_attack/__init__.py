"""Reusable components for the ViDAR nonlinear-nullspace study.

The package deliberately separates privileged activation teachers from ordinary
RGB replays.  Nothing in this package labels an activation intervention as a
pixel attack.
"""

from .instrumentation import (
    CrossAttentionRecord,
    CrossAttentionRecorder,
    TraceContext,
    TraceKey,
    flatten_trace_field,
)
from .linearized import (
    CGResult,
    LinearizedStep,
    conjugate_gradient,
    gauss_newton_step,
    project_local_nullspace,
    retract_to_response,
)
from .integrity import (
    DirectionalDerivativeResult,
    NoOpResult,
    check_directional_derivative,
    compare_noop,
    tensor_sha256,
)
from .objectives import FeatureTargetBank, multi_site_mse
from .offsets import (
    SharedLayerOffsets,
    trace_field_mapping,
    trace_key_name,
)
from .pipeline import (
    Stage1Config,
    Stage2Config,
    Stage3Config,
    optimize_nullspace_teacher,
    optimize_pixels,
    optimize_response_initializer,
    solve_response_initializer,
)
from .replay import (
    GradientWanI2VReplay,
    WanI2VPrepared,
    WanI2VReplayResult,
    WanI2VReplaySpec,
    WanI2VSingleCallResult,
    prepare_pil_pixels,
)
from .stochastic import (
    StochasticCell,
    cpu_bank_loss,
    flow_matching_state,
    freeze_cpu_bank,
    pooled_trace_mapping,
)
from .study import NativeControlPair, VidarK1Study

__all__ = [
    "CGResult",
    "CrossAttentionRecord",
    "CrossAttentionRecorder",
    "DirectionalDerivativeResult",
    "FeatureTargetBank",
    "GradientWanI2VReplay",
    "LinearizedStep",
    "NoOpResult",
    "NativeControlPair",
    "SharedLayerOffsets",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "TraceContext",
    "TraceKey",
    "VidarK1Study",
    "WanI2VPrepared",
    "WanI2VReplayResult",
    "WanI2VReplaySpec",
    "WanI2VSingleCallResult",
    "check_directional_derivative",
    "compare_noop",
    "conjugate_gradient",
    "flatten_trace_field",
    "gauss_newton_step",
    "multi_site_mse",
    "optimize_nullspace_teacher",
    "optimize_pixels",
    "optimize_response_initializer",
    "project_local_nullspace",
    "prepare_pil_pixels",
    "StochasticCell",
    "cpu_bank_loss",
    "flow_matching_state",
    "freeze_cpu_bank",
    "pooled_trace_mapping",
    "retract_to_response",
    "solve_response_initializer",
    "tensor_sha256",
    "trace_field_mapping",
    "trace_key_name",
]
