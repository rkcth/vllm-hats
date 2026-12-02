# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CAST v3+ and Generic Conditional Projection control vectors for vLLM."""

from .controller import ModelControlVectorHooks, VLLMCastV3Controller, attach_to_model
from .cuda_graph_runtime import StaticBatchBuffers, apply_static_layer, register_static_buffers
from .loader import (
    CastBundle,
    CastThinkExitConfig,
    CastTokenGateConfig,
    ControlVector,
    CvecMode,
    CvecTune,
    load_control_vector,
)
from .logits_processor import (
    ThinkExitConfig,
    ThinkExitLogitsProcessor,
    cast_think_exit_apply_logit,
    cast_think_exit_boost,
)
from .runtime import (
    CastV3RuntimeEngine,
    cast_pid_commit_rows,
    hc_cast_add,
    hc_cast_route,
    hc_project,
    hc_token_gate_eval,
)
from .state import BatchControlPlan, ControlVectorRegistry, ReasoningConfig

__all__ = [
    "BatchControlPlan",
    "CastBundle",
    "CastThinkExitConfig",
    "CastTokenGateConfig",
    "CastV3RuntimeEngine",
    "ControlVector",
    "ControlVectorRegistry",
    "CvecMode",
    "CvecTune",
    "ModelControlVectorHooks",
    "ReasoningConfig",
    "StaticBatchBuffers",
    "ThinkExitConfig",
    "ThinkExitLogitsProcessor",
    "VLLMCastV3Controller",
    "apply_static_layer",
    "attach_to_model",
    "cast_pid_commit_rows",
    "cast_think_exit_apply_logit",
    "cast_think_exit_boost",
    "hc_cast_add",
    "hc_cast_route",
    "hc_project",
    "hc_token_gate_eval",
    "load_control_vector",
    "register_static_buffers",
]
