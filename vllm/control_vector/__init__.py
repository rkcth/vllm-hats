# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CAST v3+ and Generic Conditional Projection control vectors for vLLM."""

from .controller import ModelControlVectorHooks, VLLMCastV3Controller, attach_to_model
from .loader import CastBundle, CastTokenGateConfig, ControlVector, CvecMode, CvecTune, load_control_vector
from .logits_processor import ThinkExitConfig, ThinkExitLogitsProcessor
from .runtime import CastV3RuntimeEngine, cast_pid_commit_rows, hc_cast_add, hc_cast_route, hc_project, hc_token_gate_eval
from .state import BatchControlPlan, ControlVectorRegistry, ReasoningConfig

__all__ = [
    "BatchControlPlan",
    "CastBundle",
    "CastTokenGateConfig",
    "CastV3RuntimeEngine",
    "ControlVector",
    "ControlVectorRegistry",
    "CvecMode",
    "CvecTune",
    "ModelControlVectorHooks",
    "ReasoningConfig",
    "ThinkExitConfig",
    "ThinkExitLogitsProcessor",
    "VLLMCastV3Controller",
    "attach_to_model",
    "cast_pid_commit_rows",
    "hc_cast_add",
    "hc_cast_route",
    "hc_project",
    "hc_token_gate_eval",
    "load_control_vector",
]
