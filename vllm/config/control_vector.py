# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for CAST v3+ and Generic Conditional Projection control vectors."""

from __future__ import annotations

from dataclasses import field

from pydantic.dataclasses import dataclass

from vllm.config.utils import config


@config
@dataclass
class ControlVectorConfig:
    """Configuration for runtime activation-steering control vectors (CAST v3+ / project / add)."""

    control_vector_dir: str | None = None
    """Directory containing `.control-vector.gguf` + `.json` sidecar files to load at startup."""

    control_vector_files: list[str] = field(default_factory=list)
    """Optional explicit `name=/path/to/vector.gguf` mappings to load at startup."""

    control_vector_default: bool = False
    """If True, enable the `default` (or `auto`) control vector when a request omits `control_vector`."""

    max_control_vector_slots: int = 64
    """Maximum number of concurrently loaded named control-vector slots."""

    hc_streams: int = 1
    """Number of parallel Hyper-Connections residual streams (`1` for dense models, `>1` for HC MoE)."""

    think_open_token_id: int | None = None
    """Optional `<think>` opening token ID for CAST phase-aware steering."""

    think_close_token_id: int | None = None
    """Optional `</think>` closing token ID for CAST phase-aware steering."""
