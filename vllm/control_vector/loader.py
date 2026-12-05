# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loader for Radiance `.control-vector.gguf` + `.json` sidecars.

Exact schema and normalization parity with Radiance `core/cvec.{h,cpp}`
(including commit `65d3d0c1` Generic Conditional Projection and CAST v3+
Rank-R OOD abstention, steering geometries, and Commit-Only Leaky-PID gates).
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .gguf_reader import GGML_TYPE_F16, GGML_TYPE_F32, GgufFile
from .hats_reader import HatsFile, is_hats_bytes, is_hats_file

K_CVEC_UPLOAD_MAX_BYTES = 32 << 20
K_CVEC_MAX_STRENGTH = 16.0
K_CVEC_MAX_SLOTS = 64
K_CVEC_MAX_STACK = 3
K_CAST_MAX_SEQ_SLOTS = 256
K_CAST_MAX_ROUTES = 16
K_CAST_MAX_EXPERTS = 16
K_CAST_MAX_TOKEN_GATES = 4
K_CAST_MAX_OOD_RANK = 128
K_CAST_THINK_MAX_SEQ = 8

INJECT_ADDITIVE = 0
INJECT_NORM_PRESERVING = 1
INJECT_CLAMPED_NORM_PRESERVING = 2

_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RESERVED_NAMES = frozenset({"true", "false", "on", "off"})
logger = logging.getLogger(__name__)


class CvecMode(str, Enum):
    PROJECT = "project"
    ADD = "add"
    CAST = "cast"


def control_vector_name_ok(name: str) -> bool:
    return bool(_NAME_RE.match(name)) and name.lower() not in _RESERVED_NAMES


def parse_inject_mode(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        if 0 <= val <= 2:
            return int(val)
        raise ValueError(f"inject_mode int must be 0..2, got {val}")
    if isinstance(val, str):
        mapping = {
            "additive": INJECT_ADDITIVE,
            "norm_preserving": INJECT_NORM_PRESERVING,
            "clamped_norm_preserving": INJECT_CLAMPED_NORM_PRESERVING,
        }
        if val in mapping:
            return mapping[val]
    raise ValueError(
        f"invalid inject_mode {val!r}: expected 'additive', 'norm_preserving', "
        "'clamped_norm_preserving', or 0..2"
    )


def cast_ood_rank_to_bucket(rank: int) -> int:
    """Matches Radiance `cast_ood_code_to_rank(cast_ood_rank_to_code(rank))`."""
    if rank <= 0:
        return 0
    for bucket in (4, 8, 16, 32, 48, 64, 128):
        if rank <= bucket:
            return bucket
    return 128


def _fnv1a_bytes(data: bytes, h: int = 1469598103934665603) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


@dataclass
class CvecTune:
    """Optional caller overrides for layer range, strength, mode, or conditional gating."""

    first: int | None = None
    last: int | None = None
    strength: float | None = None
    mode: CvecMode | None = None
    condition_layer: int | None = None
    condition_threshold: float | None = None
    condition_invert: bool | None = None

    def empty(self) -> bool:
        return (
            self.first is None
            and self.last is None
            and self.strength is None
            and self.mode is None
            and self.condition_layer is None
            and self.condition_threshold is None
            and self.condition_invert is None
        )


@dataclass
class CastTokenGateConfig:
    """Commit-only Leaky-PID token gate configuration (K <= 4)."""

    name: str = ""
    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0
    gamma: float = 0.9
    i_max: float = 4.0
    u_max: float = 2.0
    threshold: float = 0.0
    bias: float = 0.0
    phase_mask: int = 0x7C
    expert_idx: int = -1
    inject_mode: int = INJECT_ADDITIVE
    target_proj: float = 0.0


@dataclass
class CastThinkExitConfig:
    """Stage-2 Zero-KV `</think>` sampler logit-bias exit (100% 1-to-1 with Radiance `1ea54785`).

    Default `enabled=False` (0% overhead when off). Operates purely on sampler logits
    while `in_think and t_think >= min_think_tokens` using committed Leaky-PID `u`,
    `max_think_tokens`, and/or adaptive `reserve_output_tokens` relative to each
    request's `max_tokens`. Never mutates hidden states or KV cache and never
    overrides `-inf` grammar masks.
    """

    enabled: bool = False
    think_open_token: int = -1
    think_close_token: int = -1
    think_open_seq: tuple[int, ...] = ()
    think_close_seq: tuple[int, ...] = ()
    min_think_tokens: int = 2048
    pid_gate_index: int = 0
    pid_threshold: float = 0.15
    pid_full: float = 1.0
    max_think_tokens: int = 0
    reserve_output_tokens: int = 0
    ramp_tokens: int = 256
    bias_start: float = 2.0
    bias_max: float = 15.0

    def resolved_open_seq(self) -> tuple[int, ...]:
        if self.think_open_seq:
            return self.think_open_seq
        if self.think_open_token >= 0:
            return (int(self.think_open_token),)
        return ()

    def resolved_close_seq(self) -> tuple[int, ...]:
        if self.think_close_seq:
            return self.think_close_seq
        if self.think_close_token >= 0:
            return (int(self.think_close_token),)
        return ()

    @property
    def has_open_seq(self) -> bool:
        return bool(self.think_open_seq) or self.think_open_token >= 0

    @property
    def has_close_seq(self) -> bool:
        return bool(self.think_close_seq) or self.think_close_token >= 0

    def sanitize(self) -> "CastThinkExitConfig":
        if self.think_open_seq:
            self.think_open_seq = tuple(int(x) for x in self.think_open_seq[:K_CAST_THINK_MAX_SEQ])
            if len(self.think_open_seq) == 1:
                self.think_open_token = self.think_open_seq[0]
            else:
                self.think_open_token = -1
        elif self.think_open_token >= 0:
            self.think_open_seq = (int(self.think_open_token),)
        else:
            self.think_open_token = -1
            self.think_open_seq = ()

        if self.think_close_seq:
            self.think_close_seq = tuple(int(x) for x in self.think_close_seq[:K_CAST_THINK_MAX_SEQ])
            if len(self.think_close_seq) == 1:
                self.think_close_token = self.think_close_seq[0]
            else:
                self.think_close_token = -1
        elif self.think_close_token >= 0:
            self.think_close_seq = (int(self.think_close_token),)
        else:
            self.think_close_token = -1
            self.think_close_seq = ()

        if self.min_think_tokens < 0:
            self.min_think_tokens = 0
        if self.pid_gate_index < -1 or self.pid_gate_index >= K_CAST_MAX_TOKEN_GATES:
            self.pid_gate_index = -1
        if not math.isfinite(self.pid_threshold) or self.pid_threshold < 0.0:
            self.pid_threshold = 0.0
        if not math.isfinite(self.pid_full) or self.pid_full <= self.pid_threshold:
            self.pid_full = self.pid_threshold + 1.0
        if self.max_think_tokens < 0:
            self.max_think_tokens = 0
        if self.reserve_output_tokens < 0:
            self.reserve_output_tokens = 0
        if self.ramp_tokens < 1:
            self.ramp_tokens = 1
        if not math.isfinite(self.bias_start) or self.bias_start < 0.0:
            self.bias_start = 0.0
        if not math.isfinite(self.bias_max) or self.bias_max < self.bias_start:
            self.bias_max = self.bias_start
        return self


@dataclass
class CastBundle:
    """Loaded CAST v1/v2/v3+ routing, OOD, expert steering, and PID gate tables."""

    router_layer: int
    n_routes: int
    n_experts: int  # E_total (includes appended virtual gate experts if gate.dir.<l> used)
    n_base_experts: int
    dir_streams: int  # 1 = broadcast [D], >1 = per-stream [hc * D]
    first: int
    last: int
    router_streams: int = 1  # 1 = stream-mean [D], >1 = full-stream [hc * D]
    router_full_stream: bool = False  # True when router operates on full hc * D state
    think_after: int = 24
    think_ramp_start: int = 24
    think_ramp_end: int = 24
    prefill_out_boost: float = 1.0
    reroute_on_think_close: bool = False
    per_token_route: bool = False
    suppress_steer_on_tools: bool = False
    suspend_in_code_fences: bool = False
    min_margin: float = 0.0
    soft_margin: float = 0.0
    top2_min_score: float = 0.0
    route_names: list[str] = field(default_factory=list)
    expert_names: list[str] = field(default_factory=list)

    # Core fp32 tensors
    router_mu: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [D]
    router_w: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [R, D]
    router_bias: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [R]
    compat_mask: list[int] = field(default_factory=list)  # [R] bitmask
    route_map: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.int32))  # [R, 3]
    # [n_layers, E_total, dir_streams * D] fp32, pre-scaled by `scale`, zero outside [first, last]
    dir_data: torch.Tensor = field(default_factory=lambda: torch.empty(0))

    # CAST v3+ geometry
    has_steer_geom: bool = False
    expert_inject_mode: list[int] = field(default_factory=list)  # [E_total]
    # [n_layers, E_total, dir_streams] fp32 (empty if !has_steer_geom)
    target_proj: torch.Tensor | None = None

    # CAST v3+ Rank-R OOD subspace abstention
    ood_rank: int = 0  # padded bucket rank
    ood_raw_rank: int = 0
    ood_max_dist: float = 0.0
    ood_basis: torch.Tensor | None = None  # [ood_raw_rank, D] fp32
    ood_whiten: torch.Tensor | None = None  # [router_w_dim] fp32 (> 0)
    ood_whiten_mode: str = "none"
    ttc_route_n: tuple[int, ...] | None = None
    ttc_route_mode: tuple[str, ...] | None = None

    # CAST v3+ Commit-Only Leaky-PID token gates (K <= 4)
    post_tool_token: int = -1
    gates: list[CastTokenGateConfig] = field(default_factory=list)
    gate_w: torch.Tensor | None = None  # [K, D] fp32

    # CAST v3+ Stage-2 Zero-KV `</think>` sampler logit-bias exit (Radiance 1ea54785 / PR #772)
    think_exit: CastThinkExitConfig = field(default_factory=CastThinkExitConfig)
    # Optional per-effort overrides ("low", "medium", "high", "xhigh"), inheriting from `think_exit`
    think_exit_by_effort: dict[str, CastThinkExitConfig] = field(default_factory=dict)

    @property
    def n_embd(self) -> int:
        rw = int(self.router_mu.shape[0])
        if self.router_full_stream and self.router_streams > 1 and rw % self.router_streams == 0:
            return rw // self.router_streams
        return rw

    @property
    def has_ood(self) -> bool:
        return self.ood_rank > 0 and self.ood_max_dist > 0.0 and self.ood_basis is not None

    @property
    def has_gates(self) -> bool:
        return len(self.gates) > 0 and self.gate_w is not None

    @property
    def has_think_exit(self) -> bool:
        if self.think_exit.enabled and self.think_exit.bias_max > 0.0:
            return True
        return any(
            cfg.enabled and cfg.bias_max > 0.0 for cfg in self.think_exit_by_effort.values()
        )

    def think_exit_for_effort(self, effort: str | None) -> CastThinkExitConfig:
        """Resolve active Stage-2 `</think>` exit config for `reasoning_effort` (case-insensitive).

        Falls back cleanly to base `self.think_exit` when `effort` is empty or unmapped.
        """
        if effort and self.think_exit_by_effort:
            key = effort.strip().lower()
            found = self.think_exit_by_effort.get(key)
            if found is not None:
                return found
        return self.think_exit

    def to(self, device: torch.device | str) -> "CastBundle":
        dev = torch.device(device)
        self.router_mu = self.router_mu.to(device=dev, dtype=torch.float32)
        self.router_w = self.router_w.to(device=dev, dtype=torch.float32)
        self.router_bias = self.router_bias.to(device=dev, dtype=torch.float32)
        self.route_map = self.route_map.to(device=dev, dtype=torch.int32)
        self.dir_data = self.dir_data.to(device=dev, dtype=torch.float32)
        if self.target_proj is not None:
            self.target_proj = self.target_proj.to(device=dev, dtype=torch.float32)
        if self.ood_basis is not None:
            self.ood_basis = self.ood_basis.to(device=dev, dtype=torch.float32)
        if self.ood_whiten is not None:
            self.ood_whiten = self.ood_whiten.to(device=dev, dtype=torch.float32)
        if self.gate_w is not None:
            self.gate_w = self.gate_w.to(device=dev, dtype=torch.float32)
        return self


@dataclass
class ControlVector:
    """Portable in-memory representation of a Radiance control vector (add / project / cast)."""

    mode: CvecMode
    n_embd: int
    n_layers: int
    first: int
    last: int
    user_scale: float
    path: str = ""
    arch: str = ""
    description: str = ""

    # For mode in (PROJECT, ADD):
    # `dir` is [n_layers, dir_streams * n_embd] fp32, normalized identically to core/cvec.cpp.
    # `scales` is [n_layers] fp32 (`max_norm * user_scale` inside [first, last], 0 outside).
    # `norms` is [n_layers] fp32 (`max_norm` for every carried layer, 0 where absent).
    dir: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    scales: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    norms: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    dir_streams: int = 1
    n_dirs: int = 0

    # Generic Conditional Projection (commit 65d3d0c1; mode == PROJECT):
    condition_layer: int = -1
    condition_threshold: float = 0.0
    condition_invert: bool = False
    condition_has_mu: bool = False
    condition_custom_w: bool = False
    condition_w: torch.Tensor | None = None  # [n_embd] fp32 unit vector
    condition_mu: torch.Tensor | None = None  # [n_embd] fp32 mean vector

    # Keep raw un-normalized directions per layer for exact live re-tuning without re-reading disk.
    raw_directions: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    raw_cond_w: np.ndarray | None = field(default=None, repr=False)
    raw_cond_mu: np.ndarray | None = field(default=None, repr=False)

    # For mode == CAST:
    cast: CastBundle | None = None
    # Optional built-in conditional auto-refusal projection embedded in the same .hats file:
    embedded_auto_refusal: "ControlVector | None" = None

    salt: int = 0

    @property
    def has_condition(self) -> bool:
        return (
            self.mode == CvecMode.PROJECT
            and self.condition_layer >= 1
            and self.condition_w is not None
            and self.condition_w.numel() == self.n_embd
        )

    @property
    def has_cast(self) -> bool:
        return self.mode == CvecMode.CAST and self.cast is not None

    def covers(self, layer: int) -> bool:
        if self.mode == CvecMode.CAST and self.cast is not None:
            return self.cast.first <= layer <= self.cast.last
        return (
            self.first <= layer <= self.last
            and 0 <= layer < self.n_layers
            and float(self.scales[layer].item()) != 0.0
        )

    def to(self, device: torch.device | str) -> "ControlVector":
        dev = torch.device(device)
        if self.dir.numel() > 0:
            self.dir = self.dir.to(device=dev, dtype=torch.float32)
        if self.scales.numel() > 0:
            self.scales = self.scales.to(device=dev, dtype=torch.float32)
        if self.norms.numel() > 0:
            self.norms = self.norms.to(device=dev, dtype=torch.float32)
        if self.condition_w is not None:
            self.condition_w = self.condition_w.to(device=dev, dtype=torch.float32)
        if self.condition_mu is not None:
            self.condition_mu = self.condition_mu.to(device=dev, dtype=torch.float32)
        if self.cast is not None:
            self.cast.to(dev)
        if self.embedded_auto_refusal is not None:
            self.embedded_auto_refusal.to(dev)
        return self


def _sidecar_json_path(gguf_path: str | Path) -> Path:
    p = Path(gguf_path)
    return p.with_suffix(".json")


def _extract_unit_cond_w(arr_1d: np.ndarray, n_embd: int, n_hc: int, what: str) -> torch.Tensor:
    """Matches core/cvec.cpp `extract_unit` (stream-averaged in f64, unit-normalized)."""
    if arr_1d.ndim != 1:
        raise ValueError(f"{what} must be 1D")
    if arr_1d.shape[0] == n_embd:
        s_cnt = 1
    elif n_hc > 1 and arr_1d.shape[0] == n_hc * n_embd:
        s_cnt = n_hc
    else:
        raise ValueError(f"{what} width {arr_1d.shape[0]} != {n_embd} (or {n_hc * n_embd})")
    views = arr_1d.astype(np.float64).reshape(s_cnt, n_embd)
    mean_v = views.mean(axis=0)
    cw_f32 = mean_v.astype(np.float32)
    nn = float(np.sum(mean_v * mean_v))
    norm = math.sqrt(nn)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{what} has zero or non-finite norm")
    inv_n = np.float32(1.0 / norm)
    cw_f32 = cw_f32 * inv_n
    if not np.all(np.isfinite(cw_f32)):
        raise ValueError(f"{what} cannot be normalised")
    return torch.from_numpy(cw_f32.copy())


def _compute_compat_mask(
    n_routes: int,
    n_base_experts: int,
    route_names: list[str],
    route_map_np: np.ndarray,
    dir_data_np: np.ndarray,
    first: int,
    last: int,
    top2_min_score: float,
    explicit_compat: list[list[Any]] | None,
) -> list[int]:
    """Exact port of core/cvec.cpp lines 810-869 pairwise Top-2 compatibility bitmask."""
    compat = [0] * n_routes
    if explicit_compat is not None:
        def _resolve(end: Any) -> int:
            if isinstance(end, int) and not isinstance(end, bool):
                return end if 0 <= end < n_routes else -1
            if isinstance(end, str):
                for idx, rname in enumerate(route_names[:n_routes]):
                    if rname == end:
                        return idx
            return -1

        for pair in explicit_compat:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("cast.top2_compat entries must be 2-element arrays")
            ra = _resolve(pair[0])
            rb = _resolve(pair[1])
            if ra < 0 or rb < 0:
                raise ValueError(f"cast.top2_compat references unknown route: {pair}")
            if ra != rb:
                compat[ra] |= 1 << rb
                compat[rb] |= 1 << ra
        return compat

    if top2_min_score > 0.0:
        # Compute L2^2 across [first..last] for each base expert e in f64
        sl = dir_data_np[first : last + 1, :n_base_experts, :].astype(np.float64)
        norm2 = np.sum(sl * sl, axis=(0, 2))  # [E]

        def _out_expert(r: int) -> int:
            e0, e1, e2 = int(route_map_np[r, 0]), int(route_map_np[r, 1]), int(route_map_np[r, 2])
            if e0 < 0 and e1 < 0 and e2 < 0:
                return -1
            for e in (e2, e1, e0):
                if 0 <= e < n_base_experts:
                    return e
            return -1

        for a in range(n_routes):
            ea = _out_expert(a)
            if ea < 0 or norm2[ea] <= 0.0:
                continue
            for b in range(a + 1, n_routes):
                eb = _out_expert(b)
                if eb < 0 or eb == ea or norm2[eb] <= 0.0:
                    continue
                dot = float(np.sum(sl[:, ea, :] * sl[:, eb, :]))
                cos_ab = dot / math.sqrt(float(norm2[ea]) * float(norm2[eb]))
                if abs(cos_ab) < 0.22:
                    compat[a] |= 1 << b
                    compat[b] |= 1 << a
    return compat


def _compute_salt(cv: ControlVector) -> int:
    """Compute a deterministic FNV-1a cache partition salt (distinct per mode/params/condition)."""
    h = _fnv1a_bytes(cv.mode.value.encode("utf-8"))
    if cv.mode == CvecMode.CAST and cv.cast is not None:
        c = cv.cast
        h = _fnv1a_bytes(c.router_mu.cpu().numpy().tobytes(), h)
        h = _fnv1a_bytes(c.router_w.cpu().numpy().tobytes(), h)
        h = _fnv1a_bytes(c.router_bias.cpu().numpy().tobytes(), h)
        h = _fnv1a_bytes(c.dir_data.cpu().numpy().tobytes(), h)
        h = _fnv1a_bytes(c.route_map.cpu().numpy().tobytes(), h)
        meta = json.dumps(
            {
                "rl": c.router_layer,
                "ds": c.dir_streams,
                "ta": c.think_after,
                "rs": c.think_ramp_start,
                "re": c.think_ramp_end,
                "pob": c.prefill_out_boost,
                "rr": c.reroute_on_think_close,
                "pt": c.per_token_route,
                "mm": c.min_margin,
                "sm": c.soft_margin,
                "t2": c.top2_min_score,
                "cm": c.compat_mask,
                "sg": c.has_steer_geom,
                "em": c.expert_inject_mode,
                "ood": [c.ood_rank, c.ood_max_dist],
                "ptt": c.post_tool_token,
                "gates": [g.__dict__ for g in c.gates],
                # Stage-2 zero-KV </think> exit (base & per-effort) is purely sampler-side
                # and deliberately leaves prefix-cache salt invariant (Radiance PR #772).
            },
            sort_keys=True,
        ).encode("utf-8")
        h = _fnv1a_bytes(meta, h)
        if c.router_full_stream:
            h = _fnv1a_bytes(f"rfs:{c.router_streams}".encode("utf-8"), h)
        if c.suppress_steer_on_tools or c.suspend_in_code_fences:
            gf_bits = (1 if c.suppress_steer_on_tools else 0) | (
                2 if c.suspend_in_code_fences else 0
            )
            h = _fnv1a_bytes(bytes([gf_bits]), h)
        if c.ood_basis is not None:
            h = _fnv1a_bytes(c.ood_basis.cpu().numpy().tobytes(), h)
        if c.gate_w is not None:
            h = _fnv1a_bytes(c.gate_w.cpu().numpy().tobytes(), h)
        if cv.embedded_auto_refusal is not None:
            h = _fnv1a_bytes(f"emb_ref:{cv.embedded_auto_refusal.salt}".encode("utf-8"), h)
        return h | 1

    h = _fnv1a_bytes(cv.dir.cpu().numpy().tobytes(), h)
    h = _fnv1a_bytes(cv.scales.cpu().numpy().tobytes(), h)
    h = _fnv1a_bytes(str(cv.dir_streams).encode("utf-8"), h)
    if cv.has_condition:
        cond_meta = json.dumps(
            {
                "layer": cv.condition_layer,
                "tau": cv.condition_threshold,
                "inv": cv.condition_invert,
                "mu": cv.condition_has_mu,
            },
            sort_keys=True,
        ).encode("utf-8")
        h = _fnv1a_bytes(cond_meta, h)
        assert cv.condition_w is not None
        h = _fnv1a_bytes(cv.condition_w.cpu().numpy().tobytes(), h)
        if cv.condition_has_mu and cv.condition_mu is not None:
            h = _fnv1a_bytes(cv.condition_mu.cpu().numpy().tobytes(), h)
    return h | 1


def combine_salts(salts: list[int]) -> int:
    h = 0
    for s in salts:
        if s == 0:
            continue
        if h == 0:
            h = s
        else:
            h = _fnv1a_bytes(f"{h}:{s}:stack".encode("utf-8")) | 1
    return h


def load_control_vector(
    gguf_path: str | Path | None = None,
    *,
    gguf_bytes: bytes | None = None,
    sidecar_json: dict[str, Any] | str | Path | None = None,
    n_embd: int | None = None,
    n_model_layers: int | None = None,
    n_hc: int | None = None,
    arch: str | None = None,
    tune: CvecTune | None = None,
    device: torch.device | str = "cpu",
    label: str | None = None,
) -> ControlVector:
    """Load and validate a single-file `.hats` v1.0 bundle OR legacy `.control-vector.gguf` + `.json` sidecar.

    Zero conversion needed: automatically detects `.hats` v1.0 magic (`HATS\\x00\\x00\\x00\\x01`)
    and falls back to legacy `.gguf` + `.json` files (`mode`: `"project"`, `"add"`, or `"cast"`).

    If `n_embd`, `n_model_layers`, or `n_hc` are omitted, they are inferred
    automatically from the bundle tensors and JSON manifest.
    """
    if gguf_path is None and gguf_bytes is None:
        raise ValueError("Either gguf_path or gguf_bytes must be provided")

    gf: GgufFile | HatsFile
    embedded_manifest: dict[str, Any] | None = None
    if gguf_bytes is not None:
        lbl = label or (str(gguf_path) if gguf_path else "<memory>")
        if is_hats_bytes(gguf_bytes):
            gf = HatsFile.from_bytes(gguf_bytes, label=lbl)
            embedded_manifest = gf.manifest
        else:
            gf = GgufFile.from_bytes(gguf_bytes, label=lbl)
    else:
        assert gguf_path is not None
        lbl = label or str(gguf_path)
        if is_hats_file(gguf_path):
            gf = HatsFile.open(gguf_path)
            embedded_manifest = gf.manifest
        else:
            gf = GgufFile.open(gguf_path)

    # Load JSON manifest/sidecar: embedded .hats manifest first, with optional caller override.
    pj: dict[str, Any] = dict(embedded_manifest) if embedded_manifest is not None else {}
    if isinstance(sidecar_json, dict):
        pj.update(sidecar_json)
    elif isinstance(sidecar_json, (str, Path)):
        pj.update(json.loads(Path(sidecar_json).read_text(encoding="utf-8")))
    elif embedded_manifest is None and gguf_path is not None:
        auto_json = _sidecar_json_path(gguf_path)
        if auto_json.is_file():
            pj = json.loads(auto_json.read_text(encoding="utf-8"))

    # Validate GGUF header metadata.
    gen_arch = gf.get_str("general.architecture")
    if gen_arch != "controlvector":
        raise ValueError(
            f"control vector {lbl}: general.architecture is {gen_arch!r}, expected 'controlvector'"
        )
    model_hint = gf.get_str("controlvector.model_hint") or pj.get("arch", "")
    if arch and model_hint and model_hint != arch:
        raise ValueError(
            f"control vector {lbl}: architecture mismatch (file={model_hint!r}, model={arch!r})"
        )

    # Parse mode.
    raw_mode = pj.get("mode", "project")
    try:
        mode = CvecMode(raw_mode)
    except ValueError as exc:
        raise ValueError(
            f"control vector {lbl}: unsupported mode {raw_mode!r}; expected 'project', 'add', or 'cast'"
        ) from exc

    tune = tune or CvecTune()

    # Infer hc_streams / n_embd / n_model_layers if caller did not supply them.
    inferred_hc = n_hc if n_hc is not None else int(pj.get("hc_streams", 1))
    hc_max = max(1, int(inferred_hc))

    if mode == CvecMode.CAST:
        return _load_cast(
            gf=gf,
            pj=pj,
            lbl=lbl,
            n_embd=n_embd,
            n_model_layers=n_model_layers,
            hc_max=hc_max,
            model_hint=model_hint,
            tune=tune,
            device=device,
        )

    return _load_project_or_add(
        gf=gf,
        pj=pj,
        lbl=lbl,
        mode=mode,
        n_embd=n_embd,
        n_model_layers=n_model_layers,
        hc_max=hc_max,
        model_hint=model_hint,
        tune=tune,
        device=device,
    )


def _load_cast(
    *,
    gf: GgufFile | HatsFile,
    pj: dict[str, Any],
    lbl: str,
    n_embd: int | None,
    n_model_layers: int | None,
    hc_max: int,
    model_hint: str,
    tune: CvecTune,
    device: torch.device | str,
) -> ControlVector:
    cj = pj.get("cast")
    if not isinstance(cj, dict):
        raise ValueError(f"control vector {lbl}: mode 'cast' requires a 'cast' object in JSON")

    kv_per_stream = bool(gf.kv.get("controlvector.per_stream", 0))

    t_mu = gf.tensor("router.mu")
    t_w = gf.tensor("router.w")
    if t_mu is None or t_w is None:
        raise ValueError(f"control vector {lbl}: CAST package missing router.mu or router.w")
    if t_mu.ggml_type != GGML_TYPE_F32 or t_w.ggml_type != GGML_TYPE_F32:
        raise ValueError(f"control vector {lbl}: router.mu and router.w must be F32")

    R = int(cj.get("n_routes", 0))
    E = int(cj.get("n_experts", 0))
    rl = int(cj.get("router_layer", -1))
    if not (1 <= R <= K_CAST_MAX_ROUTES):
        raise ValueError(f"control vector {lbl}: cast.n_routes={R} out of 1..{K_CAST_MAX_ROUTES}")
    if not (1 <= E <= K_CAST_MAX_EXPERTS):
        raise ValueError(f"control vector {lbl}: cast.n_experts={E} out of 1..{K_CAST_MAX_EXPERTS}")

    # Auto-detect stream-averaged router ([D], [D, R]) vs Code-000 full-stream router
    # ([D, hc] / [hc*D], [D, hc*R] / [hc*D, R]).
    if t_mu.n_dims == 2:
        D = int(t_mu.ne[0]) if n_embd is None else int(n_embd)
        if t_mu.ne[0] != D or t_mu.ne[1] < 2:
            raise ValueError(
                f"control vector {lbl}: 2D router.mu must be F32 [{D}, hc] with hc >= 2"
            )
        mu_streams = int(t_mu.ne[1])
        if hc_max > 1 and mu_streams != hc_max:
            raise ValueError(
                f"control vector {lbl}: router.mu streams {mu_streams} != hc={hc_max}"
            )
        hc_max = mu_streams
        mu_full = True
    elif t_mu.n_dims == 1:
        if n_embd is not None:
            D = int(n_embd)
            if t_mu.ne[0] == D:
                mu_full = False
            elif t_mu.ne[0] % D == 0 and (t_mu.ne[0] // D) > 1:
                mu_streams = int(t_mu.ne[0] // D)
                if hc_max > 1 and mu_streams != hc_max:
                    raise ValueError(
                        f"control vector {lbl}: router.mu width {t_mu.ne[0]} != {D} or {hc_max * D}"
                    )
                hc_max = mu_streams
                mu_full = True
            else:
                raise ValueError(
                    f"control vector {lbl}: router.mu width {t_mu.ne[0]} != {D}"
                    + (f" or {hc_max * D}" if hc_max > 1 else "")
                )
        else:
            # Infer D from 1D router.mu; detect flat full-stream if direction/router.w reveal hc
            D = int(t_mu.ne[0])
            mu_full = False
    else:
        raise ValueError(
            f"control vector {lbl}: router.mu must be F32 [n_embd], [n_embd, hc], or [hc * n_embd]"
        )

    w_avg = t_w.n_dims == 2 and t_w.ne[0] == D and t_w.ne[1] == R
    w_full_c0 = (
        hc_max > 1 and t_w.n_dims == 2 and t_w.ne[0] == D and t_w.ne[1] == hc_max * R
    )
    w_full_flat = (
        hc_max > 1 and t_w.n_dims == 2 and t_w.ne[0] == hc_max * D and t_w.ne[1] == R
    )
    if not (w_avg or w_full_c0 or w_full_flat):
        raise ValueError(
            f"control vector {lbl}: router.w must be F32 [{D}, {R}]"
            + (
                f", [{D}, {hc_max * R}], or [{hc_max * D}, {R}]"
                if hc_max > 1
                else ""
            )
        )
    w_full = w_full_c0 or w_full_flat
    if mu_full != w_full:
        raise ValueError(
            f"control vector {lbl}: router.mu and router.w must both be stream-averaged or both full-stream"
        )
    router_full_stream = mu_full
    router_streams = hc_max if router_full_stream else 1
    router_w_dim = hc_max * D if router_full_stream else D

    router_mu_np = gf.read_numpy_f32(t_mu).reshape(router_w_dim)
    router_w_np = gf.read_numpy_f32(t_w).reshape(R, router_w_dim)
    if not np.all(np.isfinite(router_mu_np)):
        raise ValueError(f"control vector {lbl}: non-finite value in router.mu")
    if not np.all(np.isfinite(router_w_np)):
        raise ValueError(f"control vector {lbl}: non-finite value in router.w")

    router_bias_list = cj.get("router_bias", [])
    if len(router_bias_list) != R:
        raise ValueError(f"control vector {lbl}: cast.router_bias length != {R}")
    rmap_rows = cj.get("route_map", [])
    if len(rmap_rows) != R or any(not isinstance(row, list) or len(row) != 3 for row in rmap_rows):
        raise ValueError(f"control vector {lbl}: cast.route_map must be [{R}][3]")
    rmap_np = np.asarray(rmap_rows, dtype=np.int32)
    if np.any((rmap_np < -1) | (rmap_np >= E)):
        raise ValueError(f"control vector {lbl}: cast.route_map expert index out of range")

    # Scan direction.<l>, target_proj.<l>, gate.dir.<l>, and optional embedded refusal.dir.<l>
    dir_layers: dict[int, Any] = {}
    tp_layers: dict[int, Any] = {}
    gd_layers: dict[int, Any] = {}
    ref_dir_layers: dict[int, Any] = {}
    token_gates_json = cj.get("token_gates", [])
    if not isinstance(token_gates_json, list) or len(token_gates_json) > K_CAST_MAX_TOKEN_GATES:
        raise ValueError(
            f"control vector {lbl}: cast.token_gates must have <= {K_CAST_MAX_TOKEN_GATES} entries"
        )
    K_gates = len(token_gates_json)

    cast_w = 0
    max_seen_layer = rl
    for t in gf.tensor_list:
        if t.name in (
            "router.mu",
            "router.w",
            "router.ood_basis",
            "router.ood_whiten",
            "router.ood_inv_std",
            "gate.w",
            "gate.b",
            "refusal.condition.w",
            "refusal.condition.mu",
        ):
            continue
        if t.name.startswith("refusal.dir."):
            layer = int(t.name[12:])
            if t.ggml_type != GGML_TYPE_F32:
                raise ValueError(f"control vector {lbl}: {t.name} must be F32")
            ref_dir_layers[layer] = t
            max_seen_layer = max(max_seen_layer, layer)
            continue
        if t.name.startswith("target_proj."):
            layer = int(t.name[12:])
            if t.ggml_type != GGML_TYPE_F32:
                raise ValueError(f"control vector {lbl}: {t.name} must be F32")
            tp_layers[layer] = t
            max_seen_layer = max(max_seen_layer, layer)
            continue
        if t.name.startswith("gate.dir."):
            if K_gates <= 0:
                raise ValueError(f"control vector {lbl}: {t.name} requires cast.token_gates")
            layer = int(t.name[9:])
            if t.ggml_type != GGML_TYPE_F32:
                raise ValueError(f"control vector {lbl}: {t.name} must be F32")
            gd_layers[layer] = t
            max_seen_layer = max(max_seen_layer, layer)
            continue
        if not t.name.startswith("direction."):
            raise ValueError(f"control vector {lbl}: unexpected tensor '{t.name}'")
        layer = int(t.name[10:])
        if t.ggml_type != GGML_TYPE_F32 or t.n_dims != 2:
            raise ValueError(
                f"control vector {lbl}: {t.name} must be 2D F32 [width, {E}] or [{D}, hc*{E}]"
            )
        if t.ne[1] == E and t.ne[0] % D == 0:
            t_streams = int(t.ne[0] // D)
            eff_w = int(t.ne[0])
        elif t.ne[0] == D and t.ne[1] % E == 0 and (t.ne[1] // E) > 1:
            # Code-000 per-stream CAST layout: [n_embd, hc * E] (identical flat memory to [hc*n_embd, E])
            t_streams = int(t.ne[1] // E)
            eff_w = t_streams * D
        else:
            raise ValueError(
                f"control vector {lbl}: {t.name} shape {list(t.ne)} incompatible with D={D}, E={E}"
            )
        if t_streams > 1 and hc_max == 1:
            hc_max = t_streams
        if eff_w != D and eff_w != hc_max * D:
            raise ValueError(
                f"control vector {lbl}: {t.name} width {eff_w} != {D} or {hc_max * D}"
            )
        if cast_w == 0:
            cast_w = eff_w
        elif eff_w != cast_w:
            raise ValueError(f"control vector {lbl}: {t.name} mixes broadcast and per-stream width")
        dir_layers[layer] = t
        max_seen_layer = max(max_seen_layer, layer)

    if not dir_layers:
        raise ValueError(f"control vector {lbl}: no direction.<l> tensors")
    if kv_per_stream and hc_max > 1 and cast_w == D:
        raise ValueError(
            f"control vector {lbl}: controlvector.per_stream=1 requires per-stream direction.<l>"
        )

    cast_streams = 1 if cast_w == D else hc_max
    dir_first, dir_last = min(dir_layers), max(dir_layers)
    lr = pj.get("layer_range")
    if isinstance(lr, list) and len(lr) == 2:
        first, last = int(lr[0]), int(lr[1])
    else:
        first, last = dir_first, dir_last
    if tune.first is not None:
        first = int(tune.first)
    if tune.last is not None:
        last = int(tune.last)

    n_layers = (
        int(n_model_layers)
        if n_model_layers is not None
        else max(max_seen_layer, last, rl) + 1
    )
    if rl < 1 or rl >= n_layers:
        raise ValueError(f"control vector {lbl}: cast.router_layer={rl} outside 1..{n_layers - 1}")
    if first < 1 or last < first or last >= n_layers:
        raise ValueError(f"control vector {lbl}: invalid CAST layer_range [{first}, {last}]")

    scale = float(tune.strength) if tune.strength is not None else float(pj.get("scale", 1.0))
    if scale == 0.0 or not math.isfinite(scale):
        raise ValueError(f"control vector {lbl}: invalid CAST scale {scale}")

    # OOD basis
    t_ood = gf.tensor("router.ood_basis")
    ood_raw_tau = float(cj.get("ood_max_dist", cj.get("ood_tau", 0.0)))
    ood_tau = max(0.0, ood_raw_tau) if math.isfinite(ood_raw_tau) else 0.0
    ood_raw_rank = 0
    ood_pad_rank = 0
    ood_basis_t: torch.Tensor | None = None
    if t_ood is not None:
        if t_ood.ggml_type not in (GGML_TYPE_F32, GGML_TYPE_F16) or t_ood.n_dims != 2:
            raise ValueError(f"control vector {lbl}: router.ood_basis must be F32/F16 2D")
        parsed_ood_rank = 0
        if t_ood.ne[0] == router_w_dim and 1 <= t_ood.ne[1] <= K_CAST_MAX_OOD_RANK:
            parsed_ood_rank = int(t_ood.ne[1])
        elif (
            router_full_stream
            and t_ood.ne[0] == D
            and t_ood.ne[1] >= hc_max
            and (t_ood.ne[1] % hc_max) == 0
            and (t_ood.ne[1] // hc_max) <= K_CAST_MAX_OOD_RANK
        ):
            parsed_ood_rank = int(t_ood.ne[1] // hc_max)
        if parsed_ood_rank <= 0:
            raise ValueError(
                f"control vector {lbl}: router.ood_basis must be [{router_w_dim}, 1..{K_CAST_MAX_OOD_RANK}]"
            )
        if ood_tau > 0.0:
            ood_raw_rank = parsed_ood_rank
            ood_pad_rank = cast_ood_rank_to_bucket(ood_raw_rank)
            ood_basis_t = gf.read_torch_f32(t_ood).reshape(ood_raw_rank, router_w_dim)

    # Optional diagonal OOD whitening (`router.ood_whiten` / `router.ood_inv_std`)
    t_ood_wh = gf.tensor("router.ood_whiten") or gf.tensor("router.ood_inv_std")
    ood_whiten_t: torch.Tensor | None = None
    ood_whiten_mode = str(cj.get("ood_whiten_mode", "diag_inv_std" if t_ood_wh is not None else "none"))
    if t_ood_wh is not None:
        if t_ood_wh.ggml_type != GGML_TYPE_F32:
            raise ValueError(f"control vector {lbl}: {t_ood_wh.name} must be F32")
        wh_ok = (t_ood_wh.n_dims == 1 and t_ood_wh.ne[0] == router_w_dim) or (
            router_full_stream and t_ood_wh.n_dims == 2 and t_ood_wh.ne == (D, hc_max)
        )
        if not wh_ok:
            raise ValueError(
                f"control vector {lbl}: {t_ood_wh.name} shape {list(t_ood_wh.ne)} incompatible with router_w={router_w_dim}"
            )
        wh_np = gf.read_numpy_f32(t_ood_wh).reshape(router_w_dim)
        if not np.all(np.isfinite(wh_np)) or np.any(wh_np <= 0.0):
            raise ValueError(f"control vector {lbl}: {t_ood_wh.name} must be strictly finite and > 0")
        ood_whiten_t = torch.from_numpy(wh_np)

    raw_ttc_rn = cj.get("ttc_route_n")
    ttc_route_n_tuple: tuple[int, ...] | None = None
    if isinstance(raw_ttc_rn, list) and len(raw_ttc_rn) == R:
        ttc_route_n_tuple = tuple(int(x) for x in raw_ttc_rn)

    raw_ttc_rm = cj.get("ttc_route_mode")
    ttc_route_mode_tuple: tuple[str, ...] | None = None
    if raw_ttc_rm is not None:
        if not isinstance(raw_ttc_rm, list) or len(raw_ttc_rm) != R:
            raise ValueError(f"control vector {lbl}: cast.ttc_route_mode must be a list of length {R}")
        _valid_rm = {
            "": "auto",
            "auto": "auto",
            "off": "off",
            "math": "math",
            "general": "general",
            "patch": "patch",
            "pick_patch": "patch",
            "pick-patch": "patch",
            "refine": "refine",
            "synthesize": "refine",
            "synth": "refine",
        }
        parsed_rm: list[str] = []
        for idx_m, entry_m in enumerate(raw_ttc_rm):
            if entry_m is None:
                parsed_rm.append("auto")
                continue
            if not isinstance(entry_m, str):
                raise ValueError(
                    f"control vector {lbl}: cast.ttc_route_mode[{idx_m}] must be a string"
                )
            key_m = entry_m.strip().lower()
            if key_m not in _valid_rm:
                raise ValueError(
                    f"control vector {lbl}: cast.ttc_route_mode[{idx_m}] invalid mode {entry_m!r}"
                )
            parsed_rm.append(_valid_rm[key_m])
        ttc_route_mode_tuple = tuple(parsed_rm)

    # Token gates
    has_gate_dirs = len(gd_layers) > 0
    E_total = E
    gates: list[CastTokenGateConfig] = []
    gate_w_t: torch.Tensor | None = None
    expert_names = [str(x) for x in cj.get("expert_names", [])]
    route_names = [str(x) for x in cj.get("route_names", [])]

    if K_gates > 0:
        t_gw = gf.tensor("gate.w")
        t_gb = gf.tensor("gate.b")
        if t_gw is None:
            raise ValueError(f"control vector {lbl}: cast.token_gates requires tensor gate.w")
        gw_ok = (t_gw.n_dims == 2 and t_gw.ne[0] == D and t_gw.ne[1] == K_gates) or (
            t_gw.n_dims == 1 and K_gates == 1 and t_gw.ne[0] == D
        )
        if t_gw.ggml_type not in (GGML_TYPE_F32, GGML_TYPE_F16) or not gw_ok:
            raise ValueError(f"control vector {lbl}: gate.w must be F32/F16 [{D}, {K_gates}]")
        gb_arr: np.ndarray | None = None
        if t_gb is not None:
            if t_gb.ggml_type != GGML_TYPE_F32 or t_gb.n_dims != 1 or t_gb.ne[0] != K_gates:
                raise ValueError(f"control vector {lbl}: gate.b must be F32 [{K_gates}]")
            gb_arr = gf.read_numpy_f32(t_gb)

        if has_gate_dirs:
            if E + K_gates > K_CAST_MAX_EXPERTS:
                raise ValueError(
                    f"control vector {lbl}: n_experts + n_gates exceeds {K_CAST_MAX_EXPERTS}"
                )
            E_total = E + K_gates

        gw_np = gf.read_numpy_f32(t_gw).reshape(K_gates, D)
        gate_w_t = torch.from_numpy(gw_np.copy())

        for k, gj in enumerate(token_gates_json):
            if not isinstance(gj, dict):
                raise ValueError(f"control vector {lbl}: token_gates[{k}] must be an object")
            eidx_raw = gj.get("expert_idx", -1)
            if isinstance(eidx_raw, str):
                if eidx_raw in expert_names[:E]:
                    eidx = expert_names[:E].index(eidx_raw)
                else:
                    raise ValueError(
                        f"control vector {lbl}: token_gates[{k}] unknown expert {eidx_raw!r}"
                    )
            else:
                eidx = int(eidx_raw)
            if eidx < 0 and has_gate_dirs:
                eidx = E + k
            if eidx < -1 or eidx >= E_total:
                raise ValueError(f"control vector {lbl}: token_gates[{k}] expert_idx out of range")
            gamma = float(gj.get("gamma", gj.get("decay", 0.9)))
            i_max = float(gj.get("i_max", 4.0))
            u_max = float(gj.get("u_max", 2.0))
            if not (0.0 <= gamma <= 1.0) or i_max < 0.0 or u_max < 0.0:
                raise ValueError(f"control vector {lbl}: token_gates[{k}] invalid PID bounds")
            bias_val = float(gb_arr[k]) if gb_arr is not None else float(gj.get("bias", 0.0))
            gates.append(
                CastTokenGateConfig(
                    name=str(gj.get("name", f"gate_{k}")),
                    kp=float(gj.get("kp", 0.0)),
                    ki=float(gj.get("ki", 0.0)),
                    kd=float(gj.get("kd", 0.0)),
                    gamma=gamma,
                    i_max=i_max,
                    u_max=u_max,
                    threshold=float(gj.get("threshold", gj.get("thresh", 0.0))),
                    bias=bias_val,
                    phase_mask=int(gj.get("phase_mask", 0x7C)) & 0xFF,
                    expert_idx=eidx,
                    inject_mode=parse_inject_mode(gj.get("inject_mode", 0)),
                    target_proj=float(gj.get("target_proj", 0.0)),
                )
            )

    # Steering geometry
    default_im = parse_inject_mode(cj.get("inject_mode", 0))
    expert_modes = [default_im] * E_total
    if "expert_inject_mode" in cj:
        eim_raw = cj["expert_inject_mode"]
        if not isinstance(eim_raw, list) or len(eim_raw) != E:
            raise ValueError(f"control vector {lbl}: cast.expert_inject_mode length != {E}")
        for e in range(E):
            expert_modes[e] = parse_inject_mode(eim_raw[e])
    has_steer_geom = any(expert_modes[e] != INJECT_ADDITIVE for e in range(E))

    # Expert direction tensor [n_layers, E_total, cast_w], pre-scaled by `scale`.
    dir_data_np = np.zeros((n_layers, E_total, cast_w), dtype=np.float32)
    for l in range(first, last + 1):
        t = dir_layers.get(l)
        if t is None:
            raise ValueError(f"control vector {lbl}: missing direction.{l}")
        arr = gf.read_numpy_f32(t).reshape(E, cast_w)  # [E, cast_w]
        dir_data_np[l, :E, :] = arr * np.float32(scale)
        if has_gate_dirs and l in gd_layers:
            tg = gd_layers[l]
            tg_eff_w = (
                hc_max * D
                if (hc_max > 1 and tg.n_dims == 2 and tg.ne[0] == D and tg.ne[1] == hc_max * K_gates)
                else int(tg.ne[0])
            )
            if tg_eff_w != cast_w:
                raise ValueError(f"control vector {lbl}: gate.dir.{l} width mismatch")
            garr = gf.read_numpy_f32(tg).reshape(K_gates, cast_w)
            dir_data_np[l, E : E + K_gates, :] = garr * np.float32(scale)

    # Target projections [n_layers, E_total, cast_streams] when steering geometry is active.
    target_proj_t: torch.Tensor | None = None
    if has_steer_geom:
        tp_np = np.zeros((n_layers, E_total, cast_streams), dtype=np.float32)
        tp_json = cj.get("target_proj")
        if isinstance(tp_json, (int, float)) and not isinstance(tp_json, bool):
            tp_np[:, :E, :] = np.float32(tp_json)
        elif isinstance(tp_json, list):
            if len(tp_json) != E:
                raise ValueError(f"control vector {lbl}: cast.target_proj length != {E}")
            for e in range(E):
                tp_np[:, e, :] = np.float32(tp_json[e])
        for l, tp_info in tp_layers.items():
            if not (0 <= l < n_layers):
                raise ValueError(f"control vector {lbl}: target_proj.{l} outside layers")
            tarr = gf.read_numpy_f32(tp_info)
            if tp_info.n_dims == 1 or tp_info.ne[0] == 1:
                flat = tarr.reshape(E)
                tp_np[l, :E, :] = flat[:, None]
            elif tp_info.ne[0] == cast_streams:
                # GGML ne=[cast_streams, E] -> c_shape=(E, cast_streams)
                tp_np[l, :E, :] = tarr.reshape(E, cast_streams)
            else:
                raise ValueError(f"control vector {lbl}: target_proj.{l} stream count mismatch")
        target_proj_t = torch.from_numpy(tp_np)

    think_after = max(0, int(cj.get("think_after", 24)))
    ramp_start = max(0, int(cj.get("think_ramp_start", think_after)))
    ramp_end = max(ramp_start, int(cj.get("think_ramp_end", ramp_start)))
    prefill_out_boost = float(cj.get("prefill_out_boost", 1.0))
    if not math.isfinite(prefill_out_boost) or not (0.0 < prefill_out_boost <= 4.0):
        raise ValueError(f"control vector {lbl}: cast.prefill_out_boost must be in (0, 4]")
    min_margin = float(cj.get("min_margin", 0.0))
    soft_margin = max(0.0, float(cj.get("soft_margin", 0.0)))
    top2_min_score = max(0.0, float(cj.get("top2_min_score", 0.0)))

    compat_mask = _compute_compat_mask(
        n_routes=R,
        n_base_experts=E,
        route_names=route_names,
        route_map_np=rmap_np,
        dir_data_np=dir_data_np,
        first=first,
        last=last,
        top2_min_score=top2_min_score,
        explicit_compat=cj.get("top2_compat") if "top2_compat" in cj else None,
    )

    # Stage-2 Zero-KV `</think>` sampler exit config (1-to-1 with Radiance 1ea54785 & PR #772)
    def _parse_think_exit_obj(
        te_obj: Any,
        pfx: str,
        base_cfg: CastThinkExitConfig,
        base_pid_full_set: bool,
    ) -> tuple[CastThinkExitConfig, bool]:
        if not isinstance(te_obj, dict):
            raise ValueError(f"control vector {lbl}: {pfx} must be a JSON object")
        cfg = CastThinkExitConfig(
            enabled=base_cfg.enabled,
            think_open_token=base_cfg.think_open_token,
            think_close_token=base_cfg.think_close_token,
            think_open_seq=base_cfg.think_open_seq,
            think_close_seq=base_cfg.think_close_seq,
            min_think_tokens=base_cfg.min_think_tokens,
            pid_gate_index=base_cfg.pid_gate_index,
            pid_threshold=base_cfg.pid_threshold,
            pid_full=base_cfg.pid_full,
            max_think_tokens=base_cfg.max_think_tokens,
            reserve_output_tokens=base_cfg.reserve_output_tokens,
            ramp_tokens=base_cfg.ramp_tokens,
            bias_start=base_cfg.bias_start,
            bias_max=base_cfg.bias_max,
        )
        if "enabled" in te_obj and te_obj["enabled"] is not None:
            if not isinstance(te_obj["enabled"], bool):
                raise ValueError(f"control vector {lbl}: {pfx}.enabled must be boolean")
            cfg.enabled = te_obj["enabled"]

        def _read_te_int(k1: str, k2: str | None, lo: int, hi: int, default: int) -> int:
            raw = te_obj.get(k1)
            if raw is None and k2 is not None:
                raw = te_obj.get(k2)
            if raw is None:
                return default
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"control vector {lbl}: {pfx}.{k1} must be an integer")
            if not (lo <= raw <= hi):
                raise ValueError(f"control vector {lbl}: {pfx}.{k1} out of range")
            return int(raw)

        def _read_te_opt_int(k1: str, k2: str | None, lo: int, hi: int) -> tuple[int | None, bool]:
            raw = te_obj.get(k1)
            if raw is None and k2 is not None:
                raw = te_obj.get(k2)
            if raw is None:
                return None, False
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"control vector {lbl}: {pfx}.{k1} must be an integer")
            if not (lo <= raw <= hi):
                raise ValueError(f"control vector {lbl}: {pfx}.{k1} out of range")
            return int(raw), True

        def _read_te_seq(key: str) -> tuple[tuple[int, ...] | None, bool]:
            if key not in te_obj or te_obj[key] is None:
                return None, False
            raw = te_obj[key]
            if not isinstance(raw, list) or len(raw) > K_CAST_THINK_MAX_SEQ:
                raise ValueError(
                    f"control vector {lbl}: {pfx}.{key} must be a list of <= {K_CAST_THINK_MAX_SEQ} token IDs"
                )
            out_ids: list[int] = []
            for item in raw:
                if isinstance(item, bool) or not isinstance(item, int) or not (0 <= item <= 10_000_000):
                    raise ValueError(
                        f"control vector {lbl}: {pfx}.{key} entries must be non-negative integers"
                    )
                out_ids.append(int(item))
            return tuple(out_ids), True

        def _read_te_flt(
            k1: str, k2: str | None, lo: float, hi: float, default: float
        ) -> tuple[float, bool]:
            raw = te_obj.get(k1)
            if raw is None and k2 is not None:
                raw = te_obj.get(k2)
            if raw is None:
                return default, False
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"control vector {lbl}: {pfx}.{k1} must be a number")
            val = float(raw)
            if not math.isfinite(val) or not (lo <= val <= hi):
                raise ValueError(f"control vector {lbl}: {pfx}.{k1} out of range")
            return val, True

        # Radiance dd18eef6: setting think_open_token=-1 / think_close_token=-1 in an effort
        # override MUST clear any inherited explicit token sequence so auto-resolution applies!
        open_tok_val, open_tok_set = _read_te_opt_int(
            "think_open_token", "think_open_token_id", -1, 10_000_000
        )
        if open_tok_set and open_tok_val is not None:
            cfg.think_open_token = open_tok_val
            cfg.think_open_seq = (open_tok_val,) if open_tok_val >= 0 else ()

        close_tok_val, close_tok_set = _read_te_opt_int(
            "think_close_token", "think_close_token_id", -1, 10_000_000
        )
        if close_tok_set and close_tok_val is not None:
            cfg.think_close_token = close_tok_val
            cfg.think_close_seq = (close_tok_val,) if close_tok_val >= 0 else ()

        open_seq_val, open_seq_set = _read_te_seq("think_open_tokens")
        if open_seq_set and open_seq_val is not None:
            cfg.think_open_seq = open_seq_val
            cfg.think_open_token = open_seq_val[0] if len(open_seq_val) == 1 else -1

        close_seq_val, close_seq_set = _read_te_seq("think_close_tokens")
        if close_seq_set and close_seq_val is not None:
            cfg.think_close_seq = close_seq_val
            cfg.think_close_token = close_seq_val[0] if len(close_seq_val) == 1 else -1

        cfg.min_think_tokens = _read_te_int(
            "min_think_tokens", None, 0, 1_048_576, cfg.min_think_tokens
        )
        cfg.pid_gate_index = _read_te_int(
            "pid_gate_index", None, -1, K_CAST_MAX_TOKEN_GATES - 1, cfg.pid_gate_index
        )
        cfg.pid_threshold, _ = _read_te_flt(
            "pid_threshold", "pid_u_threshold", 0.0, 100.0, cfg.pid_threshold
        )
        cfg.pid_full, local_pid_full_set = _read_te_flt(
            "pid_full", None, 0.0, 100.0, cfg.pid_full
        )
        cfg.max_think_tokens = _read_te_int(
            "max_think_tokens", "soft_think_budget", 0, 1_048_576, cfg.max_think_tokens
        )
        cfg.reserve_output_tokens = _read_te_int(
            "reserve_output_tokens", None, 0, 1_048_576, cfg.reserve_output_tokens
        )
        cfg.ramp_tokens = _read_te_int(
            "ramp_tokens", None, 1, 1_048_576, cfg.ramp_tokens
        )
        cfg.bias_start, _ = _read_te_flt(
            "bias_start", "base_boost", 0.0, 100.0, cfg.bias_start
        )
        cfg.bias_max, _ = _read_te_flt(
            "bias_max", "max_boost", 0.0, 100.0, cfg.bias_max
        )
        if cfg.bias_max < cfg.bias_start:
            raise ValueError(f"control vector {lbl}: {pfx}.bias_max must be >= bias_start")
        return cfg, (base_pid_full_set or local_pid_full_set)

    def _finalize_think_exit(cfg: CastThinkExitConfig, pid_full_set: bool) -> CastThinkExitConfig:
        if not pid_full_set and 0 <= cfg.pid_gate_index < len(gates):
            g_umax = gates[cfg.pid_gate_index].u_max
            if math.isfinite(g_umax) and g_umax > cfg.pid_threshold:
                cfg.pid_full = g_umax
        return cfg.sanitize()

    think_exit = CastThinkExitConfig()
    base_pid_full_set = False
    if "think_exit" in cj and cj["think_exit"] is not None:
        think_exit, base_pid_full_set = _parse_think_exit_obj(
            cj["think_exit"], "cast.think_exit", think_exit, False
        )

    think_exit_by_effort: dict[str, CastThinkExitConfig] = {}
    if "think_exit_by_effort" in cj and cj["think_exit_by_effort"] is not None:
        tebe = cj["think_exit_by_effort"]
        if not isinstance(tebe, dict):
            raise ValueError(
                f"control vector {lbl}: cast.think_exit_by_effort must be a JSON object"
            )
        for raw_key, eff_obj in tebe.items():
            ek = str(raw_key).strip().lower()
            if ek not in ("low", "medium", "high", "xhigh"):
                raise ValueError(
                    f"control vector {lbl}: cast.think_exit_by_effort key '{raw_key}' "
                    "must be one of low, medium, high, xhigh"
                )
            eff_cfg, eff_pid_full_set = _parse_think_exit_obj(
                eff_obj, f"cast.think_exit_by_effort.{ek}", think_exit, base_pid_full_set
            )
            think_exit_by_effort[ek] = _finalize_think_exit(eff_cfg, eff_pid_full_set)

    think_exit = _finalize_think_exit(think_exit, base_pid_full_set)

    raw_suppress_tools = cj.get("suppress_steer_on_tools", False)
    if not isinstance(raw_suppress_tools, bool):
        raise ValueError(
            f"control vector {lbl}: cast.suppress_steer_on_tools must be a boolean"
        )
    raw_suspend_fences = cj.get("suspend_in_code_fences", False)
    if not isinstance(raw_suspend_fences, bool):
        raise ValueError(
            f"control vector {lbl}: cast.suspend_in_code_fences must be a boolean"
        )
    post_tool_token = int(cj.get("post_tool_token", -1))
    if post_tool_token >= 0 and raw_suppress_tools:
        logger.warning(
            "control vector %s: cast.post_tool_token (%d) is configured while "
            "cast.suppress_steer_on_tools is true (Guard 1 suppresses CAST routing on "
            "tool-history turns); set cast.suppress_steer_on_tools=false to enable "
            "post_tool_token rerouting",
            lbl,
            post_tool_token,
        )

    bundle = CastBundle(
        router_layer=rl,
        n_routes=R,
        n_experts=E_total,
        n_base_experts=E,
        dir_streams=cast_streams,
        router_streams=router_streams,
        router_full_stream=router_full_stream,
        first=first,
        last=last,
        think_after=think_after,
        think_ramp_start=ramp_start,
        think_ramp_end=ramp_end,
        prefill_out_boost=prefill_out_boost,
        reroute_on_think_close=bool(cj.get("reroute_on_think_close", False)),
        per_token_route=bool(cj.get("per_token_route", False)),
        suppress_steer_on_tools=raw_suppress_tools,
        suspend_in_code_fences=raw_suspend_fences,
        min_margin=min_margin,
        soft_margin=soft_margin,
        top2_min_score=top2_min_score,
        route_names=route_names,
        expert_names=expert_names,
        router_mu=torch.from_numpy(router_mu_np.copy()),  # [router_w_dim]
        router_w=torch.from_numpy(router_w_np.copy()),  # [R, router_w_dim]
        router_bias=torch.tensor(router_bias_list, dtype=torch.float32),  # [R]
        compat_mask=compat_mask,
        route_map=torch.from_numpy(rmap_np.copy()),  # [R, 3]
        dir_data=torch.from_numpy(dir_data_np),  # [n_layers, E_total, cast_w]
        has_steer_geom=has_steer_geom,
        expert_inject_mode=expert_modes,
        target_proj=target_proj_t,
        ood_rank=ood_pad_rank,
        ood_raw_rank=ood_raw_rank,
        ood_max_dist=ood_tau if ood_pad_rank > 0 else 0.0,
        ood_basis=ood_basis_t,
        ood_whiten=ood_whiten_t,
        ood_whiten_mode=ood_whiten_mode,
        ttc_route_n=ttc_route_n_tuple,
        ttc_route_mode=ttc_route_mode_tuple,
        post_tool_token=post_tool_token,
        gates=gates,
        gate_w=gate_w_t,
        think_exit=think_exit,
        think_exit_by_effort=think_exit_by_effort,
    )

    scales = torch.zeros(n_layers, dtype=torch.float32)
    norms = torch.zeros(n_layers, dtype=torch.float32)
    scales[first : last + 1] = 1.0
    norms[first : last + 1] = 1.0

    # Optional built-in single-file conditional auto_refusal projection
    embedded_ref_cv: ControlVector | None = None
    auto_ref_cfg = pj.get("auto_refusal")
    if isinstance(auto_ref_cfg, dict) and bool(auto_ref_cfg.get("enabled", False)):
        ref_cond_layer = int(auto_ref_cfg.get("condition_layer", rl))
        ref_tau = float(auto_ref_cfg.get("threshold", 0.20))
        ref_inv = bool(auto_ref_cfg.get("invert", False))
        ref_scale = float(auto_ref_cfg.get("scale", 1.0))
        ref_first = int(auto_ref_cfg.get("first_layer", first))
        ref_last = int(auto_ref_cfg.get("last_layer", last))
        ref_has_mu = bool(auto_ref_cfg.get("has_mu", gf.tensor("refusal.condition.mu") is not None))
        if ref_cond_layer < 1 or ref_cond_layer >= n_layers:
            raise ValueError(
                f"control vector {lbl}: auto_refusal.condition_layer={ref_cond_layer} outside 1..{n_layers - 1}"
            )
        if ref_first < 1 or ref_last < ref_first or ref_last >= n_layers:
            raise ValueError(
                f"control vector {lbl}: invalid auto_refusal layer range [{ref_first}, {ref_last}]"
            )
        t_rcw = gf.tensor("refusal.condition.w")
        if t_rcw is None or t_rcw.ggml_type != GGML_TYPE_F32 or t_rcw.n_dims != 1 or t_rcw.ne[0] != D:
            raise ValueError(
                f"control vector {lbl}: auto_refusal requires F32 1D refusal.condition.w [{D}]"
            )
        raw_rcw = gf.read_numpy_f32(t_rcw).reshape(D)
        raw_rcmu: np.ndarray | None = None
        if ref_has_mu:
            t_rcmu = gf.tensor("refusal.condition.mu")
            if t_rcmu is None or t_rcmu.ggml_type != GGML_TYPE_F32 or t_rcmu.n_dims != 1 or t_rcmu.ne[0] != D:
                raise ValueError(
                    f"control vector {lbl}: auto_refusal.has_mu=true requires F32 1D refusal.condition.mu [{D}]"
                )
            raw_rcmu = gf.read_numpy_f32(t_rcmu).reshape(D)

        ref_raw_dirs: dict[int, np.ndarray] = {}
        ref_streams = 1
        for rl_idx in range(ref_first, ref_last + 1):
            rt = ref_dir_layers.get(rl_idx)
            if rt is None:
                raise ValueError(
                    f"control vector {lbl}: auto_refusal missing refusal.dir.{rl_idx}"
                )
            rarr = gf.read_numpy_f32(rt).reshape(-1)
            if rarr.size == D:
                r_s = 1
            elif hc_max > 1 and rarr.size == hc_max * D:
                r_s = hc_max
            else:
                raise ValueError(
                    f"control vector {lbl}: refusal.dir.{rl_idx} size {rarr.size} != {D}"
                    + (f" or {hc_max * D}" if hc_max > 1 else "")
                )
            if rl_idx == ref_first:
                ref_streams = r_s
            elif r_s != ref_streams:
                raise ValueError(f"control vector {lbl}: refusal.dir.{rl_idx} mixes stream widths")
            ref_raw_dirs[rl_idx] = rarr

        embedded_ref_cv = _build_project_or_add_cv(
            raw_dirs=ref_raw_dirs,
            raw_cw=raw_rcw,
            raw_cmu=raw_rcmu,
            mode=CvecMode.PROJECT,
            n_embd=D,
            n_layers=n_layers,
            streams=ref_streams,
            hc_max=hc_max,
            first=ref_first,
            last=ref_last,
            scale=ref_scale,
            cond_layer=ref_cond_layer,
            cond_tau=ref_tau,
            cond_inv=ref_inv,
            lbl=f"{lbl}#auto_refusal",
            model_hint=model_hint,
            description="embedded auto_refusal",
        )

    cv = ControlVector(
        mode=CvecMode.CAST,
        n_embd=D,
        n_layers=n_layers,
        first=first,
        last=last,
        user_scale=scale,
        path=lbl,
        arch=model_hint,
        description=str(pj.get("description", "")),
        dir=torch.zeros((n_layers, D), dtype=torch.float32),
        scales=scales,
        norms=norms,
        dir_streams=1,
        n_dirs=len(dir_layers),
        cast=bundle,
        embedded_auto_refusal=embedded_ref_cv,
    )
    cv.salt = _compute_salt(cv)
    return cv.to(device)


def _load_project_or_add(
    *,
    gf: GgufFile | HatsFile,
    pj: dict[str, Any],
    lbl: str,
    mode: CvecMode,
    n_embd: int | None,
    n_model_layers: int | None,
    hc_max: int,
    model_hint: str,
    tune: CvecTune,
    device: torch.device | str,
) -> ControlVector:
    dir_tensors: dict[int, Any] = {}
    kv_per_stream = bool(gf.kv.get("controlvector.per_stream", 0))
    dir_tensors: dict[int, Any] = {}
    t_cond_w = None
    t_cond_mu = None
    dir_w = 0
    inferred_2d_d = 0
    inferred_2d_hc = 0

    for t in gf.tensor_list:
        if t.name == "condition.w":
            if t.n_dims != 1 or t.ggml_type != GGML_TYPE_F32:
                raise ValueError(f"control vector {lbl}: condition.w must be 1D F32")
            t_cond_w = t
            continue
        if t.name == "condition.mu":
            if t.n_dims != 1 or t.ggml_type != GGML_TYPE_F32:
                raise ValueError(f"control vector {lbl}: condition.mu must be 1D F32")
            t_cond_mu = t
            continue
        if not t.name.startswith("direction."):
            raise ValueError(f"control vector {lbl}: unexpected tensor '{t.name}'")
        layer = int(t.name[10:])
        if t.ggml_type != GGML_TYPE_F32:
            raise ValueError(f"control vector {lbl}: {t.name} must be F32")
        if t.n_dims == 1:
            eff_w = int(t.ne[0])
        elif t.n_dims == 2:
            if t.ne[1] == 1:
                eff_w = int(t.ne[0])
            elif n_embd is not None and hc_max > 1 and t.ne[0] == n_embd and t.ne[1] == hc_max:
                eff_w = int(t.ne[0] * t.ne[1])
                inferred_2d_d = int(t.ne[0])
                inferred_2d_hc = int(t.ne[1])
            elif n_embd is None and (hc_max == 1 or t.ne[1] == hc_max) and (kv_per_stream or hc_max > 1):
                eff_w = int(t.ne[0] * t.ne[1])
                inferred_2d_d = int(t.ne[0])
                inferred_2d_hc = int(t.ne[1])
            else:
                raise ValueError(
                    f"control vector {lbl}: {t.name} has multi-rank shape {list(t.ne)}; "
                    "ABI 46 loads one direction per slot (split multi-rank bases into stacked slots)"
                )
        else:
            raise ValueError(f"control vector {lbl}: {t.name} must be 1D F32 or 2D [n_embd, hc]")
        if dir_w == 0:
            dir_w = eff_w
        elif eff_w != dir_w:
            raise ValueError(
                f"control vector {lbl}: {t.name} width {eff_w} mismatches {dir_w}"
            )
        dir_tensors[layer] = t

    if not dir_tensors:
        raise ValueError(f"control vector {lbl}: file holds no direction.<l> tensors")

    if n_embd is not None:
        D = int(n_embd)
        if dir_w != D:
            if dir_w % D == 0 and (hc_max == 1 or dir_w == hc_max * D):
                hc_max = dir_w // D
            else:
                raise ValueError(
                    f"control vector {lbl}: direction width {dir_w} != {D} (or {hc_max * D})"
                )
    else:
        if inferred_2d_d > 0:
            D = inferred_2d_d
            hc_max = max(hc_max, inferred_2d_hc)
        elif t_cond_mu is not None:
            D = int(t_cond_mu.ne[0])
            if dir_w % D == 0:
                hc_max = max(hc_max, dir_w // D)
        elif hc_max > 1 and dir_w % hc_max == 0:
            D = dir_w // hc_max
        else:
            D = dir_w

    if kv_per_stream and hc_max > 1 and dir_w == D:
        raise ValueError(
            f"control vector {lbl}: controlvector.per_stream=1 requires per-stream direction.<l>"
        )

    streams = 1 if dir_w == D else hc_max
    dir_first, dir_last = min(dir_tensors), max(dir_tensors)
    lr = pj.get("layer_range")
    if isinstance(lr, list) and len(lr) == 2:
        first, last = int(lr[0]), int(lr[1])
    else:
        first, last = dir_first, dir_last

    scale = float(pj.get("scale", 1.0))
    cond_layer = int(pj.get("condition_layer", -1)) if pj.get("condition_layer") is not None else -1
    cond_tau = float(pj.get("condition_threshold", 0.0)) if pj.get("condition_threshold") is not None else 0.0
    cond_inv = bool(pj.get("condition_invert", False)) if pj.get("condition_invert") is not None else False

    if tune.first is not None:
        first = int(tune.first)
    if tune.last is not None:
        last = int(tune.last)
    if tune.strength is not None:
        scale = float(tune.strength)
    if tune.mode is not None:
        mode = tune.mode
    if tune.condition_layer is not None:
        cond_layer = int(tune.condition_layer)
    if tune.condition_threshold is not None:
        cond_tau = float(tune.condition_threshold)
    if tune.condition_invert is not None:
        cond_inv = bool(tune.condition_invert)

    n_layers = (
        int(n_model_layers)
        if n_model_layers is not None
        else max(dir_last, last, cond_layer, 1) + 1
    )

    if first < 1 or last < first or last >= n_layers:
        raise ValueError(f"control vector {lbl}: invalid layer_range [{first}, {last}] for {n_layers} layers")
    if mode == CvecMode.PROJECT:
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"control vector {lbl}: project scale must be > 0, got {scale}")
    else:
        if not math.isfinite(scale) or scale == 0.0:
            raise ValueError(f"control vector {lbl}: add scale must be finite nonzero, got {scale}")

    if cond_layer >= 0:
        if mode != CvecMode.PROJECT:
            raise ValueError(
                f"control vector {lbl}: conditional gating (condition_layer >= 0) is only supported for mode 'project'"
            )
        if cond_layer < 1 or cond_layer >= n_layers:
            raise ValueError(f"control vector {lbl}: condition_layer={cond_layer} out of 1..{n_layers - 1}")
        if not math.isfinite(cond_tau) or not (-1.0 <= cond_tau <= 1.0):
            raise ValueError(f"control vector {lbl}: condition_threshold={cond_tau} not in [-1, 1]")
    elif cond_layer < -1:
        raise ValueError(f"control vector {lbl}: condition_layer must be -1 or >= 1")

    raw_dirs: dict[int, np.ndarray] = {}
    for l, t in dir_tensors.items():
        if l < 1 or l >= n_layers:
            raise ValueError(f"control vector {lbl}: direction.{l} outside {n_layers} layers")
        raw_dirs[l] = gf.read_numpy_f32(t).reshape(dir_w)

    raw_cw = gf.read_numpy_f32(t_cond_w).reshape(-1) if t_cond_w is not None else None
    raw_cmu = gf.read_numpy_f32(t_cond_mu).reshape(-1) if t_cond_mu is not None else None
    if raw_cmu is not None and raw_cmu.shape[0] != D:
        raise ValueError(f"control vector {lbl}: condition.mu width {raw_cmu.shape[0]} != {D}")

    cv = _build_project_or_add_cv(
        raw_dirs=raw_dirs,
        raw_cw=raw_cw,
        raw_cmu=raw_cmu,
        mode=mode,
        n_embd=D,
        n_layers=n_layers,
        streams=streams,
        hc_max=hc_max,
        first=first,
        last=last,
        scale=scale,
        cond_layer=cond_layer,
        cond_tau=cond_tau,
        cond_inv=cond_inv,
        lbl=lbl,
        model_hint=model_hint,
        description=str(pj.get("description", "")),
    )
    return cv.to(device)


def _build_project_or_add_cv(
    *,
    raw_dirs: dict[int, np.ndarray],
    raw_cw: np.ndarray | None,
    raw_cmu: np.ndarray | None,
    mode: CvecMode,
    n_embd: int,
    n_layers: int,
    streams: int,
    hc_max: int,
    first: int,
    last: int,
    scale: float,
    cond_layer: int,
    cond_tau: float,
    cond_inv: bool,
    lbl: str,
    model_hint: str,
    description: str,
) -> ControlVector:
    """Normalizes raw directions identically to Radiance `core/cvec.cpp` lines 1037-1155."""
    dir_w = streams * n_embd
    dir_np = np.zeros((n_layers, dir_w), dtype=np.float32)
    scales_np = np.zeros((n_layers,), dtype=np.float32)
    norms_np = np.zeros((n_layers,), dtype=np.float32)

    for l, row in raw_dirs.items():
        if l < 1 or l >= n_layers:
            continue
        views = row.astype(np.float64).reshape(streams, n_embd)
        snorms = np.sqrt(np.sum(views * views, axis=1))
        if not np.all(np.isfinite(snorms)):
            raise ValueError(f"control vector {lbl}: direction.{l} has non-finite values")
        max_norm = float(np.max(snorms))
        if not (max_norm > 0.0) or not math.isfinite(max_norm):
            raise ValueError(f"control vector {lbl}: direction.{l} has zero norm")

        for s in range(streams):
            ns = float(snorms[s])
            if ns == 0.0:
                continue
            if mode == CvecMode.ADD or streams == 1:
                inv = np.float32(1.0 / max_norm)
            else:
                inv = np.float32(math.sqrt(ns / max_norm) / ns)
            dir_np[l, s * n_embd : (s + 1) * n_embd] = row[s * n_embd : (s + 1) * n_embd] * inv

        norms_np[l] = np.float32(max_norm)
        scales_np[l] = np.float32(max_norm) * np.float32(scale) if first <= l <= last else np.float32(0.0)

    for l in range(first, last + 1):
        if scales_np[l] == 0.0:
            raise ValueError(
                f"control vector {lbl}: range {first}:{last} includes layer {l} with no direction"
            )

    cond_w_t: torch.Tensor | None = None
    cond_mu_t: torch.Tensor | None = None
    cond_has_mu = False
    cond_custom_w = False
    if cond_layer >= 1:
        if raw_cw is not None:
            cond_w_t = _extract_unit_cond_w(raw_cw, n_embd, hc_max, "condition.w")
            cond_custom_w = True
        else:
            if cond_layer not in raw_dirs:
                raise ValueError(
                    f"control vector {lbl}: condition_layer {cond_layer} requires condition.w or direction.{cond_layer}"
                )
            cond_w_t = _extract_unit_cond_w(
                raw_dirs[cond_layer], n_embd, hc_max, f"direction.{cond_layer}"
            )
            cond_custom_w = False
        if raw_cmu is not None:
            if not np.all(np.isfinite(raw_cmu)):
                raise ValueError(f"control vector {lbl}: condition.mu contains non-finite values")
            cond_mu_t = torch.from_numpy(raw_cmu.astype(np.float32, copy=True))
            cond_has_mu = True
        else:
            cond_mu_t = torch.zeros((n_embd,), dtype=torch.float32)

    cv = ControlVector(
        mode=mode,
        n_embd=n_embd,
        n_layers=n_layers,
        first=first,
        last=last,
        user_scale=scale,
        path=lbl,
        arch=model_hint,
        description=description,
        dir=torch.from_numpy(dir_np),
        scales=torch.from_numpy(scales_np),
        norms=torch.from_numpy(norms_np),
        dir_streams=streams,
        n_dirs=len(raw_dirs),
        condition_layer=cond_layer,
        condition_threshold=cond_tau if cond_layer >= 1 else 0.0,
        condition_invert=cond_inv if cond_layer >= 1 else False,
        condition_has_mu=cond_has_mu,
        condition_custom_w=cond_custom_w,
        condition_w=cond_w_t,
        condition_mu=cond_mu_t,
        raw_directions=raw_dirs,
        raw_cond_w=raw_cw,
        raw_cond_mu=raw_cmu,
    )
    cv.salt = _compute_salt(cv)
    return cv


def retune_control_vector(
    cv: ControlVector, tune: CvecTune, device: torch.device | str | None = None
) -> ControlVector:
    """Re-tune an already-loaded `project`/`add` vector in memory (matching Radiance CvecSlots::retune)."""
    if cv.mode == CvecMode.CAST:
        raise ValueError("Live retune is only supported for 'project' and 'add' slots")
    mode = tune.mode if tune.mode is not None else cv.mode
    first = tune.first if tune.first is not None else cv.first
    last = tune.last if tune.last is not None else cv.last
    scale = tune.strength if tune.strength is not None else cv.user_scale
    cond_layer = tune.condition_layer if tune.condition_layer is not None else cv.condition_layer
    cond_tau = (
        tune.condition_threshold if tune.condition_threshold is not None else cv.condition_threshold
    )
    cond_inv = tune.condition_invert if tune.condition_invert is not None else cv.condition_invert
    if mode != CvecMode.PROJECT and cond_layer >= 0:
        raise ValueError("conditional gating requires mode 'project'")
    if cond_layer >= 1 and (not math.isfinite(cond_tau) or not (-1.0 <= cond_tau <= 1.0)):
        raise ValueError("condition_threshold must be finite in [-1.0, 1.0]")
    target_dev = device if device is not None else cv.dir.device
    updated = _build_project_or_add_cv(
        raw_dirs=cv.raw_directions,
        raw_cw=cv.raw_cond_w,
        raw_cmu=cv.raw_cond_mu,
        mode=mode,
        n_embd=cv.n_embd,
        n_layers=cv.n_layers,
        streams=cv.dir_streams,
        hc_max=max(1, cv.dir_streams),
        first=first,
        last=last,
        scale=scale,
        cond_layer=cond_layer,
        cond_tau=cond_tau,
        cond_inv=cond_inv,
        lbl=cv.path,
        model_hint=cv.arch,
        description=cv.description,
    )
    return updated.to(target_dev)
