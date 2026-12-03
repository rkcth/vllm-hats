# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-Graph & `torch.compile(fullgraph=True)` compatible static-buffer CAST v3+ engine.

Design (mirrors Radiance `d_cast_on_rows` + vLLM LoRA `punica` static GPU buffers):
- Pre-allocates fixed-address device buffers once (`StaticBatchBuffers`).
- Before each step (outside CUDA Graph replay), `prepare_step_static()` copies active
  row metadata (`0..num_tokens`) in-place (`non_blocking=True`) and zeros padding rows
  `num_tokens..cap` so CUDA-graph padding tokens are guaranteed `0.0f` no-ops.
- Registers `torch.library.custom_op` ops (`vllm_cast_v3::apply_layer_inplace` and
  `vllm_cast_v3::apply_layer_residual`) with exact `register_fake` implementations so
  `torch.compile(model, fullgraph=True)` traces with ZERO graph breaks.
- Inside the captured forward pass:
  - ZERO `.item()` calls,
  - ZERO `.cpu()` calls,
  - ZERO data-dependent Python `if tensor.any():` branches,
  - ZERO dynamic shape allocations for control tables,
  - Bit-exact `0.0f` preservation on all unsteered, inactive, early-prefill, and
    CUDA-graph padding rows!
"""

from __future__ import annotations

import threading
import weakref
from typing import Any

import torch

from .loader import (
    INJECT_ADDITIVE,
    INJECT_CLAMPED_NORM_PRESERVING,
    INJECT_NORM_PRESERVING,
    K_CAST_MAX_TOKEN_GATES,
    K_CVEC_MAX_SLOTS,
    K_CVEC_MAX_STACK,
    CastBundle,
    ControlVector,
    CvecMode,
)
from .state import (
    COND_PHASE_EARLY_PREFILL,
    COND_PHASE_PREFILL_LAST,
    COND_PHASE_UNCOND,
    BatchControlPlan,
    ControlVectorRegistry,
)


_MAX_STATIC_PROJ_PASSES = K_CVEC_MAX_STACK + 1  # 0..2 user stack + pass 3 built-in embedded auto_refusal


def _c_llround_tensor(x: torch.Tensor) -> torch.Tensor:
    """Branchless C99 `std::llround` (half-away-from-zero) in pure tensor ops."""
    return torch.where(x >= 0.0, torch.floor(x + 0.5), -torch.floor(-x + 0.5)).to(torch.int64)


class StaticBatchBuffers:
    """Fixed-address device buffers for CUDA-Graph & `torch.compile` execution.

    Every persistent state table allocates one extra sink index at the end (or slot 0
    for direction banks filled with exact zeros) so inactive rows scatter/gather
    branchlessly without host synchronization or Python control flow.
    """

    def __init__(
        self,
        registry: ControlVectorRegistry,
        *,
        max_num_batched_tokens: int = 8192,
        max_proj_slots: int = 8,
        max_spec_depth: int = 1,
        device: torch.device | str | None = None,
    ) -> None:
        self.registry = registry
        self.device = torch.device(device) if device is not None else registry.device
        self.max_tokens = max(1, int(max_num_batched_tokens))
        self.max_seq_slots = registry.max_seq_slots
        self.max_proj_slots = max(1, int(max_proj_slots))
        self.max_spec_depth = max(1, int(max_spec_depth))

        # --- Fixed-address per-step row metadata (copied H2D before graph replay) ---
        self.row_cast_on = torch.zeros((self.max_tokens,), dtype=torch.int32, device=self.device)
        self.row_spec_pos = torch.zeros((self.max_tokens,), dtype=torch.int32, device=self.device)
        self.row_proj_slot = torch.zeros(
            (self.max_tokens, _MAX_STATIC_PROJ_PASSES), dtype=torch.long, device=self.device
        )
        self.row_proj_card = torch.zeros(
            (self.max_tokens, _MAX_STATIC_PROJ_PASSES), dtype=torch.long, device=self.device
        )
        self.row_proj_cph = torch.zeros(
            (self.max_tokens, _MAX_STATIC_PROJ_PASSES), dtype=torch.int32, device=self.device
        )

        # --- Fixed-address per-sequence persistent state (+1 dummy sink index!) ---
        self.seq_route = torch.full(
            (self.max_seq_slots + 1,), -1, dtype=torch.int32, device=self.device
        )
        self.tok_route = torch.full(
            (self.max_tokens,), -1, dtype=torch.int32, device=self.device
        )
        self.ood_dist = torch.zeros(
            (self.max_seq_slots + 1,), dtype=torch.float32, device=self.device
        )
        self.pid_state = torch.zeros(
            (self.max_seq_slots + 1, K_CAST_MAX_TOKEN_GATES, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self.pid_preview_scores = torch.full(
            (self.max_tokens, K_CAST_MAX_TOKEN_GATES),
            float("nan"),
            dtype=torch.float32,
            device=self.device,
        )
        self.pid_preview_u = torch.zeros(
            (self.max_tokens, K_CAST_MAX_TOKEN_GATES),
            dtype=torch.float32,
            device=self.device,
        )
        # Flattened [ (max_proj_slots + 1) * (max_seq_slots + 1) ] so slot 0 or card=sink is always safe
        cond_total = (self.max_proj_slots + 1) * (self.max_seq_slots + 1)
        self.cond_active = torch.zeros((cond_total,), dtype=torch.int32, device=self.device)
        self.cond_score = torch.zeros((cond_total,), dtype=torch.float32, device=self.device)

        # Packed weight banks (populated by `sync_weight_banks()`)
        self._bank_version: int = -1
        self._proj_name_to_bank_idx: dict[str, int] = {}
        self._emb_ref_bank_idx: int = 0
        self._emb_ref_slot_id: int = -1
        self.cast_slot_name: str | None = None
        self.cast_enabled: bool = False
        self.cast_router_layer: int = -1
        self.cast_first: int = 1
        self.cast_last: int = 0
        self.cast_n_routes: int = 0
        self.cast_n_experts: int = 0
        self.cast_min_margin: float = 0.0
        self.cast_soft_margin: float = 0.0
        self.cast_top2_min_score: float = 0.0
        self.cast_has_ood: bool = False
        self.cast_ood_max_dist: float = 0.0
        self.cast_has_steer_geom: bool = False
        self.cast_router_full_stream: bool = False
        self.cast_n_gates: int = 0

        # CAST device tensors (allocated in sync_weight_banks)
        self.cast_router_mu: torch.Tensor | None = None
        self.cast_gate_mu: torch.Tensor | None = None
        self.cast_router_w: torch.Tensor | None = None
        self.cast_router_bias: torch.Tensor | None = None
        self.cast_compat_mask: torch.Tensor | None = None
        self.cast_ood_basis: torch.Tensor | None = None
        self.cast_route_map_shifted: torch.Tensor | None = None  # [R + 1, 3] (0 = zero expert)
        self.cast_dir_bank: torch.Tensor | None = None  # [n_layers, E + 1, hc, D] fp32
        self.cast_expert_modes: torch.Tensor | None = None  # [E + 1] int32
        self.cast_target_proj: torch.Tensor | None = None  # [n_layers, E + 1, hc] fp32
        self.cast_gate_w: torch.Tensor | None = None  # [K, D] fp64
        self.cast_gate_bias: torch.Tensor | None = None  # [K] fp64
        self.cast_gate_kp: torch.Tensor | None = None
        self.cast_gate_ki: torch.Tensor | None = None
        self.cast_gate_kd: torch.Tensor | None = None
        self.cast_gate_gamma: torch.Tensor | None = None
        self.cast_gate_i_max: torch.Tensor | None = None
        self.cast_gate_u_max: torch.Tensor | None = None
        self.cast_gate_threshold: torch.Tensor | None = None
        self.cast_gate_phase_mask: list[int] = []
        self.cast_gate_expert_shifted: list[int] = []
        self.cast_gate_inject_mode: list[int] = []
        self.cast_gate_target_proj: list[float] = []

        # Projection/Add device banks (slot 0 is ALWAYS exact zeros!)
        self.proj_enabled: bool = False
        self.proj_dir_bank: torch.Tensor | None = None  # [n_layers, S+1, hc, D] fp32
        self.proj_scale_bank: torch.Tensor | None = None  # [n_layers, S+1] fp32
        self.proj_is_add: torch.Tensor | None = None  # [S+1] bool
        self.proj_has_cond: torch.Tensor | None = None  # [S+1] bool
        self.proj_cond_layer: torch.Tensor | None = None  # [S+1] int32
        self.proj_cond_tau: torch.Tensor | None = None  # [S+1] fp32
        self.proj_cond_invert: torch.Tensor | None = None  # [S+1] bool
        self.proj_cond_w: torch.Tensor | None = None  # [S+1, D] fp32
        self.proj_cond_mu: torch.Tensor | None = None  # [S+1, D] fp32

        self.sync_weight_banks()

    def ensure_capacity(self, num_tokens: int) -> None:
        """Grow static row buffers BEFORE CUDA graph capture if batch exceeds initial cap."""
        if num_tokens <= self.max_tokens:
            return
        new_cap = max(num_tokens, self.max_tokens * 2)
        self.max_tokens = new_cap
        self.row_cast_on = torch.zeros((new_cap,), dtype=torch.int32, device=self.device)
        self.row_spec_pos = torch.zeros((new_cap,), dtype=torch.int32, device=self.device)
        self.row_proj_slot = torch.zeros(
            (new_cap, _MAX_STATIC_PROJ_PASSES), dtype=torch.long, device=self.device
        )
        self.row_proj_card = torch.zeros(
            (new_cap, _MAX_STATIC_PROJ_PASSES), dtype=torch.long, device=self.device
        )
        self.row_proj_cph = torch.zeros(
            (new_cap, _MAX_STATIC_PROJ_PASSES), dtype=torch.int32, device=self.device
        )
        self.tok_route = torch.full((new_cap,), -1, dtype=torch.int32, device=self.device)
        self.pid_preview_scores = torch.full(
            (new_cap, K_CAST_MAX_TOKEN_GATES),
            float("nan"),
            dtype=torch.float32,
            device=self.device,
        )
        self.pid_preview_u = torch.zeros(
            (new_cap, K_CAST_MAX_TOKEN_GATES), dtype=torch.float32, device=self.device
        )

    def sync_weight_banks(self) -> None:
        """Pack current registry slots into fixed-address GPU banks (slot 0 = exact zeros)."""
        reg = self.registry
        dev = self.device
        hc = reg.n_hc
        D = reg.n_embd
        L = reg.n_layers

        if D is None or L is None:
            self.cast_enabled = False
            self.proj_enabled = False
            return

        # 1. Pack CAST slot (if any)
        cast_entry = None
        for entry in reg._slots.values():
            if entry.cv.mode == CvecMode.CAST and entry.cv.cast is not None:
                cast_entry = entry
                if entry.name == "auto":
                    break

        if cast_entry is not None and cast_entry.cv.cast is not None:
            b: CastBundle = cast_entry.cv.cast
            R = b.n_routes
            E = b.n_experts
            self.cast_slot_name = cast_entry.name
            self.cast_enabled = True
            self.cast_router_layer = b.router_layer
            self.cast_first = b.first
            self.cast_last = b.last
            self.cast_n_routes = R
            self.cast_n_experts = E
            self.cast_min_margin = float(b.min_margin)
            self.cast_soft_margin = float(b.soft_margin)
            self.cast_top2_min_score = float(b.top2_min_score)
            self.cast_has_ood = b.has_ood
            self.cast_ood_max_dist = float(b.ood_max_dist)
            self.cast_has_steer_geom = b.has_steer_geom
            self.cast_router_full_stream = bool(b.router_full_stream) and hc > 1

            self.cast_router_mu = b.router_mu.to(device=dev, dtype=torch.float64).contiguous()
            if self.cast_router_full_stream and self.cast_router_mu.numel() == hc * D:
                self.cast_gate_mu = self.cast_router_mu.reshape(hc, D).mean(dim=0).contiguous()
            else:
                self.cast_gate_mu = self.cast_router_mu
            self.cast_router_w = b.router_w.to(device=dev, dtype=torch.float64).contiguous()
            self.cast_router_bias = b.router_bias.to(device=dev, dtype=torch.float64).contiguous()
            self.cast_compat_mask = torch.tensor(
                b.compat_mask, dtype=torch.int32, device=dev
            )
            self.cast_ood_basis = (
                b.ood_basis.to(device=dev, dtype=torch.float64).contiguous()
                if b.has_ood and b.ood_basis is not None
                else None
            )

            # Shift route_map by +1 so index 0 is exact zero expert; row R is dummy zero row
            rmap_s = torch.zeros((R + 1, 3), dtype=torch.long, device=dev)
            rmap_raw = b.route_map.to(device=dev, dtype=torch.long)
            rmap_s[:R] = torch.where(
                (rmap_raw >= 0) & (rmap_raw < E), rmap_raw + 1, torch.zeros_like(rmap_raw)
            )
            self.cast_route_map_shifted = rmap_s

            # Expert direction bank: [L, E + 1, hc, D] fp32, index 0 = EXACT ZEROS
            # Reuse existing fixed-address tensor in-place whenever shape matches!
            if (
                self.cast_dir_bank is not None
                and self.cast_dir_bank.shape == (L, E + 1, hc, D)
                and self.cast_dir_bank.device == dev
            ):
                dir_bank = self.cast_dir_bank
                dir_bank.zero_()
            else:
                dir_bank = torch.zeros((L, E + 1, hc, D), dtype=torch.float32, device=dev)
                self.cast_dir_bank = dir_bank
            per_stream = hc > 1 and b.dir_streams == hc
            src_dir = b.dir_data.to(device=dev, dtype=torch.float32)
            if per_stream:
                dir_bank[: src_dir.shape[0], 1 : E + 1].copy_(src_dir.reshape(-1, E, hc, D))
            else:
                dir_bank[: src_dir.shape[0], 1 : E + 1].copy_(
                    src_dir.reshape(-1, E, 1, D).expand(-1, E, hc, D)
                )

            em = torch.zeros((E + 1,), dtype=torch.int32, device=dev)
            if b.expert_inject_mode:
                em[1 : E + 1] = torch.tensor(
                    b.expert_inject_mode[:E], dtype=torch.int32, device=dev
                )
            self.cast_expert_modes = em

            tp_bank = torch.zeros((L, E + 1, hc), dtype=torch.float32, device=dev)
            if b.has_steer_geom and b.target_proj is not None:
                tp_src = b.target_proj.to(device=dev, dtype=torch.float32)
                if per_stream:
                    tp_bank[: tp_src.shape[0], 1 : E + 1] = tp_src
                else:
                    tp_bank[: tp_src.shape[0], 1 : E + 1] = tp_src.expand(-1, E, hc)
            self.cast_target_proj = tp_bank.contiguous()

            # Leaky-PID gates
            K = min(len(b.gates), K_CAST_MAX_TOKEN_GATES) if b.has_gates else 0
            self.cast_n_gates = K
            if K > 0 and b.gate_w is not None:
                self.cast_gate_w = b.gate_w[:K].to(device=dev, dtype=torch.float64).contiguous()
                self.cast_gate_bias = torch.tensor(
                    [g.bias for g in b.gates[:K]], dtype=torch.float64, device=dev
                )
                self.cast_gate_kp = torch.tensor(
                    [g.kp for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_ki = torch.tensor(
                    [g.ki for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_kd = torch.tensor(
                    [g.kd for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_gamma = torch.tensor(
                    [g.gamma for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_i_max = torch.tensor(
                    [g.i_max for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_u_max = torch.tensor(
                    [g.u_max for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_threshold = torch.tensor(
                    [g.threshold for g in b.gates[:K]], dtype=torch.float32, device=dev
                )
                self.cast_gate_phase_mask = [g.phase_mask & 0xFF for g in b.gates[:K]]
                self.cast_gate_expert_shifted = [
                    (g.expert_idx + 1) if (0 <= g.expert_idx < E) else 0 for g in b.gates[:K]
                ]
                self.cast_gate_inject_mode = [g.inject_mode for g in b.gates[:K]]
                self.cast_gate_target_proj = [float(g.target_proj) for g in b.gates[:K]]
            else:
                self.cast_gate_w = None
        else:
            self.cast_slot_name = None
            self.cast_enabled = False

        # 2. Pack non-CAST project / add / conditional-project slots (slot 0 = exact zeros).
        # Pre-allocate fixed-address bank of capacity `max_proj_slots` whenever dims are known
        # so live hot-uploads via `POST /admin/control-vectors` update device buffers in-place
        # without changing GPU addresses after CUDA Graph capture!
        proj_items: list[tuple[str | None, int, ControlVector]] = [
            (e.name, e.slot_id, e.cv)
            for e in reg._slots.values()
            if e.cv.mode in (CvecMode.PROJECT, CvecMode.ADD)
        ]
        self._emb_ref_bank_idx = 0
        self._emb_ref_slot_id = -1
        if cast_entry is not None and cast_entry.cv.embedded_auto_refusal is not None:
            proj_items.append((None, cast_entry.slot_id, cast_entry.cv.embedded_auto_refusal))
        S = len(proj_items)
        self._proj_name_to_bank_idx.clear()
        cap_S = max(self.max_proj_slots, S)
        if cap_S > self.max_proj_slots:
            self.max_proj_slots = cap_S
            cond_total = (self.max_proj_slots + 1) * (self.max_seq_slots + 1)
            self.cond_active = torch.zeros((cond_total,), dtype=torch.int32, device=dev)
            self.cond_score = torch.zeros((cond_total,), dtype=torch.float32, device=dev)

        want_shape = (L, cap_S + 1, hc, D)
        if (
            self.proj_dir_bank is not None
            and self.proj_dir_bank.shape == want_shape
            and self.proj_dir_bank.device == dev
            and self.proj_scale_bank is not None
            and self.proj_is_add is not None
            and self.proj_has_cond is not None
            and self.proj_cond_layer is not None
            and self.proj_cond_tau is not None
            and self.proj_cond_invert is not None
            and self.proj_cond_w is not None
            and self.proj_cond_mu is not None
        ):
            dir_bank = self.proj_dir_bank
            scale_bank = self.proj_scale_bank
            is_add = self.proj_is_add
            has_cond = self.proj_has_cond
            cond_layer = self.proj_cond_layer
            cond_tau = self.proj_cond_tau
            cond_inv = self.proj_cond_invert
            cond_w = self.proj_cond_w
            cond_mu = self.proj_cond_mu
            dir_bank.zero_()
            scale_bank.zero_()
            is_add.zero_()
            has_cond.zero_()
            cond_layer.fill_(-1)
            cond_tau.zero_()
            cond_inv.zero_()
            cond_w.zero_()
            cond_mu.zero_()
        else:
            dir_bank = torch.zeros(want_shape, dtype=torch.float32, device=dev)
            scale_bank = torch.zeros((L, cap_S + 1), dtype=torch.float32, device=dev)
            is_add = torch.zeros((cap_S + 1,), dtype=torch.bool, device=dev)
            has_cond = torch.zeros((cap_S + 1,), dtype=torch.bool, device=dev)
            cond_layer = torch.full((cap_S + 1,), -1, dtype=torch.int32, device=dev)
            cond_tau = torch.zeros((cap_S + 1,), dtype=torch.float32, device=dev)
            cond_inv = torch.zeros((cap_S + 1,), dtype=torch.bool, device=dev)
            cond_w = torch.zeros((cap_S + 1, D), dtype=torch.float32, device=dev)
            cond_mu = torch.zeros((cap_S + 1, D), dtype=torch.float32, device=dev)
            self.proj_dir_bank = dir_bank
            self.proj_scale_bank = scale_bank
            self.proj_is_add = is_add
            self.proj_has_cond = has_cond
            self.proj_cond_layer = cond_layer
            self.proj_cond_tau = cond_tau
            self.proj_cond_invert = cond_inv
            self.proj_cond_w = cond_w
            self.proj_cond_mu = cond_mu

        for idx, (slot_name, slot_id, cv) in enumerate(proj_items, start=1):
            if slot_name is not None:
                self._proj_name_to_bank_idx[slot_name] = idx
            else:
                self._emb_ref_bank_idx = idx
                self._emb_ref_slot_id = slot_id
            n_l = min(L, cv.dir.shape[0])
            per_s = hc > 1 and cv.dir_streams == hc
            d_src = cv.dir[:n_l].to(device=dev, dtype=torch.float32)
            if per_s:
                dir_bank[:n_l, idx].copy_(d_src.reshape(n_l, hc, D))
            else:
                dir_bank[:n_l, idx].copy_(d_src.reshape(n_l, 1, D).expand(n_l, hc, D))
            sc_src = cv.scales[:n_l].to(device=dev, dtype=torch.float32).clone()
            for l_i in range(n_l):
                if not cv.covers(l_i):
                    sc_src[l_i] = 0.0
            scale_bank[:n_l, idx].copy_(sc_src)
            is_add[idx] = cv.mode == CvecMode.ADD
            if cv.has_condition and cv.condition_w is not None:
                has_cond[idx] = True
                cond_layer[idx] = int(cv.condition_layer)
                cond_tau[idx] = float(cv.condition_threshold)
                cond_inv[idx] = bool(cv.condition_invert)
                cond_w[idx].copy_(cv.condition_w.to(device=dev, dtype=torch.float32))
                if cv.condition_has_mu and cv.condition_mu is not None:
                    cond_mu[idx].copy_(cv.condition_mu.to(device=dev, dtype=torch.float32))

        self.proj_enabled = True

        # Keep seq_route / pid_state / cond_active mirrored from registry
        self.sync_state_from_registry()

    def sync_state_from_registry(self) -> None:
        """Copy registry's committed state into static fixed-address device buffers."""
        reg = self.registry
        if self.cast_slot_name is not None and self.cast_slot_name in reg._cast_seq_route:
            sr = reg.cast_seq_route(self.cast_slot_name).to(self.device)
            self.seq_route[: sr.shape[0]].copy_(sr, non_blocking=True)
            od = reg.cast_ood_dist(self.cast_slot_name).to(self.device)
            self.ood_dist[: od.shape[0]].copy_(od, non_blocking=True)
            ps = reg.cast_pid_state(self.cast_slot_name).to(self.device)
            self.pid_state[: ps.shape[0]].copy_(ps, non_blocking=True)
        stride = self.max_seq_slots + 1
        for name, b_idx in self._proj_name_to_bank_idx.items():
            entry = reg.get(name)
            if entry is not None and entry.slot_id in reg._cond_active:
                ca = reg.cond_active(entry.slot_id).to(self.device)
                cs = reg.cond_score(entry.slot_id).to(self.device)
                base = b_idx * stride
                self.cond_active[base : base + ca.shape[0]].copy_(ca, non_blocking=True)
                self.cond_score[base : base + cs.shape[0]].copy_(cs, non_blocking=True)
        if self._emb_ref_bank_idx > 0 and self._emb_ref_slot_id in reg._cond_active:
            ca = reg.cond_active(self._emb_ref_slot_id).to(self.device)
            cs = reg.cond_score(self._emb_ref_slot_id).to(self.device)
            base = self._emb_ref_bank_idx * stride
            self.cond_active[base : base + ca.shape[0]].copy_(ca, non_blocking=True)
            self.cond_score[base : base + cs.shape[0]].copy_(cs, non_blocking=True)

    def sync_state_to_registry(self, plan: BatchControlPlan | None = None) -> None:
        """Mirror latched route / OOD / cond_active / PID preview back into registry & plan."""
        reg = self.registry
        if self.cast_slot_name is not None and self.cast_slot_name in reg._cast_seq_route:
            sr_reg = reg.cast_seq_route(self.cast_slot_name)
            sr_reg.copy_(self.seq_route[: sr_reg.shape[0]].to(sr_reg.device))
            od_reg = reg.cast_ood_dist(self.cast_slot_name)
            od_reg.copy_(self.ood_dist[: od_reg.shape[0]].to(od_reg.device))
            if plan is not None and plan.num_tokens > 0:
                n = min(plan.num_tokens, self.max_tokens)
                plan.cast_tok_route = self.tok_route[:n].clone()
                if self.cast_n_gates > 0:
                    plan.pid_preview_scores = self.pid_preview_scores[:n].clone()
                    plan.pid_preview_u = self.pid_preview_u[:n].clone()
        stride = self.max_seq_slots + 1
        for name, b_idx in self._proj_name_to_bank_idx.items():
            entry = reg.get(name)
            if entry is not None and entry.slot_id in reg._cond_active:
                ca_reg = reg.cond_active(entry.slot_id)
                cs_reg = reg.cond_score(entry.slot_id)
                base = b_idx * stride
                ca_reg.copy_(self.cond_active[base : base + ca_reg.shape[0]].to(ca_reg.device))
                cs_reg.copy_(self.cond_score[base : base + cs_reg.shape[0]].to(cs_reg.device))
        if self._emb_ref_bank_idx > 0 and self._emb_ref_slot_id in reg._cond_active:
            ca_reg = reg.cond_active(self._emb_ref_slot_id)
            cs_reg = reg.cond_score(self._emb_ref_slot_id)
            base = self._emb_ref_bank_idx * stride
            ca_reg.copy_(self.cond_active[base : base + ca_reg.shape[0]].to(ca_reg.device))
            cs_reg.copy_(self.cond_score[base : base + cs_reg.shape[0]].to(cs_reg.device))

    def prepare_step_static(
        self,
        plan: BatchControlPlan | None,
        *,
        padded_num_tokens: int | None = None,
    ) -> None:
        """Pre-step H2D in-place update BEFORE CUDA Graph replay.

        Copies active rows `0..n` into the fixed-address GPU buffers (`non_blocking=True`)
        and zeros padding rows `n..clear_end` so CUDA Graph padding tokens are guaranteed
        exact `0.0f` no-ops!
        """
        n = plan.num_tokens if plan is not None else 0
        clear_end = max(n, int(padded_num_tokens or n))
        if clear_end > self.max_tokens:
            self.ensure_capacity(clear_end)

        # Always zero entire active + padding slice first so padding rows are exact 0.0f no-ops
        zero_end = min(self.max_tokens, max(clear_end, 1))
        self.row_cast_on[:zero_end].zero_()
        self.row_spec_pos[:zero_end].zero_()
        self.row_proj_slot[:zero_end].zero_()
        self.row_proj_card[:zero_end].zero_()
        self.row_proj_cph[:zero_end].zero_()

        if plan is None or n <= 0:
            return

        # Sync latest committed state (e.g. reset cards on add_request, committed PID state)
        self.sync_state_from_registry()

        # Copy CAST flags
        if plan.has_cast and plan.cast_on_rows is not None:
            src_on = plan.cast_on_rows[:n].to(device=self.device, dtype=torch.int32, non_blocking=True)
            self.row_cast_on[:n].copy_(src_on, non_blocking=True)

            # Compute per-row speculative offset within each request (for PID preview chaining)
            max_len = 1
            spec_pos_list = [0] * n
            for b_start, b_end in plan.req_row_spans.values():
                span = min(b_end, n) - b_start
                if span > max_len:
                    max_len = span
                for j in range(max(0, span)):
                    spec_pos_list[b_start + j] = j
            if max_len > self.max_spec_depth:
                self.max_spec_depth = max_len
            if max_len > 1:
                self.row_spec_pos[:n].copy_(
                    torch.tensor(spec_pos_list, dtype=torch.int32, device=self.device),
                    non_blocking=True,
                )

        # Copy stacked non-CAST projection/add slot tables
        if plan.pass_slots and self.proj_enabled:
            for p_idx, p_dict in enumerate(plan.pass_slots[:K_CVEC_MAX_STACK]):
                for sname, (r_idx, r_cards, r_cph) in p_dict.items():
                    bank_idx = self._proj_name_to_bank_idx.get(sname)
                    if bank_idx is None:
                        continue
                    r_dev = r_idx.to(device=self.device, dtype=torch.long, non_blocking=True)
                    c_dev = r_cards.to(device=self.device, dtype=torch.long, non_blocking=True)
                    ph_dev = r_cph.to(device=self.device, dtype=torch.int32, non_blocking=True)
                    self.row_proj_slot[r_dev, p_idx] = bank_idx
                    self.row_proj_card[r_dev, p_idx] = c_dev
                    self.row_proj_cph[r_dev, p_idx] = ph_dev

        # Copy built-in single-file `.hats` embedded conditional auto_refusal into pass K_CVEC_MAX_STACK
        if (
            self.proj_enabled
            and self._emb_ref_bank_idx > 0
            and plan.embedded_refusal_slot is not None
            and plan.embedded_refusal_rows is not None
        ):
            er_idx, er_cards, er_cph = plan.embedded_refusal_rows
            r_dev = er_idx.to(device=self.device, dtype=torch.long, non_blocking=True)
            c_dev = er_cards.to(device=self.device, dtype=torch.long, non_blocking=True)
            ph_dev = er_cph.to(device=self.device, dtype=torch.int32, non_blocking=True)
            self.row_proj_slot[r_dev, K_CVEC_MAX_STACK] = self._emb_ref_bank_idx
            self.row_proj_card[r_dev, K_CVEC_MAX_STACK] = c_dev
            self.row_proj_cph[r_dev, K_CVEC_MAX_STACK] = ph_dev


# ---------------------------------------------------------------------------
# Branchless Pure-Tensor Layer Execution (Zero .item(), Zero Host Syncs!)
# ---------------------------------------------------------------------------


def _apply_stream_steer_branchless(
    h_f32: torch.Tensor,  # [T, hc, D] fp32
    v_tot: torch.Tensor,  # [T, hc, D] fp32
    mode_per_row: torch.Tensor | int,  # [T] int32 or int scalar
    target_proj: torch.Tensor | float,  # [T, hc] fp32 or float scalar
) -> torch.Tensor:
    """100% branchless vectorized steering geometry (`additive`, `norm_preserving`, `clamped_norm_preserving`)."""
    h_add = h_f32 + v_tot
    if isinstance(mode_per_row, int) and mode_per_row == INJECT_ADDITIVE:
        return h_add

    h_sq = (h_f32 * h_f32).sum(dim=-1, keepdim=True)  # [T, hc, 1]
    v_sq = (v_tot * v_tot).sum(dim=-1, keepdim=True)
    hv = (h_f32 * v_tot).sum(dim=-1, keepdim=True)
    valid = (h_sq > 1e-24) & (v_sq > 1e-24)

    h_norm = torch.sqrt(torch.clamp(h_sq, min=1e-24))
    v_norm = torch.sqrt(torch.clamp(v_sq, min=1e-24))

    # Mode 1: norm_preserving
    post_sq_np = torch.clamp(h_sq + 2.0 * hv + v_sq, min=1e-24)
    h_np = torch.where(valid, (h_f32 + v_tot) * (h_norm * torch.rsqrt(post_sq_np)), h_f32)
    if isinstance(mode_per_row, int) and mode_per_row == INJECT_NORM_PRESERVING:
        return h_np

    # Mode 2: clamped_norm_preserving
    proj = hv / v_norm
    if isinstance(target_proj, torch.Tensor):
        tp = target_proj.unsqueeze(-1)  # [T, hc, 1]
    else:
        tp = torch.full_like(proj, float(target_proj))
    delta = tp - proj
    needs_cnp = valid & (delta > 0.0)
    delta_clamped = torch.minimum(torch.clamp(delta, min=0.0), v_norm)
    step = delta_clamped / v_norm
    post_sq_cnp = torch.clamp(
        h_sq + 2.0 * delta_clamped * proj + delta_clamped * delta_clamped, min=1e-24
    )
    h_cnp = torch.where(
        needs_cnp,
        (h_f32 + step * v_tot) * (h_norm * torch.rsqrt(post_sq_cnp)),
        h_f32,
    )
    if isinstance(mode_per_row, int):
        return h_cnp

    m_view = mode_per_row[:, None, None]
    return torch.where(m_view == INJECT_CLAMPED_NORM_PRESERVING, h_cnp, torch.where(m_view == INJECT_NORM_PRESERVING, h_np, h_add))


def _static_hc_project_layer(
    h_view: torch.Tensor,  # [T, hc, D] orig_dtype
    buf: StaticBatchBuffers,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless stacked `hc_project` (passes 0..2, unconditional + conditional `65d3d0c1`)."""
    T, hc, D = h_view.shape
    orig_dtype = h_view.dtype
    dev = h_view.device
    modified = torch.zeros((T,), dtype=torch.bool, device=dev)

    if (
        not buf.proj_enabled
        or buf.proj_dir_bank is None
        or layer_idx < 0
        or layer_idx >= buf.proj_dir_bank.shape[0]
    ):
        return h_view, modified

    assert buf.proj_dir_bank is not None and buf.proj_scale_bank is not None
    assert buf.proj_is_add is not None and buf.proj_has_cond is not None
    assert buf.proj_cond_layer is not None and buf.proj_cond_tau is not None
    assert buf.proj_cond_invert is not None and buf.proj_cond_w is not None
    assert buf.proj_cond_mu is not None

    dir_layer = buf.proj_dir_bank[layer_idx]  # [S+1, hc, D]
    scale_layer = buf.proj_scale_bank[layer_idx]  # [S+1]
    card_stride = buf.max_seq_slots + 1

    h_cur = h_view
    for p in range(_MAX_STATIC_PROJ_PASSES):
        slots = buf.row_proj_slot[:T, p]  # [T] long (0 = inactive)
        cards = buf.row_proj_card[:T, p]  # [T] long
        cph = buf.row_proj_cph[:T, p]  # [T] int32

        has_c = buf.proj_has_cond[slots]  # [T] bool
        clayer = buf.proj_cond_layer[slots]  # [T] int32
        valid_card = (cards >= 0) & (cards < buf.max_seq_slots)
        safe_cards = cards.clamp(0, buf.max_seq_slots - 1)

        # Pass 1: Conditional probe on UNMODIFIED h_cur at condition_layer for prefill-last rows
        probe_mask = (
            (slots > 0) & has_c & (clayer == layer_idx) & (cph == COND_PHASE_PREFILL_LAST) & valid_card
        )
        h_avg = h_cur.to(torch.float32).mean(dim=1)  # [T, D]
        d_vec = h_avg - buf.proj_cond_mu[slots]  # [T, D]
        dot_p = (d_vec * buf.proj_cond_w[slots]).sum(dim=-1)  # [T]
        ss_p = (d_vec * d_vec).sum(dim=-1)  # [T]
        score = dot_p * torch.rsqrt(ss_p + 1e-12)
        tau = buf.proj_cond_tau[slots]
        inv = buf.proj_cond_invert[slots]
        act = torch.where(inv, score <= tau, score >= tau).to(torch.int32)

        # Branchless scatter using sink index 0 (slot 0, card 0 is never read by active slots!)
        flat_idx = torch.where(probe_mask, slots * card_stride + safe_cards, torch.zeros_like(slots))
        prev_act = buf.cond_active[flat_idx]
        prev_sc = buf.cond_score[flat_idx]
        buf.cond_active.scatter_(0, flat_idx, torch.where(probe_mask, act, prev_act))
        buf.cond_score.scatter_(0, flat_idx, torch.where(probe_mask, score, prev_sc))

        # Pass 2: Branchless apply (unconditional or latched conditional)
        read_idx = slots * card_stride + safe_cards
        latched_on = buf.cond_active[read_idx] != 0
        sc = scale_layer[slots]  # [T] fp32 (0.0 for slot 0 or uncovered layer)
        cond_ok = (
            (~has_c)
            | (cph == COND_PHASE_UNCOND)
            | (
                valid_card
                & (cph != COND_PHASE_EARLY_PREFILL)
                & ((cph != COND_PHASE_PREFILL_LAST) | (layer_idx >= clayer))
                & latched_on
            )
        )
        apply_mask = (slots > 0) & (sc != 0.0) & cond_ok

        h_f32 = h_cur.to(torch.float32)
        v_dir = dir_layer[slots]  # [T, hc, D]
        sc_v = sc[:, None, None]
        h_add = h_f32 + sc_v * v_dir
        dot_h = (h_f32 * v_dir).sum(dim=-1, keepdim=True)
        h_proj = h_f32 - (dot_h * sc_v) * v_dir
        is_add_v = buf.proj_is_add[slots][:, None, None]
        h_steered = torch.where(is_add_v, h_add, h_proj).to(orig_dtype)

        h_cur = torch.where(apply_mask[:, None, None], h_steered, h_cur)
        modified = modified | apply_mask

    return h_cur, modified


def _static_hc_cast_route_and_gates(
    h_view: torch.Tensor,  # [T, hc, D]
    buf: StaticBatchBuffers,
) -> None:
    """Branchless `hc_cast_route` + read-only `hc_token_gate_eval` at `router_layer`."""
    T, hc, D = h_view.shape
    dev = h_view.device
    flags = buf.row_cast_on[:T]  # [T] int32
    per_tok = (flags & 0x10) != 0
    ph = flags & 0xF
    slots = ((flags >> 8) & 0xFFF).to(torch.long)

    assert buf.cast_router_mu is not None and buf.cast_router_w is not None
    assert buf.cast_router_bias is not None and buf.cast_compat_mask is not None

    # Shared fp64 centered & unit-normalized representation (exact libref parity!)
    if buf.cast_router_full_stream and hc > 1:
        h_feat = h_view.to(torch.float64).reshape(T, hc * D)  # [T, hc * D]
    else:
        h_feat = h_view.to(torch.float64).mean(dim=1)  # [T, D]
    mean_h = h_feat - buf.cast_router_mu.unsqueeze(0)
    ss = (mean_h * mean_h).sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(ss + 1e-12)

    # --- 1. hc_cast_route ---
    eligible = ((~per_tok) & ((ph == 1) | (ph == 5) | (ph == 6))) | (per_tok & (ph != 0))
    write_tok = eligible & per_tok
    write_slot = (
        eligible
        & ((~per_tok) | (ph == 1) | (ph == 5))
        & (slots >= 0)
        & (slots < buf.max_seq_slots)
        & ((~per_tok) | (slots < 256))
    )

    # Rank-R OOD distance
    sink_slot = torch.full_like(slots, buf.max_seq_slots)
    dst_slots = torch.where(write_slot, slots, sink_slot)

    ood_abstain = torch.zeros((T,), dtype=torch.bool, device=dev)
    if buf.cast_has_ood and buf.cast_ood_basis is not None:
        proj = (mean_h.unsqueeze(1) * buf.cast_ood_basis.unsqueeze(0)).sum(dim=-1) * inv_norm
        d_ood = torch.sqrt(torch.clamp(1.0 - (proj * proj).sum(dim=-1), min=0.0))
        prev_ood = buf.ood_dist[dst_slots]
        buf.ood_dist.scatter_(
            0, dst_slots, torch.where(write_slot, d_ood.to(torch.float32), prev_ood)
        )
        if buf.cast_ood_max_dist > 0.0:
            ood_abstain = d_ood > buf.cast_ood_max_dist

    # Router linear logits [T, R]
    R = buf.cast_n_routes
    logits = (
        (mean_h.unsqueeze(1) * buf.cast_router_w.unsqueeze(0)).sum(dim=-1) * inv_norm
        + buf.cast_router_bias.unsqueeze(0)
    )

    # Exact branchless top-3 selection matching Radiance `ref_hc.cpp:447-460`
    # (strict `>` guarantees identical lower-index tie-breaking for small R <= 16).
    neg_inf = torch.full((T,), -1e30, dtype=torch.float64, device=dev)
    best1_s = neg_inf.clone()
    best2_s = neg_inf.clone()
    best3_s = neg_inf.clone()
    best1_r = torch.zeros((T,), dtype=torch.long, device=dev)
    best2_r = torch.zeros((T,), dtype=torch.long, device=dev)
    for c in range(R):
        sc = logits[:, c]
        c_idx = torch.full((T,), c, dtype=torch.long, device=dev)
        gt1 = sc > best1_s
        gt2 = (~gt1) & (sc > best2_s)
        gt3 = (~gt1) & (~gt2) & (sc > best3_s)
        best3_s = torch.where(gt1, best2_s, torch.where(gt2, best2_s, torch.where(gt3, sc, best3_s)))
        best2_s = torch.where(gt1, best1_s, torch.where(gt2, sc, best2_s))
        best2_r = torch.where(gt1, best1_r, torch.where(gt2, c_idx, best2_r))
        best1_s = torch.where(gt1, sc, best1_s)
        best1_r = torch.where(gt1, c_idx, best1_r)

    cmask = buf.cast_compat_mask[best1_r]
    if buf.cast_top2_min_score > 0.0 and R >= 2:
        top2_active = (best2_s >= buf.cast_top2_min_score) & (
            ((cmask >> best2_r.to(torch.int32)) & 1) != 0
        )
    else:
        top2_active = torch.zeros((T,), dtype=torch.bool, device=dev)

    if R >= 3:
        margin = torch.where(top2_active, best1_s - best3_s, best1_s - best2_s)
    elif R == 2:
        margin = torch.where(top2_active, best1_s, best1_s - best2_s)
    else:
        margin = best1_s

    abstain = ood_abstain | ((R > 1) & (margin < buf.cast_min_margin))

    if buf.cast_soft_margin > 0.0 and R > 1:
        conf = torch.clamp(margin / buf.cast_soft_margin, 0.25, 1.0)
        cq = torch.clamp(_c_llround_tensor(conf * 128.0), 32, 128)
        w1 = cq.to(torch.float64) * (1.0 / 128.0)
    else:
        cq = torch.zeros((T,), dtype=torch.int64, device=dev)
        w1 = torch.ones((T,), dtype=torch.float64, device=dev)

    if buf.cast_top2_min_score > 0.0 and R >= 2:
        denom = torch.clamp(best1_s - buf.cast_top2_min_score, min=0.25)
        ratio = torch.clamp((best2_s - buf.cast_top2_min_score) / denom, 0.0, 1.0)
        w2_q6_raw = torch.clamp(_c_llround_tensor(w1 * ratio * 64.0), 0, 64)
        w2_q6 = torch.where(top2_active, w2_q6_raw, torch.zeros_like(w2_q6_raw))
        r2_pack = torch.where(w2_q6 > 0, best2_r & 0xF, torch.zeros_like(best2_r))
    else:
        w2_q6 = torch.zeros((T,), dtype=torch.int64, device=dev)
        r2_pack = torch.zeros((T,), dtype=torch.int64, device=dev)

    packed = ((w2_q6 << 17) | (cq << 8) | (r2_pack << 4) | (best1_r & 0xF)).to(torch.int32)
    out_val = torch.where(abstain, torch.full_like(packed, -1), packed)

    # Branchless write to tok_route and seq_route (sink slot absorbs inactive writes!)
    buf.tok_route[:T].copy_(torch.where(write_tok, out_val, buf.tok_route[:T]))
    prev_sr = buf.seq_route[dst_slots]
    buf.seq_route.scatter_(0, dst_slots, torch.where(write_slot, out_val, prev_sr))

    # --- 2. Read-Only Speculative-Local Leaky-PID Token Gate Eval ---
    K = buf.cast_n_gates
    if K <= 0 or buf.cast_gate_w is None:
        return

    assert buf.cast_gate_bias is not None
    assert buf.cast_gate_kp is not None and buf.cast_gate_ki is not None
    assert buf.cast_gate_kd is not None and buf.cast_gate_gamma is not None
    assert buf.cast_gate_i_max is not None and buf.cast_gate_u_max is not None
    assert buf.cast_gate_threshold is not None

    post_tool = (flags & 0x20) != 0
    if buf.cast_router_full_stream and hc > 1:
        assert buf.cast_gate_mu is not None
        g_mean_h = h_view.to(torch.float64).mean(dim=1) - buf.cast_gate_mu.unsqueeze(0)
        g_inv_norm = torch.rsqrt((g_mean_h * g_mean_h).sum(dim=-1, keepdim=True) + 1e-12)
    else:
        g_mean_h = mean_h
        g_inv_norm = inv_norm
    raw_g = (
        (g_mean_h.unsqueeze(1) * buf.cast_gate_w.unsqueeze(0)).sum(dim=-1) * g_inv_norm
        + buf.cast_gate_bias.unsqueeze(0)
    ).to(torch.float32)  # [T, K]

    elig_cols = []
    ph_clamped = ph.clamp(0, 7)
    for k in range(K):
        pmask = buf.cast_gate_phase_mask[k]
        p_ok = ((pmask >> ph_clamped) & 1) != 0
        pt_ok = post_tool if ((pmask & 0x80) != 0) else torch.ones((T,), dtype=torch.bool, device=dev)
        elig_cols.append((ph != 0) & p_ok & pt_ok)
    elig_k = torch.stack(elig_cols, dim=-1)  # [T, K]
    scores_k = torch.where(elig_k, raw_g, torch.full_like(raw_g, float("nan")))

    buf.pid_preview_scores[:T, :K].copy_(scores_k)
    if K < K_CAST_MAX_TOKEN_GATES:
        buf.pid_preview_scores[:T, K:].fill_(float("nan"))

    # Clone committed PID state strictly locally (NEVER mutates `buf.pid_state`!)
    local_I = buf.pid_state[:, :K, 0].clone()  # [max_seq_slots + 1, K]
    local_eprev = buf.pid_state[:, :K, 1].clone()
    u_out = torch.zeros((T, K), dtype=torch.float32, device=dev)

    valid_slot = (slots >= 0) & (slots < buf.max_seq_slots)
    safe_slots = torch.where(valid_slot, slots, sink_slot)  # [T]
    spec_pos = buf.row_spec_pos[:T]

    # Static loop over speculative depth (1 step for standard decode, M steps for spec verify)
    for step_j in range(buf.max_spec_depth):
        step_mask = (spec_pos == step_j) & valid_slot  # [T]
        active_jk = step_mask.unsqueeze(-1) & elig_k  # [T, K]
        st_I = local_I[safe_slots]  # [T, K]
        st_ep = local_eprev[safe_slots]  # [T, K]

        sc_safe = torch.where(active_jk, scores_k, torch.zeros_like(scores_k))
        e = sc_safe - buf.cast_gate_threshold.unsqueeze(0)
        I_next = torch.clamp(buf.cast_gate_gamma.unsqueeze(0) * st_I + e, min=0.0)
        I_next = torch.minimum(I_next, buf.cast_gate_i_max.unsqueeze(0))
        p_term = buf.cast_gate_kp.unsqueeze(0) * torch.clamp(e, min=0.0)
        i_term = buf.cast_gate_ki.unsqueeze(0) * I_next
        d_term = buf.cast_gate_kd.unsqueeze(0) * torch.clamp(e - st_ep, min=0.0)
        u_step = torch.clamp(p_term + i_term + d_term, min=0.0)
        u_step = torch.minimum(u_step, buf.cast_gate_u_max.unsqueeze(0))

        u_out = torch.where(active_jk, u_step, u_out)

        if buf.max_spec_depth > 1:
            # Update local preview registers for chained speculative rows
            idx_2d = torch.where(
                step_mask.unsqueeze(-1),
                safe_slots.unsqueeze(-1).expand(T, K),
                sink_slot.unsqueeze(-1).expand(T, K),
            )
            local_I.scatter_(0, idx_2d, torch.where(active_jk, I_next, st_I))
            local_eprev.scatter_(0, idx_2d, torch.where(active_jk, e, st_ep))

    buf.pid_preview_u[:T, :K].copy_(u_out)
    if K < K_CAST_MAX_TOKEN_GATES:
        buf.pid_preview_u[:T, K:].zero_()


def _static_hc_cast_add_layer(
    h_view: torch.Tensor,  # [T, hc, D] orig_dtype
    buf: StaticBatchBuffers,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless `hc_cast_add` (all 3 geometries + broadcast/per-stream + post-router PID)."""
    T, hc, D = h_view.shape
    orig_dtype = h_view.dtype
    dev = h_view.device
    modified = torch.zeros((T,), dtype=torch.bool, device=dev)

    if (
        not buf.cast_enabled
        or buf.cast_dir_bank is None
        or layer_idx < buf.cast_first
        or layer_idx > buf.cast_last
        or layer_idx < 0
        or layer_idx >= buf.cast_dir_bank.shape[0]
    ):
        return h_view, modified

    assert buf.cast_dir_bank is not None and buf.cast_route_map_shifted is not None
    assert buf.cast_expert_modes is not None and buf.cast_target_proj is not None

    post_router = layer_idx >= buf.cast_router_layer
    R = buf.cast_n_routes
    flags = buf.row_cast_on[:T]
    per_tok = (flags & 0x10) != 0
    phase = flags & 0xF

    base_phase_ok = ((~per_tok) | post_router) & (
        ((phase >= 2) & (phase <= 4)) | (((phase == 5) | (phase == 6)) & post_router)
    )
    eff_ph = torch.where((phase == 5) | (phase == 6), torch.full_like(phase, 4), phase)
    p_idx = (eff_ph - 2).clamp(0, 2).to(torch.long)

    slots = ((flags >> 8) & 0xFFF).to(torch.long)
    safe_slots = slots.clamp(0, buf.max_seq_slots)
    lat_sr = buf.seq_route[safe_slots]
    tok_sr = buf.tok_route[:T]
    sr_vals = torch.where(per_tok, tok_sr, lat_sr)

    r1 = (sr_vals & 0xF).to(torch.long)
    r2 = ((sr_vals >> 4) & 0xF).to(torch.long)
    valid_sr = base_phase_ok & (sr_vals >= 0) & (r1 < R)

    r1_safe = torch.where(valid_sr, r1, torch.full_like(r1, R))
    r2_safe = torch.where(valid_sr & (r2 < R), r2, torch.full_like(r2, R))

    sq = (flags >> 20) & 0x3FF
    step_alpha = torch.where(
        sq != 0, sq.to(torch.float32) * (1.0 / 128.0), torch.ones((T,), dtype=torch.float32, device=dev)
    )
    cq = (sr_vals >> 8) & 0x1FF
    w1 = torch.where(
        cq != 0, cq.to(torch.float32) * (1.0 / 128.0), torch.ones((T,), dtype=torch.float32, device=dev)
    )
    w2 = ((sr_vals >> 17) & 0x7F).to(torch.float32) * (1.0 / 64.0)

    e1_s = buf.cast_route_map_shifted[r1_safe, p_idx]  # 0 = zero/inactive, else expert+1
    e2_cand = buf.cast_route_map_shifted[r2_safe, p_idx]
    e2_s = torch.where((w2 > 0.0) & (e2_cand != e1_s), e2_cand, torch.zeros_like(e2_cand))

    has_e = valid_sr & ((e1_s > 0) | (e2_s > 0))
    eff_s1 = torch.where(e1_s > 0, w1 * step_alpha, torch.zeros_like(w1))
    eff_s2 = torch.where(e2_s > 0, w2 * step_alpha, torch.zeros_like(w2))

    dir_layer = buf.cast_dir_bank[layer_idx]  # [E+1, hc, D] (row 0 = exact zeros)
    v_tot = eff_s1[:, None, None] * dir_layer[e1_s] + eff_s2[:, None, None] * dir_layer[e2_s]

    h_cur = h_view
    if not buf.cast_has_steer_geom:
        h_steered = (h_cur.to(torch.float32) + v_tot).to(orig_dtype)
    else:
        m1 = buf.cast_expert_modes[e1_s]
        m2 = buf.cast_expert_modes[e2_s]
        row_mode = torch.maximum(m1, m2)
        mode_e = torch.where(e1_s > 0, e1_s, e2_s)
        mode_e = torch.where(
            (row_mode == INJECT_CLAMPED_NORM_PRESERVING) & (m1 != 2) & (m2 == 2),
            e2_s,
            mode_e,
        )
        tp = buf.cast_target_proj[layer_idx, mode_e]  # [T, hc]
        h_steered = _apply_stream_steer_branchless(
            h_cur.to(torch.float32), v_tot, row_mode, tp
        ).to(orig_dtype)

    h_cur = torch.where(has_e[:, None, None], h_steered, h_cur)
    modified = modified | has_e

    # Post-router Leaky-PID gate steering (K <= 4 static loop)
    if post_router and buf.cast_n_gates > 0:
        for k in range(buf.cast_n_gates):
            ge_s = buf.cast_gate_expert_shifted[k]
            if ge_s <= 0:
                continue
            u_k = buf.pid_preview_u[:T, k]  # [T]
            active_g = (phase != 0) & (u_k > 0.0)
            dg = dir_layer[ge_s].unsqueeze(0)  # [1, hc, D]
            v_g = u_k[:, None, None] * dg
            h_g = _apply_stream_steer_branchless(
                h_cur.to(torch.float32),
                v_g,
                buf.cast_gate_inject_mode[k],
                buf.cast_gate_target_proj[k],
            ).to(orig_dtype)
            h_cur = torch.where(active_g[:, None, None], h_g, h_cur)
            modified = modified | active_g

    return h_cur, modified


def apply_static_layer(
    h_2d: torch.Tensor,
    buf: StaticBatchBuffers,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute full Radiance layer order (`hc_project` -> `hc_cast_route`+`PID` -> `hc_cast_add`)
    using 100% branchless static GPU buffers."""
    T = h_2d.shape[0]
    hc = buf.registry.n_hc
    D = h_2d.shape[1] // hc
    h_view = h_2d.reshape(T, hc, D)

    # 1. Stacked hc_project (unconditional + conditional 65d3d0c1)
    h_cur, mod_proj = _static_hc_project_layer(h_view, buf, layer_idx)

    # 2. CAST router + Rank-R OOD + read-only Leaky-PID preview at router_layer
    if buf.cast_enabled and layer_idx == buf.cast_router_layer:
        _static_hc_cast_route_and_gates(h_cur, buf)

    # 3. CAST expert steering + post-router PID gates
    h_cur, mod_cast = _static_hc_cast_add_layer(h_cur, buf, layer_idx)

    return h_cur.reshape(T, hc * D), (mod_proj | mod_cast)


# ---------------------------------------------------------------------------
# Global Handle Table + `torch.library.custom_op` (Zero Graph Breaks!)
# ---------------------------------------------------------------------------

_BUFFERS_LOCK = threading.RLock()
_NEXT_HANDLE_ID = 1
_BUFFERS_TABLE: dict[int, weakref.ref[StaticBatchBuffers]] = {}


def register_static_buffers(buf: StaticBatchBuffers) -> int:
    global _NEXT_HANDLE_ID
    with _BUFFERS_LOCK:
        hid = _NEXT_HANDLE_ID
        _NEXT_HANDLE_ID += 1
        _BUFFERS_TABLE[hid] = weakref.ref(buf)
        return hid


def _lookup_buffers(handle_id: int) -> StaticBatchBuffers | None:
    ref = _BUFFERS_TABLE.get(handle_id)
    return ref() if ref is not None else None


@torch.library.custom_op(
    "vllm_cast_v3::apply_layer_inplace",
    mutates_args=("hidden_states",),
)
def apply_layer_inplace_op(
    hidden_states: torch.Tensor,
    layer_idx: int,
    handle_id: int,
) -> None:
    """In-place branchless CAST v3+ + Conditional Projection custom op for plain tensor layers."""
    buf = _lookup_buffers(handle_id)
    if buf is None or (not buf.cast_enabled and not buf.proj_enabled):
        return
    orig_shape = hidden_states.shape
    h_2d = hidden_states.reshape(-1, orig_shape[-1])
    if h_2d.shape[0] > buf.max_tokens:
        buf.ensure_capacity(h_2d.shape[0])
    h_out, mod = apply_static_layer(h_2d, buf, layer_idx)
    # Branchless write-back preserving exact original bits on unmodified rows!
    out_h = torch.where(mod[:, None], h_out, h_2d).reshape(orig_shape)
    hidden_states.copy_(out_h)


@apply_layer_inplace_op.register_fake
def _apply_layer_inplace_fake(
    hidden_states: torch.Tensor,
    layer_idx: int,
    handle_id: int,
) -> None:
    return None


@torch.library.custom_op(
    "vllm_cast_v3::apply_layer_residual",
    mutates_args=("hidden_states", "residual"),
)
def apply_layer_residual_op(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_idx: int,
    handle_id: int,
) -> None:
    """In-place branchless CAST v3+ + Conditional Projection custom op for vLLM
    fused-add-RMSNorm `(hidden_states, residual)` decoder layers.

    For modified rows: sets `residual = h_steered`, `hidden_states = 0` (zero
    cancellation error!).
    For unmodified / CUDA-graph padding rows: preserves exact original
    `(hidden_states, residual)` bit-for-bit (`0.0f` diff!).
    """
    buf = _lookup_buffers(handle_id)
    if buf is None or (not buf.cast_enabled and not buf.proj_enabled):
        return
    orig_shape = hidden_states.shape
    h_2d = hidden_states.reshape(-1, orig_shape[-1])
    r_2d = residual.reshape(-1, orig_shape[-1])
    if h_2d.shape[0] > buf.max_tokens:
        buf.ensure_capacity(h_2d.shape[0])
    h_full = h_2d + r_2d
    h_steered, mod = apply_static_layer(h_full, buf, layer_idx)
    m_col = mod[:, None]
    new_h = torch.where(m_col, torch.zeros_like(h_2d), h_2d).reshape(orig_shape)
    new_r = torch.where(m_col, h_steered, r_2d).reshape(orig_shape)
    hidden_states.copy_(new_h)
    residual.copy_(new_r)


@apply_layer_residual_op.register_fake
def _apply_layer_residual_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_idx: int,
    handle_id: int,
) -> None:
    return None
