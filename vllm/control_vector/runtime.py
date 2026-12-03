# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact vectorized PyTorch implementation of Radiance CAST v3+ and Conditional Projection.

Mathematical parity targets Radiance `libref/ref_hc.cpp` and `core/cvec.cpp`:
- `hc_cast_route`: hc stream averaging, `router.mu` centering, `rsqrt(ss + 1e-12)`,
  Rank-R Subspace OOD abstention (`d_ood = sqrt(max(0, 1 - ||U_ood^T z||^2)) > tau`),
  linear router logits + bias, `min_margin` / `soft_margin`, Dynamic Top-2 blending.
- `hc_token_gate_eval`: strictly read-only speculative-local Leaky-PID preview
  chaining across draft tokens `0..M-1` per sequence card.
- `cast_pid_commit_rows`: exact post-accept host/device commit of `(I, e_prev)`.
- `hc_cast_add`: `additive`, `norm_preserving`, `clamped_norm_preserving` (`target_proj`),
  broadcast `[D, E]` and per-stream `[hc*D, E]`, plus post-router PID gate steering.
- `hc_project`: unconditional `project`/`add` AND Generic Conditional Projection
  (`65d3d0c1`) with exact `0.0f` no-op when `active == 0` and bit-exact parity when `active == 1`.

Runs natively on CUDA (H100), ROCm (R9700), and CPU in fp32 (cleanly casting at
the bf16/fp16 residual boundary).
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch

from .loader import (
    INJECT_ADDITIVE,
    INJECT_CLAMPED_NORM_PRESERVING,
    INJECT_NORM_PRESERVING,
    K_CAST_MAX_TOKEN_GATES,
    CastBundle,
    CastTokenGateConfig,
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

logger = logging.getLogger(__name__)


def _trace_enabled() -> bool:
    v = os.environ.get("RADIANCE_CAST_TRACE", "")
    return bool(v) and v != "0"


def _c_llround(x: float) -> int:
    """C99 `std::llround` half-away-from-zero semantics (matches libref exact packing)."""
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


def _c_llround_tensor(x: torch.Tensor) -> torch.Tensor:
    """Vectorized C99 `llround` (half-away-from-zero) for float tensors."""
    return torch.where(x >= 0.0, torch.floor(x + 0.5), -torch.floor(-x + 0.5)).to(torch.int64)


# ---------------------------------------------------------------------------
# 1. hc_cast_route
# ---------------------------------------------------------------------------


@torch.no_grad()
def hc_cast_route(
    h: torch.Tensor,
    bundle: CastBundle,
    on: torch.Tensor,
    seq_route: torch.Tensor,
    *,
    hc: int = 1,
    tok_route: torch.Tensor | None = None,
    ood_dist: torch.Tensor | None = None,
    use_fp64_accum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact port of Radiance `ref_hc_cast_route` (`libref/ref_hc.cpp:396-537`).

    Args:
        h: `[rows, hc * D]` hidden states (fp32/bf16/fp16).
        bundle: Loaded `CastBundle`.
        on: `[rows]` int32 `cast_on_rows` flags.
        seq_route: `[max_slots]` int32 per-sequence latched route buffer (mutated in place).
        hc: Number of hyper-connection streams (`1` for dense models, `4` for QFN).
        tok_route: Optional `[rows]` int32 per-token route scratch (allocated if needed).
        ood_dist: Optional `[max_slots]` fp32 OOD distance buffer (mutated in place).
        use_fp64_accum: Optional fp64 accumulation (default fp32 for GPU speed; fp32 stays < 1e-6 vs libref).
    """
    rows = h.shape[0]
    D = bundle.n_embd
    R = bundle.n_routes
    device = h.device
    accum_dtype = torch.float64 if use_fp64_accum else torch.float32

    flags = on.to(device=device, dtype=torch.int32)
    per_tok = (flags & 0x10) != 0
    ph = flags & 0xF

    # Eligible rows: (!per_tok and ph in {1, 5, 6}) or (per_tok and ph != 0)
    eligible = ((~per_tok) & ((ph == 1) | (ph == 5) | (ph == 6))) | (per_tok & (ph != 0))
    if not bool(torch.any(eligible).item()):
        return seq_route, tok_route

    if tok_route is None and bool(torch.any(per_tok & eligible).item()):
        tok_route = torch.full((rows,), -1, dtype=torch.int32, device=device)

    elig_idx = torch.nonzero(eligible, as_tuple=False).squeeze(-1)
    elig_flags = flags[elig_idx]
    elig_per_tok = per_tok[elig_idx]
    elig_ph = ph[elig_idx]
    elig_slots = (elig_flags >> 8) & 0xFFF

    max_slots = seq_route.shape[0]
    write_tok = elig_per_tok & (tok_route is not None)
    write_slot = (
        ((~elig_per_tok) | (elig_ph == 1) | (elig_ph == 5))
        & (elig_slots >= 0)
        & (elig_slots < max_slots)
        & ((~elig_per_tok) | (elig_slots < 256))
    )
    active = write_tok | write_slot
    if not bool(torch.any(active).item()):
        return seq_route, tok_route

    elig_idx = elig_idx[active]
    elig_slots = elig_slots[active]
    write_tok = write_tok[active]
    write_slot = write_slot[active]

    # Average across hc streams, center by router.mu, unit-normalize with rsqrt(ss + 1e-12).
    # Router runs once per step (R <= 16, ood_rank <= 128), so fp64 accumulation matches
    # Radiance libref's exact double-precision normalization & OOD distance with zero
    # batch-size GEMM/GEMV drift and negligible compute cost.
    accum_dtype = torch.float64
    full_stream = bool(bundle.router_full_stream) and hc > 1
    if full_stream:
        h_feat = h[elig_idx].reshape(-1, hc * D).to(accum_dtype)  # [M, hc * D]
    else:
        h_sel = h[elig_idx].reshape(-1, hc, D).to(accum_dtype)
        h_feat = h_sel.mean(dim=1)  # [M, D]
    mu = bundle.router_mu.to(device=device, dtype=accum_dtype)
    mean_h = h_feat - mu
    ss = (mean_h * mean_h).sum(dim=-1, keepdim=True)  # [M, 1]
    inv_norm = torch.rsqrt(ss + 1e-12)
    z = mean_h * inv_norm  # [M, rw]

    M = z.shape[0]
    ood_abstain = torch.zeros((M,), dtype=torch.bool, device=device)

    # Rank-R Subspace OOD abstention
    if bundle.has_ood and bundle.ood_basis is not None:
        u_ood = bundle.ood_basis.to(device=device, dtype=accum_dtype)  # [R_ood, D]
        proj = (mean_h.unsqueeze(1) * u_ood.unsqueeze(0)).sum(dim=-1) * inv_norm  # [M, R_ood]
        proj_sq = (proj * proj).sum(dim=-1)  # [M]
        d_ood = torch.sqrt(torch.clamp(1.0 - proj_sq, min=0.0))  # [M]
        if ood_dist is not None:
            ws_mask = write_slot & (elig_slots < ood_dist.shape[0])
            if bool(torch.any(ws_mask).item()):
                ood_dist[elig_slots[ws_mask].long()] = d_ood[ws_mask].to(torch.float32)
        if bundle.ood_max_dist > 0.0:
            ood_abstain = d_ood > float(bundle.ood_max_dist)

    # Linear router logits = W @ z + bias (row-independent reduction -> batch-size invariant)
    W = bundle.router_w.to(device=device, dtype=accum_dtype)  # [R, D]
    bias = bundle.router_bias.to(device=device, dtype=accum_dtype)  # [R]
    logits = (mean_h.unsqueeze(1) * W.unsqueeze(0)).sum(dim=-1) * inv_norm + bias.unsqueeze(0)  # [M, R]

    # Compute packed route code per active row (exact tie-break + compat mask + rounding)
    logits_cpu = logits.detach().cpu().tolist()
    abstain_cpu = ood_abstain.detach().cpu().tolist()
    compat_mask = bundle.compat_mask
    min_margin = float(bundle.min_margin)
    soft_margin = float(bundle.soft_margin)
    top2_min_score = float(bundle.top2_min_score)

    out_vals: list[int] = []
    for row_i in range(M):
        if abstain_cpu[row_i]:
            out_vals.append(-1)
            continue
        sc_row = logits_cpu[row_i]
        best1_r, best2_r = -1, -1
        best1_s, best2_s, best3_s = -1e30, -1e30, -1e30
        for c in range(R):
            sc = sc_row[c]
            if sc > best1_s:
                best3_s = best2_s
                best2_s, best2_r = best1_s, best1_r
                best1_s, best1_r = sc, c
            elif sc > best2_s:
                best3_s = best2_s
                best2_s, best2_r = sc, c
            elif sc > best3_s:
                best3_s = sc

        top2_active = False
        if (
            top2_min_score > 0.0
            and R >= 2
            and best1_r >= 0
            and best2_r >= 0
            and best2_s >= top2_min_score
        ):
            cmask = compat_mask[best1_r] if best1_r < len(compat_mask) else 0
            top2_active = ((cmask >> best2_r) & 1) != 0

        if top2_active:
            margin = (best1_s - best3_s) if R >= 3 else best1_s
        else:
            margin = best1_s - best2_s

        best = best1_r
        if R > 1 and margin < min_margin:
            best = -1

        if best < 0:
            out_vals.append(-1)
            continue

        w1 = 1.0
        cq = 0
        if soft_margin > 0.0 and R > 1:
            conf = max(0.25, min(1.0, margin / soft_margin))
            cq = max(32, min(128, _c_llround(conf * 128.0)))
            w1 = cq * (1.0 / 128.0)

        w2_q6 = 0
        r2_pack = 0
        if top2_active:
            denom = max(0.25, best1_s - top2_min_score)
            ratio = max(0.0, min(1.0, (best2_s - top2_min_score) / denom))
            w2 = w1 * ratio
            w2_q6 = max(0, min(64, _c_llround(w2 * 64.0)))
            if w2_q6 > 0:
                r2_pack = best2_r & 0xF

        out_val = (w2_q6 << 17) | (cq << 8) | (r2_pack << 4) | (best & 0xF)
        out_vals.append(out_val)

    out_t = torch.tensor(out_vals, dtype=torch.int32, device=device)
    if tok_route is not None and bool(torch.any(write_tok).item()):
        tok_route[elig_idx[write_tok].long()] = out_t[write_tok]
    if bool(torch.any(write_slot).item()):
        seq_route[elig_slots[write_slot].long()] = out_t[write_slot]

    return seq_route, tok_route


# ---------------------------------------------------------------------------
# 2. hc_token_gate_eval & cast_pid_commit_rows (Commit-Only Leaky-PID)
# ---------------------------------------------------------------------------


@torch.no_grad()
def hc_token_gate_eval(
    h: torch.Tensor,
    bundle: CastBundle,
    on: torch.Tensor,
    pid_state_const: torch.Tensor,
    *,
    hc: int = 1,
    n_gates_stride: int = K_CAST_MAX_TOKEN_GATES,
    use_fp64_accum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact port of Radiance `ref_hc_token_gate_eval` (`libref/ref_hc.cpp:723-835`).

    STRICTLY READ-ONLY on `pid_state_const`! Chains speculative draft rows `0..M-1`
    in local preview registers per sequence slot so speculative verification produces
    bit-for-bit identical control outputs `u_t` to non-speculative decoding, while
    allowing rejected suffixes to be discarded with zero state contamination.

    Returns:
        (row_scores [rows, n_gates_stride], row_u [rows, n_gates_stride]) fp32 tensors.
        Phase-ineligible rows have `NaN` in `row_scores` and `0.0` in `row_u`.
    """
    rows = h.shape[0]
    D = bundle.n_embd
    device = h.device
    accum_dtype = torch.float64 if use_fp64_accum else torch.float32
    K_active = min(len(bundle.gates), n_gates_stride, K_CAST_MAX_TOKEN_GATES)

    row_scores = torch.full(
        (rows, n_gates_stride), float("nan"), dtype=torch.float32, device=device
    )
    row_u = torch.zeros((rows, n_gates_stride), dtype=torch.float32, device=device)
    if K_active == 0 or bundle.gate_w is None:
        return row_scores, row_u

    flags = on.to(device=device, dtype=torch.int32)
    ph = flags & 0xF
    post_tool = (flags & 0x20) != 0

    # Pass 1: eligibility mask [rows, K_active] & raw probe scores
    elig = torch.zeros((rows, K_active), dtype=torch.bool, device=device)
    for k in range(K_active):
        pmask = bundle.gates[k].phase_mask & 0xFF
        phase_bit = ((pmask >> ph.clamp(0, 7)) & 1) != 0
        pt_ok = True if ((pmask & 0x80) == 0) else post_tool
        elig[:, k] = (ph != 0) & phase_bit & pt_ok

    any_elig = elig.any(dim=1)
    if bool(torch.any(any_elig).item()):
        # Row-independent fp64 dot reduction guarantees 0.0f bit-exact invariance
        # between speculative multi-row verify (M > 1) and single-token decode (M == 1),
        # matching Radiance libref's double-precision probe evaluation.
        probe_dtype = torch.float64
        e_idx = torch.nonzero(any_elig, as_tuple=False).squeeze(-1)
        h_sel = h[e_idx].reshape(-1, hc, D).to(probe_dtype)
        h_avg = h_sel.mean(dim=1)
        mu = bundle.router_mu.to(device=device, dtype=probe_dtype)
        if bool(bundle.router_full_stream) and hc > 1 and mu.numel() == hc * D:
            mu = mu.reshape(hc, D).mean(dim=0)
        mean_h = h_avg - mu
        ss = (mean_h * mean_h).sum(dim=-1, keepdim=True)
        inv_norm = torch.rsqrt(ss + 1e-12)

        W = bundle.gate_w[:K_active].to(device=device, dtype=probe_dtype)  # [K_active, D]
        b = torch.tensor(
            [g.bias for g in bundle.gates[:K_active]], dtype=probe_dtype, device=device
        )
        raw = ((mean_h.unsqueeze(1) * W.unsqueeze(0)).sum(dim=-1) * inv_norm + b.unsqueeze(0)).to(
            torch.float32
        )  # [M, K_active]

        sub_scores = torch.where(
            elig[e_idx], raw, torch.full_like(raw, float("nan"))
        )
        row_scores[e_idx, :K_active] = sub_scores

    # Pass 2: speculative-local Leaky-PID preview chained per sequence slot
    # NEVER mutates `pid_state_const`!
    import numpy as np

    max_slots = pid_state_const.shape[0]
    local_st = pid_state_const.detach().cpu().clone().numpy()  # [max_slots, stride, 2]
    sc_cpu = row_scores.detach().cpu().numpy()
    u_cpu = row_u.detach().cpu().numpy()
    slots_cpu = ((flags >> 8) & 0xFFF).detach().cpu().tolist()

    for r in range(rows):
        slot = slots_cpu[r]
        if slot < 0 or slot >= max_slots:
            continue
        for k in range(K_active):
            sc = np.float32(sc_cpu[r, k])
            if not math.isfinite(float(sc)):
                u_cpu[r, k] = np.float32(0.0)
                continue
            g = bundle.gates[k]
            st_I = np.float32(local_st[slot, k, 0])
            st_eprev = np.float32(local_st[slot, k, 1])

            # Match exact fp32 scalar arithmetic of ref_hc.cpp:818-831
            e = np.float32(sc - np.float32(g.threshold))
            I_next = np.float32(np.float32(g.gamma) * st_I + e)
            if I_next < np.float32(0.0):
                I_next = np.float32(0.0)
            if I_next > np.float32(g.i_max):
                I_next = np.float32(g.i_max)
            p_term = np.float32(np.float32(g.kp) * (e if e > np.float32(0.0) else np.float32(0.0)))
            i_term = np.float32(np.float32(g.ki) * I_next)
            d_err = np.float32(e - st_eprev)
            d_term = np.float32(np.float32(g.kd) * (d_err if d_err > np.float32(0.0) else np.float32(0.0)))
            u = np.float32(np.float32(p_term + i_term) + d_term)
            if u < np.float32(0.0):
                u = np.float32(0.0)
            if u > np.float32(g.u_max):
                u = np.float32(g.u_max)

            u_cpu[r, k] = u
            local_st[slot, k, 0] = I_next
            local_st[slot, k, 1] = e

    row_u = torch.from_numpy(u_cpu).to(device=device, dtype=torch.float32)
    return row_scores, row_u


@torch.no_grad()
def cast_pid_commit_rows(
    gates: list[CastTokenGateConfig],
    card: int,
    row_scores: torch.Tensor,
    pid_state: torch.Tensor,
    pid_last_u: torch.Tensor | None = None,
) -> int:
    """Exact port of Radiance `cast_pid_commit_rows` (`core/cvec.cpp`, commit `1ea54785`).

    Advances committed `(I, e_prev)` state for sequence slot `card` ONLY over
    the accepted rows in `row_scores` (`[n_committed_rows, stride]`).
    If `pid_last_u` (`[max_slots, stride]` fp32) is provided, also records the
    committed control output `u` for Stage-2 zero-KV `</think>` exit.
    """
    import numpy as np

    max_slots = pid_state.shape[0]
    stride = pid_state.shape[1]
    if card < 0 or card >= max_slots or row_scores.numel() == 0:
        return 0
    K = min(len(gates), stride, row_scores.shape[-1])
    sc_cpu = row_scores.detach().cpu().numpy()
    st_slice = pid_state[card].detach().cpu().clone().numpy()  # [stride, 2]
    last_u_slice = (
        pid_last_u[card].detach().cpu().clone().numpy()
        if pid_last_u is not None and card < pid_last_u.shape[0]
        else None
    )

    updated = 0
    for j in range(sc_cpu.shape[0]):
        for k in range(K):
            sc = np.float32(sc_cpu[j, k])
            if not math.isfinite(float(sc)):
                continue
            g = gates[k]
            e = np.float32(sc - np.float32(g.threshold))
            I_next = np.float32(np.float32(g.gamma) * np.float32(st_slice[k, 0]) + e)
            if I_next < np.float32(0.0):
                I_next = np.float32(0.0)
            if I_next > np.float32(g.i_max):
                I_next = np.float32(g.i_max)
            if last_u_slice is not None and k < last_u_slice.shape[0]:
                p_term = np.float32(
                    np.float32(g.kp) * (e if e > np.float32(0.0) else np.float32(0.0))
                )
                i_term = np.float32(np.float32(g.ki) * I_next)
                d_err = np.float32(e - np.float32(st_slice[k, 1]))
                d_term = np.float32(
                    np.float32(g.kd) * (d_err if d_err > np.float32(0.0) else np.float32(0.0))
                )
                u = np.float32(np.float32(p_term + i_term) + d_term)
                if u < np.float32(0.0):
                    u = np.float32(0.0)
                if u > np.float32(g.u_max):
                    u = np.float32(g.u_max)
                last_u_slice[k] = u
            st_slice[k, 0] = I_next
            st_slice[k, 1] = e
            updated += 1

    if updated > 0:
        pid_state[card].copy_(torch.from_numpy(st_slice).to(device=pid_state.device, dtype=torch.float32))
        if last_u_slice is not None and pid_last_u is not None:
            pid_last_u[card].copy_(
                torch.from_numpy(last_u_slice).to(device=pid_last_u.device, dtype=torch.float32)
            )
    return updated


# ---------------------------------------------------------------------------
# 3. hc_cast_add (additive, norm_preserving, clamped_norm_preserving + PID gates)
# ---------------------------------------------------------------------------


def _apply_stream_steer_vec(
    h_stream: torch.Tensor,  # [M, D] fp32 or fp64
    v_total: torch.Tensor,  # [M, D] fp32 or fp64
    mode: int,
    target_proj: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Vectorized port of `ref_apply_stream_steer` (`libref/ref_hc.cpp:545-591`)."""
    if mode == INJECT_ADDITIVE:
        return h_stream + v_total

    h_sq = (h_stream * h_stream).sum(dim=-1, keepdim=True)  # [M, 1]
    v_sq = (v_total * v_total).sum(dim=-1, keepdim=True)  # [M, 1]
    hv = (h_stream * v_total).sum(dim=-1, keepdim=True)  # [M, 1]
    valid = (h_sq > 1e-24) & (v_sq > 1e-24)

    h_norm = torch.sqrt(torch.clamp(h_sq, min=1e-24))
    v_norm = torch.sqrt(torch.clamp(v_sq, min=1e-24))

    if mode == INJECT_NORM_PRESERVING:
        post_sq = torch.clamp(h_sq + 2.0 * hv + v_sq, min=1e-24)
        renorm = h_norm * torch.rsqrt(post_sq)
        out = (h_stream + v_total) * renorm
        return torch.where(valid, out, h_stream)

    # INJECT_CLAMPED_NORM_PRESERVING (mode == 2)
    proj = hv / v_norm
    if isinstance(target_proj, torch.Tensor):
        tp = target_proj.to(device=h_stream.device, dtype=h_stream.dtype).reshape(-1, 1)
    else:
        tp = torch.full_like(proj, float(target_proj))
    delta = tp - proj
    needs_steer = valid & (delta > 0.0)
    delta_clamped = torch.minimum(torch.clamp(delta, min=0.0), v_norm)
    step = delta_clamped / v_norm
    post_sq = torch.clamp(h_sq + 2.0 * delta_clamped * proj + delta_clamped * delta_clamped, min=1e-24)
    renorm = h_norm * torch.rsqrt(post_sq)
    out = (h_stream + step * v_total) * renorm
    return torch.where(needs_steer, out, h_stream)


@torch.no_grad()
def hc_cast_add(
    h: torch.Tensor,
    bundle: CastBundle,
    layer_idx: int,
    on: torch.Tensor,
    seq_route: torch.Tensor,
    *,
    hc: int = 1,
    tok_route: torch.Tensor | None = None,
    gate_u: torch.Tensor | None = None,
    use_fp64_accum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact port of Radiance `ref_hc_cast_add` (`libref/ref_hc.cpp:593-721`).

    Returns:
        `(h_out, modified_mask)` where `modified_mask` is `[rows]` bool so callers
        can preserve bit-exact unmodified rows.
    """
    rows = h.shape[0]
    D = bundle.n_embd
    device = h.device
    orig_dtype = h.dtype
    accum_dtype = torch.float64 if use_fp64_accum else torch.float32
    modified = torch.zeros((rows,), dtype=torch.bool, device=device)

    if layer_idx < bundle.first or layer_idx > bundle.last:
        return h, modified

    post_router = layer_idx >= bundle.router_layer
    per_stream = hc > 1 and bundle.dir_streams == hc
    dir_layer = bundle.dir_data[layer_idx].to(device=device, dtype=accum_dtype)  # [E, dir_w]
    rmap = bundle.route_map.to(device=device)  # [R, 3]
    E = bundle.n_experts
    R = bundle.n_routes

    flags = on.to(device=device, dtype=torch.int32)
    per_tok = (flags & 0x10) != 0
    phase = flags & 0xF
    base_phase_ok = ((~per_tok) | post_router) & (
        ((phase >= 2) & (phase <= 4)) | (((phase == 5) | (phase == 6)) & post_router)
    )

    h_work: torch.Tensor | None = None  # lazily allocated [rows, hc, D] in accum_dtype

    # ---- Base CAST expert steering ----
    if bool(torch.any(base_phase_ok).item()):
        b_idx = torch.nonzero(base_phase_ok, as_tuple=False).squeeze(-1)
        b_flags = flags[b_idx]
        b_pt = per_tok[b_idx]
        b_ph = phase[b_idx]
        eff_ph = torch.where((b_ph == 5) | (b_ph == 6), torch.full_like(b_ph, 4), b_ph)

        sr_vals = torch.full((b_idx.shape[0],), -1, dtype=torch.int32, device=device)
        if tok_route is not None:
            pt_mask = b_pt & (b_idx < tok_route.shape[0])
            if bool(torch.any(pt_mask).item()):
                sr_vals[pt_mask] = tok_route[b_idx[pt_mask].long()]
        slots = (b_flags >> 8) & 0xFFF
        lat_mask = (~b_pt) & (slots >= 0) & (slots < seq_route.shape[0])
        if bool(torch.any(lat_mask).item()):
            sr_vals[lat_mask] = seq_route[slots[lat_mask].long()]

        valid_sr = sr_vals >= 0
        if bool(torch.any(valid_sr).item()):
            b_idx = b_idx[valid_sr]
            b_flags = b_flags[valid_sr]
            eff_ph = eff_ph[valid_sr]
            sr_vals = sr_vals[valid_sr]

            r1 = sr_vals & 0xF
            r2 = (sr_vals >> 4) & 0xF
            valid_r1 = r1 < R
            b_idx = b_idx[valid_r1]
            b_flags = b_flags[valid_r1]
            eff_ph = eff_ph[valid_r1]
            sr_vals = sr_vals[valid_r1]
            r1 = r1[valid_r1]
            r2 = r2[valid_r1]

            if b_idx.numel() > 0:
                sq = (b_flags >> 20) & 0x3FF
                step_alpha = torch.where(
                    sq != 0, sq.to(accum_dtype) * (1.0 / 128.0), torch.ones_like(sq, dtype=accum_dtype)
                )
                cq = (sr_vals >> 8) & 0x1FF
                w1 = torch.where(
                    cq != 0, cq.to(accum_dtype) * (1.0 / 128.0), torch.ones_like(cq, dtype=accum_dtype)
                )
                w2_q6 = (sr_vals >> 17) & 0x7F
                w2 = w2_q6.to(accum_dtype) * (1.0 / 64.0)

                p_idx = (eff_ph - 2).long()
                e1_raw = rmap[r1.long(), p_idx]
                e1 = torch.where((e1_raw >= 0) & (e1_raw < E), e1_raw, torch.full_like(e1_raw, -1))

                e2 = torch.full_like(e1, -1)
                has_w2 = (w2 > 0.0) & (r2 < R)
                if bool(torch.any(has_w2).item()):
                    e2_cand = rmap[r2[has_w2].long(), p_idx[has_w2]]
                    ok_e2 = (e2_cand >= 0) & (e2_cand < E) & (e2_cand != e1[has_w2])
                    e2_sub = torch.where(ok_e2, e2_cand, torch.full_like(e2_cand, -1))
                    e2[has_w2] = e2_sub

                has_e = (e1 >= 0) | (e2 >= 0)
                if bool(torch.any(has_e).item()):
                    b_idx = b_idx[has_e]
                    e1 = e1[has_e]
                    e2 = e2[has_e]
                    eff_s1 = (w1 * step_alpha)[has_e]
                    eff_s2 = (w2 * step_alpha)[has_e]

                    if h_work is None:
                        h_work = h.reshape(rows, hc, D).to(accum_dtype).clone()

                    # Build combined delta [M, hc, D]
                    M = b_idx.shape[0]
                    dir_reshaped = (
                        dir_layer.reshape(E, hc, D)
                        if per_stream
                        else dir_layer.reshape(E, 1, D).expand(E, hc, D)
                    )
                    v_tot = torch.zeros((M, hc, D), dtype=accum_dtype, device=device)
                    m_e1 = e1 >= 0
                    if bool(torch.any(m_e1).item()):
                        v_tot[m_e1] = v_tot[m_e1] + eff_s1[m_e1, None, None] * dir_reshaped[e1[m_e1].long()]
                    m_e2 = e2 >= 0
                    if bool(torch.any(m_e2).item()):
                        v_tot[m_e2] = v_tot[m_e2] + eff_s2[m_e2, None, None] * dir_reshaped[e2[m_e2].long()]

                    if not bundle.has_steer_geom:
                        h_work[b_idx] = h_work[b_idx] + v_tot
                    else:
                        # Group rows by resolved geometry mode (0, 1, 2)
                        e1_list = e1.detach().cpu().tolist()
                        e2_list = e2.detach().cpu().tolist()
                        em = bundle.expert_inject_mode
                        row_modes: list[int] = []
                        mode_es: list[int] = []
                        for i_m in range(M):
                            a_e, b_e = e1_list[i_m], e2_list[i_m]
                            m1 = em[a_e] if 0 <= a_e < len(em) else 0
                            m2 = em[b_e] if 0 <= b_e < len(em) else 0
                            rm = m1 if m1 >= m2 else m2
                            me = a_e if a_e >= 0 else b_e
                            if rm == INJECT_CLAMPED_NORM_PRESERVING and m1 != 2 and m2 == 2:
                                me = b_e
                            row_modes.append(rm)
                            mode_es.append(me)

                        rm_t = torch.tensor(row_modes, dtype=torch.int32, device=device)
                        me_t = torch.tensor(mode_es, dtype=torch.long, device=device)

                        for gm in (
                            INJECT_ADDITIVE,
                            INJECT_NORM_PRESERVING,
                            INJECT_CLAMPED_NORM_PRESERVING,
                        ):
                            gmask = rm_t == gm
                            if not bool(torch.any(gmask).item()):
                                continue
                            sub_rows = b_idx[gmask]
                            sub_v = v_tot[gmask]
                            for c in range(hc):
                                if gm == INJECT_CLAMPED_NORM_PRESERVING and bundle.target_proj is not None:
                                    s_col = c if per_stream else 0
                                    tp = bundle.target_proj[layer_idx, me_t[gmask], s_col]
                                else:
                                    tp = 0.0
                                h_work[sub_rows, c, :] = _apply_stream_steer_vec(
                                    h_work[sub_rows, c, :], sub_v[:, c, :], gm, tp
                                )

                    modified[b_idx] = True

    # ---- Post-router Leaky-PID gate steering ----
    if post_router and bundle.has_gates and gate_u is not None:
        K_active = min(len(bundle.gates), gate_u.shape[-1], K_CAST_MAX_TOKEN_GATES)
        dir_reshaped = (
            dir_layer.reshape(E, hc, D)
            if per_stream
            else dir_layer.reshape(E, 1, D).expand(E, hc, D)
        )
        for k in range(K_active):
            g = bundle.gates[k]
            if g.expert_idx < 0 or g.expert_idx >= E:
                continue
            u_k = gate_u[:, k].to(device=device, dtype=accum_dtype)
            active_g = (phase != 0) & (u_k > 0.0)
            if not bool(torch.any(active_g).item()):
                continue
            g_idx = torch.nonzero(active_g, as_tuple=False).squeeze(-1)
            if h_work is None:
                h_work = h.reshape(rows, hc, D).to(accum_dtype).clone()
            dg = dir_reshaped[g.expert_idx]  # [hc, D]
            v_g = u_k[g_idx, None, None] * dg.unsqueeze(0)  # [Mg, hc, D]
            for c in range(hc):
                h_work[g_idx, c, :] = _apply_stream_steer_vec(
                    h_work[g_idx, c, :], v_g[:, c, :], g.inject_mode, g.target_proj
                )
            modified[g_idx] = True

    if h_work is None:
        return h, modified

    out_h = h.clone()
    out_h[modified] = h_work[modified].reshape(-1, hc * D).to(orig_dtype)
    return out_h, modified


# ---------------------------------------------------------------------------
# 4. hc_project (unconditional + Generic Conditional Projection 65d3d0c1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def hc_project(
    h: torch.Tensor,
    cv: ControlVector,
    layer_idx: int,
    row_indices: torch.Tensor,
    *,
    hc: int = 1,
    cards: torch.Tensor | None = None,
    cond_phases: torch.Tensor | None = None,
    cond_active: torch.Tensor | None = None,
    cond_score: torch.Tensor | None = None,
    use_fp64_accum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact port of Radiance `ref_hc_project` (`libref/ref_hc.cpp:277-394`, commit `65d3d0c1`).

    Supports:
    - `mode == CvecMode.PROJECT`: `h[r, s] -= scale_l * (h[r, s] . v[l, s]) * v[l, s]`
    - `mode == CvecMode.ADD`:     `h[r, s] += scale_l * v[l, s]`
    - Generic Conditional Projection (`cv.has_condition`):
      - Pass 1 (probe on UNMODIFIED `h` at `layer_idx == cv.condition_layer` for
        prefill-last rows `cond_phase == 2`): computes
        `cos = dot(h_avg - mu, c_hat) / sqrt(||h_avg - mu||^2 + 1e-12)`, latches
        `cond_active[card]` (`cos >= tau`, or `cos <= tau` if `condition_invert`).
      - Pass 2 (apply): skips early-prefill (`ph == 1`), skips `ph == 2` before
        `condition_layer`, and skips `cond_active[card] == 0` with EXACT `0.0f` diff!

    Returns:
        `(h_out, modified_mask)` where `modified_mask` is `[rows]` bool.
    """
    rows = h.shape[0]
    D = cv.n_embd
    device = h.device
    orig_dtype = h.dtype
    accum_dtype = torch.float64 if use_fp64_accum else torch.float32
    modified = torch.zeros((rows,), dtype=torch.bool, device=device)

    if row_indices.numel() == 0:
        return h, modified

    # Pass 1: Conditional probe on unmodified h at condition_layer (even if condition_layer
    # is outside [cv.first, cv.last], probing MUST still happen at condition_layer!).
    has_cond = (
        cv.has_condition
        and cards is not None
        and cond_phases is not None
        and cond_active is not None
        and cond_score is not None
    )
    if has_cond and layer_idx == cv.condition_layer:
        assert cards is not None and cond_phases is not None
        assert cond_active is not None and cond_score is not None
        assert cv.condition_w is not None
        probe_mask = (
            (cond_phases == COND_PHASE_PREFILL_LAST)
            & (cards >= 0)
            & (cards < cond_active.shape[0])
        )
        if bool(torch.any(probe_mask).item()):
            p_rows = row_indices[probe_mask]
            p_cards = cards[probe_mask].long()
            h_sel = h[p_rows].reshape(-1, hc, D).to(accum_dtype)
            h_avg = h_sel.mean(dim=1)  # [Mp, D]
            if cv.condition_has_mu and cv.condition_mu is not None:
                d = h_avg - cv.condition_mu.to(device=device, dtype=accum_dtype)
            else:
                d = h_avg
            chat = cv.condition_w.to(device=device, dtype=accum_dtype)
            dot = (d * chat.unsqueeze(0)).sum(dim=-1)
            ss = (d * d).sum(dim=-1)
            score = (dot * torch.rsqrt(ss + 1e-12)).to(torch.float32)
            tau = float(cv.condition_threshold)
            act = (score <= tau) if cv.condition_invert else (score >= tau)
            cond_active[p_cards] = act.to(torch.int32)
            cond_score[p_cards] = score

    # Pass 2: Apply steering if this layer is covered by the vector's [first, last]
    if not cv.covers(layer_idx):
        return h, modified

    active_rows = row_indices
    if has_cond:
        assert cards is not None and cond_phases is not None and cond_active is not None
        # Mirror ref_hc.cpp:359-371:
        # ph == 0 -> unconditional; ph == 1 -> skip; ph == 2 -> skip if layer < cond_layer;
        # then require cond_active[card] != 0.
        is_uncond = cond_phases == COND_PHASE_UNCOND
        valid_card = (cards >= 0) & (cards < cond_active.shape[0])
        ph_ok = (cond_phases != COND_PHASE_EARLY_PREFILL) & (
            (cond_phases != COND_PHASE_PREFILL_LAST) | (layer_idx >= cv.condition_layer)
        )
        safe_cards = cards.clamp(0, cond_active.shape[0] - 1).long()
        latched_on = cond_active[safe_cards] != 0
        keep = is_uncond | (valid_card & ph_ok & latched_on)
        if not bool(torch.any(keep).item()):
            return h, modified
        active_rows = row_indices[keep]

    sc = float(cv.scales[layer_idx].item())
    if sc == 0.0:
        return h, modified

    per_stream = hc > 1 and cv.dir_streams == hc
    v_row = cv.dir[layer_idx].to(device=device, dtype=accum_dtype)  # [dir_w]
    v_view = v_row.reshape(hc, D) if per_stream else v_row.reshape(1, D).expand(hc, D)

    h_sel = h[active_rows].reshape(-1, hc, D).to(accum_dtype)  # [Ma, hc, D]
    if cv.mode == CvecMode.ADD:
        h_new = h_sel + sc * v_view.unsqueeze(0)
    else:
        # Project: h <- h - (scale * (h . v)) * v  per stream
        dot = (h_sel * v_view.unsqueeze(0)).sum(dim=-1, keepdim=True)  # [Ma, hc, 1]
        g = (dot * sc).to(torch.float32).to(accum_dtype)
        h_new = h_sel - g * v_view.unsqueeze(0)

    out_h = h.clone()
    out_h[active_rows] = h_new.reshape(-1, hc * D).to(orig_dtype)
    modified[active_rows] = True
    return out_h, modified


# ---------------------------------------------------------------------------
# 5. Full Layer Orchestrator (exact Radiance layer dispatch order)
# ---------------------------------------------------------------------------


class CastV3RuntimeEngine:
    """Executes all control-vector operations for a decoder layer in exact Radiance order:

    1. Stacked `hc_project` passes (`0..max_pass-1`: `project`, `add`, conditional `project`)
    2. `hc_cast_route` + read-only `hc_token_gate_eval` at `router_layer`
    3. `hc_cast_add` (base CAST experts + post-router PID gates) on `[cast_first, cast_last]`
    """

    def __init__(self, registry: ControlVectorRegistry, *, use_fp64_accum: bool = False) -> None:
        self.registry = registry
        self.use_fp64_accum = use_fp64_accum

    @torch.no_grad()
    def apply_layer(
        self,
        layer_idx: int,
        h: torch.Tensor,
        plan: BatchControlPlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply all active control-vector operations for `layer_idx` onto `h`.

        `h` may be `[T, hc * D]` or `[B, S, hc * D]` (automatically flattened and
        restored with zero copies when no row is modified).

        Returns:
            `(h_out, modified_rows_mask)` where `modified_rows_mask` is 1D bool `[T]`.
        """
        orig_shape = h.shape
        if h.ndim == 3:
            T = orig_shape[0] * orig_shape[1]
            h2d = h.reshape(T, orig_shape[2])
        elif h.ndim == 2:
            T = orig_shape[0]
            h2d = h
        else:
            raise ValueError(f"Expected 2D or 3D hidden states, got shape {tuple(orig_shape)}")

        hc = self.registry.n_hc
        device = h2d.device
        any_modified = torch.zeros((T,), dtype=torch.bool, device=device)

        # Handle padded CUDA-graph batches where h2d.shape[0] > plan.num_tokens
        active_T = min(T, plan.num_tokens)
        if active_T <= 0:
            return h, any_modified
        h_slice = h2d[:active_T]
        mod_slice = torch.zeros((active_T,), dtype=torch.bool, device=device)

        # --- Step 1: Stacked `hc_project` passes (0..2) ---
        for p_dict in plan.pass_slots:
            for slot_name, (r_idx, r_cards, r_cph) in p_dict.items():
                entry = self.registry.get(slot_name)
                if entry is None:
                    continue
                cv = entry.cv
                if not cv.covers(layer_idx) and not (
                    cv.has_condition and layer_idx == cv.condition_layer
                ):
                    continue
                if cv.dir.device != device:
                    self.registry.to(device)
                h_slice, m = hc_project(
                    h_slice,
                    cv,
                    layer_idx,
                    r_idx.to(device),
                    hc=hc,
                    cards=r_cards.to(device),
                    cond_phases=r_cph.to(device),
                    cond_active=self.registry.cond_active(entry.slot_id),
                    cond_score=self.registry.cond_score(entry.slot_id),
                    use_fp64_accum=self.use_fp64_accum,
                )
                mod_slice |= m
                if _trace_enabled() and cv.has_condition and layer_idx == cv.condition_layer:
                    self._record_cond_trace(entry.name, entry.slot_id, r_cards, r_cph)

        # --- Step 1b: Built-in single-file `.hats` embedded conditional auto_refusal ---
        if plan.embedded_refusal_slot is not None and plan.embedded_refusal_rows is not None:
            ref_entry = self.registry.get(plan.embedded_refusal_slot)
            if ref_entry is not None and ref_entry.cv.embedded_auto_refusal is not None:
                ref_cv = ref_entry.cv.embedded_auto_refusal
                if ref_cv.covers(layer_idx) or (
                    ref_cv.has_condition and layer_idx == ref_cv.condition_layer
                ):
                    if ref_cv.dir.device != device:
                        self.registry.to(device)
                    er_idx, er_cards, er_cph = plan.embedded_refusal_rows
                    h_slice, m = hc_project(
                        h_slice,
                        ref_cv,
                        layer_idx,
                        er_idx.to(device),
                        hc=hc,
                        cards=er_cards.to(device),
                        cond_phases=er_cph.to(device),
                        cond_active=self.registry.cond_active(ref_entry.slot_id),
                        cond_score=self.registry.cond_score(ref_entry.slot_id),
                        use_fp64_accum=self.use_fp64_accum,
                    )
                    mod_slice |= m
                    if _trace_enabled() and ref_cv.has_condition and layer_idx == ref_cv.condition_layer:
                        self._record_cond_trace(f"{ref_entry.name}#auto_refusal", ref_entry.slot_id, er_cards, er_cph)

        # --- Step 2 & 3: CAST route + PID preview + CAST add ---
        if plan.has_cast and plan.cast_slot_name is not None and plan.cast_on_rows is not None:
            entry = self.registry.get(plan.cast_slot_name)
            if entry is not None and entry.cv.cast is not None:
                bundle = entry.cv.cast
                if bundle.router_mu.device != device:
                    self.registry.to(device)
                cast_on = plan.cast_on_rows[:active_T].to(device)
                seq_route = self.registry.cast_seq_route(entry.name)
                ood_dist = self.registry.cast_ood_dist(entry.name)
                pid_state = self.registry.cast_pid_state(entry.name)

                if layer_idx == bundle.router_layer:
                    seq_route, tok_route = hc_cast_route(
                        h_slice,
                        bundle,
                        cast_on,
                        seq_route,
                        hc=hc,
                        tok_route=plan.cast_tok_route,
                        ood_dist=ood_dist,
                        use_fp64_accum=self.use_fp64_accum,
                    )
                    plan.cast_tok_route = tok_route

                    if bundle.has_gates:
                        sc, u = hc_token_gate_eval(
                            h_slice,
                            bundle,
                            cast_on,
                            pid_state,
                            hc=hc,
                            use_fp64_accum=self.use_fp64_accum,
                        )
                        plan.pid_preview_scores = sc
                        plan.pid_preview_u = u

                    if _trace_enabled():
                        self._record_cast_trace(entry.name, bundle, cast_on, seq_route, ood_dist, plan)

                if bundle.first <= layer_idx <= bundle.last:
                    h_slice, m = hc_cast_add(
                        h_slice,
                        bundle,
                        layer_idx,
                        cast_on,
                        seq_route,
                        hc=hc,
                        tok_route=plan.cast_tok_route,
                        gate_u=plan.pid_preview_u,
                        use_fp64_accum=self.use_fp64_accum,
                    )
                    mod_slice |= m

        if not bool(torch.any(mod_slice).item()):
            return h, any_modified

        any_modified[:active_T] = mod_slice
        if active_T == T:
            return h_slice.reshape(orig_shape), any_modified

        out = h2d.clone()
        out[:active_T] = h_slice
        return out.reshape(orig_shape), any_modified

    def _record_cond_trace(
        self,
        slot_name: str,
        slot_id: int,
        r_cards: torch.Tensor,
        r_cph: torch.Tensor,
    ) -> None:
        probe_mask = r_cph == COND_PHASE_PREFILL_LAST
        if not bool(torch.any(probe_mask).item()):
            return
        act_t = self.registry.cond_active(slot_id)
        sc_t = self.registry.cond_score(slot_id)
        for card in r_cards[probe_mask].detach().cpu().tolist():
            ev = {
                "type": "cond_proj",
                "slot": slot_name,
                "card": int(card),
                "active": int(act_t[card].item()),
                "score": float(sc_t[card].item()),
            }
            self.registry.trace_events.append(ev)
            logger.info(
                "[CAST_TRACE] cond_proj slot=%s card=%d active=%d score=%.4f",
                ev["slot"],
                ev["card"],
                ev["active"],
                ev["score"],
            )

    def _record_cast_trace(
        self,
        slot_name: str,
        bundle: CastBundle,
        cast_on: torch.Tensor,
        seq_route: torch.Tensor,
        ood_dist: torch.Tensor,
        plan: BatchControlPlan,
    ) -> None:
        ph = cast_on & 0xF
        probe = (ph == 1) | (ph == 5) | (ph == 6)
        if not bool(torch.any(probe).item()):
            return
        slots = ((cast_on[probe] >> 8) & 0xFFF).detach().cpu().tolist()
        for card in slots:
            raw = int(seq_route[card].item())
            r1 = (raw & 0xF) if raw >= 0 else -1
            rname = (
                bundle.route_names[r1]
                if 0 <= r1 < len(bundle.route_names)
                else ("abstain" if r1 < 0 else str(r1))
            )
            ev: dict[str, Any] = {
                "type": "cast_route",
                "slot": slot_name,
                "card": int(card),
                "route_idx": r1,
                "route_name": rname,
                "ood_dist": float(ood_dist[card].item()) if bundle.has_ood else 0.0,
            }
            if plan.pid_preview_u is not None and plan.pid_preview_u.numel() > 0:
                ev["pid_u_max"] = float(plan.pid_preview_u.max().item())
            self.registry.trace_events.append(ev)
            logger.info(
                "[CAST_TRACE] cast_route slot=%s card=%d route=%s(%d) ood=%.4f",
                slot_name,
                card,
                rname,
                r1,
                ev["ood_dist"],
            )
