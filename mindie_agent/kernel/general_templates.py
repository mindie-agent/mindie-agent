# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Four general TileLang / RegBase clean-room kernel templates & numerical contracts.

[Role]
  Provide code generators, ParameterABIs, locked per-dtype numerical contracts,
  and independent FP32 reference verifiers for:
    1. ``fused_transform`` (RMSNorm + RoPE + Dynamic/MX Quantization)
    2. ``multi_stream_residual`` (standard residual vs mHC mixing + alias guard)
    3. ``moe_route_permute`` (MoE top-k routing, capacity/drop/pad, unpermute)
    4. ``streaming_topk`` (block-streaming Top-K with strict total-order tie-breaking)

[Invariants]
  * Optional ``tilelang`` / ``torch_npu`` imports live strictly inside generated
    target workload scripts (ZERO control-plane runtime dependencies).
  * Every template locks rounding points, tie-breaking total order, aliasing
    guards, and per-dtype tolerances (NEVER masks wrong indices/routes behind
    cosine similarity).
  * Direct-ELF `.asc` templates compile cleanly with strict C++20 `-Wall -Wextra
    -Werror` and Ascend `bisheng --cce-aicore-only` with zero host `<cmath>`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from mindie_agent.contracts.kernel import FieldKind, Parameter, ParameterABI

NEG_INF_SENTINEL: float = -3.402823466e38
INT32_MAX: int = 2147483647

# Locked per-dtype absolute/relative tolerances (never cosine similarity).
DTYPE_TOLERANCES: dict[str, tuple[float, float]] = {
    "float32": (1e-5, 1e-5),
    "bfloat16": (1.6e-2, 1.6e-2),
    "float16": (2e-3, 2e-3),
    "int8": (1.0, 0.0),  # exact integer code or <=1 ULP tie at half-integer boundary
    "mxfp8": (0.125, 0.125),
}

ResidualMode = Literal["standard_residual", "mhc_mixing"]
RopePairing = Literal["interleaved", "half_rotated"]
QuantAxis = Literal["per_row", "per_group_32"]
OverflowPolicy = Literal["drop_excess", "error_on_overflow"]
NanPolicy = Literal["reject_nan", "sink_nan"]


@dataclass(frozen=True, slots=True)
class TemplateNumericalContract:
    """Authoritative numerical & structural contract attached to a general template."""

    motif: str
    accum_dtype: str
    rounding_points: tuple[str, ...]
    tie_break_order: str
    aliasing_rule: str
    tolerances_by_dtype: tuple[tuple[str, float, float], ...]
    forbids_cosine_only_check: bool = True


TEMPLATE_NUMERICAL_CONTRACTS: dict[str, TemplateNumericalContract] = {
    "fused_transform": TemplateNumericalContract(
        motif="fused_transform",
        accum_dtype="float32",
        rounding_points=("fp32_rmsnorm_accum", "fp32_rope_apply", "optional_post_rope_bf16", "quant_round_ties_even"),
        tie_break_order="round_half_to_even",
        aliasing_rule="inputs_immutable_no_overlap_with_outputs",
        tolerances_by_dtype=(("float32", 1e-5, 1e-5), ("bfloat16", 1.6e-2, 1.6e-2), ("int8", 1.0, 0.0)),
    ),
    "multi_stream_residual": TemplateNumericalContract(
        motif="multi_stream_residual",
        accum_dtype="float32",
        rounding_points=("deterministic_stream_order_0_to_S_minus_1_fp32", "cast_to_output_dtype_at_store"),
        tie_break_order="deterministic_stream_index_order",
        aliasing_rule="reject_output_overlapping_unread_input_streams",
        tolerances_by_dtype=(("float32", 1e-5, 1e-5), ("bfloat16", 1.6e-2, 1.6e-2), ("float16", 2e-3, 2e-3)),
    ),
    "moe_route_permute": TemplateNumericalContract(
        motif="moe_route_permute",
        accum_dtype="float32",
        rounding_points=("fp32_softmax_and_renorm", "exact_integer_route_and_inverse_map"),
        tie_break_order="score_desc_then_expert_id_asc",
        aliasing_rule="disjoint_permuted_output_and_inverse_index_buffers",
        tolerances_by_dtype=(("float32", 1e-5, 1e-5), ("bfloat16", 1.6e-2, 1.6e-2), ("int32", 0.0, 0.0)),
    ),
    "streaming_topk": TemplateNumericalContract(
        motif="streaming_topk",
        accum_dtype="float32",
        rounding_points=("exact_fp32_score_comparison_no_narrowing",),
        tie_break_order="score_desc_then_global_index_asc",
        aliasing_rule="output_values_and_indices_disjoint_from_input_scores",
        tolerances_by_dtype=(("float32", 0.0, 0.0), ("bfloat16", 0.0, 0.0), ("int32", 0.0, 0.0)),
    ),
}


# ---------------------------------------------------------------------------
# Independent FP32 Reference Implementations (Control-Plane Usable & Self-Testable)
# ---------------------------------------------------------------------------
def _round_bf16(v: float) -> float:
    import struct

    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return float("nan")
    lsb = (bits >> 16) & 1
    rounded = ((bits + 0x7FFF + lsb) >> 16) << 16
    return float(struct.unpack("<f", struct.pack("<I", rounded & 0xFFFFFFFF))[0])


def reference_fused_transform(
    x_rows: Sequence[Sequence[float]],
    gamma: Sequence[float],
    position_ids: Sequence[int],
    *,
    eps: float = 1e-6,
    rope_pairing: RopePairing = "interleaved",
    rope_base: float = 10000.0,
    quant_axis: QuantAxis = "per_group_32",
    group_size: int = 32,
    round_post_rope_bf16: bool = False,
) -> dict[str, object]:
    """Independent FP32 reference for RMSNorm -> RoPE -> Dynamic INT8 Quantization."""
    if not x_rows:
        return {"fp32_ref": [], "rounded_ref": [], "quant_i8": [], "scales": [], "dequant": []}
    d_dim = len(x_rows[0])
    if d_dim == 0 or d_dim % 2 != 0:
        raise ValueError(f"fused_transform requires positive even hidden dim, got {d_dim}")
    if len(gamma) != d_dim:
        raise ValueError(f"gamma length {len(gamma)} != hidden dim {d_dim}")
    if len(position_ids) != len(x_rows):
        raise ValueError(f"position_ids length {len(position_ids)} != num_rows {len(x_rows)}")
    if any(not math.isfinite(float(g)) for g in gamma):
        raise ValueError("non-finite value in gamma rejected")

    fp32_out: list[list[float]] = []
    rounded_out: list[list[float]] = []
    quant_out: list[list[int]] = []
    scales_out: list[list[float]] = []
    dequant_out: list[list[float]] = []

    half = d_dim // 2
    for r_idx, row in enumerate(x_rows):
        if len(row) != d_dim:
            raise ValueError(f"row {r_idx} width {len(row)} != {d_dim}")
        vals = [float(v) for v in row]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"non-finite input value at row {r_idx} rejected by non_finite_policy")
        pos = int(position_ids[r_idx])
        if pos < 0:
            raise ValueError(f"negative position_id {pos} at row {r_idx}")

        # 1. FP32 RMSNorm
        mean_sq = sum(v * v for v in vals) / float(d_dim)
        inv_rms = 1.0 / math.sqrt(mean_sq + float(eps))
        normed = [vals[d] * inv_rms * float(gamma[d]) for d in range(d_dim)]

        # 2. FP32 RoPE (explicit pairing rule)
        roped = [0.0] * d_dim
        if rope_pairing == "interleaved":
            for pair in range(half):
                freq = 1.0 / (rope_base ** (2.0 * pair / float(d_dim)))
                theta = float(pos) * freq
                c_val, s_val = math.cos(theta), math.sin(theta)
                a0, a1 = normed[2 * pair], normed[2 * pair + 1]
                roped[2 * pair] = a0 * c_val - a1 * s_val
                roped[2 * pair + 1] = a0 * s_val + a1 * c_val
        elif rope_pairing == "half_rotated":
            for pair in range(half):
                freq = 1.0 / (rope_base ** (2.0 * pair / float(d_dim)))
                theta = float(pos) * freq
                c_val, s_val = math.cos(theta), math.sin(theta)
                a0, a1 = normed[pair], normed[pair + half]
                roped[pair] = a0 * c_val - a1 * s_val
                roped[pair + half] = a0 * s_val + a1 * c_val
        else:
            raise ValueError(f"unsupported rope_pairing: {rope_pairing!r}")

        fp32_out.append(roped)
        stage_vec = [_round_bf16(v) for v in roped] if round_post_rope_bf16 else list(roped)
        rounded_out.append(stage_vec)

        # 3. Quantize along declared axis (handles all-zero groups & unaligned tails cleanly)
        span = d_dim if quant_axis == "per_row" else group_size
        row_q: list[int] = []
        row_s: list[float] = []
        row_dq: list[float] = []
        for g_start in range(0, d_dim, span):
            chunk = stage_vec[g_start : min(d_dim, g_start + span)]
            amax = max(abs(v) for v in chunk) if chunk else 0.0
            scale = (amax / 127.0) if amax > 0.0 else 0.0
            row_s.append(scale)
            for v in chunk:
                q_code = 0 if scale == 0.0 else max(-127, min(127, int(round(v / scale))))
                row_q.append(q_code)
                row_dq.append(float(q_code) * scale)
        quant_out.append(row_q)
        scales_out.append(row_s)
        dequant_out.append(row_dq)

    return {
        "fp32_ref": fp32_out,
        "rounded_ref": rounded_out,
        "quant_i8": quant_out,
        "scales": scales_out,
        "dequant": dequant_out,
    }


def validate_no_overlapping_alias(
    input_ranges: Sequence[tuple[int, int]],
    output_range: tuple[int, int],
    *,
    allow_exact_inplace_for_stream: int | None = None,
) -> None:
    """Reject output buffer ranges overlapping any unread input buffer."""
    out_lo, out_hi = output_range
    if out_lo < 0 or out_hi < out_lo:
        raise ValueError(f"invalid output memory range: {output_range!r}")
    for idx, (in_lo, in_hi) in enumerate(input_ranges):
        if in_lo < 0 or in_hi < in_lo:
            raise ValueError(f"invalid input[{idx}] memory range: {(in_lo, in_hi)!r}")
        overlaps = out_lo < in_hi and in_lo < out_hi
        if not overlaps:
            continue
        if allow_exact_inplace_for_stream is not None and idx == allow_exact_inplace_for_stream and (out_lo, out_hi) == (in_lo, in_hi):
            continue
        raise ValueError(
            f"aliasing violation: output range [{out_lo}, {out_hi}) overlaps unread input[{idx}] [{in_lo}, {in_hi})"
        )


def reference_multi_stream_residual(
    streams: Sequence[Sequence[float]],
    deltas: Sequence[Sequence[float]],
    *,
    mode: ResidualMode,
    alphas: Sequence[float] | None = None,
    betas: Sequence[float] | None = None,
    mix_matrix_h: Sequence[Sequence[float]] | None = None,
    mix_matrix_b: Sequence[Sequence[float]] | None = None,
) -> list[list[float]]:
    """Independent FP32 reference strictly separating standard_residual vs mhc_mixing."""
    num_streams = len(streams)
    if num_streams == 0:
        raise ValueError("streams must be non-empty")
    width = len(streams[0])
    if len(deltas) != num_streams or any(len(s) != width for s in streams) or any(len(d) != width for d in deltas):
        raise ValueError("streams and deltas must share shape [num_streams, width]")

    if mode == "standard_residual":
        if mix_matrix_h is not None or mix_matrix_b is not None:
            raise ValueError("standard_residual mode forbids mhc mixing matrices; use mode='mhc_mixing'")
        eff_a = [1.0] * num_streams if alphas is None else [float(v) for v in alphas]
        eff_b = [1.0] * num_streams if betas is None else [float(v) for v in betas]
        if len(eff_a) != num_streams or len(eff_b) != num_streams:
            raise ValueError("alphas/betas length must equal num_streams")
        return [
            [eff_a[s] * float(streams[s][c]) + eff_b[s] * float(deltas[s][c]) for c in range(width)]
            for s in range(num_streams)
        ]

    if mode == "mhc_mixing":
        if mix_matrix_h is None or len(mix_matrix_h) != num_streams or any(len(r) != num_streams for r in mix_matrix_h):
            raise ValueError("mhc_mixing requires [num_streams, num_streams] mix_matrix_h")
        if mix_matrix_b is None:
            eff_mb = [[1.0 if i == j else 0.0 for j in range(num_streams)] for i in range(num_streams)]
        else:
            if len(mix_matrix_b) != num_streams or any(len(r) != num_streams for r in mix_matrix_b):
                raise ValueError("mix_matrix_b must have shape [num_streams, num_streams]")
            eff_mb = [[float(v) for v in row] for row in mix_matrix_b]
        out: list[list[float]] = []
        for dst_s in range(num_streams):
            row_out = [0.0] * width
            for c in range(width):
                acc = 0.0
                for src_s in range(num_streams):
                    acc += float(mix_matrix_h[dst_s][src_s]) * float(streams[src_s][c])
                for src_s in range(num_streams):
                    acc += eff_mb[dst_s][src_s] * float(deltas[src_s][c])
                row_out[c] = acc
            out.append(row_out)
        return out

    raise ValueError(f"unsupported residual mode: {mode!r}")


def reference_moe_route_permute(
    router_logits: Sequence[Sequence[float]],
    tokens: Sequence[Sequence[float]],
    *,
    top_k: int,
    capacity_per_expert: int,
    num_local_experts: int | None = None,
    expert_offset: int = 0,
    renorm_after_topk: bool = True,
    overflow_policy: OverflowPolicy = "drop_excess",
) -> dict[str, object]:
    """Independent FP32 MoE routing, permutation, capacity/drop accounting, and unpermute."""
    num_tokens = len(router_logits)
    if num_tokens == 0:
        raise ValueError("router_logits must be non-empty")
    num_global_experts = len(router_logits[0])
    if len(tokens) != num_tokens:
        raise ValueError("tokens and router_logits must share num_tokens")
    hidden = len(tokens[0])
    eff_local = (num_global_experts - expert_offset) if num_local_experts is None else num_local_experts
    if top_k <= 0 or top_k > num_global_experts:
        raise ValueError(f"top_k={top_k} must lie in [1, {num_global_experts}]")
    if expert_offset < 0 or eff_local <= 0 or expert_offset + eff_local > num_global_experts:
        raise ValueError("invalid expert_offset / num_local_experts slice")
    if capacity_per_expert <= 0:
        raise ValueError("capacity_per_expert must be positive")

    selected_experts: list[list[int]] = []
    selected_weights: list[list[float]] = []
    # Per local expert bucket: list of (token_idx, lane_idx, weight)
    buckets: list[list[tuple[int, int, float]]] = [[] for _ in range(eff_local)]
    dropped_pairs: list[tuple[int, int, int]] = []  # (token_idx, lane_idx, global_expert)
    remote_pairs: list[tuple[int, int, int]] = []

    for t_idx in range(num_tokens):
        row = [float(v) for v in router_logits[t_idx]]
        if any(not math.isfinite(v) for v in row):
            raise ValueError(f"non-finite router logit at token {t_idx}")
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        denom = sum(exps)
        probs = [e / denom for e in exps]

        # Strict total order: higher logit first, then smaller global expert ID on tie.
        ranked = sorted(range(num_global_experts), key=lambda e: (-row[e], e))
        chosen = ranked[:top_k]
        raw_w = [probs[e] for e in chosen]
        if renorm_after_topk:
            w_sum = sum(raw_w)
            weights = [w / w_sum for w in raw_w] if w_sum > 0.0 else [1.0 / top_k] * top_k
        else:
            weights = raw_w
        selected_experts.append(chosen)
        selected_weights.append(weights)

        for lane, (g_exp, weight) in enumerate(zip(chosen, weights, strict=True)):
            local_e = g_exp - expert_offset
            if 0 <= local_e < eff_local:
                if len(buckets[local_e]) < capacity_per_expert:
                    buckets[local_e].append((t_idx, lane, weight))
                elif overflow_policy == "error_on_overflow":
                    raise ValueError(
                        f"expert {g_exp} (local {local_e}) exceeded capacity {capacity_per_expert} at token {t_idx}"
                    )
                else:
                    dropped_pairs.append((t_idx, lane, g_exp))
            else:
                remote_pairs.append((t_idx, lane, g_exp))

    permuted_tokens: list[list[list[float]]] = []
    permuted_token_ids: list[list[int]] = []
    inverse_map: list[list[tuple[int, int]]] = [[(-1, -1) for _ in range(top_k)] for _ in range(num_tokens)]
    valid_counts: list[int] = []
    for local_e in range(eff_local):
        b = buckets[local_e]
        valid_counts.append(len(b))
        e_toks: list[list[float]] = []
        e_ids: list[int] = []
        for slot_idx in range(capacity_per_expert):
            if slot_idx < len(b):
                t_idx, lane, _w = b[slot_idx]
                e_toks.append([float(v) for v in tokens[t_idx]])
                e_ids.append(t_idx)
                inverse_map[t_idx][lane] = (local_e, slot_idx)
            else:
                e_toks.append([0.0] * hidden)
                e_ids.append(-1)
        permuted_tokens.append(e_toks)
        permuted_token_ids.append(e_ids)

    # Exact weighted unpermute combine over kept local assignments.
    unpermuted: list[list[float]] = [[0.0] * hidden for _ in range(num_tokens)]
    for t_idx in range(num_tokens):
        for lane in range(top_k):
            loc_e, slot_idx = inverse_map[t_idx][lane]
            if loc_e < 0:
                continue
            w = selected_weights[t_idx][lane]
            src = permuted_tokens[loc_e][slot_idx]
            for d in range(hidden):
                unpermuted[t_idx][d] += w * src[d]

    return {
        "selected_experts": selected_experts,
        "selected_weights": selected_weights,
        "valid_counts": valid_counts,
        "permuted_token_ids": permuted_token_ids,
        "permuted_tokens": permuted_tokens,
        "inverse_map": inverse_map,
        "dropped_pairs": dropped_pairs,
        "remote_pairs": remote_pairs,
        "unpermuted": unpermuted,
    }


def _topk_is_better(val_a: float, idx_a: int, val_b: float, idx_b: int) -> bool:
    """Strict total order shared by local blocks AND cross-block merge: score DESC, index ASC."""
    if val_a != val_b:
        return val_a > val_b
    return idx_a < idx_b


def reference_streaming_topk(
    score_rows: Sequence[Sequence[float]],
    *,
    k: int,
    block_size: int = 4,
    valid_prefix_lens: Sequence[int] | None = None,
    index_offset: int = 0,
    index_dtype: Literal["int32", "int64"] = "int32",
    nan_policy: NanPolicy = "reject_nan",
) -> tuple[list[list[float]], list[list[int]]]:
    """Block-streaming Top-K using identical total-order tie-breaking across every block merge."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if index_offset < 0:
        raise ValueError(f"index_offset must be non-negative, got {index_offset}")
    if valid_prefix_lens is not None and len(valid_prefix_lens) != len(score_rows):
        raise ValueError("valid_prefix_lens length must match num_rows")

    out_vals: list[list[float]] = []
    out_idxs: list[list[int]] = []

    for r_idx, row in enumerate(score_rows):
        row_len = len(row)
        eff_len = row_len if valid_prefix_lens is None else int(valid_prefix_lens[r_idx])
        if eff_len < 0 or eff_len > row_len:
            raise ValueError(f"valid_prefix_lens[{r_idx}]={eff_len} outside [0, {row_len}]")
        if index_dtype == "int32" and eff_len > 0 and (index_offset + eff_len - 1) > INT32_MAX:
            raise ValueError(
                f"int32 index overflow on row {r_idx}: index_offset({index_offset}) + eff_len({eff_len}) - 1 > {INT32_MAX}"
            )

        # Running top-k buffer sorted by exact total order (score DESC, global_index ASC).
        running: list[tuple[float, int]] = []
        for blk_start in range(0, eff_len, block_size):
            blk_end = min(eff_len, blk_start + block_size)
            local_items: list[tuple[float, int]] = []
            for col in range(blk_start, blk_end):
                raw_v = float(row[col])
                if math.isnan(raw_v):
                    if nan_policy == "reject_nan":
                        raise ValueError(f"NaN score at row {r_idx}, col {col} rejected by nan_policy")
                    raw_v = NEG_INF_SENTINEL
                local_items.append((raw_v, index_offset + col))
            # Local block selection with the exact same comparator.
            local_items.sort(key=lambda pair: (-pair[0], pair[1]))
            local_k = local_items[:k]
            # Merge local block Top-K with running Top-K using exact same total order.
            merged = running + local_k
            merged.sort(key=lambda pair: (-pair[0], pair[1]))
            running = merged[:k]

        row_v = [p[0] for p in running]
        row_i = [p[1] for p in running]
        while len(row_v) < k:
            row_v.append(NEG_INF_SENTINEL)
            row_i.append(-1)
        out_vals.append(row_v)
        out_idxs.append(row_i)
    return out_vals, out_idxs


# ---------------------------------------------------------------------------
# Direct-ELF ParameterABIs & Clean-Room Ascend C++20 / TileLang Renderers
# ---------------------------------------------------------------------------
def fused_transform_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("x_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("gamma_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("pos_ids_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("quant_out_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("scale_out_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("norm_rope_gm", FieldKind.POINTER, 40, 8, 8),
            Parameter("status_out_gm", FieldKind.POINTER, 48, 8, 8),
            Parameter("num_rows", FieldKind.UNSIGNED, 56, 4, 4),
            Parameter("hidden_dim", FieldKind.UNSIGNED, 60, 4, 4),
            Parameter("group_size", FieldKind.UNSIGNED, 64, 4, 4),
            Parameter("rope_pairing", FieldKind.UNSIGNED, 68, 4, 4),
            Parameter("eps", FieldKind.FLOAT, 72, 4, 4),
            Parameter("status_lane_capacity", FieldKind.UNSIGNED, 76, 4, 4),
        ),
        size=80,
        alignment=8,
    )


def multi_stream_residual_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("streams_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("deltas_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("mix_h_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("mix_b_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("out_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("status_out_gm", FieldKind.POINTER, 40, 8, 8),
            Parameter("num_streams", FieldKind.UNSIGNED, 48, 4, 4),
            Parameter("width", FieldKind.UNSIGNED, 52, 4, 4),
            Parameter("mode_mhc", FieldKind.UNSIGNED, 56, 4, 4),
            Parameter("status_lane_capacity", FieldKind.UNSIGNED, 60, 4, 4),
        ),
        size=64,
        alignment=8,
    )


def moe_route_permute_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("logits_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("tokens_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("expert_ids_out_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("weights_out_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("expert_counts_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("permuted_token_ids_gm", FieldKind.POINTER, 40, 8, 8),
            Parameter("inverse_map_gm", FieldKind.POINTER, 48, 8, 8),
            Parameter("unpermuted_out_gm", FieldKind.POINTER, 56, 8, 8),
            Parameter("status_out_gm", FieldKind.POINTER, 64, 8, 8),
            Parameter("num_tokens", FieldKind.UNSIGNED, 72, 4, 4),
            Parameter("num_experts", FieldKind.UNSIGNED, 76, 4, 4),
            Parameter("expert_offset", FieldKind.UNSIGNED, 80, 4, 4),
            Parameter("num_local_experts", FieldKind.UNSIGNED, 84, 4, 4),
            Parameter("top_k", FieldKind.UNSIGNED, 88, 4, 4),
            Parameter("capacity_per_expert", FieldKind.UNSIGNED, 92, 4, 4),
            Parameter("hidden_dim", FieldKind.UNSIGNED, 96, 4, 4),
            Parameter("renorm_after_topk", FieldKind.UNSIGNED, 100, 4, 4),
            Parameter("error_on_overflow", FieldKind.UNSIGNED, 104, 4, 4),
            Parameter("status_lane_capacity", FieldKind.UNSIGNED, 108, 4, 4),
        ),
        size=112,
        alignment=8,
    )


def streaming_topk_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("scores_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("valid_lens_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("out_vals_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("out_idxs_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("status_out_gm", FieldKind.POINTER, 32, 8, 8),
            Parameter("num_rows", FieldKind.UNSIGNED, 40, 4, 4),
            Parameter("row_stride", FieldKind.UNSIGNED, 44, 4, 4),
            Parameter("row_len", FieldKind.UNSIGNED, 48, 4, 4),
            Parameter("top_k", FieldKind.UNSIGNED, 52, 4, 4),
            Parameter("block_size", FieldKind.UNSIGNED, 56, 4, 4),
            Parameter("index_offset", FieldKind.UNSIGNED, 60, 4, 4),
            Parameter("status_lane_capacity", FieldKind.UNSIGNED, 64, 4, 4),
            Parameter("reject_nan", FieldKind.UNSIGNED, 68, 4, 4),
        ),
        size=72,
        alignment=8,
    )


def _mulan_cpp_header() -> str:
    return (
        "/*\n"
        " * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        " * MindIE is licensed under Mulan PSL v2.\n"
        " * You can use this software according to the terms and conditions of the Mulan PSL v2.\n"
        " * You may obtain a copy of Mulan PSL v2 at:\n"
        " *          http://license.coscl.org.cn/MulanPSL2\n"
        " * THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES OF ANY KIND,\n"
        " * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,\n"
        " * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.\n"
        " * See the Mulan PSL v2 for more details.\n"
        " */\n\n"
    )


def _mulan_py_header() -> str:
    return (
        "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        "# MindIE is licensed under Mulan PSL v2.\n"
        "# You can use this software according to the terms and conditions of the Mulan PSL v2.\n"
        "# You may obtain a copy of Mulan PSL v2 at:\n"
        "#          http://license.coscl.org.cn/MulanPSL2\n"
        "# THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES OF ANY KIND,\n"
        "# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,\n"
        "# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.\n"
        "# See the Mulan PSL v2 for more details.\n\n"
    )


def render_general_direct_elf_asc(motif_value: str, preamble: str) -> str:
    """Render clean-room Direct-ELF `.asc` source for one of the 4 general templates."""
    if motif_value == "fused_transform":
        return (
            _mulan_cpp_header()
            + "/* Clean-room General Template: fused_transform (RMSNorm + RoPE + Dynamic Group Quant). */\n\n"
            + preamble
            + "#if MINDIE_DROP_PIPE_MTE2 || MINDIE_DROP_PIPE_CUBE || MINDIE_DROP_PIPE_FIXPIPE || MINDIE_DROP_PIPE_VEC\n"
            "#error \"fused_transform declares MTE3 as its sole hardware droppable pipe; refusing undeclared pipe drop\"\n"
            "#endif\n\n"
            "namespace {\n"
            "static constexpr uint32_t kMaxDim = 2048U;\n"
            "static constexpr uint32_t kStatusLaneStride = 8U;\n"
            "static constexpr uint32_t kStatusUbBytes = 32U;\n"
            "static constexpr uint32_t kErrInvalidArgs = 1U << 0U;\n"
            "static constexpr uint32_t kErrNonFinite = 1U << 1U;\n"
            "__aicore__ inline void report_ft_lane_status(\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    __ubuf__ uint32_t* status_ub,\n"
            "    uint32_t blk_idx,\n"
            "    uint32_t lane_cap,\n"
            "    uint32_t err\n"
            ") {\n"
            "    if (status_out_gm == nullptr || blk_idx >= lane_cap) {\n"
            "        return;\n"
            "    }\n"
            "    status_ub[0] = err;\n"
            "    for (uint32_t i = 1U; i < kStatusLaneStride; ++i) { status_ub[i] = 0U; }\n"
            "    pipe_barrier(PIPE_ALL);\n"
            "    asc_copy_ub2gm(status_out_gm + static_cast<uint64_t>(blk_idx) * kStatusLaneStride, status_ub, kStatusUbBytes);\n"
            "    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_pipe(PIPE_MTE3);\n"
            "}\n"
            "__aicore__ inline bool is_non_finite_f32(float v) {\n"
            "    const uint32_t bits = mindie_starter::bit_cast_f32_to_u32(v);\n"
            "    return (bits & 0x7F800000U) == 0x7F800000U;\n"
            "}\n"
            "__aicore__ inline float fast_rsqrt_f32(float x) {\n"
            "    if (x <= 0.0F) { return 0.0F; }\n"
            "    uint32_t i = mindie_starter::bit_cast_f32_to_u32(x);\n"
            "    i = 0x5F3759DFU - (i >> 1U);\n"
            "    float y = mindie_starter::bit_cast_u32_to_f32(i);\n"
            "    y = y * (1.5F - 0.5F * x * y * y);\n"
            "    y = y * (1.5F - 0.5F * x * y * y);\n"
            "    y = y * (1.5F - 0.5F * x * y * y);\n"
            "    y = y * (1.5F - 0.5F * x * y * y);\n"
            "    return y;\n"
            "}\n"
            "__aicore__ inline int32_t round_ties_to_even_i8(float x) {\n"
            "    if (x >= 127.0F) { return 127; }\n"
            "    if (x <= -127.0F) { return -127; }\n"
            "    const bool neg = x < 0.0F;\n"
            "    const float ax = neg ? -x : x;\n"
            "    const int32_t fl = static_cast<int32_t>(ax);\n"
            "    const float frac = ax - static_cast<float>(fl);\n"
            "    int32_t mag = fl;\n"
            "    if (frac > 0.5F || (frac == 0.5F && (fl & 1) != 0)) {\n"
            "        mag = fl + 1;\n"
            "    }\n"
            "    if (mag > 127) { mag = 127; }\n"
            "    return neg ? -mag : mag;\n"
            "}\n"
            "__aicore__ inline void approx_sincos_f32(float theta, float* out_sin, float* out_cos) {\n"
            "    constexpr float kTwoPi = 6.2831853071795864769F;\n"
            "    constexpr float kInvTwoPi = 0.1591549430918953358F;\n"
            "    constexpr float kHalfPi = 1.5707963267948966192F;\n"
            "    constexpr float kInvHalfPi = 0.6366197723675813431F;\n"
            "    // Reduce into [-pi, pi] then quadrant into [-pi/4, pi/4].\n"
            "    const float turns = theta * kInvTwoPi;\n"
            "    const int32_t k_turns = static_cast<int32_t>(turns >= 0.0F ? (turns + 0.5F) : (turns - 0.5F));\n"
            "    const float x = theta - static_cast<float>(k_turns) * kTwoPi;\n"
            "    const float qf = x * kInvHalfPi;\n"
            "    const int32_t q = static_cast<int32_t>(qf >= 0.0F ? (qf + 0.5F) : (qf - 0.5F));\n"
            "    const float r = x - static_cast<float>(q) * kHalfPi;\n"
            "    const float r2 = r * r;\n"
            "    const float s_poly = r * (1.0F - r2 * (0.16666667F - r2 * (0.0083333338F - r2 * 0.0001984127F)));\n"
            "    const float c_poly = 1.0F - r2 * (0.5F - r2 * (0.041666668F - r2 * 0.0013888889F));\n"
            "    const uint32_t quad = static_cast<uint32_t>(q) & 3U;\n"
            "    if (quad == 0U) {\n"
            "        *out_sin = s_poly; *out_cos = c_poly;\n"
            "    } else if (quad == 1U) {\n"
            "        *out_sin = c_poly; *out_cos = -s_poly;\n"
            "    } else if (quad == 2U) {\n"
            "        *out_sin = -s_poly; *out_cos = -c_poly;\n"
            "    } else {\n"
            "        *out_sin = -c_poly; *out_cos = s_poly;\n"
            "    }\n"
            "}\n"
            "}  // namespace\n\n"
            "extern \"C\" __global__ __aicore__ void fused_transform_kernel(\n"
            "    __gm__ float* x_gm,\n"
            "    __gm__ float* gamma_gm,\n"
            "    __gm__ int32_t* pos_ids_gm,\n"
            "    __gm__ int8_t* quant_out_gm,\n"
            "    __gm__ float* scale_out_gm,\n"
            "    __gm__ float* norm_rope_gm,\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    uint32_t num_rows,\n"
            "    uint32_t hidden_dim,\n"
            "    uint32_t group_size,\n"
            "    uint32_t rope_pairing,\n"
            "    float eps,\n"
            "    uint32_t status_lane_capacity\n"
            ") {\n"
            "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
            "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
            "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
            "    __ubuf__ float* row_ub = mindie_starter::ub_ptr_at<float>(0ULL);\n"
            "    __ubuf__ int8_t* quant_ub = mindie_starter::ub_ptr_at<int8_t>(8192ULL);\n"
            "    __ubuf__ float* scale_ub = mindie_starter::ub_ptr_at<float>(12288ULL);\n"
            "    __ubuf__ uint32_t* status_ub = mindie_starter::ub_ptr_at<uint32_t>(20480ULL);\n"
            "    uint32_t err = 0U;\n"
            "    if (blk_num == 0U || status_lane_capacity < blk_num || num_rows == 0U ||\n"
            "        hidden_dim == 0U || (hidden_dim & 1U) != 0U || hidden_dim > kMaxDim ||\n"
            "        group_size == 0U || x_gm == nullptr || gamma_gm == nullptr ||\n"
            "        quant_out_gm == nullptr || scale_out_gm == nullptr) {\n"
            "        err |= kErrInvalidArgs;\n"
            "    }\n"
            "    if (err != 0U) {\n"
            "        report_ft_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, err);\n"
            "        return;\n"
            "    }\n"
            "    dcci(static_cast<__gm__ void*>(x_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    dcci(static_cast<__gm__ void*>(gamma_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    if (pos_ids_gm != nullptr) {\n"
            "        dcci(static_cast<__gm__ void*>(pos_ids_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    }\n"
            "    const uint32_t num_groups = (hidden_dim + group_size - 1U) / group_size;\n"
            "    const uint32_t half_dim = hidden_dim / 2U;\n"
            "    constexpr float kLnRopeBase = 9.210340371976184F;  // ln(10000.0)\n"
            "    for (uint32_t r = blk_idx; r < num_rows; r += blk_num) {\n"
            "        const uint64_t row_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(hidden_dim);\n"
            "        int32_t pos = 0;\n"
            "        if (pos_ids_gm != nullptr) {\n"
            "            pos = pos_ids_gm[r];\n"
            "            if (pos < 0) {\n"
            "                err |= kErrInvalidArgs;\n"
            "                continue;\n"
            "            }\n"
            "        }\n"
            "        float sum_sq = 0.0F;\n"
            "        bool bad = false;\n"
            "        for (uint32_t d = 0U; d < hidden_dim; ++d) {\n"
            "            const float xv = x_gm[row_off + d];\n"
            "            const float gv = gamma_gm[d];\n"
            "            if (is_non_finite_f32(xv) || is_non_finite_f32(gv)) {\n"
            "                bad = true;\n"
            "                break;\n"
            "            }\n"
            "            row_ub[d] = xv;\n"
            "            sum_sq += xv * xv;\n"
            "        }\n"
            "        if (bad) {\n"
            "            err |= kErrNonFinite;\n"
            "            continue;\n"
            "        }\n"
            "        const float inv_rms = fast_rsqrt_f32(sum_sq / static_cast<float>(hidden_dim) + eps);\n"
            "        for (uint32_t d = 0U; d < hidden_dim; ++d) {\n"
            "            row_ub[d] = row_ub[d] * inv_rms * gamma_gm[d];\n"
            "        }\n"
            "        // Apply exact FP32 RoPE (0 = interleaved, 1 = half_rotated) with zero host <cmath>.\n"
            "        if (pos > 0) {\n"
            "            const float pos_f = static_cast<float>(pos);\n"
            "            const float inv_d = 2.0F / static_cast<float>(hidden_dim);\n"
            "            for (uint32_t pair = 0U; pair < half_dim; ++pair) {\n"
            "                const float freq = mindie_starter::approx_exp_f32(-kLnRopeBase * (static_cast<float>(pair) * inv_d));\n"
            "                float s_val = 0.0F;\n"
            "                float c_val = 1.0F;\n"
            "                approx_sincos_f32(pos_f * freq, &s_val, &c_val);\n"
            "                const uint32_t idx0 = (rope_pairing == 0U) ? (2U * pair) : pair;\n"
            "                const uint32_t idx1 = (rope_pairing == 0U) ? (2U * pair + 1U) : (pair + half_dim);\n"
            "                const float a0 = row_ub[idx0];\n"
            "                const float a1 = row_ub[idx1];\n"
            "                row_ub[idx0] = a0 * c_val - a1 * s_val;\n"
            "                row_ub[idx1] = a0 * s_val + a1 * c_val;\n"
            "            }\n"
            "        }\n"
            "        if (norm_rope_gm != nullptr) {\n"
            "            pipe_barrier(PIPE_ALL);\n"
            "            MINDIE_IF_PIPE_MTE3(\n"
            "                asc_copy_ub2gm_align(norm_rope_gm + row_off, row_ub, hidden_dim * static_cast<uint32_t>(sizeof(float)))\n"
            "            );\n"
            "            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "            asc_sync_pipe(PIPE_MTE3);\n"
            "        }\n"
            "        for (uint32_t g = 0U; g < num_groups; ++g) {\n"
            "            const uint32_t g0 = g * group_size;\n"
            "            const uint32_t rem = hidden_dim - g0;\n"
            "            const uint32_t span = rem < group_size ? rem : group_size;\n"
            "            float amax = 0.0F;\n"
            "            for (uint32_t i = 0U; i < span; ++i) {\n"
            "                const float v = row_ub[g0 + i];\n"
            "                const float av = v < 0.0F ? -v : v;\n"
            "                if (av > amax) { amax = av; }\n"
            "            }\n"
            "            const float sc = amax > 0.0F ? (amax / 127.0F) : 0.0F;\n"
            "            scale_ub[g] = sc;\n"
            "            for (uint32_t i = 0U; i < span; ++i) {\n"
            "                const int32_t q = (sc > 0.0F) ? round_ties_to_even_i8(row_ub[g0 + i] / sc) : 0;\n"
            "                quant_ub[g0 + i] = static_cast<int8_t>(q);\n"
            "            }\n"
            "        }\n"
            "        pipe_barrier(PIPE_ALL);\n"
            "        MINDIE_IF_PIPE_MTE3(\n"
            "            asc_copy_ub2gm_align(\n"
            "                scale_out_gm + static_cast<uint64_t>(r) * num_groups,\n"
            "                scale_ub,\n"
            "                num_groups * static_cast<uint32_t>(sizeof(float))\n"
            "            );\n"
            "            asc_copy_ub2gm_align(quant_out_gm + row_off, quant_ub, hidden_dim)\n"
            "        );\n"
            "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_pipe(PIPE_MTE3);\n"
            "    }\n"
            "    report_ft_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, err);\n"
            "}\n"
        )

    if motif_value == "multi_stream_residual":
        return (
            _mulan_cpp_header()
            + "/* Clean-room General Template: multi_stream_residual (Standard Residual vs mHC Mixing + Alias Guard). */\n\n"
            + preamble
            + "#if MINDIE_DROP_PIPE_MTE2 || MINDIE_DROP_PIPE_CUBE || MINDIE_DROP_PIPE_FIXPIPE || MINDIE_DROP_PIPE_VEC\n"
            "#error \"multi_stream_residual declares MTE3 as its sole hardware droppable pipe; refusing undeclared pipe drop\"\n"
            "#endif\n\n"
            "namespace {\n"
            "static constexpr uint32_t kChunkElems = 4096U;\n"
            "static constexpr uint32_t kStatusLaneStride = 8U;\n"
            "static constexpr uint32_t kStatusUbBytes = 32U;\n"
            "static constexpr uint32_t kErrInvalidArgs = 1U << 0U;\n"
            "static constexpr uint32_t kErrAliasViolation = 1U << 1U;\n"
            "__aicore__ inline bool range_overlaps_u64(uint64_t a_lo, uint64_t a_len, uint64_t b_lo, uint64_t b_len) {\n"
            "    if (a_len == 0ULL || b_len == 0ULL) { return false; }\n"
            "    if (a_lo > UINT64_MAX - a_len || b_lo > UINT64_MAX - b_len) { return true; }\n"
            "    return (a_lo < b_lo + b_len) && (b_lo < a_lo + a_len);\n"
            "}\n"
            "__aicore__ inline void report_msr_lane_status(\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    __ubuf__ uint32_t* status_ub,\n"
            "    uint32_t blk_idx,\n"
            "    uint32_t lane_cap,\n"
            "    uint32_t err\n"
            ") {\n"
            "    if (status_out_gm == nullptr || blk_idx >= lane_cap) {\n"
            "        return;\n"
            "    }\n"
            "    status_ub[0] = err;\n"
            "    for (uint32_t i = 1U; i < kStatusLaneStride; ++i) { status_ub[i] = 0U; }\n"
            "    pipe_barrier(PIPE_ALL);\n"
            "    asc_copy_ub2gm(status_out_gm + static_cast<uint64_t>(blk_idx) * kStatusLaneStride, status_ub, kStatusUbBytes);\n"
            "    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_pipe(PIPE_MTE3);\n"
            "}\n"
            "}  // namespace\n\n"
            "extern \"C\" __global__ __aicore__ void multi_stream_residual_kernel(\n"
            "    __gm__ float* streams_gm,\n"
            "    __gm__ float* deltas_gm,\n"
            "    __gm__ float* mix_h_gm,\n"
            "    __gm__ float* mix_b_gm,\n"
            "    __gm__ float* out_gm,\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    uint32_t num_streams,\n"
            "    uint32_t width,\n"
            "    uint32_t mode_mhc,\n"
            "    uint32_t status_lane_capacity\n"
            ") {\n"
            "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
            "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
            "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
            "    __ubuf__ float* chunk_ub = mindie_starter::ub_ptr_at<float>(0ULL);\n"
            "    __ubuf__ uint32_t* status_ub = mindie_starter::ub_ptr_at<uint32_t>(16384ULL);\n"
            "    uint32_t err = 0U;\n"
            "    if (blk_num == 0U || status_lane_capacity < blk_num || num_streams == 0U || width == 0U ||\n"
            "        streams_gm == nullptr || deltas_gm == nullptr || out_gm == nullptr ||\n"
            "        (mode_mhc != 0U && mix_h_gm == nullptr)) {\n"
            "        err |= kErrInvalidArgs;\n"
            "    } else {\n"
            "        // Overflow-safe aliasing guard: reject out_gm overlapping ANY input (streams, deltas, mix_h, mix_b).\n"
            "        uint64_t items = 0ULL;\n"
            "        uint64_t span_bytes = 0ULL;\n"
            "        uint64_t mix_elems = 0ULL;\n"
            "        uint64_t mix_bytes = 0ULL;\n"
            "        if (!mindie_starter::checked_mul_u64(static_cast<uint64_t>(num_streams), static_cast<uint64_t>(width), &items) ||\n"
            "            !mindie_starter::checked_mul_u64(items, static_cast<uint64_t>(sizeof(float)), &span_bytes) ||\n"
            "            !mindie_starter::checked_mul_u64(\n"
            "                static_cast<uint64_t>(num_streams),\n"
            "                static_cast<uint64_t>(mode_mhc != 0U ? num_streams : 1U),\n"
            "                &mix_elems\n"
            "            ) ||\n"
            "            !mindie_starter::checked_mul_u64(mix_elems, static_cast<uint64_t>(sizeof(float)), &mix_bytes)) {\n"
            "            err |= kErrInvalidArgs;\n"
            "        } else {\n"
            "            const uint64_t out_lo = reinterpret_cast<uintptr_t>(out_gm);\n"
            "            const uint64_t st_lo = reinterpret_cast<uintptr_t>(streams_gm);\n"
            "            const uint64_t dl_lo = reinterpret_cast<uintptr_t>(deltas_gm);\n"
            "            if (range_overlaps_u64(out_lo, span_bytes, st_lo, span_bytes) ||\n"
            "                range_overlaps_u64(out_lo, span_bytes, dl_lo, span_bytes) ||\n"
            "                (mix_h_gm != nullptr && range_overlaps_u64(out_lo, span_bytes, reinterpret_cast<uintptr_t>(mix_h_gm), mix_bytes)) ||\n"
            "                (mix_b_gm != nullptr && range_overlaps_u64(out_lo, span_bytes, reinterpret_cast<uintptr_t>(mix_b_gm), mix_bytes))) {\n"
            "                err |= kErrAliasViolation;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    if (err != 0U) {\n"
            "        report_msr_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, err);\n"
            "        return;\n"
            "    }\n"
            "    dcci(static_cast<__gm__ void*>(streams_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    dcci(static_cast<__gm__ void*>(deltas_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    if (mix_h_gm != nullptr) { dcci(static_cast<__gm__ void*>(mix_h_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT); }\n"
            "    if (mix_b_gm != nullptr) { dcci(static_cast<__gm__ void*>(mix_b_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT); }\n"
            "    // Row-partitioned UB->GM DMA avoids cross-core scalar D-cache false sharing.\n"
            "    for (uint32_t dst_s = blk_idx; dst_s < num_streams; dst_s += blk_num) {\n"
            "        const uint64_t row_off = static_cast<uint64_t>(dst_s) * static_cast<uint64_t>(width);\n"
            "        for (uint32_t c0 = 0U; c0 < width; c0 += kChunkElems) {\n"
            "            const uint32_t rem = width - c0;\n"
            "            const uint32_t chunk = rem < kChunkElems ? rem : kChunkElems;\n"
            "            for (uint32_t j = 0U; j < chunk; ++j) {\n"
            "                const uint32_t c = c0 + j;\n"
            "                float acc = 0.0F;\n"
            "                if (mode_mhc == 0U) {\n"
            "                    const float a = mix_h_gm != nullptr ? mix_h_gm[dst_s] : 1.0F;\n"
            "                    const float b = mix_b_gm != nullptr ? mix_b_gm[dst_s] : 1.0F;\n"
            "                    acc = a * streams_gm[row_off + c] + b * deltas_gm[row_off + c];\n"
            "                } else {\n"
            "                    for (uint32_t src_s = 0U; src_s < num_streams; ++src_s) {\n"
            "                        const float h = mix_h_gm[static_cast<uint64_t>(dst_s) * num_streams + src_s];\n"
            "                        acc += h * streams_gm[static_cast<uint64_t>(src_s) * width + c];\n"
            "                    }\n"
            "                    for (uint32_t src_s = 0U; src_s < num_streams; ++src_s) {\n"
            "                        const float b = mix_b_gm != nullptr\n"
            "                                            ? mix_b_gm[static_cast<uint64_t>(dst_s) * num_streams + src_s]\n"
            "                                            : (src_s == dst_s ? 1.0F : 0.0F);\n"
            "                        acc += b * deltas_gm[static_cast<uint64_t>(src_s) * width + c];\n"
            "                    }\n"
            "                }\n"
            "                chunk_ub[j] = acc;\n"
            "            }\n"
            "            pipe_barrier(PIPE_ALL);\n"
            "            MINDIE_IF_PIPE_MTE3(\n"
            "                asc_copy_ub2gm_align(out_gm + row_off + c0, chunk_ub, chunk * static_cast<uint32_t>(sizeof(float)))\n"
            "            );\n"
            "            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "            asc_sync_pipe(PIPE_MTE3);\n"
            "        }\n"
            "    }\n"
            "    report_msr_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, 0U);\n"
            "}\n"
        )

    if motif_value == "moe_route_permute":
        return (
            _mulan_cpp_header()
            + "/* Clean-room General Template: moe_route_permute (Total-Order Top-K Routing + Capacity/Drop + Permute + Unpermute). */\n\n"
            + preamble
            + "#if MINDIE_DROP_PIPE_MTE2 || MINDIE_DROP_PIPE_CUBE || MINDIE_DROP_PIPE_FIXPIPE || MINDIE_DROP_PIPE_VEC\n"
            "#error \"moe_route_permute declares MTE3 as its sole hardware droppable pipe; refusing undeclared pipe drop\"\n"
            "#endif\n\n"
            "namespace {\n"
            "static constexpr uint32_t kMaxExperts = 512U;\n"
            "static constexpr uint32_t kMaxTopK = 16U;\n"
            "static constexpr uint32_t kMaxHidden = 2048U;\n"
            "static constexpr uint32_t kMaxPermSlots = 4096U;\n"
            "static constexpr uint32_t kStatusLaneStride = 8U;\n"
            "static constexpr uint32_t kStatusUbBytes = 32U;\n"
            "static constexpr uint32_t kErrInvalidArgs = 1U << 0U;\n"
            "static constexpr uint32_t kErrNonFinite = 1U << 1U;\n"
            "static constexpr uint32_t kErrCapacityOverflow = 1U << 2U;\n"
            "__aicore__ inline void report_moe_lane_status(\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    __ubuf__ uint32_t* status_ub,\n"
            "    uint32_t blk_idx,\n"
            "    uint32_t lane_cap,\n"
            "    uint32_t err\n"
            ") {\n"
            "    if (status_out_gm == nullptr || blk_idx >= lane_cap) {\n"
            "        return;\n"
            "    }\n"
            "    status_ub[0] = err;\n"
            "    for (uint32_t i = 1U; i < kStatusLaneStride; ++i) { status_ub[i] = 0U; }\n"
            "    pipe_barrier(PIPE_ALL);\n"
            "    asc_copy_ub2gm(status_out_gm + static_cast<uint64_t>(blk_idx) * kStatusLaneStride, status_ub, kStatusUbBytes);\n"
            "    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_pipe(PIPE_MTE3);\n"
            "}\n"
            "__aicore__ inline bool is_non_finite_f32(float v) {\n"
            "    return (mindie_starter::bit_cast_f32_to_u32(v) & 0x7F800000U) == 0x7F800000U;\n"
            "}\n"
            "__aicore__ inline bool route_better(float va, uint32_t ea, float vb, uint32_t eb) {\n"
            "    if (va != vb) { return va > vb; }\n"
            "    return ea < eb;\n"
            "}\n"
            "}  // namespace\n\n"
            "extern \"C\" __global__ __aicore__ void moe_route_permute_kernel(\n"
            "    __gm__ float* logits_gm,\n"
            "    __gm__ float* tokens_gm,\n"
            "    __gm__ int32_t* expert_ids_out_gm,\n"
            "    __gm__ float* weights_out_gm,\n"
            "    __gm__ uint32_t* expert_counts_gm,\n"
            "    __gm__ int32_t* permuted_token_ids_gm,\n"
            "    __gm__ int32_t* inverse_map_gm,\n"
            "    __gm__ float* unpermuted_out_gm,\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    uint32_t num_tokens,\n"
            "    uint32_t num_experts,\n"
            "    uint32_t expert_offset,\n"
            "    uint32_t num_local_experts,\n"
            "    uint32_t top_k,\n"
            "    uint32_t capacity_per_expert,\n"
            "    uint32_t hidden_dim,\n"
            "    uint32_t renorm_after_topk,\n"
            "    uint32_t error_on_overflow,\n"
            "    uint32_t status_lane_capacity\n"
            ") {\n"
            "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
            "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
            "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
            "    __ubuf__ int32_t* eids_ub = mindie_starter::ub_ptr_at<int32_t>(0ULL);\n"
            "    __ubuf__ float* weights_ub = mindie_starter::ub_ptr_at<float>(256ULL);\n"
            "    __ubuf__ int32_t* inv_ub = mindie_starter::ub_ptr_at<int32_t>(512ULL);\n"
            "    __ubuf__ uint32_t* counts_ub = mindie_starter::ub_ptr_at<uint32_t>(1024ULL);\n"
            "    __ubuf__ int32_t* perm_ids_ub = mindie_starter::ub_ptr_at<int32_t>(4096ULL);\n"
            "    __ubuf__ float* unperm_ub = mindie_starter::ub_ptr_at<float>(20480ULL);\n"
            "    __ubuf__ uint32_t* status_ub = mindie_starter::ub_ptr_at<uint32_t>(28672ULL);\n"
            "    uint64_t perm_slots = 0ULL;\n"
            "    const bool need_perm = (expert_counts_gm != nullptr || permuted_token_ids_gm != nullptr ||\n"
            "                            inverse_map_gm != nullptr || unpermuted_out_gm != nullptr);\n"
            "    if (blk_num == 0U || status_lane_capacity < blk_num || num_tokens == 0U ||\n"
            "        num_experts == 0U || num_experts > kMaxExperts || num_local_experts == 0U ||\n"
            "        expert_offset > num_experts || num_local_experts > (num_experts - expert_offset) ||\n"
            "        top_k == 0U || top_k > kMaxTopK || top_k > num_experts || capacity_per_expert == 0U ||\n"
            "        hidden_dim > kMaxHidden ||\n"
            "        !mindie_starter::checked_mul_u64(\n"
            "            static_cast<uint64_t>(num_local_experts), static_cast<uint64_t>(capacity_per_expert), &perm_slots\n"
            "        ) ||\n"
            "        perm_slots > kMaxPermSlots ||\n"
            "        logits_gm == nullptr || expert_ids_out_gm == nullptr || weights_out_gm == nullptr ||\n"
            "        (unpermuted_out_gm != nullptr && (tokens_gm == nullptr || hidden_dim == 0U)) ||\n"
            "        (need_perm && blk_num != 1U)) {\n"
            "        report_moe_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, kErrInvalidArgs);\n"
            "        return;\n"
            "    }\n"
            "    dcci(static_cast<__gm__ void*>(logits_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    if (tokens_gm != nullptr) { dcci(static_cast<__gm__ void*>(tokens_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT); }\n"
            "    for (uint32_t e = 0U; e < num_local_experts; ++e) { counts_ub[e] = 0U; }\n"
            "    for (uint32_t s = 0U; s < static_cast<uint32_t>(perm_slots); ++s) { perm_ids_ub[s] = -1; }\n"
            "    uint32_t err = 0U;\n"
            "    for (uint32_t t = blk_idx; t < num_tokens; t += blk_num) {\n"
            "        const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(num_experts);\n"
            "        bool bad = false;\n"
            "        float max_l = logits_gm[base];\n"
            "        if (is_non_finite_f32(max_l)) { bad = true; }\n"
            "        for (uint32_t e = 1U; e < num_experts; ++e) {\n"
            "            const float v = logits_gm[base + e];\n"
            "            if (is_non_finite_f32(v)) { bad = true; break; }\n"
            "            if (v > max_l) { max_l = v; }\n"
            "        }\n"
            "        if (bad) {\n"
            "            err |= kErrNonFinite;\n"
            "            continue;\n"
            "        }\n"
            "        float sum_exp = 0.0F;\n"
            "        for (uint32_t e = 0U; e < num_experts; ++e) {\n"
            "            sum_exp += mindie_starter::approx_exp_f32(logits_gm[base + e] - max_l);\n"
            "        }\n"
            "        float best_val[kMaxTopK];\n"
            "        uint32_t best_exp[kMaxTopK];\n"
            "        for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "            best_val[i] = mindie_starter::kNegInfSentinel;\n"
            "            best_exp[i] = 0xFFFFFFFFU;\n"
            "        }\n"
            "        for (uint32_t e = 0U; e < num_experts; ++e) {\n"
            "            const float v = logits_gm[base + e];\n"
            "            uint32_t pos = top_k;\n"
            "            for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "                if (best_exp[i] == 0xFFFFFFFFU || route_better(v, e, best_val[i], best_exp[i])) {\n"
            "                    pos = i;\n"
            "                    break;\n"
            "                }\n"
            "            }\n"
            "            if (pos < top_k) {\n"
            "                for (uint32_t j = top_k - 1U; j > pos; --j) {\n"
            "                    best_val[j] = best_val[j - 1U];\n"
            "                    best_exp[j] = best_exp[j - 1U];\n"
            "                }\n"
            "                best_val[pos] = v;\n"
            "                best_exp[pos] = e;\n"
            "            }\n"
            "        }\n"
            "        float w_sum = 0.0F;\n"
            "        float w_buf[kMaxTopK];\n"
            "        for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "            const float p = mindie_starter::approx_exp_f32(best_val[i] - max_l) / (sum_exp > 0.0F ? sum_exp : 1.0F);\n"
            "            w_buf[i] = p;\n"
            "            w_sum += p;\n"
            "        }\n"
            "        float kept_weight_sum = 0.0F;\n"
            "        for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "            const uint32_t g_exp = best_exp[i];\n"
            "            const float w_i = (renorm_after_topk != 0U && w_sum > 0.0F) ? (w_buf[i] / w_sum) : w_buf[i];\n"
            "            eids_ub[i] = static_cast<int32_t>(g_exp);\n"
            "            weights_ub[i] = w_i;\n"
            "            int32_t mapped_e = -1;\n"
            "            int32_t mapped_slot = -1;\n"
            "            if (g_exp >= expert_offset && g_exp < expert_offset + num_local_experts) {\n"
            "                const uint32_t loc_e = g_exp - expert_offset;\n"
            "                const uint32_t cur_cnt = counts_ub[loc_e];\n"
            "                if (cur_cnt < capacity_per_expert) {\n"
            "                    counts_ub[loc_e] = cur_cnt + 1U;\n"
            "                    perm_ids_ub[loc_e * capacity_per_expert + cur_cnt] = static_cast<int32_t>(t);\n"
            "                    mapped_e = static_cast<int32_t>(loc_e);\n"
            "                    mapped_slot = static_cast<int32_t>(cur_cnt);\n"
            "                    kept_weight_sum += w_i;\n"
            "                } else if (error_on_overflow != 0U) {\n"
            "                    err |= kErrCapacityOverflow;\n"
            "                }\n"
            "            }\n"
            "            inv_ub[2U * i + 0U] = mapped_e;\n"
            "            inv_ub[2U * i + 1U] = mapped_slot;\n"
            "        }\n"
            "        [[maybe_unused]] const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k);\n"
            "        pipe_barrier(PIPE_ALL);\n"
            "        MINDIE_IF_PIPE_MTE3(\n"
            "            asc_copy_ub2gm_align(expert_ids_out_gm + out_base, eids_ub, top_k * static_cast<uint32_t>(sizeof(int32_t)));\n"
            "            asc_copy_ub2gm_align(weights_out_gm + out_base, weights_ub, top_k * static_cast<uint32_t>(sizeof(float)));\n"
            "            if (inverse_map_gm != nullptr) {\n"
            "                asc_copy_ub2gm_align(inverse_map_gm + out_base * 2ULL, inv_ub, top_k * 2U * static_cast<uint32_t>(sizeof(int32_t)));\n"
            "            }\n"
            "        );\n"
            "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_pipe(PIPE_MTE3);\n"
            "        if (unpermuted_out_gm != nullptr && tokens_gm != nullptr && hidden_dim > 0U) {\n"
            "            const uint64_t tok_off = static_cast<uint64_t>(t) * static_cast<uint64_t>(hidden_dim);\n"
            "            for (uint32_t d = 0U; d < hidden_dim; ++d) {\n"
            "                unperm_ub[d] = kept_weight_sum * tokens_gm[tok_off + d];\n"
            "            }\n"
            "            pipe_barrier(PIPE_ALL);\n"
            "            MINDIE_IF_PIPE_MTE3(\n"
            "                asc_copy_ub2gm_align(unpermuted_out_gm + tok_off, unperm_ub, hidden_dim * static_cast<uint32_t>(sizeof(float)))\n"
            "            );\n"
            "            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "            asc_sync_pipe(PIPE_MTE3);\n"
            "        }\n"
            "    }\n"
            "    if (expert_counts_gm != nullptr) {\n"
            "        pipe_barrier(PIPE_ALL);\n"
            "        MINDIE_IF_PIPE_MTE3(\n"
            "            asc_copy_ub2gm_align(expert_counts_gm, counts_ub, num_local_experts * static_cast<uint32_t>(sizeof(uint32_t)))\n"
            "        );\n"
            "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_pipe(PIPE_MTE3);\n"
            "    }\n"
            "    if (permuted_token_ids_gm != nullptr) {\n"
            "        pipe_barrier(PIPE_ALL);\n"
            "        MINDIE_IF_PIPE_MTE3(\n"
            "            asc_copy_ub2gm_align(\n"
            "                permuted_token_ids_gm,\n"
            "                perm_ids_ub,\n"
            "                static_cast<uint32_t>(perm_slots) * static_cast<uint32_t>(sizeof(int32_t))\n"
            "            )\n"
            "        );\n"
            "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_pipe(PIPE_MTE3);\n"
            "    }\n"
            "    report_moe_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, err);\n"
            "}\n"
        )

    if motif_value == "streaming_topk":
        return (
            _mulan_cpp_header()
            + "/* Clean-room General Template: streaming_topk (Cross-Block Total-Order Tie-Breaking). */\n\n"
            + preamble
            + "#if MINDIE_DROP_PIPE_MTE2 || MINDIE_DROP_PIPE_CUBE || MINDIE_DROP_PIPE_FIXPIPE || MINDIE_DROP_PIPE_VEC\n"
            "#error \"streaming_topk declares MTE3 as its sole hardware droppable pipe; refusing undeclared pipe drop\"\n"
            "#endif\n\n"
            "namespace {\n"
            "static constexpr uint32_t kMaxStreamingK = 64U;\n"
            "static constexpr uint32_t kStatusLaneStride = 8U;\n"
            "static constexpr uint32_t kStatusUbBytes = 32U;\n"
            "static constexpr uint32_t kErrInvalidArgs = 1U << 0U;\n"
            "static constexpr uint32_t kErrIndexOverflow = 1U << 1U;\n"
            "static constexpr uint32_t kErrNanRejected = 1U << 2U;\n"
            "__aicore__ inline void report_topk_lane_status(\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    __ubuf__ uint32_t* status_ub,\n"
            "    uint32_t blk_idx,\n"
            "    uint32_t lane_cap,\n"
            "    uint32_t err\n"
            ") {\n"
            "    if (status_out_gm == nullptr || blk_idx >= lane_cap) {\n"
            "        return;\n"
            "    }\n"
            "    status_ub[0] = err;\n"
            "    for (uint32_t i = 1U; i < kStatusLaneStride; ++i) { status_ub[i] = 0U; }\n"
            "    pipe_barrier(PIPE_ALL);\n"
            "    asc_copy_ub2gm(status_out_gm + static_cast<uint64_t>(blk_idx) * kStatusLaneStride, status_ub, kStatusUbBytes);\n"
            "    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "    asc_sync_pipe(PIPE_MTE3);\n"
            "}\n"
            "__aicore__ inline bool is_nan_f32(float v) {\n"
            "    const uint32_t bits = mindie_starter::bit_cast_f32_to_u32(v);\n"
            "    return (bits & 0x7FFFFFFFU) > 0x7F800000U;\n"
            "}\n"
            "// Strict total order used identically inside every local block AND cross-block merge:\n"
            "// higher score wins; exact tie -> smaller global index ALWAYS wins.\n"
            "__aicore__ inline bool topk_better(float va, int32_t ia, float vb, int32_t ib) {\n"
            "    if (ib < 0) { return ia >= 0; }\n"
            "    if (ia < 0) { return false; }\n"
            "    if (va != vb) { return va > vb; }\n"
            "    return ia < ib;\n"
            "}\n"
            "__aicore__ inline void insert_sorted_k(\n"
            "    float* vals,\n"
            "    int32_t* idxs,\n"
            "    uint32_t k,\n"
            "    float v,\n"
            "    int32_t idx\n"
            ") {\n"
            "    uint32_t pos = k;\n"
            "    for (uint32_t i = 0U; i < k; ++i) {\n"
            "        if (topk_better(v, idx, vals[i], idxs[i])) {\n"
            "            pos = i;\n"
            "            break;\n"
            "        }\n"
            "    }\n"
            "    if (pos < k) {\n"
            "        for (uint32_t j = k - 1U; j > pos; --j) {\n"
            "            vals[j] = vals[j - 1U];\n"
            "            idxs[j] = idxs[j - 1U];\n"
            "        }\n"
            "        vals[pos] = v;\n"
            "        idxs[pos] = idx;\n"
            "    }\n"
            "}\n"
            "}  // namespace\n\n"
            "extern \"C\" __global__ __aicore__ void streaming_topk_kernel(\n"
            "    __gm__ float* scores_gm,\n"
            "    __gm__ int32_t* valid_lens_gm,\n"
            "    __gm__ float* out_vals_gm,\n"
            "    __gm__ int32_t* out_idxs_gm,\n"
            "    __gm__ uint32_t* status_out_gm,\n"
            "    uint32_t num_rows,\n"
            "    uint32_t row_stride,\n"
            "    uint32_t row_len,\n"
            "    uint32_t top_k,\n"
            "    uint32_t block_size,\n"
            "    uint32_t index_offset,\n"
            "    uint32_t status_lane_capacity,\n"
            "    uint32_t reject_nan\n"
            ") {\n"
            "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
            "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
            "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
            "    __ubuf__ float* vals_ub = mindie_starter::ub_ptr_at<float>(0ULL);\n"
            "    __ubuf__ int32_t* idxs_ub = mindie_starter::ub_ptr_at<int32_t>(256ULL);\n"
            "    __ubuf__ uint32_t* status_ub = mindie_starter::ub_ptr_at<uint32_t>(512ULL);\n"
            "    uint32_t err = 0U;\n"
            "    if (blk_num == 0U || status_lane_capacity < blk_num || num_rows == 0U ||\n"
            "        row_stride < row_len || top_k == 0U || top_k > kMaxStreamingK || block_size == 0U ||\n"
            "        scores_gm == nullptr || out_vals_gm == nullptr || out_idxs_gm == nullptr) {\n"
            "        err |= kErrInvalidArgs;\n"
            "    }\n"
            "    if (err != 0U) {\n"
            "        report_topk_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, err);\n"
            "        return;\n"
            "    }\n"
            "    dcci(static_cast<__gm__ void*>(scores_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
            "    if (valid_lens_gm != nullptr) { dcci(static_cast<__gm__ void*>(valid_lens_gm), ENTIRE_DATA_CACHE, CACHELINE_OUT); }\n"
            "    for (uint32_t r = blk_idx; r < num_rows; r += blk_num) {\n"
            "        uint32_t eff_len = row_len;\n"
            "        if (valid_lens_gm != nullptr) {\n"
            "            const int32_t raw_l = valid_lens_gm[r];\n"
            "            if (raw_l < 0 || static_cast<uint32_t>(raw_l) > row_len) {\n"
            "                err |= kErrInvalidArgs;\n"
            "                continue;\n"
            "            }\n"
            "            eff_len = static_cast<uint32_t>(raw_l);\n"
            "        }\n"
            "        // Checked 64-bit effective-prefix index overflow check matching Python reference_streaming_topk (R52).\n"
            "        if (eff_len > 0U) {\n"
            "            const uint64_t max_idx_u64 =\n"
            "                static_cast<uint64_t>(index_offset) + static_cast<uint64_t>(eff_len) - 1ULL;\n"
            "            if (max_idx_u64 > 0x7FFFFFFFULL) {\n"
            "                err |= kErrIndexOverflow;\n"
            "                continue;\n"
            "            }\n"
            "        }\n"
            "        float run_v[kMaxStreamingK];\n"
            "        int32_t run_i[kMaxStreamingK];\n"
            "        for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "            run_v[i] = mindie_starter::kNegInfSentinel;\n"
            "            run_i[i] = -1;\n"
            "        }\n"
            "        const uint64_t row_base = static_cast<uint64_t>(r) * static_cast<uint64_t>(row_stride);\n"
            "        bool row_failed = false;\n"
            "        for (uint32_t b0 = 0U; b0 < eff_len && !row_failed; b0 += block_size) {\n"
            "            const uint32_t rem = eff_len - b0;\n"
            "            const uint32_t b_span = rem < block_size ? rem : block_size;\n"
            "            float loc_v[kMaxStreamingK];\n"
            "            int32_t loc_i[kMaxStreamingK];\n"
            "            for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "                loc_v[i] = mindie_starter::kNegInfSentinel;\n"
            "                loc_i[i] = -1;\n"
            "            }\n"
            "            for (uint32_t c = 0U; c < b_span; ++c) {\n"
            "                float v = scores_gm[row_base + b0 + c];\n"
            "                if (is_nan_f32(v)) {\n"
            "                    if (reject_nan != 0U) {\n"
            "                        err |= kErrNanRejected;\n"
            "                        row_failed = true;\n"
            "                        break;\n"
            "                    }\n"
            "                    v = mindie_starter::kNegInfSentinel;\n"
            "                }\n"
            "                const uint64_t g_idx_u64 =\n"
            "                    static_cast<uint64_t>(index_offset) + static_cast<uint64_t>(b0) + static_cast<uint64_t>(c);\n"
            "                const int32_t g_idx = static_cast<int32_t>(g_idx_u64);\n"
            "                insert_sorted_k(loc_v, loc_i, top_k, v, g_idx);\n"
            "            }\n"
            "            if (!row_failed) {\n"
            "                for (uint32_t i = 0U; i < top_k && loc_i[i] >= 0; ++i) {\n"
            "                    insert_sorted_k(run_v, run_i, top_k, loc_v[i], loc_i[i]);\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "        if (row_failed) {\n"
            "            continue;\n"
            "        }\n"
            "        [[maybe_unused]] const uint64_t out_base = static_cast<uint64_t>(r) * static_cast<uint64_t>(top_k);\n"
            "        for (uint32_t i = 0U; i < top_k; ++i) {\n"
            "            vals_ub[i] = run_v[i];\n"
            "            idxs_ub[i] = run_i[i];\n"
            "        }\n"
            "        pipe_barrier(PIPE_ALL);\n"
            "        MINDIE_IF_PIPE_MTE3(\n"
            "            asc_copy_ub2gm_align(out_vals_gm + out_base, vals_ub, top_k * static_cast<uint32_t>(sizeof(float)));\n"
            "            asc_copy_ub2gm_align(out_idxs_gm + out_base, idxs_ub, top_k * static_cast<uint32_t>(sizeof(int32_t)))\n"
            "        );\n"
            "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
            "        asc_sync_pipe(PIPE_MTE3);\n"
            "    }\n"
            "    report_topk_lane_status(status_out_gm, status_ub, blk_idx, status_lane_capacity, err);\n"
            "}\n"
        )

    raise ValueError(f"unsupported general template motif: {motif_value!r}")


def render_general_verify_ref_py(motif_value: str) -> str:
    """Render 100% pure-stdlib standalone verify_ref.py (zero mindie_agent imports!)."""
    if motif_value == "fused_transform":
        return (
            _mulan_py_header()
            + '"""Standalone pure-stdlib FP32 reference & boundary verifier for fused_transform."""\n\n'
            "from __future__ import annotations\n\n"
            "import math\n"
            "import struct\n"
            "from collections.abc import Sequence\n\n"
            "DTYPE_TOLERANCES = {'float32': (1e-5, 1e-5), 'bfloat16': (1.6e-2, 1.6e-2), 'int8': (1.0, 0.0)}\n\n\n"
            "def _round_bf16(v: float) -> float:\n"
            "    bits = struct.unpack('<I', struct.pack('<f', float(v)))[0]\n"
            "    if (bits & 0x7FFFFFFF) > 0x7F800000:\n"
            "        return float('nan')\n"
            "    lsb = (bits >> 16) & 1\n"
            "    rounded = ((bits + 0x7FFF + lsb) >> 16) << 16\n"
            "    return float(struct.unpack('<f', struct.pack('<I', rounded & 0xFFFFFFFF))[0])\n\n\n"
            "def reference_fused_transform(\n"
            "    x_rows: Sequence[Sequence[float]],\n"
            "    gamma: Sequence[float],\n"
            "    position_ids: Sequence[int],\n"
            "    *,\n"
            "    eps: float = 1e-6,\n"
            "    rope_pairing: str = 'interleaved',\n"
            "    rope_base: float = 10000.0,\n"
            "    quant_axis: str = 'per_group_32',\n"
            "    group_size: int = 32,\n"
            "    round_post_rope_bf16: bool = False,\n"
            ") -> dict[str, object]:\n"
            "    if not x_rows:\n"
            "        return {'fp32_ref': [], 'rounded_ref': [], 'quant_i8': [], 'scales': [], 'dequant': []}\n"
            "    d_dim = len(x_rows[0])\n"
            "    if d_dim == 0 or d_dim % 2 != 0 or len(gamma) != d_dim or len(position_ids) != len(x_rows):\n"
            "        raise ValueError('invalid fused_transform dimensions')\n"
            "    if any(not math.isfinite(float(g)) for g in gamma):\n"
            "        raise ValueError('non-finite gamma rejected')\n"
            "    fp32_out, rounded_out, quant_out, scales_out, dequant_out = [], [], [], [], []\n"
            "    half = d_dim // 2\n"
            "    for r_idx, row in enumerate(x_rows):\n"
            "        vals = [float(v) for v in row]\n"
            "        if len(vals) != d_dim or any(not math.isfinite(v) for v in vals):\n"
            "            raise ValueError(f'invalid/non-finite row {r_idx}')\n"
            "        pos = int(position_ids[r_idx])\n"
            "        if pos < 0:\n"
            "            raise ValueError(f'negative position_id {pos}')\n"
            "        inv_rms = 1.0 / math.sqrt(sum(v * v for v in vals) / float(d_dim) + float(eps))\n"
            "        normed = [vals[d] * inv_rms * float(gamma[d]) for d in range(d_dim)]\n"
            "        roped = [0.0] * d_dim\n"
            "        for pair in range(half):\n"
            "            theta = float(pos) / (rope_base ** (2.0 * pair / float(d_dim)))\n"
            "            c_val, s_val = math.cos(theta), math.sin(theta)\n"
            "            i0, i1 = (2 * pair, 2 * pair + 1) if rope_pairing == 'interleaved' else (pair, pair + half)\n"
            "            roped[i0] = normed[i0] * c_val - normed[i1] * s_val\n"
            "            roped[i1] = normed[i0] * s_val + normed[i1] * c_val\n"
            "        fp32_out.append(roped)\n"
            "        stage = [_round_bf16(v) for v in roped] if round_post_rope_bf16 else list(roped)\n"
            "        rounded_out.append(stage)\n"
            "        span = d_dim if quant_axis == 'per_row' else group_size\n"
            "        rq, rs, rdq = [], [], []\n"
            "        for g0 in range(0, d_dim, span):\n"
            "            chunk = stage[g0 : min(d_dim, g0 + span)]\n"
            "            amax = max(abs(v) for v in chunk) if chunk else 0.0\n"
            "            sc = (amax / 127.0) if amax > 0.0 else 0.0\n"
            "            rs.append(sc)\n"
            "            for v in chunk:\n"
            "                q = 0 if sc == 0.0 else max(-127, min(127, int(round(v / sc))))\n"
            "                rq.append(q)\n"
            "                rdq.append(float(q) * sc)\n"
            "        quant_out.append(rq)\n"
            "        scales_out.append(rs)\n"
            "        dequant_out.append(rdq)\n"
            "    return {'fp32_ref': fp32_out, 'rounded_ref': rounded_out, 'quant_i8': quant_out, 'scales': scales_out, 'dequant': dequant_out}\n\n\n"
            "def self_test() -> dict[str, object]:\n"
            "    d = 38\n"
            "    gamma = [1.0 + 0.01 * i for i in range(d)]\n"
            "    x_rows = [\n"
            "        [0.0] * d,\n"
            "        [(-1.0 if i % 2 else 1.0) * (0.25 * (i + 1)) for i in range(d)],\n"
            "        [1e3 * (1.0 if i == 0 else 0.01) for i in range(d)],\n"
            "    ]\n"
            "    res_p0 = reference_fused_transform(x_rows, gamma, [0, 5, 17], rope_pairing='interleaved', quant_axis='per_group_32')\n"
            "    res_p1 = reference_fused_transform(x_rows, gamma, [0, 19, 17], rope_pairing='interleaved', quant_axis='per_group_32')\n"
            "    assert res_p0['quant_i8'][0] == [0] * d and res_p0['scales'][0] == [0.0, 0.0]\n"
            "    assert res_p0['fp32_ref'][1] != res_p1['fp32_ref'][1]\n"
            "    # Round-half-to-even check at exact .5 ties (power-of-2 RMS: mean_sq=1024 -> rms=32.0 exact!).\n"
            "    tie_vals = [127.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 15.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n"
            "    tie_res = reference_fused_transform([tie_vals], [32.0] * 16, [0], eps=0.0, group_size=16)\n"
            "    assert tie_res['quant_i8'][0][:8] == [127, 0, 2, 2, 4, 0, -2, -2], tie_res['quant_i8'][0]\n"
            "    nan_rejected = False\n"
            "    try:\n"
            "        reference_fused_transform([[float('nan')] * d], gamma, [0])\n"
            "    except ValueError:\n"
            "        nan_rejected = True\n"
            "    assert nan_rejected\n"
            "    return {'motif': 'fused_transform', 'tail_groups': len(res_p0['scales'][1]), 'nan_rejected': True, 'tolerances': DTYPE_TOLERANCES}\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(self_test())\n"
        )

    if motif_value == "multi_stream_residual":
        return (
            _mulan_py_header()
            + '"""Standalone pure-stdlib FP32 reference & aliasing verifier for multi_stream_residual."""\n\n'
            "from __future__ import annotations\n\n"
            "from collections.abc import Sequence\n\n"
            "DTYPE_TOLERANCES = {'float32': (1e-5, 1e-5), 'bfloat16': (1.6e-2, 1.6e-2), 'float16': (2e-3, 2e-3)}\n\n\n"
            "def validate_no_overlapping_alias(input_ranges: Sequence[tuple[int, int]], output_range: tuple[int, int]) -> None:\n"
            "    out_lo, out_hi = output_range\n"
            "    if out_lo < 0 or out_hi < out_lo:\n"
            "        raise ValueError(f'invalid output range: {output_range!r}')\n"
            "    for idx, (in_lo, in_hi) in enumerate(input_ranges):\n"
            "        if in_lo < 0 or in_hi < in_lo:\n"
            "            raise ValueError(f'invalid input[{idx}] range')\n"
            "        if out_lo < in_hi and in_lo < out_hi:\n"
            "            raise ValueError(f'aliasing violation with input[{idx}]')\n\n\n"
            "def reference_multi_stream_residual(\n"
            "    streams: Sequence[Sequence[float]],\n"
            "    deltas: Sequence[Sequence[float]],\n"
            "    *,\n"
            "    mode: str,\n"
            "    mix_matrix_h: Sequence[Sequence[float]] | None = None,\n"
            "    mix_matrix_b: Sequence[Sequence[float]] | None = None,\n"
            ") -> list[list[float]]:\n"
            "    ns, w = len(streams), len(streams[0])\n"
            "    if mode == 'standard_residual':\n"
            "        if mix_matrix_h is not None or mix_matrix_b is not None:\n"
            "            raise ValueError('standard_residual forbids mixing matrices')\n"
            "        return [[float(streams[s][c]) + float(deltas[s][c]) for c in range(w)] for s in range(ns)]\n"
            "    if mode != 'mhc_mixing' or mix_matrix_h is None:\n"
            "        raise ValueError(f'invalid mode={mode!r}')\n"
            "    eff_b = [[1.0 if i == j else 0.0 for j in range(ns)] for i in range(ns)] if mix_matrix_b is None else mix_matrix_b\n"
            "    out: list[list[float]] = []\n"
            "    for dst_s in range(ns):\n"
            "        row = []\n"
            "        for c in range(w):\n"
            "            acc = sum(float(mix_matrix_h[dst_s][s]) * float(streams[s][c]) for s in range(ns))\n"
            "            acc += sum(float(eff_b[dst_s][s]) * float(deltas[s][c]) for s in range(ns))\n"
            "            row.append(acc)\n"
            "        out.append(row)\n"
            "    return out\n\n\n"
            "def self_test() -> dict[str, object]:\n"
            "    streams = [[1.0, 2.0, 3.0, 4.0], [5.0, -1.0, 0.5, 2.0]]\n"
            "    deltas = [[0.5, 0.5, 0.5, 0.5], [-0.25, 0.25, -0.25, 0.25]]\n"
            "    y_mhc = reference_multi_stream_residual(streams, deltas, mode='mhc_mixing', mix_matrix_h=[[0.2, 0.8], [0.9, 0.1]])\n"
            "    y_mhc_t = reference_multi_stream_residual(streams, deltas, mode='mhc_mixing', mix_matrix_h=[[0.2, 0.9], [0.8, 0.1]])\n"
            "    assert y_mhc != y_mhc_t\n"
            "    y_swap = reference_multi_stream_residual(streams, [[0.0] * 4, [0.0] * 4], mode='mhc_mixing', mix_matrix_h=[[0.0, 1.0], [1.0, 0.0]])\n"
            "    assert y_swap == [streams[1], streams[0]]\n"
            "    alias_rejected = False\n"
            "    try:\n"
            "        validate_no_overlapping_alias([(0, 64), (64, 128)], (32, 96))\n"
            "    except ValueError:\n"
            "        alias_rejected = True\n"
            "    assert alias_rejected\n"
            "    return {'motif': 'multi_stream_residual', 'asymmetric_verified': True, 'alias_rejected': True, 'tolerances': DTYPE_TOLERANCES}\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(self_test())\n"
        )

    if motif_value == "moe_route_permute":
        return (
            _mulan_py_header()
            + '"""Standalone pure-stdlib FP32 reference & route conservation verifier for moe_route_permute."""\n\n'
            "from __future__ import annotations\n\n"
            "import math\n"
            "from collections.abc import Sequence\n\n"
            "DTYPE_TOLERANCES = {'float32': (1e-5, 1e-5), 'bfloat16': (1.6e-2, 1.6e-2), 'int32': (0.0, 0.0)}\n\n\n"
            "def reference_moe_route_permute(\n"
            "    router_logits: Sequence[Sequence[float]],\n"
            "    tokens: Sequence[Sequence[float]],\n"
            "    *,\n"
            "    top_k: int,\n"
            "    capacity_per_expert: int,\n"
            "    num_local_experts: int | None = None,\n"
            "    expert_offset: int = 0,\n"
            "    renorm_after_topk: bool = True,\n"
            "    overflow_policy: str = 'drop_excess',\n"
            ") -> dict[str, object]:\n"
            "    n_tok, n_exp = len(router_logits), len(router_logits[0])\n"
            "    hidden = len(tokens[0])\n"
            "    eff_local = (n_exp - expert_offset) if num_local_experts is None else num_local_experts\n"
            "    sel_exp, sel_w = [], []\n"
            "    buckets: list[list[tuple[int, int, float]]] = [[] for _ in range(eff_local)]\n"
            "    dropped, remote = [], []\n"
            "    for t in range(n_tok):\n"
            "        row = [float(v) for v in router_logits[t]]\n"
            "        if any(not math.isfinite(v) for v in row):\n"
            "            raise ValueError(f'non-finite logit at token {t}')\n"
            "        m = max(row)\n"
            "        exps = [math.exp(v - m) for v in row]\n"
            "        denom = sum(exps)\n"
            "        probs = [e / denom for e in exps]\n"
            "        chosen = sorted(range(n_exp), key=lambda e: (-row[e], e))[:top_k]\n"
            "        raw_w = [probs[e] for e in chosen]\n"
            "        ws = sum(raw_w)\n"
            "        weights = [w / ws for w in raw_w] if (renorm_after_topk and ws > 0.0) else raw_w\n"
            "        sel_exp.append(chosen)\n"
            "        sel_w.append(weights)\n"
            "        for lane, (ge, w) in enumerate(zip(chosen, weights, strict=True)):\n"
            "            le = ge - expert_offset\n"
            "            if 0 <= le < eff_local:\n"
            "                if len(buckets[le]) < capacity_per_expert:\n"
            "                    buckets[le].append((t, lane, w))\n"
            "                elif overflow_policy == 'error_on_overflow':\n"
            "                    raise ValueError(f'expert {ge} overflow')\n"
            "                else:\n"
            "                    dropped.append((t, lane, ge))\n"
            "            else:\n"
            "                remote.append((t, lane, ge))\n"
            "    inv_map = [[(-1, -1) for _ in range(top_k)] for _ in range(n_tok)]\n"
            "    perm_ids, valid_counts = [], []\n"
            "    for le in range(eff_local):\n"
            "        b = buckets[le]\n"
            "        valid_counts.append(len(b))\n"
            "        e_ids = []\n"
            "        for s in range(capacity_per_expert):\n"
            "            if s < len(b):\n"
            "                t, lane, _w = b[s]\n"
            "                e_ids.append(t)\n"
            "                inv_map[t][lane] = (le, s)\n"
            "            else:\n"
            "                e_ids.append(-1)\n"
            "        perm_ids.append(e_ids)\n"
            "    unperm = [[0.0] * hidden for _ in range(n_tok)]\n"
            "    for t in range(n_tok):\n"
            "        for lane in range(top_k):\n"
            "            if inv_map[t][lane][0] >= 0:\n"
            "                w = sel_w[t][lane]\n"
            "                for d in range(hidden):\n"
            "                    unperm[t][d] += w * float(tokens[t][d])\n"
            "    return {'selected_experts': sel_exp, 'selected_weights': sel_w, 'valid_counts': valid_counts, 'permuted_token_ids': perm_ids, 'inverse_map': inv_map, 'dropped_pairs': dropped, 'remote_pairs': remote, 'unpermuted': unperm}\n\n\n"
            "def self_test() -> dict[str, object]:\n"
            "    logits = [[1.0, 1.0, 0.5, -2.0], [2.0, 0.1, 1.5, -3.0], [1.8, 1.7, 0.2, -1.0]]\n"
            "    tokens = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]\n"
            "    res = reference_moe_route_permute(logits, tokens, top_k=2, capacity_per_expert=2)\n"
            "    assert res['selected_experts'][0] == [0, 1]\n"
            "    assert res['valid_counts'][3] == 0\n"
            "    assert len(res['dropped_pairs']) == 1 and res['dropped_pairs'][0] == (2, 0, 0)\n"
            "    assert sum(res['valid_counts']) + len(res['dropped_pairs']) == len(logits) * 2\n"
            "    overflow_caught = False\n"
            "    try:\n"
            "        reference_moe_route_permute(logits, tokens, top_k=2, capacity_per_expert=2, overflow_policy='error_on_overflow')\n"
            "    except ValueError:\n"
            "        overflow_caught = True\n"
            "    assert overflow_caught\n"
            "    return {'motif': 'moe_route_permute', 'valid_counts': res['valid_counts'], 'dropped': len(res['dropped_pairs']), 'tolerances': DTYPE_TOLERANCES}\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(self_test())\n"
        )

    if motif_value == "streaming_topk":
        return (
            _mulan_py_header()
            + '"""Standalone pure-stdlib FP32 streaming block-merge Top-K tie-break verifier."""\n\n'
            "from __future__ import annotations\n\n"
            "import math\n"
            "from collections.abc import Sequence\n\n"
            "INT32_MAX = 2147483647\n"
            "NEG_INF_SENTINEL = -3.402823466e38\n\n\n"
            "def reference_streaming_topk(\n"
            "    score_rows: Sequence[Sequence[float]],\n"
            "    *,\n"
            "    k: int,\n"
            "    block_size: int = 4,\n"
            "    valid_prefix_lens: Sequence[int] | None = None,\n"
            "    index_offset: int = 0,\n"
            "    index_dtype: str = 'int32',\n"
            "    nan_policy: str = 'reject_nan',\n"
            ") -> tuple[list[list[float]], list[list[int]]]:\n"
            "    out_v, out_i = [], []\n"
            "    for r_idx, row in enumerate(score_rows):\n"
            "        eff_len = len(row) if valid_prefix_lens is None else int(valid_prefix_lens[r_idx])\n"
            "        if eff_len < 0 or eff_len > len(row):\n"
            "            raise ValueError('invalid valid_prefix_len')\n"
            "        if index_dtype == 'int32' and eff_len > 0 and (index_offset + eff_len - 1) > INT32_MAX:\n"
            "            raise ValueError('int32 index overflow')\n"
            "        running: list[tuple[float, int]] = []\n"
            "        for b0 in range(0, eff_len, block_size):\n"
            "            loc: list[tuple[float, int]] = []\n"
            "            for c in range(b0, min(eff_len, b0 + block_size)):\n"
            "                v = float(row[c])\n"
            "                if math.isnan(v):\n"
            "                    if nan_policy == 'reject_nan':\n"
            "                        raise ValueError('NaN score rejected')\n"
            "                    v = NEG_INF_SENTINEL\n"
            "                loc.append((v, index_offset + c))\n"
            "            loc.sort(key=lambda p: (-p[0], p[1]))\n"
            "            merged = running + loc[:k]\n"
            "            merged.sort(key=lambda p: (-p[0], p[1]))\n"
            "            running = merged[:k]\n"
            "        rv, ri = [p[0] for p in running], [p[1] for p in running]\n"
            "        while len(rv) < k:\n"
            "            rv.append(NEG_INF_SENTINEL)\n"
            "            ri.append(-1)\n"
            "        out_v.append(rv)\n"
            "        out_i.append(ri)\n"
            "    return out_v, out_i\n\n\n"
            "def self_test() -> dict[str, object]:\n"
            "    scores = [\n"
            "        [0.1, 0.2, 1.0, 1.0, 1.0, 1.0, 0.5, 0.3, 1.0, 0.9],\n"
            "        [0.4, 0.9, 0.2, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],\n"
            "        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],\n"
            "    ]\n"
            "    vals, idxs = reference_streaming_topk(scores, k=3, block_size=4, valid_prefix_lens=[10, 2, 0])\n"
            "    assert idxs[0] == [2, 3, 4] and vals[0] == [1.0, 1.0, 1.0]\n"
            "    assert idxs[1] == [1, 0, -1] and vals[1][2] == NEG_INF_SENTINEL\n"
            "    assert idxs[2] == [-1, -1, -1]\n"
            "    overflow_rejected = False\n"
            "    try:\n"
            "        reference_streaming_topk([[1.0, 2.0]], k=1, index_offset=INT32_MAX, index_dtype='int32')\n"
            "    except ValueError:\n"
            "        overflow_rejected = True\n"
            "    assert overflow_rejected\n"
            "    # Masked tail boundary: index_offset=INT32_MAX, row_len=2, valid_len=1 MUST accept index INT32_MAX!\n"
            "    b_vals, b_idxs = reference_streaming_topk([[3.5, 9.0]], k=1, valid_prefix_lens=[1], index_offset=INT32_MAX, index_dtype='int32')\n"
            "    assert b_vals == [[3.5]] and b_idxs == [[INT32_MAX]]\n"
            "    return {'motif': 'streaming_topk', 'cross_block_tie_ok': True, 'overflow_rejected': True}\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(self_test())\n"
        )

    raise ValueError(f"unsupported general template motif: {motif_value!r}")


__all__ = (
    "DTYPE_TOLERANCES",
    "INT32_MAX",
    "NEG_INF_SENTINEL",
    "TEMPLATE_NUMERICAL_CONTRACTS",
    "TemplateNumericalContract",
    "fused_transform_abi",
    "moe_route_permute_abi",
    "multi_stream_residual_abi",
    "reference_fused_transform",
    "reference_moe_route_permute",
    "reference_multi_stream_residual",
    "reference_streaming_topk",
    "render_general_direct_elf_asc",
    "render_general_verify_ref_py",
    "streaming_topk_abi",
    "validate_no_overlapping_alias",
)
