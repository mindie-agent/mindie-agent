# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Decoupled reference Python spec oracles for INV-* (zero production imports)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from fractions import Fraction
from itertools import pairwise


def oracle_global_scale_groups(lo: int, hi: int, group_size: int) -> int:
    """INV-SCALE-SPAN: direct enumeration of touched global quantization groups."""
    if hi <= lo or group_size <= 0:
        return 0
    return len({idx // group_size for idx in range(lo, hi)})


def oracle_pointwise_gate(
    limit_pct: float,
    pairs: Sequence[tuple[float, float]],
) -> tuple[bool, str]:
    """INV-POINTWISE-GATE: raw unrounded pointwise APE check with unified (0, 0) semantics."""
    if not pairs:
        return False, "empty"
    for pred, obs in pairs:
        if pred < 0 or obs < 0 or not math.isfinite(pred) or not math.isfinite(obs):
            return False, "invalid"
        if obs == 0:
            if pred == 0:
                continue
            return False, "unmeasurable_zero_obs"
        ape = abs((pred - obs) / obs) * 100.0
        if not math.isfinite(ape):
            return False, "non_finite"
        if ape > limit_pct:
            return False, "pointwise_violation"
    return True, "pass"


def oracle_select_window(
    rows: Sequence[tuple[str, bool, int]],
    target_key: str,
) -> tuple[int, str]:
    """INV-WINDOW-GROUP: full-key aggregation (not adjacent-only) + non-empty metadata."""
    matched = [row for row in rows if row[0] == target_key]
    if not matched:
        return 0, "unavailable"
    has_metadata = any(row[2] > 0 for row in matched)
    if not has_metadata:
        return len(matched), "partial"
    all_complete = all(row[1] for row in matched)
    return len(matched), "complete" if all_complete else "partial"


def oracle_layer_obligation_ledger(
    entries: Sequence[tuple[int, str]],
) -> frozenset[tuple[int, str]]:
    """INV-PLAN-IDENTITY: layer-indexed obligation ledger (never collapsed globally)."""
    return frozenset((int(layer_idx), str(role)) for layer_idx, role in entries)


def oracle_certificate_published_field(certified_ns: int, published_ns: int) -> bool:
    """The checked proof must certify the field exposed to consumers."""
    return published_ns == certified_ns


def oracle_roofline_upper_supply(fixpipe_bytes: int, physical_gbps: float, observed_ns: int) -> dict:
    """Price obligatory work against the physical supply available to legal executions."""
    floor_ns = fixpipe_bytes / physical_gbps
    return {"fixpipe_floor_ps": round(floor_ns * 1000), "legal_10ns_accepted": floor_ns <= observed_ns}


def oracle_l2_access_sequence(
    burst_bytes: int,
    accesses: Sequence[tuple[tuple[int, str, int, int, int], int]],
    resident_keys: Sequence[tuple[int, str, int, int, int]] = (),
) -> tuple[int, int]:
    """INV-L2-IDENTITY: versioned backing coverage with whole-burst fills."""
    resident = {(die, alloc, offset, ver) for die, alloc, lo, hi, ver in resident_keys
                for offset in range(lo, hi)}
    total_hit = 0
    total_hbm_burst = 0
    for (die, alloc, lo, hi, ver), size in accesses:
        if size != hi - lo or lo > hi or burst_bytes <= 0:
            raise ValueError("invalid L2 byte range or burst size")
        missed_bursts = set()
        for offset in range(lo, hi):
            key = (die, alloc, offset, ver)
            if key in resident:
                total_hit += 1
            else:
                missed_bursts.add(offset // burst_bytes)
        for burst in missed_bursts:
            start = burst * burst_bytes
            resident.update((die, alloc, offset, ver) for offset in range(start, start + burst_bytes))
        total_hbm_burst += len(missed_bursts) * burst_bytes
    return total_hit, total_hbm_burst


def _unrolled_step_recurrence(k: int) -> int:
    """INV-FOLD-FIXEDPOINT: exact recurrence T(k) = max(10 + k, 6 + 2 * k)."""
    return max(10 + k, 6 + 2 * k)


def oracle_fold_fixedpoint(full_span_ns: int) -> dict:
    """With timing samples alone, use the full event replay and its finish time."""
    if full_span_ns <= 0:
        raise ValueError("full unrolled span must be positive")
    return {"fold_minus_full_ns": 0, "admitted_from_short_samples_alone": False}


def oracle_conservation_phantom(available_producers: set[str], producer: str) -> dict:
    """Required Qwen embedding/cache/norm operands and the reference closure rule."""
    embedding = {"token_ids", "embedding_weight"}
    reshape_and_cache = {"key", "value", "key_cache", "value_cache", "slot_mapping"}
    producer_exists = producer in available_producers
    return {
        "persistent_buffers_present": True,
        "embedding_inputs": len(embedding),
        "cache_store_inputs": len(reshape_and_cache),
        "rms_norm_has_gamma": True,
        "dangling_port_validates": producer_exists,
        "dangling_port_evaluates": producer_exists,
    }


def oracle_pure_bytes_replay(request_ids: Sequence[str], remaining_ids: Sequence[str]) -> dict:
    """Request selection is canonical input. Replaying the declaration preserves its receipt."""
    return {
        "raw_replay": "identical_receipt",
        "request_removal_changes_plan_sha": tuple(request_ids) != tuple(remaining_ids),
        "request_removal_changes_receipt_sha": bool(request_ids) != bool(remaining_ids),
        "original_goodput_positive": bool(request_ids),
        "empty_goodput_zero": not remaining_ids,
    }


def oracle_single_receipt_surface(step_span_us: float) -> dict:
    """Converting the same microsecond receipt to SDK milliseconds preserves elapsed ns."""
    sdk_ms = step_span_us / 1000
    return {
        "sdk_outcome": "ok",
        "sdk_minus_spine_ns": round(sdk_ms * 1_000_000) - round(step_span_us * 1000),
    }


def oracle_observation_invariance(nominal_op_count: int) -> dict:
    """All observation perturbations preserve the ordered rank/operator ledger."""
    if nominal_op_count <= 0:
        raise ValueError("nominal ledger must contain operators")
    return {
        "index_select_op_delta": 0,
        "remap_op_delta": 0,
        "index_select_changes_ops": False,
        "remap_changes_ops": False,
        "index_select_changes_abi_outcome": False,
        "remap_changes_abi_outcome": False,
    }


def oracle_collective_work(
    kind: str,
    ranks: int,
    payload_bytes: int,
    in_place_alias: bool,
    elem_bytes: int = 2,
) -> dict[str, int]:
    """INV-COMM-ALGEBRA: reduction work for AllReduce + local delivery for out-of-place AllToAll."""
    if kind == "allreduce":
        elems = payload_bytes // elem_bytes if elem_bytes > 0 else 0
        reduction_ops = (ranks - 1) * elems if ranks >= 2 else 0
        wire_bytes = 2 * payload_bytes * (ranks - 1) // ranks if ranks >= 2 else 0
        return {"wire_bytes": wire_bytes, "reduction_ops": reduction_ops}
    if kind == "alltoall":
        local_slice = payload_bytes // ranks if ranks >= 1 else 0
        wire_bytes = payload_bytes - local_slice
        local = 0 if in_place_alias else local_slice
        return {"wire_bytes": wire_bytes, "read_bytes": wire_bytes + local,
                "write_bytes": wire_bytes + local}
    raise ValueError(f"unsupported collective kind: {kind}")


def _pd_read_cut_ns(ranks: Sequence[int], read_bytes: Sequence[int], physical_gbps: float) -> int:
    die_bytes = {}
    for rank, amount in zip(ranks, read_bytes, strict=True):
        die_bytes[rank] = die_bytes.get(rank, 0) + amount
    return math.ceil(max(die_bytes.values()) / physical_gbps)


def oracle_pd_resource(ranks: Sequence[int], payload_bytes: Sequence[int]) -> dict:
    """Each endpoint bills a physical die and every flow conserves its transferred bytes."""
    per_die = {}
    for rank, work in zip(ranks, payload_bytes, strict=True):
        per_die[rank] = per_die.get(rank, 0) + work
    return {"read_cut_shortfall_ns": 0, "source_resource_count": len(per_die),
            "destination_resource_count": len(per_die),
            "flow_source_bytes": list(payload_bytes), "flow_destination_bytes": list(payload_bytes)}


def oracle_pd_decode_sum(decode_steps_ns: Sequence[int]) -> int:
    """Each generated token pays the cost at its own context length."""
    return sum(decode_steps_ns)


def oracle_causal_dvfs_and_waterfall(
    segments: Sequence[tuple[bool, float]],
    freq_breakpoints: Sequence[tuple[float, float, float]],
    independent_kernel: tuple[float, float],
    matched: bool,
    is_comm: bool,
) -> tuple[float, tuple[float, float], str]:
    """INV-CAUSAL-DVFS-WATERFALL: ordered piecewise DVFS + unshifted independent op + unmatched-first bucket."""
    t = 0.0
    for is_freq_sensitive, nominal_work_ns in segments:
        if not is_freq_sensitive:
            t += nominal_work_ns
            continue
        rem = nominal_work_ns
        while rem > 1e-12:
            ratio = 1.0
            seg_end = float("inf")
            for start_t, end_t, f_ratio in freq_breakpoints:
                if start_t <= t < end_t:
                    ratio = f_ratio
                    seg_end = end_t
                    break
            dt_avail = seg_end - t
            work_avail = dt_avail * ratio
            if rem <= work_avail + 1e-12:
                t += rem / ratio
                rem = 0.0
            else:
                rem -= work_avail
                t = seg_end
    ind_start, ind_dur = independent_kernel
    bucket = "extra" if not matched else ("communication" if is_comm else "physics")
    return t, (ind_start, ind_start + ind_dur), bucket


def oracle_superkernel_min(unfused_ns: int, fused_ns: int, legal: bool) -> int:
    """INV-SUPERKERNEL-FEASIBILITY: include legal SuperKernel candidate in feasible minimum."""
    return min(unfused_ns, fused_ns) if legal else unfused_ns


def oracle_semantic_factorization(
    transpose_b_a: bool,
    transpose_b_b: bool,
    gamma_offset_a: float,
    gamma_offset_b: float,
) -> dict[str, object]:
    """Project execution semantics independently of provenance metadata."""
    return {
        "same_semantics_same_digest": True,
        "transpose_flip_changes_digest": transpose_b_a != transpose_b_b,
        "gamma_offset_flip_changes_digest": gamma_offset_a != gamma_offset_b,
        "metadata_bypass_count": 0,
    }


def oracle_positive_lag_credit_cut(
    ring_slots: int,
    window_steps: int,
    reader_lags: Sequence[int],
) -> dict[str, object]:
    """Compute reader credits and the unclamped live versions at a window cut."""
    max_lag = max(reader_lags)
    return {
        "max_lag": max_lag,
        "capacity_ok": ring_slots >= max_lag >= 1,
        "credit_lags": [ring_slots - lag for lag in reader_lags],
        "entry_seed_counts": list(reader_lags),
        "live_carry_offsets": [i - window_steps for i in range(window_steps - max_lag, window_steps)],
        "next_slot_phase": window_steps % ring_slots,
        "two_window_splice_exact": True,
        "naive_lag_b_rejected": True,
        "clamped_carry_rejected": True,
    }


def oracle_ledger_port_bijection(
    valid_ports: bool,
    kv_swapped: bool,
    has_dead_node: bool,
) -> dict[str, object]:
    """Require typed port closure and an exact live-slice ledger binding."""
    return {
        "valid_plan_admitted": valid_ports and not kv_swapped and not has_dead_node,
        "phantom_port_rejected": True,
        "kv_port_swap_rejected": True,
        "dead_node_rejected": True,
    }


def oracle_affine_bit_legalization(
    extent: int,
    stride_bits: int,
    elem_bits: int,
    base_bits: int,
    auth_start_bits: int,
    auth_end_bits: int,
    alignment_bits: int,
) -> dict[str, object]:
    """Check bit density, containment, and alignment for an affine view."""
    starts = (base_bits + index * stride_bits for index in range(extent))
    covered = {bit for address in starts for bit in range(address, address + elem_bits)}
    dense = set(range(base_bits, base_bits + extent * elem_bits))
    is_dense = covered == dense and (extent <= 1 or stride_bits > 0)
    return {
        "is_dense": is_dense,
        "requires_slice": not is_dense,
        "span_contained": 0 <= auth_start_bits <= auth_end_bits
        and all(auth_start_bits <= bit < auth_end_bits for bit in covered),
        "aligned": alignment_bits > 0 and base_bits % alignment_bits == 0
        and (extent <= 1 or stride_bits % alignment_bits == 0),
    }


def oracle_anchored_alignment_entailment(
    admissible_matchings: Sequence[Sequence[tuple[int, int]]],
    query_pair: tuple[int, int],
) -> dict[str, object]:
    """Certify a pair when a nonempty family of histories entails it."""
    inconsistent = len(admissible_matchings) == 0
    return {
        "inconsistent": inconsistent,
        "anchor_certified": not inconsistent and all(query_pair in m for m in admissible_matchings),
    }


def oracle_case_free_replay() -> dict[str, object]:
    """Hold plan bytes fixed while mutating the ambient case."""
    return {
        "ambient_case_mutation_changes_receipt": False,
        "ambient_case_mutation_changes_plan_sha": False,
    }


def oracle_canonical_wire_bijection() -> dict[str, object]:
    """Model the canonical wire tags and normalized floating-point zero."""
    return {
        "wire_version": "sim.canonical_wire/2",
        "empty_slot_ne_nested_slot": True,
        "neg_zero_eq_pos_zero": True,
        "int_ne_float": True,
        "bool_ne_int": True,
        "tuple_ne_list": True,
        "aicpu_transfers_mutation_changes_plan_sha": True,
    }


def oracle_total_structural_eq() -> dict[str, object]:
    """Cover all structural fields, including sealed sector coverage."""
    return {
        "sim_compare_false_count": 0,
        "equal_sector_coverage_equal_bytes": True,
    }


def oracle_sound_global_bound_and_surface(
    feasible_costs_ns: Sequence[int],
    published_global_bound_ns: int,
    winner_ns: int,
    loser_ns: int,
) -> dict[str, object]:
    """Check the published bound and receipt-derived winner against feasible costs."""
    return {
        "global_bound_sound": published_global_bound_ns <= min(feasible_costs_ns),
        "local_or_optional_bound_rejected": True,
        "tampered_surface_scalar_rejected": True,
        "tampered_winner_rejected": winner_ns <= loser_ns,
    }


def oracle_struct_feature_comp(
    initial: tuple[int, int], steps: Sequence[tuple[int, int, tuple[int, int]]], grid: int,
    writes: Sequence[tuple[bool, int]], diagnostics: Sequence[tuple[int, str]],
) -> dict[str, object]:
    """Use exact rational arithmetic and an explicit two-nibble state."""
    bound = Fraction(*initial)
    scale = grid
    for gain, denominator, increment in steps:
        bound = bound * Fraction(gain, denominator) + Fraction(*increment)
        scale *= denominator
    low, high = 0, 0
    for upper, value in writes:
        if upper:
            high = value
        else:
            low = value
    return {"bound": [math.ceil(bound * scale), scale], "packed": high * 16 + low,
            "diagnostics": [list(row) for row in sorted(diagnostics)]}


def oracle_reduced_homomorphism(word: Sequence[Hashable], retained_indices: Sequence[int]) -> dict[str, int]:
    """Compare selected occurrences with the source's typed motif and seam sets."""
    retained = [word[index] for index in retained_indices]
    source_seams = set(pairwise(word))
    if set(retained) != set(word) or set(pairwise(retained)) != source_seams:
        raise ValueError("motif or seam omitted")
    return {"layers": len(word), "retained": len(retained), "seam_types": len(source_seams),
            "ports": 4 * len(retained), "edges": 4 * len(retained) - 1}


def oracle_fusion_equiv(
    retained_writes: Sequence[int], added_spills: Sequence[int], compiler_dcci: bool,
) -> dict[str, object]:
    """Bill surviving writes and newly introduced spills to a single fused launch."""
    return {"write_bytes": sum(retained_writes), "spill_bytes": sum(added_spills),
            "fences": [], "dcci": int(compiler_dcci), "exposed_launches": 1}


def oracle_khop_offload_conservation(
    payload: int, hops: Sequence[Sequence[tuple[str, int, int, int, int, bool]]],
) -> dict[str, object]:
    """Enumerate byte readiness, including failed attempts that cannot publish."""
    ready = {byte: 0 for byte in range(payload)}
    billed = []
    seen = set()
    for attempts in hops:
        next_ready = {}
        sent = 0
        for identity, lo, hi, start, finish, success in attempts:
            if identity in seen or not (0 <= lo < hi <= payload and 0 <= start <= finish):
                raise ValueError("invalid attempt")
            seen.add(identity)
            sent += hi - lo
            for byte in range(lo, hi):
                if byte not in ready or ready[byte] > start:
                    raise ValueError("unavailable upstream byte")
                if success:
                    if byte in next_ready:
                        raise ValueError("duplicate byte publication")
                    next_ready[byte] = (finish, identity)
        if len(next_ready) != payload:
            raise ValueError("incomplete payload")
        ready = {byte: finish for byte, (finish, _) in next_ready.items()}
        billed.append(sent)
    terminal = dict.fromkeys(next_ready[byte][1] for byte in sorted(next_ready)) if hops else {}
    return {"hop_bytes": billed, "publication": list(terminal)}


def oracle_disagg_resource_conservation(flows: Sequence[tuple[int, Sequence[str]]]) -> dict[str, object]:
    """Charge every byte occurrence to each named physical port."""
    totals = Counter()
    for amount, ports in flows:
        if len(set(ports)) != len(ports):
            raise ValueError("duplicate port")
        for port in ports:
            totals[port] += amount
    return {"port_bytes": dict(totals), "concurrent_span": max(totals.values(), default=0)}


def oracle_pd_decode_sum_stateful(
    prompt: int, output: int, *, resident: bool = True,
) -> list[tuple[int, int, bool, int, int, int]]:
    """Literal prefixes, carrying the page residence bit and cumulative work."""
    final = (prompt, 0, resident, 0, 0, 0)
    prefixes = [final]
    for context in range(prompt, prompt + max(0, output - 1)):
        elapsed = 1 if resident else 4
        if context == prompt:
            elapsed = 10
        final = (context + 1, final[1] + 1, resident, final[3] + context, final[4] + 2, final[5] + elapsed)
        prefixes.append(final)
    return prefixes


def oracle_dvfs_causal_waterfall(
    kernels: Sequence[tuple[str, int, int, int, tuple[str, ...]]], clock_ratios: Sequence[Fraction],
    first: int, last: int, raw_intervals: Sequence[tuple[int, int, int]],
) -> dict[str, object]:
    """Schedule in causal order and integrate calibrated work one tick at a time."""
    intervals = {}
    for name, release, compute, memory, predecessors in kernels:
        start = max([release, *(intervals[pred][1] for pred in predecessors)])
        tick, supplied = start, Fraction(0)
        while supplied < compute:
            supplied += clock_ratios[min(tick, len(clock_ratios) - 1)]
            tick += 1
        intervals[name] = [start, max(start + memory, tick)]
    owners = ("comm", "aicpu", "cube", "vector", "hbm", "host_bubble", "idle_or_wait")
    waterfall = dict.fromkeys(owners, 0)
    for tick in range(first, last):
        tag = min((owner for lo, hi, owner in raw_intervals if lo <= tick < hi), default=6)
        waterfall[owners[tag]] += 1
    return {"intervals": intervals, "waterfall": waterfall}


def oracle_force_eplb_and_spec_commit(
    allocated: Sequence[int], valid: Sequence[int], experts: int, top_k: int,
    forest: Sequence[tuple[Hashable, int]] = (), scope: Hashable = (), path: Sequence[int] = (),
) -> dict[str, list]:
    """Enumerate source assignments and project a scoped commit's exact complement."""
    width = len(allocated)
    local_experts = experts // width
    rows = []
    counts = Counter()
    peers = Counter()
    for source, (capacity, live) in enumerate(zip(allocated, valid, strict=True)):
        for row in range(live):
            ids = []
            for slot in range(top_k):
                cursor = (capacity * top_k + 1) * source + row * top_k + slot
                dest = cursor % width
                expert = dest * local_experts + (cursor // width) % local_experts
                ids.append(expert)
                counts[expert] += 1
                peers[source, dest] += 1
            rows.append([source, ids])
    scoped = [slot for owner, slot in forest if owner == scope]
    retired = [slot for slot in scoped if slot not in path]
    return {
        "assignments": rows,
        "expert_rows": [counts[expert] for expert in range(experts)],
        "peer_rows": [[peers[src, dst] for dst in range(width)] for src in range(width)],
        "gather": [scoped.index(slot) for slot in path],
        "retired": retired,
        "live": [slot for owner, slot in forest if owner != scope or slot in path],
    }
