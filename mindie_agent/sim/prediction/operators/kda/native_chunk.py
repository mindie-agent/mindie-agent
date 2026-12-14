# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ChunkKdaFwd on tiled V-first KDA inputs from the FLA wrapper."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import pairwise
from math import ceil

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import (
    LeafStageSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import KdaParams, RecurrentKernelSpec
from mindie_agent.sim.prediction.operators.kda.native_work import (
    ELEMENT_BYTES,
    gate_work,
    recurrent_cube_caps,
    work_terms,
)

_NATIVE_VECTOR_TAIL = 16
_DIAGONAL_PANEL = 16
_PREPARE_SCORE_ROWS = 32
_PREPARE_HEADS_PER_PAIR = 2
_PREPARE_FACTOR_EXPS = 4  # Direct, positive, negative and final-negative gate factors.
# op_host/chunk_kda_fwd_tiling.cpp::AllocateWorkspace and scratch geometry.
_ALIGN = 512
_SOLVE_SLOTS = 5
_SOLVE_DEPTH = 4
_SCORE_SLOTS = 4
_SCORE_PLANES = 3
_GDN_DEPTH = 2
_FWD_ACTIVATION_PLANES = 3  # V-work, V-update, K-decay
_METADATA_BYTES = 8
_GATE_SCORE_LANES = 4  # Positive/negative gate and two gated operands.
_DIAG_PAIR_OPS = 4


def _workspace_bytes(
    p: KdaParams, blocks: int, requests: int, tokens: int, chunks: int,
) -> int:
    """Device scratch for vllm_ascend/ops/kda.py::run_chunk_kda.

    The FLA call always supplies cu_seqlens and chunk_indices, requests the
    final state, and suppresses intermediate outputs. Even 64-aligned input
    therefore uses the varlen path, with a full H and V-new working set.
    Library-owned bytes remain with the enclosing invocation.
    """
    elem, acc = ELEMENT_BYTES["bf16"], ELEMENT_BYTES["fp32"]
    d, bt = p.dk, p.chunk_size
    panel = tokens * d * elem
    matrices = tokens * bt * acc
    state = chunks * d * d * elem
    solve = blocks * (_SOLVE_DEPTH if p.safe_gate else 1) * _SOLVE_SLOTS * bt * bt * acc
    score = blocks * _SCORE_SLOTS * _SCORE_PLANES * bt * d * elem
    fwd_panel = blocks * bt * d * acc * _GDN_DEPTH
    fwd_state = blocks * d * d * acc * _GDN_DEPTH
    metadata = (requests + 1) * _METADATA_BYTES
    # Host cursor order: gk / W U Qg Kg Vnew / H / scaled Qg / Aqk Akk /
    # Prepare scratch / PostWu scratch / FwdH / output scratch.
    buffers = (
        tokens * d * acc, panel, panel, panel, panel, panel, state, panel,
        matrices, matrices, solve, score, tokens * d * acc,
        *((fwd_panel,) * _FWD_ACTIVATION_PLANES), fwd_state,
        metadata, metadata, 2 * tokens * d * acc,
    )
    return sum(ceil(size / _ALIGN) * _ALIGN for size in buffers)


def _sync(name: str, latency: float) -> LeafStageSpec:
    return LeafStageSpec(name, latency_ms=latency, keep_empty=True, stage_role=StageRole.SYNC)


def native_chunk_stages(
    spec: RecurrentKernelSpec, p: KdaParams, hw: ResolvedHardwareEnv, stream: StreamOverlapContract,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...], int]:
    """ChunkKdaFwdV2 prepare, FwdH and finalize inside a single device invocation."""
    arch = hw.microarch.value
    arch35 = hw.soc_arch == "A5"
    gate_in_prepare = (arch35 and p.gate_dtype in {"fp32", "float32"}
                       and p.has_a_log and p.use_gate_in_kernel and p.safe_gate)
    fix = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0)) / 1e6
    pair_sync = (hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0)) / 1e6
    load_flag = (hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0)) / 1e6
    store_flag = (hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0)) / 1e6
    local_flag = (hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0)) / 1e6
    load_setup = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0)) / 1e6
    barrier = max(hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0),
                  hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value_or(0)) / 1e6
    direct_sync = (hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns").value_or(0)) / 1e6
    store_rate = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0)
    load_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0)
    vector_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0)
    elem = ELEMENT_BYTES["bf16"]
    acc = ELEMENT_BYTES["fp32"]
    d, bt = p.dk, p.chunk_size
    head_tokens = sum(spec.lengths) * p.heads
    chunks: Counter[int] = Counter()
    for length in spec.lengths:
        full, tail = divmod(length, bt)
        if full:
            chunks[bt] += full * p.heads
        if tail:
            chunks[tail] += p.heads
    head_chunks = sum(chunks.values())
    # Prepare exposes FP32 gk, BF16 gated Q/K, W/U and the BF16 score
    # panel. The diagonal inverse and its block merges feed both WY products.
    panel = head_tokens * d * elem
    gate_bytes = head_tokens * d * acc
    score_bytes = head_tokens * bt * elem
    state_bytes = d * d * acc
    h_snapshot = d * d * elem
    gate_read, gate_ops = gate_work(p, head_tokens, head_chunks)
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = frozenset(stream.aiv_core_partition or range(arch.aiv_count))
    pairs = tuple((core, (2 * core, 2 * core + 1)) for core in aics
                  if {2 * core, 2 * core + 1} <= aivs)
    if not pairs:
        raise ValueError("kda_chunk_requires_paired_cube_vector_owners")
    # Host blockDim excludes excess AICs on Arch35 only. Empty requests are
    # compacted later by the FwdH scheduler, after workspace allocation.
    if arch35:
        pairs = pairs[:len(spec.lengths) * p.heads]
    blocks = len(pairs)
    paired = arch35 and p.safe_gate and p.heads % _PREPARE_HEADS_PER_PAIR == 0
    heads_per_task = _PREPARE_HEADS_PER_PAIR if paired else 1
    prepare_tasks = head_chunks // heads_per_task
    prepare_owners = min(prepare_tasks, len(pairs))
    aic_depth = -(-prepare_tasks // prepare_owners)
    prepare_aics = tuple(core for core, _ in pairs[:prepare_owners])
    prepare_aivs = tuple(lane for _, lanes in pairs[:prepare_owners] for lane in lanes)
    active = min(head_chunks, blocks)
    active_aics = tuple(core for core, _ in pairs[:active])
    active_aivs = tuple(lane for _, lanes in pairs[:active] for lane in lanes)
    merge_flops = merge_bytes = merge_write = panel_dot_flops = 0
    wu_tail_ops = wu_tail_rows = 0
    score_stripes = diagonal_blocks = merge_products = 0
    score_dots = score_operand_bytes = score_accum_bytes = factor_exp = diag_ops = 0
    for rows, count in chunks.items():
        ts = -(-rows // _DIAGONAL_PANEL) * _DIAGONAL_PANEL
        # ProcessPostAicPipelineArch35 skips partial chunks. Their WY
        # transforms execute on AIV (regbase for <16, then generic vector).
        if arch35 and rows < bt:
            wu_tail_ops += 2 * count * rows * rows * d
            wu_tail_rows += count * rows
        else:
            panel_dot_flops += 2 * count * ts * ts * d
        # Only occupied rows contribute depth. The merge tree for N
        # diagonal blocks has N-1 nodes and two FP32 products per node.
        diagonals = ts // _DIAGONAL_PANEL
        score_stripes += count * ceil(ts / _PREPARE_SCORE_ROWS)
        diagonal_blocks += count * diagonals
        merge_products += count * 2 * (diagonals - 1)
        for first in range(0, ts, _PREPARE_SCORE_ROWS):
            m = min(ts - first, _PREPARE_SCORE_ROWS)
            n = first + m
            # A packs Q and beta-weighted K vertically. B is loaded once for both.
            score_dots += 2 * count * (2 * m) * n * d
            score_operand_bytes += count * (2 * m + n) * d * elem
            score_accum_bytes += count * (2 * m) * n * acc
        factor_exp += count * (rows * (_PREPARE_FACTOR_EXPS - (not p.safe_gate))
                               + max(0, rows - _PREPARE_SCORE_ROWS)) * d
        for first in range(0, rows, _DIAGONAL_PANEL):
            width = min(rows - first, _DIAGONAL_PANEL)
            diag_ops += count * _DIAGONAL_PANEL * (1 + sum(2 * row + 1 for row in range(2, width)))
        span = _DIAGONAL_PANEL
        while span < ts:
            for first in range(0, ts - span, 2 * span):
                right = min(span, ts - first - span)
                merge_flops += count * 2 * right * span * (span + right)
                # Both tiled GEMMs publish FP32, including the first product
                # which is copied through GM into L1 for the dependent product.
                merge_bytes += count * (span**2 + right**2 + 2 * right * span) * acc
                merge_write += count * 2 * right * span * acc
            span *= 2
    gk_ops = (head_tokens - head_chunks) * d + gate_ops
    special = (PipeWorkTerm("reg_special_lanes", factor_exp, "ops"),) if any(
        pipe == "reg_special_lanes" for pipe, _ in arch.pipe_rates_per_s
    ) else ()
    def stage(
        name: str, work: ResourceWorkTerms, owners: tuple[int, ...], lanes: tuple[int, ...], latency: float = 0.0,
    ) -> LeafStageSpec:
        placement_work: tuple[tuple[PipeName, tuple[int, ...], float], ...] = (
            ("aic", owners, work.total_aic_flops), ("mte1", owners, work.mte1_bytes),
            ("fixpipe", owners, work.fixpipe_bytes), ("mte2_aic", owners, work.mte2_aic_bytes),
            ("aiv", lanes, work.total_aiv_ops), ("mte2_aiv", lanes, work.mte2_aiv_bytes),
            ("mte3", lanes, work.mte3_bytes),
        )
        placement = tuple(PipePlacement(pipe, units) for pipe, units, amount in placement_work if amount)
        cap_rates: tuple[tuple[PipeName, float, tuple[int, ...], float], ...] = (
            ("mte3", store_rate, lanes, work.mte3_bytes),
            ("mte2_aiv", load_rate, lanes, work.mte2_aiv_bytes),
            ("aiv", vector_rate, lanes, work.total_aiv_ops),
        )
        caps = tuple(PipeCapTerm(pipe, rate * len(units) / 1000, rate_scope="chip_total")
                     for pipe, rate, units, amount in cap_rates if rate and amount)
        if work.mte1_bytes or work.fixpipe_bytes:
            caps += recurrent_cube_caps(work, hw, arch, len(owners))
        if work.extended:
            placement += tuple(PipePlacement(term.pipe, lanes) for term in work.extended)
        return LeafStageSpec(name, work, latency_ms=latency, placement=placement, caps=caps)

    score_depth = ceil(score_stripes / (prepare_owners * heads_per_task))
    inverse_depth = ceil(merge_products / prepare_owners)
    diagonal_depth = ceil(diagonal_blocks / (prepare_owners * heads_per_task))
    inverse_setup = inverse_depth * (fix + 2 * load_setup) + aic_depth * heads_per_task * pair_sync
    # RunFrontEnd always materializes gk, but a Prepare-local gate avoids
    # rereading it and the separate RunGateCumsum/SyncAll sequence.
    gate_transfer = 0 if gate_in_prepare else gate_bytes
    gate_stage = stage("gate_prefix", work_terms(
        read=head_tokens * d * ELEMENT_BYTES[p.gate_dtype] + gate_read, write=gate_bytes, vector=gk_ops,
    ), prepare_aics, prepare_aivs)
    # The Arch22 score output crosses GM to the vector solve. Arch35 uses a
    # direct UB handoff on the paired template.
    score_spill = 0 if paired else score_accum_bytes
    wu_tail_bytes = wu_tail_rows * d * elem
    wu_vector_read = 2 * wu_tail_bytes + wu_tail_rows * bt * elem
    wu_cube_read = 2 * (panel - wu_tail_bytes) + (head_tokens - wu_tail_rows) * bt * elem
    wu_work = replace(work_terms(
        read=wu_cube_read + wu_vector_read + head_tokens * ELEMENT_BYTES[p.beta_dtype],
        write=2 * panel, cube=2 * panel_dot_flops, mte1=wu_cube_read, fixpipe=2 * (panel - wu_tail_bytes),
        vector=2 * head_tokens * d + 2 * wu_tail_ops,
    ), mte2_aic_bytes=wu_cube_read,
       mte2_aiv_bytes=wu_vector_read + head_tokens * ELEMENT_BYTES[p.beta_dtype],
       mte3_bytes=2 * wu_tail_bytes)
    gate_sync: tuple[LeafStageSpec, ...] = () if gate_in_prepare else (_sync("gate_done", barrier),)
    prepare: tuple[LeafStageSpec, ...] = (
        gate_stage, *gate_sync,
        stage("gate_score_operands", replace(work_terms(
            read=2 * panel + gate_transfer, write=2 * panel, vector=_GATE_SCORE_LANES * head_tokens * d,
        ), extended=special), prepare_aics, prepare_aivs),
        stage("causal_scores", replace(work_terms(
            read=score_operand_bytes, write=score_spill, cube=score_dots, mte1=score_operand_bytes,
            fixpipe=score_accum_bytes,
        ), mte3_bytes=0), prepare_aics, prepare_aivs, score_depth * (pair_sync + heads_per_task * fix)),
        stage("diagonal_inverse", work_terms(
            read=head_tokens * ELEMENT_BYTES[p.beta_dtype] + score_spill, write=score_bytes * (1 + acc // elem),
            vector=diag_ops + _DIAG_PAIR_OPS * sum(count * rows * (rows + 1) // 2 for rows, count in chunks.items()),
        ), prepare_aics, prepare_aivs, diagonal_depth * 2 * local_flag),
        stage("inverse_merges", replace(work_terms(
            read=merge_bytes, write=merge_write, cube=merge_flops, dtype="fp32", mte1=merge_bytes,
            fixpipe=merge_write,
        ), mte3_bytes=0), prepare_aics, prepare_aivs, inverse_setup if merge_flops else 0.0),
        _sync("prepare_done", barrier),
        stage("prepare_wu", wu_work, active_aics, active_aivs),
        _sync("post_wu_done", barrier),
    )
    # FwdH persistent owners are assigned per sequence/head. The FP32 state
    # is written through GM across chunks even on the direct-UB result path.
    init = spec.has_initial_state or (p.has_initial_state,) * len(spec.lengths)
    slots = tuple((index.value if index.present else None) for index in spec.cache_indices) or (0,) * len(spec.lengths)
    requests = tuple((length, bool(seed and slot is not None and slot >= 0))
                     for length, seed, slot in zip(spec.lengths, init, slots, strict=True) if length)
    tasks = len(requests) * p.heads
    # chunk_kda_fwd_common.h::RunFrontEnd and RunGenericBackEnd use SyncAll
    # between phases. First issue belongs to the outer kernel dispatch.
    waves = [TileWaveSpec(0, (0,), (WavePhaseSpec(
        "state_begin", (_sync("state_begin", barrier),),
    ),), slots_depth=1)]

    for start in range(0, tasks, len(pairs)):
        cohort = tuple(requests[task // p.heads] for task in range(start, min(tasks, start + len(pairs))))
        owners = tuple(core for core, _ in pairs[:len(cohort)])
        lanes = tuple(lane for _, pair in pairs[:len(cohort)] for lane in pair)
        initial = stage("initial_state_and_snapshot", work_terms(
            read=sum(seed for _, seed in cohort) * state_bytes, write=len(cohort) * h_snapshot,
            vector=len(cohort) * d * d,
        ), owners, lanes)
        # Arch22 calls SyncAll once for every task wave. Arch35's persistent
        # scheduler does it once after all initial snapshots are published.
        initialize: tuple[LeafStageSpec, ...] = (initial,)
        if not arch35 or start == 0:
            initialize += (_sync("initial_snapshots_ready", barrier),)
        init_edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(initialize))
        waves.append(TileWaveSpec(len(waves), owners[:1], (
            WavePhaseSpec("initialize", initialize, init_edges),
        ), slots_depth=1))
        # Split at the first chunk, ragged tails and the last chunk, which
        # writes the final state without publishing an additional H snapshot.
        ends = {1}
        for length, _ in cohort:
            full, tail = divmod(length, bt)
            ends.add(full)
            if full and not tail:
                ends.add(full - 1)
            if tail:
                ends.add(full + 1)
        previous = 0
        for end in sorted(ends - {0}):
            live = tuple((min(bt, length - previous * bt), core, pair, seed, length > (previous + 1) * bt)
                         for (length, seed), (core, pair) in zip(cohort, pairs[:len(cohort)], strict=True)
                         if length > previous * bt)
            owners = tuple(core for _, core, _, _, _ in live)
            lanes = tuple(lane for _, _, pair, _, _ in live for lane in pair)
            rows = sum(width for width, _, _, _, _ in live)
            # Both FwdH architectures bypass Cube for sub-fractal rows.
            # Arch22 rereads each H row for every output token. Arch35 caches
            # the whole matrix once per participating vector subblock.
            tiny = tuple(width for width, _, _, _, _ in live if width < _NATIVE_VECTOR_TAIL)
            vector_rows = sum(tiny)
            vector_h = sum(min(2, width) for width in tiny) if arch35 else vector_rows
            cube_heads = len(live) - len(tiny)
            cube_rows = rows - vector_rows
            issued = sum(ceil(width / _DIAGONAL_PANEL) * _DIAGONAL_PANEL
                         for width, _, _, _, _ in live if width >= _NATIVE_VECTOR_TAIL)
            panels = rows * d * elem
            cube_panels = cube_rows * d * elem
            vector_panels = panels - cube_panels
            # arch22/fwd_h/.../kda_fwd_h_kernel_arch22.hpp:494-570 routes
            # both C1 and C2 through GM and drains PIPE_ALL before the flag.
            # Arch35 dispatches C1/C2 directly into UB. Its tiny final tail
            # reads prior state and fuses the rank update into the final store
            # (ComputeKdaTailFinalState), so it never writes H-work.
            spill_v = (vector_rows if arch35 else rows) * d * acc
            spill_h = 0 if arch35 else len(live) * state_bytes
            prior_states = sum(seed or previous > 0 for _, _, _, seed, _ in live)
            next_snapshots = sum(following for _, _, _, _, following in live)
            cube_snapshot = cube_heads * h_snapshot
            row_tiles = d // (2 * _DIAGONAL_PANEL)
            cube_load = cube_panels + cube_snapshot
            vector_load = vector_panels + vector_h * h_snapshot
            residual = replace(work_terms(
                read=cube_load + vector_load, write=spill_v,
                vector=2 * vector_rows * d * d, cube=2 * issued * d * d,
                mte1=cube_load, fixpipe=cube_rows * d * acc,
            ), mte2_aic_bytes=cube_load, mte2_aiv_bytes=vector_load, mte3_bytes=vector_rows * d * acc)
            residual_load = work_terms(read=panels + spill_v)
            residual_cast = work_terms(vector=2 * 2 * rows * d)
            # V1 publishes both V-new and the transformed V-update through
            # GlobalTensor. Arch35 also copies Kg into the K-decay workspace.
            residual_publish = work_terms(write=2 * panels)
            vector_kv = 2 * 2 * vector_panels  # K and V reread by each of two AIVs.
            delta = replace(work_terms(
                read=2 * cube_panels + vector_kv, write=spill_h,
                vector=2 * vector_rows * d * d, cube=2 * issued * d * d,
                mte1=2 * cube_panels, fixpipe=cube_heads * state_bytes,
            ), mte2_aic_bytes=2 * cube_panels, mte2_aiv_bytes=vector_kv,
                mte3_bytes=0 if arch35 else len(tiny) * state_bytes)
            sync_ms = max(direct_sync if arch35 and cube_rows else 0.0,
                          pair_sync if vector_rows or not arch35 else 0.0)
            # Explicit drain edges enforce PIPE_ALL even without a dedicated
            # all-pipes microbenchmark. No fabricated per-barrier delay.
            drain_c1: tuple[LeafStageSpec, ...] = (_sync("drain_c1", 0),) if not arch35 and cube_rows else ()
            drain_c2: tuple[LeafStageSpec, ...] = (_sync("drain_c2", 0),) if not arch35 and cube_rows else ()
            key_stages: tuple[LeafStageSpec, ...] = (
                stage("load_gated_keys", work_terms(read=panels), owners, lanes),
                _sync("gated_keys_ready", local_flag),
                stage("copy_gated_keys", work_terms(write=panels), owners, lanes),
            ) if arch35 else ()
            wave_stages: tuple[LeafStageSpec, ...] = (
                stage("state_residual_product", residual, owners, lanes, fix if cube_rows else 0.0),
                *drain_c1,
                stage("load_residual_operands", residual_load, owners, lanes),
                _sync("residual_operands_ready", load_flag + sync_ms),
                stage("cast_residual", residual_cast, owners, lanes),
                LeafStageSpec("residual_store_ready", latency_ms=store_flag, keep_empty=True),
                stage("materialize_residual", residual_publish, owners, lanes),
                *key_stages,
                LeafStageSpec("cube_update_ready", latency_ms=pair_sync, keep_empty=True),
                stage("state_update_product", delta, owners, lanes, fix if cube_rows else 0.0),
                *drain_c2,
                _sync("vector_update_ready", sync_ms),
                stage("load_state_and_decay", work_terms(
                    read=prior_states * state_bytes + len(live) * d * acc + spill_h,
                ), owners, lanes, row_tiles * 2 * load_flag + direct_sync),
                stage("update_fp32_state", work_terms(
                    vector=(2 * len(live) + next_snapshots) * d * d + len(live) * d,
                ), owners, lanes),
                stage("publish_state", work_terms(
                    write=len(live) * state_bytes + next_snapshots * h_snapshot,
                ), owners, lanes, row_tiles * (store_flag + local_flag)),
                LeafStageSpec("state_snapshot_ready", latency_ms=pair_sync, keep_empty=True),
            )
            edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(wave_stages))
            phases = (WavePhaseSpec("state_chunk", wave_stages, edges),)
            waves.append(TileWaveSpec(len(waves), owners[:1], phases, slots_depth=1, wave_repeats=end - previous))
            previous = end
    # RunChunkKdaOutput materializes two independent FP32 projections
    # (state and local) in GM. Arch35 executes both in registers below 16.
    tiny_rows = sum(width * count for width, count in chunks.items()
                    if arch35 and width < _NATIVE_VECTOR_TAIL)
    tiny_heads = sum(count for width, count in chunks.items() if arch35 and width < _NATIVE_VECTOR_TAIL)
    cubic = tuple((ceil(width / _DIAGONAL_PANEL) * _DIAGONAL_PANEL, count)
                  for width, count in chunks.items() if not arch35 or width >= _NATIVE_VECTOR_TAIL)
    cube_outputs = 2 * sum(count * width * d * (d + width) for width, count in cubic)
    vector_outputs = 2 * sum(count * width * d * (d + width) for width, count in chunks.items()
                             if arch35 and width < _NATIVE_VECTOR_TAIL)
    scratch = 2 * (head_tokens - tiny_rows) * d * acc
    tiny_bytes = tiny_rows * (2 * d + bt) * elem + tiny_heads * h_snapshot
    cube_bytes = 2 * panel + score_bytes + head_chunks * h_snapshot - tiny_bytes
    finalize = (
        _sync("state_done", barrier),
        stage("output_products", replace(work_terms(
            read=cube_bytes, write=scratch, cube=cube_outputs, mte1=cube_bytes, fixpipe=scratch,
        ), mte3_bytes=0), active_aics, active_aivs, 2 * fix if cube_outputs else 0.0),
        stage("finalize_output", work_terms(
            read=scratch + tiny_bytes, write=panel, vector=vector_outputs + 2 * head_tokens * d,
        ), active_aics, active_aivs, pair_sync if cube_outputs else 0.0),
    )
    edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(finalize))
    waves.append(TileWaveSpec(len(waves), (0,), (WavePhaseSpec("finalize", finalize, edges),), slots_depth=1))
    workspace = _workspace_bytes(p, blocks, len(spec.lengths), head_tokens, head_chunks)
    return prepare, tuple(waves), workspace
