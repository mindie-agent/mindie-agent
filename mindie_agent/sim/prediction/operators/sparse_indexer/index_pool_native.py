# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN KeyPool caller contract with analytical native-kernel envelopes.

[Role] Preserve BF16 K/gate, FP32 head weights, sentinel and rollback work, and
  bind the pooled indexer to its declared 32-AIC wave program.
[Invariants] Caller shapes and formats are source facts. Native score algebra,
  internal traffic and core scheduling remain explicit analytical
  declarations, never fitted durations. Capacity rows never become fictitious
  valid pools or attention candidates. Local-TP row shards move query rows and
  their sequence metadata together, and only the assembled index plane is
  visible after the group gather.
[Timeouts & Locks] O(requests) scalar counts; no I/O, contexts or locks.
[Side-Effect Policy] Constructs immutable metadata and caller-owned graph nodes.
"""
from dataclasses import replace
import math
from typing import Literal

from mindie_agent.sim.catalog.index_pool import pool_selection
from mindie_agent.sim.catalog.ops import comm_op, compute_dtype_for
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.parallel import GlobalRank, RankCoord
from mindie_agent.sim.prediction.operators.attention.batch_prefix_attention import annotate_sparse_prefix_unknown
from .index_pool import (
    _row_shard_value, _selection_for, native_shard_sizes, row_shard_tp, row_slice,
)
from mindie_agent.sim.prediction.operators.mla.mla_native import index_layer_norm
from mindie_agent.sim.prediction.mechanism import PlannedRecipe
from .sparse_indexer_pipeline import (
    FP32_ELEMENT_BYTES, KEYPOOL_LEDGER, POOL_LEDGER,
    KeyPoolRingRecipe, PoolKeyIndexerRecipe, indexer_waves, key_blocks,
    key_pool_work, pool_key_compulsory_union_bytes, pool_key_indexer_work,
    resolve_pool_key_tiling,
)
from mindie_agent.sim.prediction.structure_groups import declare_group

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_VLLM_ASCEND_REV = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"
_OPS_TRANSFORMER_REV = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_VLLM_ASCEND_REV,
        relative_path="vllm_ascend/attention/indexer_kpool.py",
        source_sha256="c7268fa24836f3ef33f9fb626ece9430c6c752a596e3bc07d230de5e9fb99e9b",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_VLLM_ASCEND_REV,
        relative_path="vllm_ascend/ops/cann_keypool.py",
        source_sha256="5deb787e94c4b31f5246747778b2bbe3a9c69447b2ca9701c90b500c0da94696",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_VLLM_ASCEND_REV,
        relative_path="vllm_ascend/ops/triton/glm5_next_cann_keypool.py",
        source_sha256="b02108fc0ac4e5ec77828abd2f69811511ee226ee90894500943d2175c2b4dd6",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_VLLM_ASCEND_REV,
        relative_path="vllm_ascend/ops/triton/prepare_nonempty_keypool_inputs.py",
        source_sha256="1864a2affc64dee1f033aeae7ce92d9159948ee3b6bb80b6fa81c739b9745184",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision=_OPS_TRANSFORMER_REV,
        relative_path="attention/key_pool/op_kernel/arch35/key_pool_kernel.h",
        source_sha256="79a8b71792b211408eaa37dead28debbce74ecc1ffe58533499819af645d29d0",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision=_OPS_TRANSFORMER_REV,
        relative_path="attention/pool_key_indexer/op_kernel/arch35/pool_key_indexer_kernel_arch35.h",
        source_sha256="cafeaaba33bf4a95a24ff368a1643a7a1cee8ca542e521a770f624d07c9b7daa",
    ),
)

FP32_ELEMENT_BYTES = 4
POSITION_AND_GATE_BYTES = 8
SLOT_AND_POSITION_BYTES = 8

IMPLEMENTATION = "vllm_ascend_cann_keypool_caller"
FP8_INDEX_DTYPE = "fp8_e4m3"
FP8_INDEX_DTYPES = frozenset({"fp8", FP8_INDEX_DTYPE})
FP32_BYTES = int(dtype_bytes("fp32"))
FP8_BYTES = int(dtype_bytes("fp8_e4m3"))
INT32_BYTES = int(dtype_bytes("int32"))
INT64_BYTES = int(dtype_bytes("int64"))
INDEX_POOL_SCALES = 1
SUPPORTED_INDEX_DTYPES = frozenset({"bf16", *FP8_INDEX_DTYPES})
#: The native FP8 caller requires per-pool FP32 scales (`indexer_kpool.py:1036-1042`).
SUPPORTED_INDEX_SCALES = frozenset({"fp32"})
#: Checkpoint categories whose native caller keeps BF16 wk/wgate projections.
POOL_PROJECTION_CATEGORIES = ("indexer.pool_projection", "indexer.pool_gate")
SUPPORTED_HEAD_WEIGHTS = frozenset({("bf16", "bf16"), ("fp32", "fp32")})
SUPPORTED_PHASES = frozenset({"prefill", "decode", "draft"})
POOL_KEY_RECIPE = "cann_pool_key_indexer"
KEY_POOL_RECIPE = "cann_key_pool"
ROW_SHARD_GATHER = "ring_allgather"
BLOCK_TABLE_ROW = 128
#: Per-request scalar metadata: prompt/context lengths and slot identities.
REQUEST_METADATA_BYTES = 24
#: Two BF16 projections (key and gate), each a multiply and an add per element.
POOL_PROJECTION_FLOPS = 4
#: Declared copy-tile element count for the non-empty input preparation grid.
COPY_TILE_ELEMENTS = 8192
SOURCE = {
    "repository": "vllm-project/vllm-ascend",
    "revision": "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "path": "vllm_ascend/attention/indexer_kpool.py",
    "sha256": "c7268fa24836f3ef33f9fb626ece9430c6c752a596e3bc07d230de5e9fb99e9b",
    "lines": "44-106,168-200,315-367,935-950,1112-1150",
    "adapters": {
        "cann_keypool.py": "5deb787e94c4b31f5246747778b2bbe3a9c69447b2ca9701c90b500c0da94696",
        "glm5_next_cann_keypool.py": "b02108fc0ac4e5ec77828abd2f69811511ee226ee90894500943d2175c2b4dd6",
        "prepare_nonempty_keypool_inputs.py": "1864a2affc64dee1f033aeae7ce92d9159948ee3b6bb80b6fa81c739b9745184",
    },
    "row_shard": {"path": "vllm_ascend/attention/indexer_kpool.py",
                  "scope": "configured_caller_and_cost_balanced_TP_exchange"},
    "scope": "native_caller_contract; installed_binary_and_core_schedule_unbound",
}


def recipes():
    """Both recipes dispatch to their own physical program, not one envelope."""
    return {
        KEY_POOL_RECIPE: PlannedRecipe(KeyPoolRingRecipe().build),
        POOL_KEY_RECIPE: PlannedRecipe(PoolKeyIndexerRecipe().build),
    }


def prepare_model(model, runtime, binding):
    options = binding.options
    pools = [p.index_kpool for p in model.layer_plans if p.index_kpool > 1]
    if not pools:
        raise ModelingError("native_keypool_requires_pooled_index_layers")
    capacity = options.get("tail_capacity", max(pools))
    columns = options.get("block_table_columns",
                          math.ceil(runtime.max_model_len / BLOCK_TABLE_ROW))
    if (not isinstance(capacity, int) or capacity < max(pools)
            or not isinstance(columns, int) or columns < 1):
        raise ModelingError("native_keypool_requires_positive_table_and_tail_capacity_at_least_pool")
    metadata = {**dict(model.metadata), "native_keypool_caller": {
        "implementation": IMPLEMENTATION, "tail_capacity": capacity,
        "block_table_columns": columns,
        "block_table_columns_explicit": "block_table_columns" in options,
        "row_shard_tp": _explicit_width(options, runtime),
        "source": SOURCE}}
    # The analytic prefill fallback executes the checkpoint's BF16 wk/wgate
    # projections.  Bind those two categories to the resident native format so
    # prefill and the native decode caller read the same checkpoint weights;
    # an explicit caller override (including a parent role) still wins.
    native_format = str(model.quant.native_format or "bf16")
    explicit = dict(model.quant.category_overrides)

    def declared(category):
        names = category.split(".")
        return any(".".join(names[:index + 1]) in explicit
                   for index in range(len(names)))

    additions = tuple(
        (category, (("weight_format", native_format),
                    ("activation_format", native_format)))
        for category in POOL_PROJECTION_CATEGORIES
        if not declared(category))
    quant = (replace(model.quant, category_overrides=(
        *model.quant.category_overrides, *additions))
        if additions else model.quant)
    return replace(model, quant=quant, metadata=tuple(sorted(metadata.items())))


def _supported(views, plan, model, quant):
    """Native causal TND scorer with BF16 projections and the declared cache dtype."""
    from mindie_agent.sim.catalog.quant import projection_quant
    # The builder's per-layer prepared quant is the operand contract; a
    # caller-supplied model-level preset may still be W8A8.
    resolved = projection_quant(quant, plan)
    weights = compute_dtype_for(resolved, "indexer.weights")[:2]
    return bool(
        plan.index_kpool_compress and plan.index_kpool > 1
        and plan.index_input == "hidden" and not plan.compress_ratio
        and not plan.qk_rope_head_dim
        and model.activation_dtype == "bf16"
        and resolved.index_dtype in SUPPORTED_INDEX_DTYPES
        and (resolved.index_dtype not in FP8_INDEX_DTYPES
             or resolved.index_scale_dtype in SUPPORTED_INDEX_SCALES)
        and all(v.phase in SUPPORTED_PHASES and v.q_len >= 1 for v in views)
        and weights in SUPPORTED_HEAD_WEIGHTS)


def supported(*, views, plan, model, quant):
    """Public preflight for the native caller's declared call domain."""
    return _supported(views, plan, model, quant)


def _contract(b, views, plan, quant):
    if not _supported(views, plan, b.model, b.quant):
        raise ModelingError("native_keypool_caller_requires_bf16_nope_decode_and_declared_head_weights")
    return dict(b.model.metadata)["native_keypool_caller"]


def _pooled_scale_bytes(quant):
    """Declared scale bytes of one FP8 pool row (FP32 or none)."""
    if quant.index_dtype not in FP8_INDEX_DTYPES:
        return 0
    if str(quant.index_scale_dtype) in {"", "none"}:
        return 0
    return INDEX_POOL_SCALES * FP32_BYTES


def _pooled_row_bytes(quant, width):
    """One quantized pool row: payload plus its declared group scale."""
    if quant.index_dtype in FP8_INDEX_DTYPES:
        return width * FP8_BYTES + _pooled_scale_bytes(quant)
    return width * int(dtype_bytes(quant.index_dtype))


def _common(**facts):
    return tuple({"implementation": IMPLEMENTATION, "source": SOURCE,
                  "implementation_basis": "caller_contract_with_analytical_resource_envelope",
                  "native_owner_schedule": "declared_wave_program", **facts}.items())


def _planned(b, name, deps, shape, work, *, kernel, family, dtype,
             metadata=(), recipe=None):
    """Bind one native occurrence to exactly the work its program consumes."""
    op_id = b.work(name, deps, shape, family=family, dtype=dtype, recipe=recipe,
                   metadata=metadata + (("kernel", kernel), ("native_kind", kernel)))
    b.ops[-1] = replace(work.apply(b.ops[-1]), source_boundary="kernel")
    return op_id


def _keypool_ledger(views, plan, model, count):
    live_views = tuple(v for v in views if not getattr(v, "padding", False) and int(v.q_len) > 0)
    geometry = tuple(pool_selection(
        v.q_len, v.context, plan.index_topk, plan.index_kpool,
        always_select_tail=plan.index_kpool_always_select_tail) for v in live_views)
    query_lengths = tuple(int(v.q_len) for v in live_views)
    contexts = tuple(int(v.context) for v in live_views)
    completed_by_request = tuple(int(g.completed_pools) for g in geometry)
    completed = sum(completed_by_request)
    width = plan.index_dim
    act_bytes = dtype_bytes(model.activation_dtype)
    return geometry, {
        "batch": len(live_views),
        "steps": max(query_lengths, default=0),
        "query_lengths": query_lengths,
        "contexts_by_request": contexts,
        "completed_pools_by_request": completed_by_request,
        "pool_size": plan.index_kpool,
        "width": width,
        "completed_pools": completed,
        "projection_flops": (float(POOL_PROJECTION_FLOPS) * count * width
                             * model.hidden_size),
        "hidden_bytes": float(count) * model.hidden_size * act_bytes,
        "weight_bytes": 2.0 * width * model.hidden_size * act_bytes,
        # KeyPoolBlockCube::CopyOutMm1Res writes FP32 key & gate workspaces via Fixpipe.
        "projection_output_bytes": 2.0 * float(count) * width * FP32_BYTES,
    }


def producer(b, *, source, views, plan, model, quant, padded_tokens, **options):
    declaration = _contract(b, views, plan, quant)
    count, width, pool, batch = padded_tokens, plan.index_dim, plan.index_kpool, len(views)
    geometry, ledger = _keypool_ledger(views, plan, model, count)
    completed = ledger["completed_pools"]
    capacity = min(count, count // pool + batch)
    state_bytes = batch * pool * 2 * width * FP32_ELEMENT_BYTES
    valid_views = tuple(v for v in views if not getattr(v, "padding", False) and int(v.q_len) > 0)
    common = _common(valid_query_rows=sum(v.q_len for v in valid_views), padded_query_rows=count,
                     pool_size=pool, completed_pools=completed, pooled_capacity=capacity,
                     query_lengths=tuple(v.q_len for v in valid_views),
                     tail_capacity=declaration["tail_capacity"])
    start = len(b.ops)
    gather = b.work("cann_keypool_state_gather", (source,), (batch, pool, 2 * width),
        read=state_bytes + batch * pool * POSITION_AND_GATE_BYTES, write=state_bytes, family="copy", dtype="fp32",
        metadata=common + (("state_shape", (1 + 2 * batch, pool, 2 * width)),
                           ("state_input_pages", (1, batch + 1)),
                           ("temporary_state_bytes", (1 + 2 * batch) * pool * 2 * width * FP32_ELEMENT_BYTES)))
    # The two-stage native program: BF16 wk/wgate on the AIC owners, a workspace
    # join, then one token-serial FP32 ring per sequence on the AIV owners.
    pooled = _planned(
        b, KEY_POOL_RECIPE, (source, gather), (count, width, model.hidden_size),
        key_pool_work(ledger), kernel="KeyPool", family="key_pool", dtype="bf16",
        recipe=KEY_POOL_RECIPE, metadata=common + (
            (KEYPOOL_LEDGER, ledger),
            ("projection_formats", {"hidden": "bf16", "wk": "bf16", "gate": "bf16"}),
            ("state_dtype", "fp32"), ("output_shape", (capacity, width)),
            ("valid_output_rows", completed),
            ("state_io_basis", "full_request_pool_reference_bound"),
            ("ring_steps", ledger["steps"]), ("ring_owners_per_step", 1),
            ("internal_traffic", "declared_aic_projection_and_aiv_ring")))
    tail_key = tail_gate = None
    if declaration["tail_capacity"] > pool:
        retained_width = min(declaration["tail_capacity"], max(v.q_len for v in views))
        rows = batch * retained_width
        gathered = b.work("cann_keypool_retained_hidden", (pooled, source), (rows, model.hidden_size),
            read=rows * (model.hidden_size * 2 + SLOT_AND_POSITION_BYTES), write=rows * model.hidden_size * 2,
            family="copy", dtype="bf16", metadata=common)
        outputs = []
        for name in ("key", "gate"):
            projected = b.work("cann_keypool_rollback_" + name, (gathered,), (rows, width, model.hidden_size),
                flops=2 * rows * width * model.hidden_size,
                read=(rows * model.hidden_size + width * model.hidden_size) * 2,
                write=rows * width * 2, family="gemm", dtype="bf16", metadata=common)
            if name == "key":
                # ``aclnnLayerNorm`` consumes the BF16 projected key directly
                # and keeps FP32 accumulation in UB; no external Cast pair.
                outputs.append(index_layer_norm(
                    b, source=projected, rows=rows, width=width, native=True))
            else:
                outputs.append(b.vector(
                    "cann_keypool_rollback_" + name + "_fp32", (projected,),
                    rows * width, 1, family="cast", dtype="fp32",
                    shape=(rows, width), read_bytes_override=rows * width * 2,
                    write_bytes_override=rows * width * FP32_ELEMENT_BYTES, metadata=common))
        tail_key = outputs[0]
        tail_gate = outputs[1]
        valid_tail_rows = sum(min(v.q_len, retained_width) for v in views)
        tail_mode = "mtp_rollback_reprojection"
    else:
        rows = batch * pool
        valid_tail_rows = sum((v.context + v.q_len) % pool for v in views)
        tail_mode = "cann_state_tail"
    deps = (pooled, tail_key, tail_gate) if tail_key else (pooled,)
    pooled_row = _pooled_row_bytes(quant, width)
    tail_row_bytes = 2 * width * FP32_BYTES
    stored = b.work("cann_keypool_cache_write", deps, (rows + capacity, width),
        read=valid_tail_rows * tail_row_bytes + completed * width * 2
             + (rows + capacity) * INT64_BYTES,
        write=valid_tail_rows * tail_row_bytes + completed * pooled_row,
        family="cache_store", dtype=quant.index_dtype, metadata=common + (
            ("tail_mode", tail_mode), ("tail_launch_rows", rows), ("valid_tail_rows", valid_tail_rows),
            ("pooled_launch_rows", capacity), ("masked_pooled_rows", capacity - completed),
            ("tail_dtype", "fp32"), ("cache_visible", True),
            ("pooled_row_bytes", pooled_row),
            ("pooled_payload_bytes", width * int(dtype_bytes(quant.index_dtype))),
            ("pooled_scale_bytes", _pooled_scale_bytes(quant)),
            ("pooled_scale_dtype", "fp32" if _pooled_scale_bytes(quant) else "none"),
            ("cache_dtype", quant.index_dtype)))
    declare_group(b.ops, key=b.prefix + ".key_pool", role="key_pool", family="pooled_indexer",
        members=tuple(op.op_id for op in b.ops[start:]), entries=(gather,), anchor=stored,
        view={"tokens": count, "valid_tokens": sum(v.q_len for v in views), "width": width,
              "pool_size": pool, "completed_pools": completed, "pooled_capacity": capacity,
              "tail_capacity": declaration["tail_capacity"],
              "cache_dtype": quant.index_dtype, "state_dtype": "fp32"},
        implementation={"native_kind": "KeyPool", "conditions": {
            "caller": IMPLEMENTATION,
            "native_core_schedule": "aic_projection_then_aiv_token_serial_ring"}},
        source=SOURCE, coverage={"kind": "native_caller_declared_wave_program"})
    return stored, None


def _candidate_pools(views, plan):
    """Pool rows the selection can scan: the populated request cache extent."""
    pool = max(1, int(plan.index_kpool))
    return max((max(1, (int(view.kv_len) if plan.noncausal_attention
                        else int(view.context) + int(view.q_len)) // pool)
                for view in views), default=1)


def _explicit_width(options, runtime):
    width = _row_shard_value(options)
    metadata = dict(getattr(runtime, "metadata", ()) or ())
    return width if width is not None else _row_shard_value(metadata)


def _row_shard(views, plan, *, options, runtime):
    valid = tuple(v for v in views if not v.padding)
    rows = sum(v.q_len for v in valid)
    explicit = _explicit_width(options, runtime)
    if explicit is not None:
        width = row_shard_tp(options=options, runtime=runtime)
        q, r = divmod(rows, width)
        return tuple(q + (i < r) for i in range(width))
    parallel = getattr(runtime, "parallel", None)
    if (getattr(parallel, "pcp", 1) != 1 or getattr(parallel, "dcp", 1) != 1
            or (getattr(runtime, "graph_mode", "none") not in {"none", "off", "disabled", "eager"}
                and (runtime.graph_capture_mode == "full" or
                     _captured(views, runtime)))):
        return (rows,)
    return native_shard_sizes(valid, plan.index_kpool, getattr(parallel, "tp", 1))


def _captured(views, runtime):
    from mindie_agent.sim.prediction.graph import GraphPolicy
    return GraphPolicy().select(views, runtime)[1] != "none"


def _view_owned_offsets(view):
    ranges = tuple((int(start), int(end))
                   for start, end in (getattr(view, "query_ranges", ()) or ())
                   if int(end) > int(start))
    return ranges or ((0, max(0, int(view.q_len))),)


def _wave_pool_geometry(views, plan, local_tokens, pool_row_bytes,
                        wave_rows, runtime=None):
    """Per-wave distinct pool-cache bytes and exact scanned pools per wave."""
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    pool = max(1, int(plan.index_kpool))
    waves = indexer_waves(local_tokens, wave_rows)
    shared = (runtime is not None
              and getattr(runtime, "prefix_cache_mode", "private") == "shared"
              and getattr(runtime, "prefix_read_mode", "auto") != "per_sequence")
    wave_reqs: list[dict[int, int]] = [{} for _ in range(waves)]
    wave_scanned: list[int] = [0 for _ in range(waves)]
    row_cursor = 0
    for req_idx, view in enumerate(views):
        if getattr(view, "padding", False) or int(view.q_len) <= 0:
            continue
        for start, end in _view_owned_offsets(view):
            for offset in range(start, end):
                visible = (int(view.kv_len) if plan.noncausal_attention
                           else int(view.context) + offset + 1)
                req_pools = max(0, visible // pool)
                wave = min(waves - 1, row_cursor // wave_rows)
                wave_scanned[wave] += req_pools
                prev = wave_reqs[wave].get(req_idx, 0)
                if req_pools > prev:
                    wave_reqs[wave][req_idx] = req_pools
                row_cursor += 1
    mte2_by_wave = []
    phys_by_wave = []
    for req_map in wave_reqs:
        mte2_pools = sum(req_map.values())
        mte2_by_wave.append(float(mte2_pools * pool_row_bytes))
        if not shared:
            phys_by_wave.append(float(mte2_pools * pool_row_bytes))
            continue
        shared_groups: dict[str, int] = {}
        private_pools = 0
        for req_idx, req_pools in req_map.items():
            view = views[req_idx]
            prefix = min(max(0, int(getattr(view, "prefix_tokens", 0) or 0)),
                         max(0, int(view.context)))
            shared_pools = min(req_pools, prefix // pool)
            if shared_pools:
                key = canonical_prefix_cache_key(
                    "shared", getattr(view, "prefix_cache_key", ""))
                shared_groups[key] = max(shared_groups.get(key, 0), shared_pools)
            private_pools += req_pools - shared_pools
        phys_by_wave.append(float((sum(shared_groups.values()) + private_pools)
                                  * pool_row_bytes))
    return tuple(mte2_by_wave), tuple(phys_by_wave), tuple(wave_scanned)


def _apply_pool_prefix_reads(op, *, views, plan, pool_row_bytes, runtime,
                             hierarchy, kv_hbm_bytes, kv_mte2_bytes):
    """Apply L2 residency to distinct complete pool rows (no fractional-token drift)."""
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    runtime_meta = dict(getattr(runtime, "metadata", ()) or ())
    raw_eager = bool(runtime_meta.get("raw_eager")
                     or runtime_meta.get("execution_policy", {}).get("raw_eager"))
    if (getattr(runtime, "prefix_cache_mode", "private") != "shared"
            or getattr(runtime, "prefix_read_mode", "auto") == "per_sequence"
            or raw_eager):
        return annotate_sparse_prefix_unknown(op, runtime)
    pool = max(1, int(plan.index_kpool))
    shared_groups: dict[str, int] = {}
    private_pools = 0
    for view in views:
        if getattr(view, "padding", False) or int(view.q_len) <= 0:
            continue
        last_offset = max((end for _, end in _view_owned_offsets(view)), default=int(view.q_len))
        extent = int(view.kv_len) if plan.noncausal_attention else int(view.context) + last_offset
        complete_pools = max(0, extent // pool)
        prefix = min(max(0, int(getattr(view, "prefix_tokens", 0) or 0)),
                     max(0, int(view.context)))
        shared_pools = min(complete_pools, prefix // pool)
        if shared_pools:
            key = canonical_prefix_cache_key("shared", getattr(view, "prefix_cache_key", ""))
            shared_groups[key] = max(shared_groups.get(key, 0), shared_pools)
        private_pools += complete_pools - shared_pools
    working_set = min(float(kv_mte2_bytes),
                      float(sum(shared_groups.values()) + private_pools) * float(pool_row_bytes))
    retained = min(working_set, float(hierarchy.effective_l2_bytes))
    spill = max(0.0, 1.0 - retained / working_set) if working_set else 0.0
    external = min(float(kv_hbm_bytes),
                   working_set + max(0.0, float(kv_mte2_bytes) - working_set) * spill)
    metadata = dict(op.metadata)
    metadata.update(
        sparse_selection_unknown=True,
        prefix_read_reuse_applied=external < kv_hbm_bytes,
        prefix_read_reason="shared_sparse_candidate_working_set_with_l2_spill",
        prefix_read_hbm_bytes=external,
        prefix_read_l2_core_bytes=float(kv_mte2_bytes),
        prefix_cache_reads={
            "working_set_bytes": working_set,
            "l2_capacity_bytes": float(hierarchy.effective_l2_bytes),
            "spill_fraction": spill,
        },
    )
    return replace(op, hbm_bytes=op.hbm_bytes - kv_hbm_bytes + external,
                   metadata=tuple(metadata.items()))


DEFAULT_ARCH22_AIC_COUNT = 20
DEFAULT_ARCH35_AIC_COUNT = 32


def _machine_aic_and_arch(machine, runtime) -> tuple[int, str]:
    """Resolve physical AIC count and arch family from ``machine`` / ``runtime``."""
    aics = 0
    arch_fam = "A5"
    if machine is not None:
        m_fam = str(getattr(machine, "arch_family", "") or "").strip().upper()
        if m_fam:
            arch_fam = m_fam
        dies = tuple(getattr(machine, "dies", ()) or ())
        if dies:
            aics = max(1, int(getattr(dies[0], "compute_units", 0) or 0))
            if not m_fam:
                ca = getattr(dies[0], "compute_arch", None)
                preset = str(getattr(ca, "preset", "") or getattr(ca, "arch_id", "") or "")
                if preset == "npu_arch_2201":
                    arch_fam = "A3"
                elif preset == "npu_arch_3510":
                    arch_fam = "A5"
        if aics <= 0:
            aics = int(getattr(machine, "compute_units", 0) or 0)
    if runtime is not None:
        rt_meta = dict(getattr(runtime, "metadata", ()) or ())
        r_fam = str(rt_meta.get("arch_family") or "").strip().upper()
        if r_fam and machine is None:
            arch_fam = r_fam
    if aics <= 0:
        aics = DEFAULT_ARCH22_AIC_COUNT if arch_fam in {"A2", "A3"} else DEFAULT_ARCH35_AIC_COUNT
    return aics, arch_fam


def _collect_pool_intervals(views, plan, pool_row_bytes, runtime=None) -> tuple[tuple[str, int, int], ...]:
    """Build physical pool-cache byte intervals across requests for compulsory union."""
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    pool = max(1, int(plan.index_kpool))
    shared = (
        runtime is not None
        and getattr(runtime, "prefix_cache_mode", "private") == "shared"
        and getattr(runtime, "prefix_read_mode", "auto") != "per_sequence"
    )
    intervals: list[tuple[str, int, int]] = []
    for req_idx, view in enumerate(views):
        if getattr(view, "padding", False) or int(view.q_len) <= 0:
            continue
        last_offset = max((end for _, end in _view_owned_offsets(view)), default=int(view.q_len))
        extent = int(view.kv_len) if plan.noncausal_attention else int(view.context) + last_offset
        req_pools = max(0, extent // pool)
        if req_pools <= 0:
            continue
        if shared:
            prefix = min(max(0, int(getattr(view, "prefix_tokens", 0) or 0)), max(0, int(view.context)))
            shared_pools = min(req_pools, prefix // pool)
            if shared_pools > 0:
                skey = f"shared:{canonical_prefix_cache_key('shared', getattr(view, 'prefix_cache_key', ''))}"
                intervals.append((skey, 0, int(shared_pools * pool_row_bytes)))
            if req_pools > shared_pools:
                intervals.append((
                    f"req:{getattr(view, 'request_id', req_idx)}",
                    int(shared_pools * pool_row_bytes),
                    int(req_pools * pool_row_bytes),
                ))
        else:
            intervals.append((f"req:{getattr(view, 'request_id', req_idx)}", 0, int(req_pools * pool_row_bytes)))
    return tuple(intervals)


def _pool_ledger(views, plan, quant, local_tokens, output_width, pool_row_bytes,
                 visited_pools, *, runtime=None, hierarchy=None, machine=None,
                 return_value: bool = False):
    geometry = tuple(_selection_for(v, plan) for v in views)
    heads, width, pool = plan.index_heads, plan.index_dim, plan.index_kpool
    blocks = key_blocks(visited_pools)
    request_s1_s2: list[tuple[int, int]] = []
    for view in views:
        if getattr(view, "padding", False) or int(view.q_len) <= 0:
            continue
        last_offset = max((end for _, end in _view_owned_offsets(view)), default=int(view.q_len))
        extent = int(view.kv_len) if plan.noncausal_attention else int(view.context) + last_offset
        request_s1_s2.append((int(view.q_len), max(0, extent // max(1, pool))))
    aic_count, arch_fam = _machine_aic_and_arch(machine, runtime)
    tiling = resolve_pool_key_tiling(
        query_rows=int(local_tokens),
        request_s1_s2=tuple(request_s1_s2),
        topk=int(plan.index_topk),
        pool_size=int(pool),
        aic_count=aic_count,
        arch_family=arch_fam,
    )
    resolved_wave_rows = int(tiling["wave_rows"])
    waves = int(tiling["waves"])
    score_dtype = (
        FP8_INDEX_DTYPE if quant.index_dtype in FP8_INDEX_DTYPES else str(quant.index_dtype)
    )
    mte2_by_wave, _phys_by_wave, scanned_by_wave = _wave_pool_geometry(
        views, plan, local_tokens, pool_row_bytes, resolved_wave_rows, runtime=runtime)
    pool_intervals = _collect_pool_intervals(views, plan, pool_row_bytes, runtime=runtime)
    compulsory_pool_hbm, _ = pool_key_compulsory_union_bytes(pool_intervals)
    mean_wave_cache = sum(mte2_by_wave) / float(max(1, waves))
    wave_score_pairs = tuple(float(scanned * heads) for scanned in scanned_by_wave)
    max_visible_pools = max((s2 for _, s2 in request_s1_s2), default=0)
    idx_cols = int(plan.index_topk) + max(1, int(pool)) - 1
    val_cols = (int(plan.index_topk) // max(1, int(pool))) if return_value else 0
    output_bytes = float(local_tokens) * float(idx_cols * INT32_BYTES + val_cols * FP32_BYTES)
    sort_selected = (not bool(tiling["all_tail"])) and (max_visible_pools > int(tiling["sparse_count"]))
    ledger = {
        "query_rows": int(local_tokens),
        "score_dtype": score_dtype,
        "wave_rows": resolved_wave_rows,
        "waves": waves,
        "blocks": blocks,
        "heads": heads,
        "width": width,
        "pool_size": pool,
        "topk": int(plan.index_topk),
        "sparse_count": int(tiling["sparse_count"]),
        "s1_base_size": int(tiling["s1_base_size"]),
        "s2_base_size": int(tiling["s2_base_size"]),
        "total_block_num": int(tiling["total_block_num"]),
        "active_cores": int(tiling["active_cores"]),
        "all_tail": bool(tiling["all_tail"]),
        "sort_selected": sort_selected,
        "max_visible_pools": max_visible_pools,
        "request_s1_s2": tuple(request_s1_s2),
        "pool_intervals": pool_intervals,
        "compulsory_pool_hbm_bytes": float(compulsory_pool_hbm),
        "output_width": int(output_width),
        "index_output_width": idx_cols,
        "value_output_width": val_cols,
        "return_value": bool(return_value),
        "pool_row_bytes": int(pool_row_bytes),
        "score_pairs": float(sum(g.scanned_pools for g in geometry) * heads),
        "wave_score_pairs": wave_score_pairs,
        "wave_cache_bytes": float(mean_wave_cache),
        "wave_cache_bytes_by_wave": mte2_by_wave,
        # BF16 has no descales; FP8 pool scales are already inside pool_row_bytes
        # and per-query descales are billed per active query row on AIV in _pool_wave_work.
        "wave_descale_bytes": 0.0,
        "weight_bytes": float(heads * width * int(dtype_bytes(score_dtype)) + heads * FP32_BYTES),
        "output_bytes": output_bytes,
    }
    return geometry, ledger


def _emit_row_shard_gather(
    b, packed, sizes, divisor, forced, valid_rows, output_width, selection_ids, selection_rows,
):
    row_bytes = output_width * INT32_BYTES
    packet = max(sizes) * row_bytes
    assembled = sum(sizes) * row_bytes
    scratch = b.work("index_exchange_stage", (packed,), (max(sizes), output_width),
                     read=valid_rows * row_bytes, write=packet, family="copy")
    wire = b.add(comm_op(
        op_id=b.prefix + ".index_kpool_row_shard_gather", deps=(scratch,),
        family="allgather", phase=b.common["phase"], recipe=ROW_SHARD_GATHER,
        stage=b.common["stage"], layer=b.common["layer"], requests=b.common["requests"],
        link_bytes=packet * (divisor - 1), shape=(divisor * max(sizes), output_width),
        metadata=tuple(sorted({
            "group_axis": "local_tp" if forced else "tp", "steps": divisor - 1,
            "local_tp_width": divisor, "row_shard_tp": divisor,
            "local_rows": valid_rows, "shard_sizes": sizes,
            "local_payload_bytes": valid_rows * row_bytes,
            "peer_shard_bytes": packet * (divisor - 1),
            "assembled_bytes": assembled, "assembled_shape": (sum(sizes), output_width),
            "padded_exchange_bytes": packet * divisor, "output_dtype": "int32",
            "gather_position": "before_sfa_consumes_index_topk",
        }.items()))))
    gathered = b.work("index_exchange_restore", (wire,), (sum(sizes), output_width),
                      read=assembled, write=assembled, family="copy", dtype="int32",
                      metadata=(
                          ("selected_request_ids", selection_ids),
                          ("selected_tokens_by_request", selection_rows),
                          ("selected_token_rows", sum(selection_rows))))
    return scratch, wire, gathered


def _restore_producer_order(b, prepared, query, weights):
    """Keep KeyPool producer ops (and PCP index gather) before ``prepared``."""
    group = b.prefix + ".key_pool"
    producer_ops = [op for op in b.ops if group in dict(op.metadata).get(
        "structure_subgraph_memberships", ())]
    producer_ids = {op.op_id for op in producer_ops}
    pcp_gathers = [
        op for op in b.ops
        if op.op_id not in producer_ids and op.recipe == "pcp_index_gather"
        and any(dep in producer_ids for dep in op.deps)
    ]
    moved_ids = producer_ids | {op.op_id for op in pcp_gathers}
    remaining = [op for op in b.ops if op.op_id not in moved_ids]
    rewired_producers = [
        replace(op, deps=tuple(dict.fromkeys((*op.deps, query, weights))))
        if op.recipe == "cann_keypool_state_gather" else op
        for op in producer_ops
    ]
    insert_at = next(
        (idx for idx, op in enumerate(remaining) if op.op_id == prepared),
        len(remaining),
    )
    b.ops = remaining[:insert_at] + rewired_producers + pcp_gathers + remaining[insert_at:]


def _shard_rank_from_coord(coord: RankCoord, parallel, divisor: int) -> int:
    """Project a typed ``RankCoord`` onto the active row-shard lane in ``[0, divisor)``."""
    tp = max(1, int(getattr(parallel, "tp", 1) or 1))
    if tp >= divisor:
        return coord.tp_lane % divisor
    dp = max(1, int(getattr(parallel, "dp", 1) or 1))
    if dp * tp >= divisor:
        return ((coord.replica % dp) * tp + coord.tp_lane) % divisor
    return (coord.replica * tp + coord.tp_lane) % divisor


def resolve_row_shard_rank(options, divisor, *, physical_rank=None, parallel=None, machine=None) -> int:
    """Resolve local-TP row-shard rank from explicit override or ``RankCoord`` placement."""
    if "row_shard_rank" in options:
        rank = options["row_shard_rank"]
        if type(rank) is not int or not 0 <= rank < divisor:
            raise ModelingError("index_pool_row_shard_rank_out_of_range")
        return rank
    if divisor <= 1 or physical_rank is None:
        return 0
    if type(physical_rank) is not int or physical_rank < 0:
        raise ModelingError("index_pool_row_shard_rank_out_of_range")
    if (machine is not None and parallel is not None
            and hasattr(machine, "validate_placement")
            and len(getattr(machine, "dies", ())) >= getattr(parallel, "world_size", 0)):
        placement = machine.validate_placement(parallel)
        global_rank = GlobalRank(physical_rank)
        if global_rank in placement.active_ranks:
            coord = placement.coord_for_physical_rank(global_rank)
            return _shard_rank_from_coord(coord, parallel, divisor)
    tp = max(1, int(getattr(parallel, "tp", 1) or 1)) if parallel is not None else 0
    if tp >= divisor:
        return (physical_rank % tp) % divisor
    return physical_rank % divisor


def selection(b, *, query, weights, cache, views, plan, quant, padded_tokens,
              score_mode="linear_weighted_query", hierarchy=None, runtime=None,
              shard_sizes=None, physical_rank=None, parallel=None, machine=None, **options):
    declaration = _contract(b, views, plan, quant)
    if score_mode not in {"linear_weighted_query", "per_head_relu"}:
        raise ModelingError("native_keypool_reference_score_mode_unknown")
    tokens, heads, width, pool = padded_tokens, plan.index_heads, plan.index_dim, plan.index_kpool
    pool_topk = plan.index_topk // pool
    forced = _explicit_width(options, runtime) is not None
    if not forced:
        plan = replace(plan, index_kpool_always_select_tail=True)
    output_width = plan.index_topk + (pool - 1 if plan.index_kpool_always_select_tail else 0)
    output_columns = options.get("output_buffer_columns", output_width)
    if type(output_columns) is not int or output_columns < output_width:
        raise ModelingError("native_keypool_output_buffer_too_narrow")
    live_context = max((v.context + v.q_len for v in views), default=0)
    columns = (declaration["block_table_columns"]
               if declaration.get("block_table_columns_explicit", True)
               else max(declaration["block_table_columns"],
                        math.ceil(live_context / BLOCK_TABLE_ROW)))
    pool_row_bytes = _pooled_row_bytes(quant, width)
    sizes = shard_sizes or _row_shard(views, plan, options=options, runtime=runtime)
    divisor = len(sizes)
    eff_parallel = parallel if parallel is not None else getattr(runtime, "parallel", None)
    rank = resolve_row_shard_rank(
        options, divisor, physical_rank=physical_rank, parallel=eff_parallel, machine=machine,
    )
    valid_views = tuple(v for v in views if not v.padding)
    begin = sum(sizes[:rank])
    owned_views = row_slice(valid_views, begin, begin + sizes[rank])
    valid_rows = sizes[rank]
    local_tokens = valid_rows if divisor > 1 else tokens
    # The captured graph appends one sentinel request, so the native call owns
    # one dummy query row beyond the padded partition.
    native_rows = local_tokens + 1
    visited_pools = _candidate_pools(owned_views, plan)
    return_value = bool(options.get("return_value", False))
    geometry, ledger = _pool_ledger(owned_views, plan, quant, native_rows,
                                    output_width, pool_row_bytes, visited_pools,
                                    runtime=runtime, hierarchy=hierarchy,
                                    machine=machine, return_value=return_value)
    # The row-shard gather assembles the complete selection plane, so its
    # declared per-request rows cover every request, not only the local badge.
    global_geometry = tuple(_selection_for(v, plan) for v in valid_views)
    selection_ids = tuple(v.request_id for v in valid_views)
    selection_rows = tuple(g.selected_tokens for g in global_geometry)
    scanned = sum(g.scanned_pools for g in geometry)
    selected = sum(g.selected_pools for g in geometry)
    common = _common(valid_query_rows=valid_rows,
        padded_query_rows=local_tokens, native_query_rows=native_rows,
        pool_size=pool, query_lengths=tuple(v.q_len for v in owned_views),
        context_lengths=tuple(v.context for v in owned_views),
        active_requests=len(owned_views), native_requests=len(owned_views) + 1,
        sentinel_rows=1,
        # Padding and the sentinel row never consume a valid query row, so a
        # narrow local shard cannot report a negative dummy count.
        dummy_request_queries=max(0, native_rows - valid_rows),
        local_tp_shard=divisor,
        scanned_pools=scanned, selected_pools=selected,
        safe_reference_scanned_pools=scanned,
        selected_token_rows=sum(g.selected_tokens for g in geometry),
        selected_request_ids=tuple(v.request_id for v in owned_views),
        selected_tokens_by_request=tuple(g.selected_tokens for g in geometry),
        blocks=ledger["blocks"], waves=ledger["waves"],
        score_mode=score_mode, score_algebra_basis="declared_analytical_reference; native_CANN_algebra_unbound")
    input_bytes = (local_tokens * heads * (width + 1) * 2
                   + len(owned_views) * (REQUEST_METADATA_BYTES
                                         + columns * INT32_BYTES))
    prepared = b.work("cann_keypool_nonempty_inputs", (query, weights, cache),
        (native_rows, heads, width),
        read=input_bytes, write=input_bytes, vector=len(owned_views) + 1,
        family="copy", dtype="bf16", metadata=common + (
            ("wave_rows", ledger["wave_rows"]),
            ("stage_role", "nonempty_inputs"),
            ("block_table_shape", (len(owned_views) + 1, columns)),
            ("tile_grid", max(math.ceil((local_tokens * heads * width) / COPY_TILE_ELEMENTS), 1))))
    indices = _planned(
        b, POOL_KEY_RECIPE, (prepared, cache), (native_rows, heads, width),
        pool_key_indexer_work(ledger), kernel="PoolKeyIndexer",
        family="indexer", dtype=ledger["score_dtype"], recipe=POOL_KEY_RECIPE,
        metadata=common + (
            (POOL_LEDGER, ledger),
            ("output_shape", (native_rows, output_width)),
            ("topk_tokens", plan.index_topk), ("native_output", "expanded_token_indices"),
            ("pool_row_bytes", pool_row_bytes), ("score_dtype", ledger["score_dtype"]),
            ("score_arithmetic", "cube_dot_product_per_query_head"),
            ("cache_reuse", "batch_shared_prefix_l2_deduplicated"),
            ("internal_traffic", "declared_wave_stream_and_score_tile")))
    if hierarchy is not None and runtime is not None:
        by_id = {op.op_id: op for op in b.ops}
        scored = by_id[indices]
        # Compulsory HBM is already the physical pool-interval union; pass
        # compulsory HBM vs wave MTE2 rescans so L2 spill never drives HBM negative.
        kv_hbm = float(ledger.get("compulsory_pool_hbm_bytes", 0.0))
        kv_mte2 = float(sum(ledger.get("wave_cache_bytes_by_wave", ())))
        b.ops[b.ops.index(scored)] = _apply_pool_prefix_reads(
            scored, views=owned_views, plan=plan,
            pool_row_bytes=pool_row_bytes, runtime=runtime,
            hierarchy=hierarchy, kv_hbm_bytes=kv_hbm,
            kv_mte2_bytes=kv_mte2)
    # The generic MLA composer creates cache producers first. This caller
    # computes Q/head weights before entering the producer, then gathers state
    # and calls KeyPool. Restore that real enqueue/dependency order while
    # keeping producer ops (and any PCP index gather consuming them) strictly
    # before ``cann_keypool_nonempty_inputs`` so the DAG stays topological.
    _restore_producer_order(b, prepared, query, weights)
    packed = b.work("index_topk", (indices,), (local_tokens, output_width),
        read=selected * pool * INT32_BYTES + (valid_rows + local_tokens) * INT64_BYTES,
        write=local_tokens * output_columns * INT32_BYTES, vector=local_tokens * output_columns,
        family="elementwise", dtype="int32", metadata=common + (
            ("native_kind", "cann_keypool_pack"),
            ("kernel", "cann_keypool_pack"),
            ("selection_capacity", output_width), ("selection_output_dtype", "int32"),
            ("selection_layout", "native_token_indices_then_causal_tail; padded_rows_minus_one"),
            ("pool_id_expansion_in_adapter", False),
            ("causal_tail_rows", sum(g.causal_tail_tokens for g in geometry))))
    gathered = packed
    if divisor > 1:
        scratch, wire, gathered = _emit_row_shard_gather(
            b, packed, sizes, divisor, forced, valid_rows, output_width,
            selection_ids, selection_rows)
    group_ops = (prepared, indices, packed)
    if divisor > 1:
        group_ops += (scratch, wire, gathered)
    # The producer group is re-appended after `start` while restoring enqueue
    # order, so this group names its own members instead of slicing the list.
    declare_group(b.ops, key=b.prefix + ".pool_key_indexer", role="pool_key_indexer",
        family="pooled_indexer",
        members=group_ops,
        entries=(prepared,), anchor=gathered,
        view={"tokens": local_tokens, "valid_tokens": valid_rows,
              "native_tokens": native_rows,
              "global_tokens": tokens, "heads": heads, "width": width, "pool_size": pool,
              "pool_topk": pool_topk, "output_width": output_width,
              "query_dtype": "bf16", "cache_dtype": quant.index_dtype,
              "score_mode": score_mode, "score_dtype": quant.index_dtype,
              "pool_row_bytes": pool_row_bytes, "row_shard_tp": divisor},
        implementation={"native_kind": "PoolKeyIndexer", "conditions": {
            "caller": IMPLEMENTATION,
            "native_core_schedule": "32_aic_wave_quant_mode_0_score_topk_expand",
            "row_shard": ("ascend_indexer_kpool_row_shard" if divisor > 1
                          else "replicated_query_plane")}},
        source=SOURCE, coverage={"kind": "native_caller_declared_wave_program"})
    return gathered
