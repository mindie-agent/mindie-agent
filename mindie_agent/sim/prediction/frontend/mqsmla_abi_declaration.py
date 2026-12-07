# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate mixed-quantization sparse MLA ABI declarations."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import DSL_MQS_ABI
from mindie_agent.sim.schema.abi import (
    MODEL_SCOPES,
    AbiQueryKey,
    AbiSupportVerdict,
    OperandLayout,
    OperandPortSig,
)
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.stack import STACK_TRACKS, ManifestBinding

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import TypedDict

    from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry
    from mindie_agent.sim.ir.total_values import JsonNull
    from mindie_agent.sim.schema.stack import StackPairs, StackTrackSpec, StackValue


    class _ManifestBindingInput(TypedDict, total=False):
        mechanism_id: StackValue
        state: StackValue
        ref: StackValue
        provenance: Mapping[str, StackValue]
        lowering_pass_id: StackValue
        archs: Iterable[StackValue]
        models: Iterable[StackValue]
        options: Mapping[str, StackValue] | StackPairs
        capability_predicates: Iterable[StackValue]
        phase_scope: Iterable[StackValue]
        notes: StackValue

_MQSMLA_API_SOURCE = SourceRef(
    repository="cann/ops-transformer",
    revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
    relative_path="attention/mixed_quant_sparse_flash_mla/op_api/aclnn_mixed_quant_sparse_flash_mla.h",
    source_sha256="4b613b72ec6cb36209328b084b74aa76e32ec86ad872976e564d9e4eea60e671",
)


SOURCE = {
    "repository": _MQSMLA_API_SOURCE.repository,
    "revision": _MQSMLA_API_SOURCE.revision,
    "base_revision": "nightly-ci-main-a5-openeuler-cann9.2.1-20261111",
    "source_state": "committed",
    "path": _MQSMLA_API_SOURCE.relative_path,
    "source_sha256": _MQSMLA_API_SOURCE.source_sha256,
    "symbol": cann_symbols.MixedQuantSparseFlashMla,
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


DSL_SOURCE = {
    "repository": "tilelang-ascend/kernels",
    "revision": "5e7ace8cdcc16a5b062ba69d8fdf93d4f1d62223",
    "source_state": "unmerged_pr",
    "path": "samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py",
    "source_sha256": "9fd0ad943a677e630ffb13df255b73a7b8889de0ed5a032996c2a3be6fc5ee36",
    "symbol": DSL_MQS_ABI,
    "scope": "tilelang_dsl_544_320; unmerged_pr_requires_manifest_binding",
}


RECIPE = "cann_mixed_quant_sparse_flash_mla"


NATIVE_KIND = cann_symbols.MixedQuantSparseFlashMla


DSL_NATIVE_KIND = DSL_MQS_ABI


SUPPORTED_PHASES = frozenset({"decode", "draft"})


SUPPORTED_ADDRESSING = frozenset({"scalar"})


_MQS_CANN_MOTIF = "mixed_quant_sparse_flash_mla"


_MQS_DSL_MOTIF = "mixed_quant_sparse_flash_mla_dsl"


_MQS_CANN_PACKED_GROUP = 64


_MQS_DSL_FP8_GROUP = 32


_MQS_DSL_FP4_GROUP = 16


_MQS_DEFAULT_PAGE_SIZE = 128


_MQS_KV_HEADS = 1


_MQS_METADATA_ELEMS = 2048


_MQS_ADMITTED_STATUSES = frozenset({"admitted_shipping", "admitted_proposed_pr"})


_SOC_DEFAULT_SKU = {
    "A2": "ascend910b2",
    "A3": "ascend910_9392",
    "A5": "ascend950dt_9582",
}


MQSMLA_HEAD_WIDTH = 512


MQSMLA_ROPE_WIDTH = 64


CUBE_HEAD_TILE_ALIGN = 16


MIN_PADDED_LOCAL_HEADS = 8


HEAD_GROUP_START = 0


ORIGINAL_CACHE_ROW_BYTES = 544


COMPRESSED_CACHE_ROW_BYTES = 320


BF16_ELEMENT_BYTES = 2


KV_QUANT_BF16 = 0


KV_QUANT_FP8 = 1


KV_QUANT_MXFP8 = 2


KV_QUANT_BF16_ROW_BYTES = 512 * BF16_ELEMENT_BYTES


KV_QUANT_FP8_ROW_BYTES = 576 + 16 * BF16_ELEMENT_BYTES


KV_QUANT_MXFP8_ROW_BYTES = 576 + 8


KV_QUANT_ROW_BYTES = {
    KV_QUANT_BF16: KV_QUANT_BF16_ROW_BYTES,
    KV_QUANT_FP8: KV_QUANT_FP8_ROW_BYTES,
    KV_QUANT_MXFP8: KV_QUANT_MXFP8_ROW_BYTES,
}


def supported_heads(heads: int) -> bool:
    """Keep the padded eight-head shard and complete 16-head cube faces."""
    return (heads == MIN_PADDED_LOCAL_HEADS
            or heads >= CUBE_HEAD_TILE_ALIGN and heads % CUBE_HEAD_TILE_ALIGN == HEAD_GROUP_START)


def is_abi_admitted(verdict: AbiSupportVerdict) -> bool:
    """Return True iff the sealed ABI registry admitted the query."""
    return verdict.status in _MQS_ADMITTED_STATUSES


def _abi_port(
    role: str,
    dtype: str,
    layout: OperandLayout,
    shape: tuple[int, ...],
    quant_mode: str = "none",
    group_shape: tuple[int, ...] | None = None,
    scale_dtype: str = "none",
) -> OperandPortSig:
    return OperandPortSig.create(
        role=role,
        dtype=dtype,
        layout=layout,
        transposed=False,
        shape=shape,
        quant_mode=quant_mode,
        group_shape=group_shape or (),
        scale_dtype=scale_dtype,
        scale_shape=(),
    )


def _mqsmla_kv_ports(
    quant_mode: int | None,
    pages: int,
    page_size: int,
) -> tuple[str, str, str, OperandPortSig, OperandPortSig]:
    if quant_mode is None:
        ori_kv = _abi_port(
            "ori_kv", "fp8_e4m3fn", "PA_BBND",
            (pages, page_size, _MQS_KV_HEADS, ORIGINAL_CACHE_ROW_BYTES),
            "per_group_fp8", (_MQS_DSL_FP8_GROUP,), "bf16",
        )
        cmp_kv = _abi_port(
            "cmp_kv", "fp4_e2m1", "PA_BBND",
            (pages, page_size, _MQS_KV_HEADS, COMPRESSED_CACHE_ROW_BYTES),
            "per_group_fp4", (_MQS_DSL_FP4_GROUP,), "bf16",
        )
        return DSL_NATIVE_KIND, _MQS_DSL_MOTIF, "fp8_e4m3fn", ori_kv, cmp_kv
    if quant_mode == KV_QUANT_FP8:
        ori_kv = _abi_port(
            "ori_kv", "fp8_e4m3fn", "PA_BBND",
            (pages, page_size, _MQS_KV_HEADS, KV_QUANT_FP8_ROW_BYTES),
            "packed_kv_608", (_MQS_CANN_PACKED_GROUP,), "bf16",
        )
        cmp_kv = _abi_port(
            "cmp_kv", "fp8_e4m3fn", "PA_BBND",
            (pages, page_size, _MQS_KV_HEADS, KV_QUANT_FP8_ROW_BYTES),
            "packed_kv_608", (_MQS_CANN_PACKED_GROUP,), "bf16",
        )
        return NATIVE_KIND, _MQS_CANN_MOTIF, "fp8_e4m3fn", ori_kv, cmp_kv
    if quant_mode == KV_QUANT_MXFP8:
        ori_kv = _abi_port(
            "ori_kv", "fp8_e4m3fn", "PA_BBND",
            (pages, page_size, _MQS_KV_HEADS, KV_QUANT_MXFP8_ROW_BYTES),
            "packed_kv_584", (_MQS_CANN_PACKED_GROUP,), "fp8_e8m0",
        )
        cmp_kv = _abi_port(
            "cmp_kv", "fp8_e4m3fn", "PA_BBND",
            (pages, page_size, _MQS_KV_HEADS, KV_QUANT_MXFP8_ROW_BYTES),
            "packed_kv_584", (_MQS_CANN_PACKED_GROUP,), "fp8_e8m0",
        )
        return NATIVE_KIND, _MQS_CANN_MOTIF, "fp8_e4m3fn", ori_kv, cmp_kv
    ori_kv = _abi_port(
        "ori_kv", "bf16", "PA_BBND",
        (pages, page_size, _MQS_KV_HEADS, KV_QUANT_BF16_ROW_BYTES),
        "dense", (), "none",
    )
    cmp_kv = _abi_port(
        "cmp_kv", "bf16", "PA_BBND",
        (pages, page_size, _MQS_KV_HEADS, KV_QUANT_BF16_ROW_BYTES),
        "dense", (), "none",
    )
    return NATIVE_KIND, _MQS_CANN_MOTIF, "bf16", ori_kv, cmp_kv


def build_mqsmla_abi_query(
    *,
    soc_arch: str = "A5",
    sku_id: str | None = None,
    quant_mode: int | None,
    active_q: int,
    heads: int,
    batch: int,
    compressed_cache: bool,
    topk_present: bool,
    topk: int = 0,
    page_size: int = _MQS_DEFAULT_PAGE_SIZE,
    pages: int = 1,
    return_softmax_lse: bool = False,
    pr_track: str = "shipping",
    model_scope: str = "target",
) -> AbiQueryKey:
    """Build the exact 1:1 positional ``AbiQueryKey`` for CANN or TileLang DSL MQSMLA."""
    eff_pages = max(1, int(pages))
    eff_page_size = max(1, int(page_size))
    eff_batch = max(1, int(batch))
    eff_q = max(1, int(active_q))
    eff_heads = max(1, int(heads))
    abi_id, motif, kv_dtype, ori_kv, cmp_kv = _mqsmla_kv_ports(
        quant_mode, eff_pages, eff_page_size,
    )
    q_port = _abi_port("q", "bf16", "ND", (eff_q, eff_heads, MQSMLA_HEAD_WIDTH), "dense")
    cu_seqlens_q_port = _abi_port("cu_seqlens_q", "int32", "ND", (eff_batch + 1,))
    sinks_port = _abi_port("sinks", "fp32", "ND", (eff_heads,), "dense")
    meta_port = _abi_port("metadata", "int32", "ND", (_MQS_METADATA_ELEMS,))
    if compressed_cache:
        operands = [q_port, ori_kv, cmp_kv]
        if topk_present:
            operands.append(_abi_port(
                "cmp_sparse_indices", "int32", "ND", (eff_q, _MQS_KV_HEADS, max(1, int(topk))),
            ))
        operands.extend((
            _abi_port("ori_block_table", "int32", "ND", (eff_batch, eff_pages)),
            _abi_port("cmp_block_table", "int32", "ND", (eff_batch, eff_pages)),
            cu_seqlens_q_port,
            _abi_port("seqused_ori_kv", "int32", "ND", (eff_batch,)),
            _abi_port("seqused_cmp_kv", "int32", "ND", (eff_batch,)),
            sinks_port,
            meta_port,
        ))
    else:
        operands = [
            q_port,
            ori_kv,
            _abi_port("ori_block_table", "int32", "ND", (eff_batch, eff_pages)),
            cu_seqlens_q_port,
            _abi_port("seqused_ori_kv", "int32", "ND", (eff_batch,)),
            sinks_port,
            meta_port,
        ]
    outputs = [_abi_port("attn_out", "bf16", "ND", (eff_q, eff_heads, MQSMLA_HEAD_WIDTH), "dense")]
    if return_softmax_lse:
        outputs.append(_abi_port("softmax_lse", "fp32", "ND", (eff_q, eff_heads), "dense"))
    arch_norm = operator_choice(str(soc_arch).strip().upper(), registered_soc_archs())
    snapshot = resolve_abi_registry().get_snapshot(arch_norm)
    return AbiQueryKey.create(
        soc_arch=arch_norm,
        sku_id=sku_id or _SOC_DEFAULT_SKU.get(arch_norm, snapshot.sku_id),
        abi_id=abi_id,
        graph_motif=motif,
        model_scope=operator_choice(model_scope, MODEL_SCOPES),
        draft_quant_mode="none",
        pr_track=operator_choice(pr_track, STACK_TRACKS),
        operands=tuple(operands),
        outputs=tuple(outputs),
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="none",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=-1,
        shared_experts_per_rank=0,
        top_k=max(0, int(topk)),
        moe_expert_num=0,
        qk_rope_head_dim=MQSMLA_ROPE_WIDTH,
        mla_variant="latent_mla",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype=kv_dtype,
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=snapshot.stack_or_cann_version,
    )


def verify_mqsmla_abi(
    *,
    soc_arch: str = "A5",
    sku_id: str | None = None,
    quant_mode: int | None,
    active_q: int,
    heads: int,
    batch: int,
    compressed_cache: bool,
    topk_present: bool,
    topk: int = 0,
    page_size: int = _MQS_DEFAULT_PAGE_SIZE,
    pages: int = 1,
    return_softmax_lse: bool = False,
    pr_track: str = "shipping",
    model_scope: str = "target",
    track_spec: StackTrackSpec | None = None,
    manifest_bindings: tuple[ManifestBinding, ...] = (),
    registry: ProbedAbiRegistry | None = None,
) -> AbiSupportVerdict:
    """Verify an MQSMLA invocation against the sealed per-SoC ``ProbedAbiRegistry``."""
    query = build_mqsmla_abi_query(
        soc_arch=soc_arch,
        sku_id=sku_id,
        quant_mode=quant_mode,
        active_q=active_q,
        heads=heads,
        batch=batch,
        compressed_cache=compressed_cache,
        topk_present=topk_present,
        topk=topk,
        page_size=page_size,
        pages=pages,
        return_softmax_lse=return_softmax_lse,
        pr_track=pr_track,
        model_scope=model_scope,
    )
    reg = registry if registry is not None else resolve_abi_registry()
    providers = frozenset({"tilelang"}) if quant_mode is None else frozenset()
    return reg.verify(
        query, track_spec=Slot.of(track_spec) if track_spec is not None else EMPTY_SLOT, manifest_bindings=tuple(manifest_bindings),
        installed_providers=providers,
    )


def manifest_binding_from_dict(
    item: ManifestBinding | _ManifestBindingInput | str | int | float | JsonNull
    | list[StackValue] | tuple[StackValue, ...] | None,
) -> ManifestBinding | None:
    if isinstance(item, ManifestBinding):
        return item
    if not isinstance(item, Mapping):
        return None
    mid = str(item.get("mechanism_id") or "").strip()
    state = str(item.get("state") or "unmerged_pr").strip()
    ref = str(item.get("ref") or "").strip()
    if not mid or state not in {"merged", "unmerged_pr"} or not ref:
        return None
    prov_raw = item.get("provenance")
    prov_map = prov_raw if isinstance(prov_raw, Mapping) else {}
    prov = SourceRef(
        repository=str(prov_map.get("repository") or ""),
        revision=str(prov_map.get("revision") or ""),
        relative_path=str(prov_map.get("relative_path") or ""),
        source_sha256=str(prov_map.get("source_sha256") or ""),
    )
    raw_opts = item.get("options") or ()
    opts = tuple(
        (str(k), v)
        for k, v in (raw_opts.items() if isinstance(raw_opts, Mapping) else raw_opts)
    )
    return ManifestBinding(
        mechanism_id=mid,
        state="merged" if state == "merged" else "unmerged_pr",
        ref=ref,
        lowering_pass_id=str(item.get("lowering_pass_id") or ""),
        provenance=prov,
        archs=tuple(str(a) for a in (item.get("archs") or ())),
        models=tuple(str(m) for m in (item.get("models") or ())),
        options=opts,
        capability_predicates=tuple(str(p) for p in (item.get("capability_predicates") or ())),
        phase_scope=tuple(str(p) for p in (item.get("phase_scope") or ())),
        notes=str(item.get("notes") or ""),
    )
