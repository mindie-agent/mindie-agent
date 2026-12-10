# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit mixed-quantization sparse MLA calls."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard

from mindie_agent.contracts.abi_registry.symbols import SparseFlashMla
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import DTypeFlops, SymbolName, dtype_flop_entries
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    AttentionTrafficPlan,
    CacheRepresentation,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    DeclarationSource,
    NativeCallDeclaration,
    NativeSelection,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    resolve_mqsmla_cache_representations,
    resolve_sparse_mla_kernel_name,
    synthesize_mqsmla_cache_inputs,
)
from mindie_agent.sim.prediction.frontend.mqsmla_abi_declaration import (
    DSL_NATIVE_KIND,
    DSL_SOURCE,
    KV_QUANT_BF16,
    KV_QUANT_FP8,
    KV_QUANT_MXFP8,
    MQSMLA_HEAD_WIDTH,
    MQSMLA_ROPE_WIDTH,
    NATIVE_KIND,
    RECIPE,
    SOURCE,
    SUPPORTED_ADDRESSING,
    SUPPORTED_PHASES,
    build_mqsmla_abi_query,
    is_abi_admitted,
    manifest_binding_from_dict,
    supported_heads,
    verify_mqsmla_abi,
)
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonValue, project_json
from mindie_agent.sim.schema.stack import ManifestBinding, StackTrackSpec

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    from .mqsmla_abi_declaration import _ManifestBindingInput

    _RuntimeValue = (
        JsonValue | StackTrackSpec | ManifestBinding | None
        | Mapping[str, "_RuntimeValue"] | Iterable["_RuntimeValue"]
    )
    _RuntimeMetadata = Mapping[str, _RuntimeValue] | Iterable[tuple[str, _RuntimeValue]]
    _AbiOptions = tuple[str, str | None, str, StackTrackSpec | None, tuple[ManifestBinding, ...]]

    class _LoweringSelection(Protocol):
        @property
        def name(self) -> str: ...
        @property
        def options(self) -> Mapping[str, JsonValue]: ...


FP8_WINDOW_GROUP_SIZE = 32


FP4_COMPRESSED_GROUP_SIZE = 16


SINGLE_KV_HEAD = 1


UNIT_CONTEXT_PARALLEL = 1


MIN_ACTIVE_ROWS = 1


QUERY_ORIGIN = 0


NO_COMPRESSED_ROWS = 0


DEFAULT_PAGE_SIZE = 128


VALID_ADDRESSING = SUPPORTED_ADDRESSING


FORMATS = MappingProxyType({
    "window": CacheFormat("fp8_e4m3", FP8_WINDOW_GROUP_SIZE, "bf16"),
    "compressed_kv": CacheFormat("fp4_e2m1", FP4_COMPRESSED_GROUP_SIZE, "bf16"),
})


def quant_mode_of(model: ModelSpec, head_dim: int) -> int | None:
    """Declared packed-KV mode of the arch35 mixed-quant kernel, or ``None``.

    Packed FP8 rows use seven native scale groups over the 448 NoPE lanes.
    The mixed FP8/FP4 declaration selects the retained DSL layout.
    """
    del head_dim
    return _declared_mode(cache_format(model, "window"),
                          cache_format(model, "compressed_kv"))


def _declared_mode(window: CacheFormat, compressed: CacheFormat) -> int | None:
    from mindie_agent.sim.catalog.cache_format import packed_scale_type
    kind = packed_scale_type(window, compressed)
    if kind:
        return KV_QUANT_FP8 if kind == "bf16" else KV_QUANT_MXFP8
    if window == compressed == CacheFormat("bf16"):
        return KV_QUANT_BF16
    return None


def _region_format(regions: tuple[CacheRepresentation, ...], name: str) -> CacheFormat | None:
    for region in regions:
        if region.region == name:
            fmt = CacheFormat(
                dtype=region.dtype.value,
                group_size=region.group_size.value_or(0),
                scale_dtype=region.scale_dtype.text_or("none"),
                packed_elements=region.packed_elements.value_or(1),
            )
            suffix_elements = region.suffix_elements.value_or(0)
            if region.suffix_dtype.present:
                return replace(fmt, suffix_elements=suffix_elements, suffix_dtype=region.suffix_dtype.value.value)
            if suffix_elements:
                raise ModelingError(f"mqsmla_cache_suffix_dtype_required:{name}")
            return fmt
    return None


def declared_quant_mode(op: OpSpec) -> int | None:
    """Read one analytic attention op's declared cache representation pair."""
    regions = op.execution.attention.cache_representations
    window = _region_format(regions, "window")
    compressed = _region_format(regions, "compressed_kv")
    return _declared_mode(window, compressed) if window is not None and compressed is not None else None



def unsupported_reason(
    *, views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec | None,
    model: ModelSpec, padded_tokens: int, addressing: str = "scalar",
    metadata_support_fd: bool = False, return_softmax_lse: bool = False,
    cores: int | None = None, topk_present: bool = False, implementation: str = RECIPE,
) -> str | None:
    """Return the first failed source-domain predicate, or ``None``.

    ``cores`` is the declared AIC owner count; when supplied, the retained
    SELECTIVE_FD_72 wrapper geometry is rejected through the same predicate the
    builder uses.
    """
    if (metadata_support_fd or addressing not in VALID_ADDRESSING
            or return_softmax_lse):
        return "mqsmla_supported_branch_is_whole_row_address_no_lse"
    tp = max(int((parallel.tp if parallel is not None else SINGLE_KV_HEAD) or SINGLE_KV_HEAD), SINGLE_KV_HEAD)
    cp = int((parallel.cp if parallel is not None else UNIT_CONTEXT_PARALLEL) or UNIT_CONTEXT_PARALLEL)
    if cp != UNIT_CONTEXT_PARALLEL:
        return "mqsmla_requires_context_parallel_cp1"
    supports_heads: Callable[[int], bool] = supported_heads
    quant_mode = quant_mode_of(model, plan.head_dim)
    if quant_mode != KV_QUANT_BF16 and not supports_heads(plan.num_heads // tp):
        return "mqsmla_local_heads_outside_source_tp_tiling"
    groups = int((plan.o_groups if plan is not None else 0) or 0)
    if groups and groups % tp:
        return "mqsmla_output_groups_not_divisible_by_tp"
    if (plan.num_kv_heads != SINGLE_KV_HEAD or plan.head_dim != MQSMLA_HEAD_WIDTH
            or plan.qk_rope_head_dim != MQSMLA_ROPE_WIDTH):
        return "mqsmla_requires_d512_rope64_single_kv_head"
    if model.activation_dtype != "bf16":
        return "mqsmla_requires_bf16_activation"
    valid_rows = sum(int(v.q_len) for v in views)
    if valid_rows < MIN_ACTIVE_ROWS or padded_tokens < valid_rows:
        return "mqsmla_binding_requires_positive_padded_rows"
    if any(v.phase not in SUPPORTED_PHASES or v.padding
           or (v.query_ranges and v.query_ranges != ((QUERY_ORIGIN, v.q_len),))
           for v in views):
        return "mqsmla_binding_requires_contiguous_unpadded_decode_or_draft_rows"
    if quant_mode in {KV_QUANT_BF16, KV_QUANT_FP8, KV_QUANT_MXFP8}:
        return None
    for region, declaration in FORMATS.items():
        if cache_format(model, region) != declaration:
            return "mqsmla_cache_representation_contract_required:" + region
    return None


def validate(
    *, views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec | None,
    model: ModelSpec, padded_tokens: int, metadata_support_fd: bool = False,
    addressing: str = "scalar", return_softmax_lse: bool = False, cores: int | None = None,
    topk_present: bool = False, implementation: str = RECIPE,
) -> None:
    reason = unsupported_reason(
        views=views, plan=plan, parallel=parallel, model=model,
        padded_tokens=padded_tokens, addressing=addressing,
        metadata_support_fd=metadata_support_fd,
        return_softmax_lse=return_softmax_lse, cores=cores,
        topk_present=topk_present, implementation=implementation,
    )
    if reason:
        raise ModelingError(reason)


def _matches_dsl_formats(op: OpSpec) -> bool:
    regions = op.execution.attention.cache_representations
    return all(_region_format(regions, region) == declaration for region, declaration in FORMATS.items())



def _layout_contract(quant_mode: int | None) -> Literal["PA_BBND", "PACKED_LATENT"]:
    if quant_mode == KV_QUANT_BF16:
        return "PA_BBND"
    return "PACKED_LATENT"


def _member_local_pairs(attention: OpAttentionContract) -> Slot[int]:
    if attention.local_pairs.present:
        return attention.local_pairs
    if attention.attention_traffic_plan.present and attention.attention_traffic_plan.value.local_pairs.present:
        return attention.attention_traffic_plan.value.local_pairs
    return attention.attention_score_pairs


def _aggregate_member_matrix_flops(members: Sequence[OpSpec]) -> tuple[DTypeFlops, ...]:
    totals: dict[str, float] = {}
    for member in members:
        for term in member.matrix_flops_typed:
            dtype = term.dtype.value
            if dtype in totals:
                totals[dtype] += term.flops
            else:
                totals[dtype] = term.flops
    return dtype_flop_entries(tuple(sorted(totals.items())))


def _aggregate_member_kernels(members: Sequence[OpSpec]) -> Slot[KernelExecutionDeclarations]:
    all_kernels = tuple(member.execution.kernels.value_or(KernelExecutionDeclarations()) for member in members)
    paired = all(
        kernels.q_lens.present and len(kernels.q_lens.value) == len(member.execution.attention.kv_lens)
        for kernels, member in zip(all_kernels, members, strict=True)
    )
    q_lens = Slot.of(tuple(query for kernels in all_kernels for query in kernels.q_lens.value)) if paired else EMPTY_SLOT
    return Slot.of(replace(all_kernels[0], q_lens=q_lens))


def _aggregate_member_attention(
    members: Sequence[OpSpec], *, active_q: int, sequences: tuple[SequenceLengthPair, ...],
) -> tuple[Slot[int], Slot[AttentionTrafficPlan], Slot[AttentionIndexGeometry], tuple[int, ...], float, float]:
    attentions = tuple(op.execution.attention for op in members)
    pair_slots = tuple(_member_local_pairs(attn) for attn in attentions)
    local_pairs = (
        Slot.of(sum(slot.value for slot in pair_slots))
        if all(slot.present for slot in pair_slots) else EMPTY_SLOT
    )
    plans = tuple(attn.attention_traffic_plan for attn in attentions)
    traffic_plan: Slot[AttentionTrafficPlan] = EMPTY_SLOT
    if all(item.present for item in plans):
        traffic_plan = Slot.of(AttentionTrafficPlan(
            sequences=sequences,
            logical_pairs=Slot.of(sum(item.value.logical_pairs.value for item in plans))
            if all(item.value.logical_pairs.present for item in plans) else EMPTY_SLOT,
            local_pairs=local_pairs,
            query_bytes=Slot.of(sum(item.value.query_bytes.value_or(0.0) for item in plans)),
            output_bytes=Slot.of(sum(item.value.output_bytes.value_or(0.0) for item in plans)),
            cache_read_bytes=Slot.of(sum(item.value.cache_read_bytes.value_or(0.0) for item in plans)),
            score_flops=Slot.of(sum(item.value.score_flops.value_or(0.0) for item in plans)),
        ))
    geometries = tuple(attn.indexed_attention_geometry for attn in attentions)
    indexed_geom: Slot[AttentionIndexGeometry] = EMPTY_SLOT
    if geometries[0].present and all(item.present for item in geometries):
        indexed_geom = Slot.of(replace(
            geometries[0].value,
            query_rows=Slot.of(active_q),
            context_rows=Slot.of(max(item.value.context_rows.value_or(0) for item in geometries)),
            kv_lengths=tuple(length for item in geometries for length in item.value.kv_lengths),
        ))
    kv_lens = tuple(length for attn in attentions for length in attn.kv_lens)
    cert_bytes = sum(attn.cert_kv_hbm_read_bytes.value_or(0.0) for attn in attentions)
    sel_bytes = sum(attn.selection_index_read_bytes.value_or(0.0) for attn in attentions)
    return local_pairs, traffic_plan, indexed_geom, kv_lens, cert_bytes, sel_bytes


def _serialize_manifest_binding(binding: Mapping[str, JsonValue] | ManifestBinding) -> dict[str, JsonValue]:
    if isinstance(binding, ManifestBinding):
        return binding.to_dict()
    return dict(binding)


def _runtime_mapping(value: _RuntimeValue) -> TypeGuard[Mapping[str, _RuntimeValue]]:
    return isinstance(value, Mapping)


def _runtime_items(value: _RuntimeValue) -> Iterable[_RuntimeValue]:
    if isinstance(value, Iterable):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _parse_manifest_binding(item: _RuntimeValue) -> ManifestBinding | None:
    if isinstance(item, ManifestBinding):
        return item
    if not _runtime_mapping(item):
        return None
    record = {key: project_json(value) for key, value in item.items() if value is not None}
    binding: _ManifestBindingInput = {}
    if "mechanism_id" in record:
        binding["mechanism_id"] = record["mechanism_id"]
    if "state" in record:
        binding["state"] = record["state"]
    if "ref" in record:
        binding["ref"] = record["ref"]
    if "lowering_pass_id" in record:
        binding["lowering_pass_id"] = record["lowering_pass_id"]
    if "notes" in record:
        binding["notes"] = record["notes"]
    provenance = record.get("provenance")
    if isinstance(provenance, dict):
        binding["provenance"] = {key: value for key, value in provenance.items() if value is not JsonNull.NULL}
    options = record.get("options")
    if isinstance(options, dict):
        binding["options"] = options
    elif isinstance(options, list):
        pairs = []
        for pair in options:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ModelingError("mqsmla_manifest_binding_invalid_options")
            key, value = pair
            pairs.append((str(key), value))
        binding["options"] = tuple(pairs)
    archs = record.get("archs")
    if isinstance(archs, (list, str, dict)):
        binding["archs"] = archs
    models = record.get("models")
    if isinstance(models, (list, str, dict)):
        binding["models"] = models
    capability_predicates = record.get("capability_predicates")
    if isinstance(capability_predicates, (list, str, dict)):
        binding["capability_predicates"] = capability_predicates
    phase_scope = record.get("phase_scope")
    if isinstance(phase_scope, (list, str, dict)):
        binding["phase_scope"] = phase_scope
    return manifest_binding_from_dict(binding)


def resolve_abi_options(
    runtime_metadata: _RuntimeMetadata | None, *, arch: str | None = None, sku_id: str | None = None,
) -> _AbiOptions:
    rt_meta: dict[str, _RuntimeValue] = dict(runtime_metadata or ()) if runtime_metadata else {}
    soc_arch = str(
        rt_meta.get("soc_arch") or rt_meta.get("arch_family") or arch or "A5"
    ).strip().upper()
    resolved_sku = str(raw_sku).strip().lower() if (raw_sku := rt_meta.get("sku_id") or sku_id) else None
    track_spec = rt_meta.get("abi_track_spec")
    if track_spec is not None and not isinstance(track_spec, StackTrackSpec):
        raise AttributeError(f"'{type(track_spec).__name__}' object has no attribute 'track'")
    report = rt_meta.get("feature_track_report")
    report_map = report if _runtime_mapping(report) else {}
    single_spine = rt_meta.get("single_spine")
    spine_map = single_spine if _runtime_mapping(single_spine) else {}
    explicit_track = (track_spec.track if track_spec is not None else "") or rt_meta.get("abi_pr_track")
    if explicit_track:
        pr_track = str(explicit_track).strip().lower()
    elif rt_meta.get("raw_eager"):
        pr_track = "eager"
    else:
        pr_track = str(
            report_map.get("feature_track")
            or spine_map.get("stack_track")
            or "shipping"
        ).strip().lower()
    raw_bindings = rt_meta.get("abi_manifest_bindings")
    bindings: tuple[ManifestBinding, ...]
    if raw_bindings:
        raw_entries = map(_parse_manifest_binding, _runtime_items(raw_bindings))
        bindings = tuple(binding for binding in raw_entries if binding is not None)
    elif track_spec is not None and track_spec.active_bindings:
        bindings = tuple(track_spec.active_bindings)
    elif pr_track in {"proposed", "target"} and report_map:
        active_ids = {
            str(entry.get("id") or "").strip()
            for entry in _runtime_items(report_map.get("active_mechanisms") or ())
            if _runtime_mapping(entry) and str(entry.get("id") or "").strip()
        }
        parsed = []
        for item in _runtime_items(report_map.get("unmerged_pr_mechanisms") or ()):
            parsed_binding = _parse_manifest_binding(item)
            if parsed_binding is not None and parsed_binding.mechanism_id in active_ids:
                parsed.append(parsed_binding)
        bindings = tuple(parsed)
    else:
        bindings = ()
    return soc_arch, resolved_sku, pr_track, track_spec, bindings


def _abi_options_from_runtime(runtime: Software | None) -> _AbiOptions:
    rt_meta = runtime.metadata if runtime is not None else None
    return resolve_abi_options(rt_meta, arch="")


def _verify_bf16_sparse_mla(
    *, arch: str, sku_id: str | None, track: str, rows: tuple[tuple[int, int], ...],
    heads: int, ratio: int, page_size: int, draft: bool, operands: tuple[TensorGeometry, ...],
    bindings: tuple[ManifestBinding, ...],
) -> tuple[str, DeclarationSource]:
    query = build_mqsmla_abi_query(
        soc_arch=arch, sku_id=sku_id, pr_track=track, quant_mode=KV_QUANT_BF16,
        active_q=sum(q for q, _ in rows), heads=heads, batch=len(rows),
        page_size=page_size, compressed_cache=ratio > 0, topk_present=False,
        model_scope="draft" if draft else "target",
    )
    query = replace(
        query, abi_id=SparseFlashMla, graph_motif="sparse_flash_mla",
        operands=tuple(
            OperandPortSig.create(tensor.port.value, tensor.dtype.value.value, "ND", False,
                                  tensor.shape.value, "dense", (), "none", ())
            for tensor in operands if tensor.port.value in {"q", "ori_kv", "cmp_kv"}
        ),
    )
    registry = resolve_abi_registry()
    verdict = registry.verify(query, manifest_bindings=bindings)
    entry_id = verdict.matched_entry_id
    if not is_abi_admitted(verdict) or not entry_id:
        raise ModelingError(f"sparse_flash_mla_bf16_abi_rejected:{verdict.rejection_reason}")
    entry = next(item for item in registry.lookup(SparseFlashMla, arch) if item.entry_id == entry_id)
    ref = entry.source_ref
    return entry_id, DeclarationSource(
        SparseFlashMla, repository=ref.repository, revision=ref.revision,
        path=ref.relative_path, sha256=ref.source_sha256,
        symbol="torch.ops._C_ascend.npu_sparse_flash_mla",
    )


def lower_attention(
    ops: list[OpSpec], outputs: Sequence[str], *, selection: _LoweringSelection | None,
    views: Sequence[RequestView], plan: LayerPlan, topk_present: bool, prefix: str,
    parallel: ParallelSpec | None = None, runtime: Software | None = None,
) -> list[str]:
    ids = set(outputs)
    members = [op for op in ops if op.op_id in ids]
    tp_degree = max(int((parallel.tp if parallel is not None else SINGLE_KV_HEAD) or SINGLE_KV_HEAD),
                    SINGLE_KV_HEAD)
    heads = plan.num_heads // tp_degree
    rows = tuple((v.q_len, v.context) for v in views)
    active_q = sum(q for q, _ in rows)
    effective_ratio = (plan.compress_ratio if topk_present or plan.owns_long_kv
                       else NO_COMPRESSED_ROWS)
    implementation = str(selection.name if selection is not None else RECIPE)
    if selection is None:
        raise AttributeError("'NoneType' object has no attribute 'options'")
    addressing = str(selection.options.get("addressing", "scalar"))
    if addressing not in VALID_ADDRESSING:
        raise ModelingError("mqsmla_addressing_mode_unsupported")
    dependencies = tuple(dict.fromkeys((dep for op in members for dep in op.deps), False))
    metadata = next((op for op in ops if op.op_id in dependencies
                     and op.execution.attention.cache_representations), None)
    representations = (
        metadata.execution.attention.cache_representations
        if metadata is not None
        else resolve_mqsmla_cache_representations(ops, dependencies)
    )
    anchor = members[0]
    if representations:
        anchor = replace(anchor, execution=replace(anchor.execution, attention=replace(
            anchor.execution.attention,
            cache_representations=representations,
        )))
    quant_mode = declared_quant_mode(anchor)
    if quant_mode is None and not _matches_dsl_formats(anchor):
        raise ModelingError("mqsmla_cache_representation_contract_required")
    topk = plan.index_topk if topk_present else 0
    is_dsl = quant_mode is None
    bf16_sparse = quant_mode == KV_QUANT_BF16
    native_kind = DSL_NATIVE_KIND if is_dsl else NATIVE_KIND
    source_rec = DSL_SOURCE if is_dsl else SOURCE
    api_entry = DSL_NATIVE_KIND if is_dsl else "cann_ops_transformer.ops.mixed_quant_sparse_flash_mla"
    kernel_name = resolve_sparse_mla_kernel_name(runtime, is_bf16_sparse=bf16_sparse)
    soc_arch, sku_id, pr_track, track_spec, bindings = _abi_options_from_runtime(runtime)
    page_size = int((runtime.kv_block_size if runtime is not None else 0) or DEFAULT_PAGE_SIZE)
    abi_verdict = None if bf16_sparse else verify_mqsmla_abi(
        soc_arch=soc_arch,
        sku_id=sku_id,
        quant_mode=quant_mode,
        active_q=active_q,
        heads=heads,
        batch=len(rows),
        compressed_cache=effective_ratio > 0,
        topk_present=bool(topk_present),
        topk=plan.index_topk if topk_present else 0,
        page_size=page_size,
        pr_track=pr_track,
        track_spec=track_spec,
        manifest_bindings=bindings,
    )
    query = (active_q, heads, MQSMLA_HEAD_WIDTH)
    view = AttentionTensorView(
        kind=Slot.of("mixed_quant_shared_kv"),
        query=Slot.of(TensorGeometry(PortName("query"), Slot.of(DTypeCode.BF16), Slot.of(query))),
        output=Slot.of(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(query))),
    )
    source = DeclarationSource(
        native_kind, repository=source_rec["repository"], revision=source_rec["revision"],
        path=source_rec["path"], symbol=source_rec["symbol"], sha256=source_rec["source_sha256"],
    )
    query_input = replace(view.query.value, port=PortName("q"), producer=Slot.of(NodeId(anchor.deps[0])))
    caller_inputs: tuple[TensorGeometry, ...] = (query_input,)
    if metadata is not None:
        caller_inputs += (*metadata.ports.tensor_inputs, TensorGeometry(
            PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of(metadata.local_shape),
            producer=Slot.of(NodeId(metadata.op_id)),
        ))
    else:
        caller_inputs += synthesize_mqsmla_cache_inputs(
            ops, dependencies, views, plan, representations, topk_present=topk_present,
        )
    matched_abi = None
    if bf16_sparse:
        effective_ratio = plan.compress_ratio
        matched_abi, source = _verify_bf16_sparse_mla(
            arch=soc_arch, sku_id=sku_id, track=pr_track, rows=rows, heads=heads,
            ratio=effective_ratio, page_size=page_size, draft=anchor.phase == "draft", bindings=bindings,
            operands=caller_inputs,
        )
        native_kind = SparseFlashMla
        implementation, api_entry = "sparse_flash_mla", source.symbol
    elif abi_verdict is not None and is_abi_admitted(abi_verdict):
        matched_abi = abi_verdict.matched_entry_id
    native = NativeCallDeclaration(
        abi_id=Slot.of(native_kind) if matched_abi else EMPTY_SLOT,
        implementation=Slot.of(implementation), source=Slot.of(source), block_size=Slot.of(page_size),
        batch=Slot.of(len(rows)), query_rows=Slot.of(active_q), native_kinds=(kernel_name,),
        inputs=caller_inputs, outputs=(replace(view.output.value, port=PortName("attn_out")),),
        selection=Slot.of(NativeSelection(
            implementation=implementation, selector_label=native_kind, pass_id="mqsmla_attention",
            selection_evidence=abi_verdict.status if abi_verdict is not None else "admitted_shipping",
            reason=(abi_verdict.rejection_reason or "") if abi_verdict is not None else "",
            submitted_kernels=Slot.of(1),
        )),
    )
    kv_layout = _layout_contract(quant_mode)
    kv_dtype = representations[0].dtype if representations else DTypeCode.BF16
    sequences = tuple(SequenceLengthPair(q, context) for q, context in rows)
    reqs = tuple(dict.fromkeys((req for op in members for req in op.requests), False))
    local_pairs, traffic_plan, indexed_geom, kv_lens, cert_bytes, sel_bytes = _aggregate_member_attention(
        members, active_q=active_q, sequences=sequences,
    )
    selected_slot = Slot.of(plan.window + topk) if topk else EMPTY_SLOT
    attention = replace(
        anchor.execution.attention,
        logical_pairs=Slot.of(sum(op.execution.attention.logical_pairs.value_or(0.0) for op in members)),
        local_pairs=local_pairs,
        attention_score_pairs=EMPTY_SLOT,
        attention_batch=Slot.of(len(members)),
        kv_sweeps=Slot.of(sum(op.execution.attention.kv_sweeps.value_or(0) for op in members)),
        query_rows=Slot.of(active_q), physical_query_rows=Slot.of(active_q),
        heads=Slot.of(heads), head_dim=Slot.of(MQSMLA_HEAD_WIDTH),
        sel_topk=Slot.of(topk), compress_ratio=Slot.of(effective_ratio), page_size=Slot.of(page_size),
        attention_tensor_view=Slot.of(view), kv_layout=Slot.of(op_enums.parse_tensor_layout(kv_layout)),
        sequences=sequences, kv_lens=kv_lens, indexed_attention_geometry=indexed_geom,
        attention_traffic_plan=traffic_plan, cert_kv_hbm_read_bytes=Slot.of(cert_bytes),
        selection_index_read_bytes=Slot.of(sel_bytes) if indexed_geom.present else EMPTY_SLOT,
        attention_contract=Slot.of(NativeAttentionContract(
            abi=SymbolName(native_kind), quant_mode=Slot.of(quant_mode) if quant_mode is not None else EMPTY_SLOT,
            shared_prefix=runtime is not None and runtime.prefix_cache_mode == "shared",
            geometry=AttentionKernelSpec(
                variant="dsa_sparse_mla" if bf16_sparse else "mqsmla_v41",
                phase="draft" if anchor.phase == "draft" else "decode",
                batch_size=len(rows), query_tokens=active_q, num_q_heads=heads,
                head_dim=MQSMLA_HEAD_WIDTH, v_head_dim=MQSMLA_HEAD_WIDTH,
                sequences=tuple((q, q + context) for q, context in rows), window_size=plan.window,
                kv_layout=kv_layout, kv_dtype=kv_dtype,
                mla=Slot.of(MlaParams(
                    kv_lora_rank=plan.kv_lora_rank or MQSMLA_HEAD_WIDTH,
                    q_lora_rank=plan.q_lora_rank,
                    qk_nope_head_dim=plan.qk_nope_head_dim,
                    qk_rope_head_dim=plan.qk_rope_head_dim,
                    v_head_dim=MQSMLA_HEAD_WIDTH,
                    absorbed=False,
                )),
                paged=Slot.of(PagedAttentionParams(
                    page_size=page_size, selected_tokens=selected_slot,
                    ori_bank_tokens=plan.window, cmp_bank_tokens=topk,
                    cmp_ratio=max(1, effective_ratio),
                    is_mqsmla_packed=quant_mode in (KV_QUANT_FP8, KV_QUANT_MXFP8) or is_dsl,
                    precompute_scale_addr=addressing == "precompute",
                )),
            ),
        )),
    )
    lowering = replace(
        anchor.execution.lowering, implementation=Slot.of(implementation),
        kernel=Slot.of(SymbolName(kernel_name)),
        native_kind=Slot.of(SymbolName(native_kind)),
        aclnn_symbol=EMPTY_SLOT if is_dsl else Slot.of(SymbolName(native_kind)), api=Slot.of(api_entry),
        native_call=Slot.of(native), native_source=Slot.of(source), execution_core=Slot.of("mix"),
        abi_id=Slot.of(matched_abi) if matched_abi else EMPTY_SLOT,
    )
    result = replace(
        anchor, op_id=prefix + (".sparse_flash_mla" if bf16_sparse else ".mqsmla"),
        recipe="sparse_flash_mla" if bf16_sparse else RECIPE, requests=reqs, deps=dependencies,
        semantic_shape=query, local_shape=query, padded_shape=query, launch_shape=query,
        flops=sum(op.flops for op in members), matrix_flops_typed=_aggregate_member_matrix_flops(members),
        vector_ops=sum(op.vector_ops for op in members),
        hbm_bytes=sum(op.hbm_bytes for op in members), mte2_bytes=sum(op.mte2_bytes for op in members),
        mte3_bytes=sum(op.mte3_bytes for op in members), source_boundary="kernel",
        execution=replace(
            anchor.execution, attention=attention, lowering=lowering, kernels=_aggregate_member_kernels(members),
        ),
        ports=replace(anchor.ports, request_shapes=tuple(
            RequestShapeRecord(view.request_id, (view.q_len, view.context)) for view in views if view.request_id in reqs
        )),
    )
    ops[:] = [op for op in ops if op.op_id not in ids]
    ops.append(result)
    return [result.op_id]
