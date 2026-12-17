# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Documented ABI tensor signature verifiers and ideal port bijection checks.

[Role]
  Validate documented CANN / Triton tensor contracts (affine copy, GeLU, TP QK
  norm, sandwich router sampling, shared INT32 SwiGLU accumulator matmul) and
  verify logical/physical port bijection for ideal hardware primitives.
[Invariants]
  Fail-closed signature checks returning ``EMPTY_SLOT`` on any contract mismatch;
  zero legacy recipe-string reads; strictly Layer 3 acyclic.
[Timeouts & Locks]
  Pure in-memory checks; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input nodes, queries, or snapshots.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from enum import StrEnum
from math import prod
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_invocation import L1BackendKind
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_API_BACKEND
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.catalog.speculative_state import record_head_bytes
from mindie_agent.sim.ir.bindings import DeclaredLaunchPort, DeclaredLaunchPortContract
from mindie_agent.sim.ir.hub_contracts import (
    CannAbiSnapshot,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    validate_executable_abi,
)
from mindie_agent.sim.ir.logical_graph import TensorSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.abi import (
    AbiQueryKey,
    OperandPortSig,
    ProbedAbiEntry,
    resolve_l1_backend_kind,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

from .spec_loader import NEG_ABI_ID, SPEC
from .types import (
    ABI_BACKEND_BY_LAUNCH,
    FLOAT16_DTYPES,
    AbiCallContext,
    AbiDescriptor,
    BindingOrigin,
    release_for,
    resolve_abi_registry,
)

VECTOR_LAUNCH_BY_BACKEND: Final[Mapping[str, cann_symbols.AbiLaunchPath]] = MappingProxyType({
    cann_symbols.CANN_API_BACKEND: cann_symbols.CANN_CALL_NAMESPACE,
    "triton": "triton", "triton_ascend": "triton", "torch_npu": "torch_npu",
    "ascend_custom_ops": "ascend_custom_ops", L1BackendKind.CUSTOM_CSRC: "ascend_custom_ops",
    "ascendc": "ascend_custom_ops", "catlass": "ascend_custom_ops",
    "tilelang": "ascend_custom_ops", "tilelang_pto": "ascend_custom_ops",
    "third_party_wheel": "ascend_custom_ops",
})
_SK_P: Final[tuple[tuple[str, ...], tuple[str, ...]]] = (("x",), ("out",))
_SO_P: Final[tuple[tuple[str, ...], tuple[str, ...]]] = (("self",), ("out",))
CHANNEL_REDUCE_CALLS: Final = frozenset({"torch.linalg.vector_norm", "torch_npu.npu_quantize", "torch_npu.npu_anti_quant",})
VECTOR_NATIVE_PORTS: Final[Mapping[str, tuple[tuple[str, ...], tuple[str, ...], str]]] = MappingProxyType({
    "torch.linalg.vector_norm": (*_SK_P, "channel_amax"),
    "torch_npu.npu_quantize": (("x", "scale"), ("out",), "channel_quantize"),
    "torch_npu.npu_anti_quant": (("x", "scale"), ("out",), "channel_anti_quant"),
    cann_symbols.Cast: (("x",), ("y",), "cast"), cann_symbols.Divs: (*_SO_P, "divs"),
    cann_symbols.Clamp: (*_SO_P, "clamp"), NEG_ABI_ID: (*_SO_P, "neg"),
    cann_symbols.Muls: (*_SO_P, "situ_gate_scale"), cann_symbols.ArgMax: (*_SO_P, "markov_argmax"),
    cann_symbols.Sigmoid: (("x",), ("y",), "sigmoid"), cann_symbols.Mul: (("x1", "x2"), ("y",), "mul"),
    cann_symbols.Adds: (("x",), ("y",), "scalar_add"), cann_symbols.NeTensor: (("x1", "x2"), ("out",), "markov_nan_check"),
    cann_symbols.InplaceMaskedFillScalar: (("self", "mask"), ("self",), "router_group_mask"),
    cann_symbols.InplaceIndexCopy: (("var", "indices", "updates"), ("var",), "state_scatter"),
    "_fused_eh_norm_kernel": (("pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr"), ("out_ptr",), "fused_eh_norm"),
    "_indexer_quant_cache_int8_kernel": (("x", "slots", "key_cache", "scale_cache"), ("key_cache", "scale_cache"), "indexer_quant_cache"),
    "TensorMove": (*_SK_P, "tensor_move"),
    **{
        f"sk_{k}_{d}": (*_SK_P, m)
        for d in ("dav_2201", "dav_3510")
        for k, m in (
            ("scope_kernel_begin", "sk_scope_begin"),
            ("placeholder_kernel", "sk_placeholder"),
            ("scope_kernel_end", "sk_scope_end"),
        )},})

_MIN_SOURCE_CANN = parse_cann_version("9.3.0")
_QK_STATISTICS_PER_ROW = 2
_RANK_2D = 2
_RANK_3D = 3
_ARITY_3 = 3
_ARITY_4 = 4


class _VectorAdmission(StrEnum):
    SHIPPING = "admitted_shipping"


def bind_verified_vector(
    query: AbiQueryKey, snap: CannAbiSnapshot, hw: ResolvedHardwareEnv,
    *, grouped_symbol: str, grouped_implementation: str,
) -> ResolvedAbiCapability:
    """Require a shipping row from this snapshot and a known launch path."""
    reg = resolve_abi_registry()
    admitted = frozenset(r.entry_id for r in snap.entries if query.abi_id in {r.abi_id, r.symbol_or_kernel})
    provs = frozenset(hw.runtime_env.value.installed_providers) if hw.runtime_env.present else frozenset()
    verdict = reg.verify(query, entry_ids=admitted, installed_providers=provs)
    row = next((c for c in reg.lookup(query.abi_id, hw.soc_arch) if c.entry_id == verdict.matched_entry_id and c.entry_id in admitted), None)
    if row is None or verdict.status != _VectorAdmission.SHIPPING.value:
        raise ModelingError(f"vector_native_abi_unavailable:{query.abi_id}:{verdict.rejection_reason}")
    src = row.source_ref
    grouped = row.symbol_or_kernel == grouped_symbol
    impl = grouped_implementation if grouped else "ssa_vector"
    if row.backend_kind not in VECTOR_LAUNCH_BY_BACKEND:
        raise ModelingError(f"vector_native_backend_unavailable:{query.abi_id}:{row.backend_kind}")
    return ResolvedAbiCapability(impl, row.symbol_or_kernel, True, EMPTY_SLOT,
        VECTOR_LAUNCH_BY_BACKEND[row.backend_kind], "caller", EMPTY_SLOT,
        upstream_source_ref=f"{src.repository}@{src.revision}:{src.relative_path}", abi_id=row.abi_id,
        abi_verification_basis=row.verification_basis(release_for(snap)).value, device_kernel_expansion=row.device_kernel_expansion,
        l1_backend=resolve_l1_backend_kind(row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=row.symbol_or_kernel),
        declared_launch_ports=EMPTY_SLOT if grouped else row.launch_ports,
    )


def affine_copy_binding(
    abi: AbiDescriptor, query_binding: Slot[AbiQueryKey], snapshot: CannAbiSnapshot, origin: BindingOrigin,
) -> Slot[ResolvedAbiCapability]:
    """Admit a materialization using its documented CANN tensor signature."""
    if not query_binding.present or not snapshot.entries:
        return EMPTY_SLOT
    query = query_binding.value
    signature = lookup_abi_signature(name=abi.symbol)
    if signature is None or len(query.operands) != 1 or len(query.outputs) != 1 or query.soc_arch != snapshot.soc_arch:
        return EMPTY_SLOT
    src, tgt = query.operands[0], query.outputs[0]
    if (src.dtype != tgt.dtype or src.scale_dtype != "none" or tgt.scale_dtype != "none"
            or src.layout != "ND" or tgt.layout != "ND" or prod(tgt.shape) > prod(src.shape)):
        return EMPTY_SLOT
    if abi == SPEC.desc("affine_contiguous") and prod(tgt.shape) != prod(src.shape):
        return EMPTY_SLOT
    kernel = "Slice" if abi == SPEC.desc("affine_slice") else "ContiguousTensorMove"
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        abi.implementation, abi.symbol, True, EMPTY_SLOT, abi.launch, origin, EMPTY_SLOT,
        upstream_source_ref=signature.notes, abi_id=signature.abi_id,
        abi_verification_basis="range_inferred_shipping", device_kernel_expansion=(kernel,),
        l1_backend=resolve_l1_backend_kind(CANN_API_BACKEND),
    )))


def gelu_binding(
    query_binding: Slot[AbiQueryKey], snapshot: CannAbiSnapshot, origin: BindingOrigin, *, text_geglu: bool,
) -> Slot[ResolvedAbiCapability]:
    """Admit the documented CANN GeLU tensor contract."""
    query = query_binding.value if query_binding.present else None
    if (query is None or len(query.operands) != 1 or len(query.outputs) != 1
            or query.soc_arch != snapshot.soc_arch or not snapshot.entries or release_for(snapshot) < _MIN_SOURCE_CANN):
        return Slot()
    op_in, out = query.operands[0], query.outputs[0]
    dtypes = FLOAT16_DTYPES if text_geglu else FLOAT16_DTYPES | {"fp32"}
    if (op_in.dtype not in dtypes or op_in.dtype != out.dtype or op_in.layout != "ND" or out.layout != "ND"
            or op_in.shape != out.shape or len(op_in.shape) != _RANK_2D or min(op_in.shape) <= 0 or op_in.scale_dtype != "none"):
        return Slot()
    gelu = SPEC.desc("gelu")
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        gelu.implementation, gelu.symbol, True, Slot(), gelu.launch, origin, Slot(),
        upstream_source_ref=gelu.source, abi_id=gelu.symbol, abi_verification_basis="range_inferred_shipping",
        device_kernel_expansion=("GeluV2" if snapshot.soc_arch == "A5" else "Gelu",),
        l1_backend=resolve_l1_backend_kind(CANN_API_BACKEND),
    )))


def _tp_qk_norm_signature(abi: AbiDescriptor, query: AbiQueryKey) -> bool:
    inputs, outputs = query.operands, query.outputs
    if abi == SPEC.desc("qk_stats") and len(inputs) == 1 and len(outputs) == _ARITY_4:
        packed, = inputs
        stats, q, k, v = outputs
        return (
            (q.role, k.role, v.role) == ("query", "key", "value")
            and packed.dtype == q.dtype == k.dtype == v.dtype and q.dtype in FLOAT16_DTYPES
            and len(q.shape) == len(k.shape) == len(v.shape) == _RANK_3D
            and q.shape[0] == k.shape[0] == v.shape[0] and q.shape[-1] == k.shape[-1] and k.shape == v.shape
            and packed.shape == (q.shape[0], sum(prod(p.shape[1:]) for p in (q, k, v)))
            and stats.dtype == "fp32" and stats.shape == (q.shape[0], _QK_STATISTICS_PER_ROW)
        )
    if abi == SPEC.desc("qk_apply") and len(inputs) == _ARITY_3 and len(outputs) == _RANK_2D:
        q, k, stats = inputs
        return (
            (q.role, k.role) == ("query", "key") and q.dtype == k.dtype and q.dtype in FLOAT16_DTYPES
            and len(q.shape) == len(k.shape) == _RANK_3D
            and q.shape[0] == k.shape[0] and q.shape[-1] == k.shape[-1]
            and 0 < query.qk_rope_head_dim <= q.shape[-1] and query.qk_rope_head_dim % _RANK_2D == 0
            and stats.dtype == "fp32" and stats.shape == (q.shape[0], _QK_STATISTICS_PER_ROW)
            and outputs == (q, k)
        )
    return False


_RouterCheck = Callable[[OperandPortSig, tuple[tuple[str, tuple[int, ...]], ...]], bool]


def _reduce_sum_sig(out: OperandPortSig, ins: tuple[tuple[str, tuple[int, ...]], ...]) -> bool:
    if len(ins) != 1:
        return False
    in_dt, in_sh = ins[0]
    if out.dtype in {"int32", "int64"}:
        if in_dt != out.dtype:
            return False
        if len(out.shape) == _RANK_2D and len(in_sh) == _RANK_3D and (in_sh[0], in_sh[2]) == out.shape:
            return True
        return len(out.shape) == 1 and len(in_sh) == _RANK_2D and (out.shape[0] == in_sh[0] or out.shape[0] == in_sh[1])
    return out.dtype == "fp32" and out.shape == (out.shape[0], 1) and in_dt == "fp32" and len(in_sh) == _RANK_2D and in_sh[0] == out.shape[0]


def _histogram_sig(out: OperandPortSig, ins: tuple[tuple[str, tuple[int, ...]], ...]) -> bool:
    return (
        len(ins) == 1
        and ins[0][0] in {"int32", "int64", "fp16", "bf16", "fp32"}
        and out.dtype == "int64"
        and len(out.shape) in {1, _RANK_2D}
    )


def _repeat_interleave_sig(out: OperandPortSig, ins: tuple[tuple[str, tuple[int, ...]], ...]) -> bool:
    return (
        len(ins) in {1, _RANK_2D}
        and ins[-1][0] in {"int32", "int64"}
        and out.dtype in {"int32", "int64"}
        and len(out.shape) == 1
    )


_ROUTER_SIG_CHECKS: Mapping[str, _RouterCheck] = MappingProxyType({
    "SoftmaxV2": lambda out, ins: len(out.shape) == _RANK_2D and out.dtype == "fp32" and ins == (("fp32", out.shape),),
    "OneHot": lambda out, ins: len(out.shape) == _RANK_3D and out.dtype == "int64" and ins == (("int64", out.shape[:-1]), ("int64", (1,)), ("int64", (1,))),
    "ReduceSum": _reduce_sum_sig,
    "HistogramV2": _histogram_sig,
    "RepeatInterleave": _repeat_interleave_sig,
    "Greater": lambda out, ins: out.shape == (out.shape[0], 1) and out.dtype == "bool" and ins == (("fp32", out.shape),),
    "SelectV2": lambda out, ins: out.shape == (out.shape[0], 1) and out.dtype == "fp32" and ins == (("bool", out.shape), ("fp32", out.shape), ("fp32", (1,))),
    "Index": lambda out, ins: len(out.shape) == _RANK_2D and out.dtype == "bf16" and ins == (("int64", out.shape),),
})
_ALLTOALLV_META_KINDS = frozenset({"HistogramV2", "RepeatInterleave"})


def kda_commit_binding(
    call: AbiCallContext, query: AbiQueryKey, snapshot: CannAbiSnapshot, origin: BindingOrigin,
) -> Slot[ResolvedAbiCapability]:
    """Check the pinned KDA replay caller, independently of the older BF16 correction probe."""
    declarations = call.op.execution.kernels
    if (not declarations.present or not declarations.value.recurrent.present
            or query.soc_arch != snapshot.soc_arch or query.rank_placement != "local" or query.world_size != 1):
        return EMPTY_SLOT
    spec = declarations.value.recurrent.value
    if (query.abi_id not in {"_commit_kda_state_kernel", "recover_ssm", "recover_ssm_commit"}
            or spec.variant != "recover_ssm_commit" or not spec.kda.present or not spec.recover_ssm.present
            or not spec.lengths or spec.recover_ssm.value.num_layers <= 0):
        return EMPTY_SLOT
    kda, batch = spec.kda.value, len(spec.lengths)
    shape = (batch, kda.heads, kda.dv, kda.dk)
    proposals = call.op.execution.speculation.draft_proposal_tokens
    params = spec.recover_ssm.value
    if (params.record_dtype.value != "fp32" or params.kg_dtype != spec.dtype
            or params.record_bytes_per_token != kda.heads * record_head_bytes(kda.dk, kda.dv, spec.dtype.value)
            or params.max_num_seqs < batch):
        return EMPTY_SLOT
    accepted = params.accepted_lengths
    proposals = call.op.execution.speculation.draft_proposal_tokens
    if not accepted.present or len(accepted.value) != batch:
        return EMPTY_SLOT
    if proposals.present:
        if proposals.value <= 0 or any(
            not 0 <= kept <= length <= 1 + proposals.value
            for kept, length in zip(accepted.value, spec.lengths, strict=True)
        ):
            return EMPTY_SLOT
    elif any(not 0 <= kept <= length for kept, length in zip(accepted.value, spec.lengths, strict=True)):
        return EMPTY_SLOT
    active = sum(kept > 0 for kept in accepted.value)
    count = params.num_layers
    grouped_state = (active, count, kda.heads, kda.dv, kda.dk)
    grouped_records = (sum(accepted.value), count, kda.heads)
    first_role = query.operands[0].role if query.operands else ""
    grouped_inputs = (
        (first_role if first_role in {"state", "x"} else "state", "fp32", grouped_state),
        ("correction_cache", "bf16", (*grouped_records, kda.dv, 2)),
        ("kg_cache", spec.dtype.value, (*grouped_records, 2, kda.dk)),
        ("state_indices", "int32", (batch,)),
        ("commit_lens", "int32", (batch,)),
        ("final_state_indices", "int32", (batch,)),
    )
    valid_io = (
        tuple((p.role, p.dtype, p.shape) for p in query.operands) == grouped_inputs
        and tuple((p.role, p.dtype, p.shape) for p in query.outputs) == (("state_out", "fp32", grouped_state),)
    )
    if not valid_io and proposals.present:
        records = (batch, kda.heads, 1 + proposals.value)
        inputs = (
            ("state", "fp32", shape),
            ("correction_cache", "fp32", (*records, kda.dv)),
            ("kg_cache", spec.dtype.value, (*records, 2 * kda.dk)),
            ("state_indices", "int32", (batch,)),
            ("commit_lens", "int32", (batch,)),
            ("final_state_indices", "int32", (batch,)),
        )
        valid_io = (
            tuple((p.role, p.dtype, p.shape) for p in query.operands) == inputs
            and tuple((p.role, p.dtype, p.shape) for p in query.outputs) == (("state_out", "fp32", shape),)
        )
    if (spec.dtype.value not in FLOAT16_DTYPES or spec.state_dtype.value != "fp32"
            or not valid_io
            or any(p.layout != "ND" or p.transposed or p.scale_dtype != "none" or min(p.shape) <= 0
                   or p.quant_mode not in {"none", "dense"} for p in (*query.operands, *query.outputs))):
        return EMPTY_SLOT
    symbol = "_commit_kda_state_kernel"
    replay = SPEC.desc("triton_recover_ssm_commit")
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        replay.implementation, symbol, True, EMPTY_SLOT, replay.launch, origin, EMPTY_SLOT,
        upstream_source_ref=f"{replay.source}:924-949",
        abi_id=symbol, abi_verification_basis="caller_unverified", device_kernel_expansion=(symbol,),
        l1_backend=resolve_l1_backend_kind(ABI_BACKEND_BY_LAUNCH["triton"], symbol=symbol),
    )))


def source_vector_binding(
    abi: AbiDescriptor, call: AbiCallContext, query_binding: Slot[AbiQueryKey], snapshot: CannAbiSnapshot,
) -> Slot[ResolvedAbiCapability]:
    """Admit documented Triton TP QK norm, AllToAllV metadata, or router sampling signatures."""
    if not query_binding.present or not snapshot.entries or release_for(snapshot) < _MIN_SOURCE_CANN:
        return EMPTY_SLOT
    query = query_binding.value
    if (query.soc_arch != snapshot.soc_arch or query.rank_placement != "local" or query.world_size != 1
            or any(p.layout != "ND" or p.transposed or p.scale_dtype != "none"
                   or p.quant_mode not in {"none", "dense"} or not p.shape or min(p.shape) <= 0
                   for p in (*query.operands, *query.outputs))):
        return EMPTY_SLOT
    triton = abi.launch == "triton"
    if triton:
        if not _tp_qk_norm_signature(abi, query):
            return EMPTY_SLOT
    else:
        check = _ROUTER_SIG_CHECKS.get(call.native_kind)
        int_reduce = call.native_kind == "ReduceSum" and bool(query.outputs) and query.outputs[0].dtype in {"int32", "int64"}
        arch_ok = snapshot.soc_arch in {"A3", "A5"} or (
            snapshot.soc_arch == "A2" and (call.native_kind in _ALLTOALLV_META_KINDS or int_reduce)
        )
        if not arch_ok or len(query.outputs) != 1 or check is None:
            return EMPTY_SLOT
        if not check(query.outputs[0], tuple((p.dtype, p.shape) for p in query.operands)):
            return EMPTY_SLOT
    return Slot.of(validate_executable_abi(ResolvedAbiCapability(
        abi.implementation, abi.symbol, True, EMPTY_SLOT, abi.launch, "auto_default", EMPTY_SLOT,
        upstream_source_ref=abi.source, abi_id=abi.symbol,
        abi_verification_basis="caller_unverified" if triton else "range_inferred_shipping",
        device_kernel_expansion=(call.native_kind,),
        l1_backend=resolve_l1_backend_kind(ABI_BACKEND_BY_LAUNCH[abi.launch], symbol=abi.symbol),
    )))


def shared_swiglu_signature(query: AbiQueryKey) -> bool:
    if len(query.operands) != _ARITY_3 or len(query.outputs) != _RANK_2D or query.has_bias or len(query.operands[0].shape) != _RANK_2D:
        return False
    acc, wt_sc, row_sc = query.operands
    out, sc = query.outputs
    rows, cols = acc.shape
    return (
        rows > 0 and cols > 0 and cols % _RANK_2D == 0 and acc.dtype == "int32" and out.dtype == "int8"
        and wt_sc.role == "weight_scale" and row_sc.role == sc.role == "activation_scales"
        and wt_sc.dtype == row_sc.dtype == sc.dtype == "fp32"
        and wt_sc.shape == (cols,) and row_sc.shape == sc.shape == (rows,) and out.shape == (rows, cols // _RANK_2D)
        and all(p.layout == "ND" and not p.transposed for p in (*query.operands, *query.outputs))
    )


def shared_int32_matmul(
    query: AbiQueryKey, snapshot: CannAbiSnapshot, rows: tuple[ProbedAbiEntry, ...], origin: BindingOrigin,
) -> Slot[ResolvedAbiCapability]:
    """Bind the documented INT32 tuple against snapshot evidence for the V5 entry."""
    quant_mm = SPEC.desc("quant_matrix")
    if (len(query.operands) != _ARITY_3 or len(query.outputs) != 1 or query.has_bias
            or query.abi_id != quant_mm.symbol or query.soc_arch != snapshot.soc_arch
            or query.rank_placement != "local" or query.world_size != 1 or query.activation_kind != "none"):
        return EMPTY_SLOT
    act, wt, sc = query.operands
    out, = query.outputs
    if ((act.role, wt.role, sc.role, out.role) != ("x1", "x2", "x2_scale", "y")
            or act.dtype != "int8" or wt.dtype != "int8" or out.dtype != "int32"
            or act.layout != "ND" or wt.layout not in {"ND", "FRACTAL_NZ"} or out.layout != "ND"
            or sc.dtype not in {"bf16", "fp32"} or sc.layout != "ND" or act.transposed or sc.transposed or out.transposed
            or any(p.scale_dtype != "none" or p.scale_shape for p in (*query.operands, out))
            or len(act.shape) != _RANK_2D or len(wt.shape) != _RANK_2D or len(out.shape) != _RANK_2D
            or min(*act.shape, *wt.shape, *out.shape) <= 0):
        return EMPTY_SLOT
    tokens, k_dim = act.shape
    cols, wt_k = wt.shape if wt.transposed else (wt.shape[1], wt.shape[0])
    if wt_k != k_dim or out.shape != (tokens, cols) or sc.shape != (cols,):
        return EMPTY_SLOT
    ref = f"matmul/quant_batch_matmul_v4/docs/{cann_symbols.QuantMatmulV5}_en.md"
    documented = tuple(r for r in rows if r.source_ref.relative_path == ref)
    if len(documented) != 1:
        return EMPTY_SLOT
    return Slot.of(validate_executable_abi(replace(
        quant_mm.binding(origin, EMPTY_SLOT, snapshot, documented[0]), abi_id=query.abi_id,
        declared_launch_ports=Slot.of(DeclaredLaunchPortContract(
            (DeclaredLaunchPort("x1", "", "ND", "@0"), DeclaredLaunchPort("x2", "", "FRACTAL_NZ", "@weight"),
             DeclaredLaunchPort("scale", "", "ND", "@scale")),
            (DeclaredLaunchPort("y", "", "ND", "@0"),),
        )),
    )))


def ideal_ports_match(logical: tuple[TensorSpec, ...], physical: tuple[OperandPortSig, ...] | None) -> bool:
    roles = {p.name for p in logical}
    if len(roles) != len(logical) or "" in roles or any(not p.dtype or p.logical_bytes < 0 or any(d < 0 for d in p.shape) for p in logical):
        return False
    if physical is None:
        return True
    return len(physical) == len(logical) and {
        (p.name, canonical_format(p.dtype), p.shape) for p in logical
    } == {(p.role, canonical_format(p.dtype), p.shape) for p in physical}
