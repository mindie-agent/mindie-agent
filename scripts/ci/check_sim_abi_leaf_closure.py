# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Verify that the Sim ABI resolver's executable IDs have physical owners."""

from __future__ import annotations

import ast
import sys
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import replace
from inspect import getsource
from math import prod
from pathlib import Path
from types import ModuleType

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.sim.hub import abi_resolver
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.kernel_spec import bind_triton_profile
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.hub_contracts import LayerQuantBinding, StackBindingPolicy
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    TritonLaunchDeclaration,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL_LEAF
from mindie_agent.sim.prediction.operators.rotary import ROTARY_DESCRIPTOR
from mindie_agent.sim.prediction.operators.rotary.common import ROTARY_MUL_ABI
from mindie_agent.sim.prediction.operators.triton import (
    ATTENTION_TRITON_KERNELS,
    MOE_ROUTING_TRITON_KERNELS,
    RECURRENT_TRITON_KERNELS,
    ROTARY_TRITON_KERNELS,
    TRITON_BUFFER_FEATURE_FLAGS,
    VECTOR_TRITON_KERNELS,
    TritonKernel,
)
from mindie_agent.sim.schema.common import dtype_bytes


def _abi_records(value: object) -> Iterator[abi_resolver._Abi]:
    if isinstance(value, abi_resolver._Abi):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _abi_records(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _abi_records(item)


def _literal_ids(node: ast.expr, namespace: Mapping[str, object]) -> Iterator[str]:
    match node:
        case ast.Constant(value=str() as value) if value:
            yield value
        case ast.Name(id=name):
            value = namespace.get(name)
            if isinstance(value, str):
                yield value
            elif isinstance(value, frozenset):
                yield from (item for item in value if isinstance(item, str))
        case ast.Attribute(value=ast.Name(id=name), attr=attribute) if isinstance(
            module := namespace.get(name), ModuleType
        ):
            value = vars(module).get(attribute)
            if isinstance(value, str):
                yield value
        case ast.IfExp(body=body, orelse=alternative):
            yield from _literal_ids(body, namespace)
            yield from _literal_ids(alternative, namespace)
        case ast.Tuple(elts=items) | ast.List(elts=items):
            for item in items:
                yield from _literal_ids(item, namespace)


def _ast_ids(source: str, namespace: Mapping[str, object]) -> set[str]:
    ids: set[str] = set()
    def visit(scope: ast.AST, inherited: Mapping[str, object]) -> None:
        names = dict(inherited)
        children = list(ast.iter_child_nodes(scope))
        for node in children:
            if isinstance(node, ast.Assign):
                if isinstance(scope, ast.Module):
                    continue
                values = frozenset(_literal_ids(node.value, names))
                for target in node.targets:
                    if values and isinstance(target, ast.Name):
                        names[target.id] = values
        for node in children:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if name in {"_Abi", "ResolvedAbiCapability"} and node.args:
                    ids.update(_literal_ids(node.args[0], names))
                if name in {"_Abi", "ResolvedAbiCapability", "replace"}:
                    for keyword in node.keywords:
                        if keyword.arg in {"implementation", "implementation_id"}:
                            ids.update(_literal_ids(keyword.value, names))
            if isinstance(node, ast.FunctionDef) and node.name == "_candidates":
                for statement in ast.walk(node):
                    if not isinstance(statement, ast.Return) or statement.value is None:
                        continue
                    result = statement.value
                    # The second field is a rejection reason, outside the candidate tuple.
                    if isinstance(result, ast.Tuple) and len(result.elts) == 2:
                        result = result.elts[0]
                    ids.update(_literal_ids(result, names))
            visit(node, names)

    visit(ast.parse(source), namespace)
    return ids


def resolver_implementation_ids() -> frozenset[str]:
    namespace = vars(abi_resolver)
    runtime = {abi.implementation for value in namespace.values() for abi in _abi_records(value)}
    return frozenset(runtime | _ast_ids(getsource(abi_resolver), namespace) | abi_resolver._CATALOG_IMPLEMENTATIONS)


def _tensor(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> PhysicalTensorLayout:
    dtype_code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(dtype_code.value))
    return PhysicalTensorLayout(name, shape, shape, "ND", dtype_code, size, size)


def _profile_operands(kernel: TritonKernel) -> tuple[
    tuple[PhysicalTensorLayout, ...], tuple[PhysicalTensorLayout, ...], LogicalOpAttributes,
]:
    t = _tensor
    q, k = t("query", (3, 4, 64)), t("key", (3, 2, 64))
    cos_sin = t("cos_sin_cache", (3, 64))
    ids, expert_load = t("topk_ids", (17,), "int32"), t("expert_load", (17,), "int32")
    req = t("request_indices", (17,), "int32")
    slot_map = t("idx_mapping_ptr", (3,), "int32")
    history = t("token_ids_ptr", (3, 32), "int32")
    ngram_attrs = LogicalOpAttributes(history_tokens=Slot.of(32), max_n=Slot.of(4), k=Slot.of(3))
    tile = LogicalOpAttributes(block_size=Slot.of(8))
    empty = LogicalOpAttributes()
    match kernel:
        case TritonKernel.ROPE:
            return (q, k, cos_sin), (q, k), empty
        case TritonKernel.SPLIT_QKV | TritonKernel.SPLIT_QKV_SIMT:
            packed = t("qkv", (3, 512))
            return (packed, t("q_weight", (64,)), t("k_weight", (64,)), cos_sin), (q, k, replace(k, name="value")), empty
        case TritonKernel.MAP_EXPERTS:
            return (ids, t("routing_table", (64,), "int32")), (replace(ids, name="physical_ids"),), tile
        case TritonKernel.RECORD_EXPERT_TOKENS:
            return (t("expert_tokens", (17,), "int64"), expert_load), (expert_load,), tile
        case TritonKernel.NGRAM_SCAN:
            return (history, slot_map), (t("scratch_ptr", (3,), "int32"),), ngram_attrs
        case TritonKernel.NGRAM_FINALIZE:
            return (history, slot_map), (t("drafts_ptr", (3, 3), "int32"),), ngram_attrs
        case TritonKernel.SELECTOR_WALK:
            scores = t("scores", (3, 4, 8), "fp32")
            candidates = t("candidates", scores.logical_shape, "int64")
            return (scores, candidates), (t("tokens", (3, 4), "int64"),), LogicalOpAttributes(sample_probabilistic=Slot.of(True))
        case TritonKernel.UPDATE_COMPUTED_TOKENS:
            counter = t("num_computed_tokens", (64,), "int32")
            return (counter, req, replace(req, name="num_scheduled_tokens")), (counter,), tile
        case TritonKernel.WRITE_OUTPUT:
            source = t("source", (3, 4, 64))
            return (source, t("query_ends", (3,), "int64")), (replace(source, name="destination"),), empty
        case TritonKernel.PREPARE_GDN:
            table = t("block_table", (3, 4), "int32")
            lens = t("seq_lens", (3,), "int32")
            return (q, table, lens), (replace(q, name="non_spec_query"),), empty
        case TritonKernel.SPLIT_QKVZBA:
            shapes = (("mixed_qkv", 512), ("z", 128), ("b", 4), ("a", 4))
            return (t("packed_qkvzba", (3, 648)),), tuple(t(role, (3, dim)) for role, dim in shapes), empty
        case TritonKernel.FUSED_MERGE:
            return (t("partial_out", (4, 3, 64)), t("partial_lse", (4, 3), "fp32")), (t("out", (3, 64)),), empty
        case TritonKernel.DCP_LOCAL_SEQ_LENS:
            lens = t("seq_lens", (17,), "int32")
            return (lens,), (replace(lens, name="local_seq_lens"),), tile
        case TritonKernel.PENALTIES:
            logits = t("logits", (3, 4096), "fp32")
            return (logits,), (logits,), empty
        case TritonKernel.PACK_PROMPT_MASK:
            return (replace(req, name="expanded_idx_mapping"),), (t("prompt_bin_mask", (17,), "int32"),), tile
        case TritonKernel.BINCOUNT:
            return (replace(ids, name="all_token_ids"),), (t("output_bin_counts", (64,), "int32"),), tile
        case TritonKernel.PACK_T1_PEER | TritonKernel.PACK_TOKEN_PEER | TritonKernel.PACK_TOKEN_PEER_TILED:
            tokens = 1 if kernel == TritonKernel.PACK_T1_PEER else 4
            heads = 128 if kernel == TritonKernel.PACK_TOKEN_PEER_TILED else 32
            return (
                (t("output_words", (tokens * heads * 2, 256), "int32"), t("lse", (tokens, heads * 2, 1), "fp32")),
                (t("send", (2, tokens * heads * 257), "int32"),), empty,
            )
    raise AssertionError(f"missing Triton witness: {kernel}")


def triton_witness(kernel: TritonKernel) -> tuple[PhysicalKernelOp, LogicalOpNode]:
    """Use the resolver's candidate route even for capture-only catalog symbols."""
    node = LogicalOpNode(kernel, kernel, 0, "decode", (), (), (), (), "")
    policy = StackBindingPolicy("abi-leaf-closure", "decode", "colocated")
    quant = LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default")
    call = abi_resolver._Call(node, "A5", quant, "ND", policy, Slot(), frozenset())
    candidates, _reason = abi_resolver._candidates(call, Slot())
    if tuple(abi.implementation for abi in candidates) != (kernel.value,):
        raise ValueError(f"resolver_did_not_select_triton_candidate:{kernel}")
    abi, = candidates
    binding = ResolvedAbiCapability(abi.implementation, abi.symbol, True, Slot(), abi.launch, "caller", Slot())
    inputs, outputs, attrs = _profile_operands(kernel)
    shape = outputs[0].logical_shape
    op = PhysicalKernelOp(
        (0, 0, 0, kernel), (kernel,), "observed", binding, inputs, outputs,
        VectorNormKernelSpec(variant="triton", rows=prod(shape[:-1]), width=shape[-1]),
        0, Slot(), 0, "eager", (), (), logical_attrs=attrs,
    )
    execution = OpExecutionContract()
    if kernel == TritonKernel.SPLIT_QKVZBA:
        execution = replace(execution, kernels=Slot.of(KernelExecutionDeclarations(
            triton=Slot.of(TritonLaunchDeclaration(q_width=Slot.of(256), k_width=Slot.of(128), v_width=Slot.of(128))),
        )))
    return op, replace(node, logical_attrs=attrs, execution=execution)


def check_closure(registry: DefaultLeafFamilyRegistry) -> tuple[str, ...]:
    issues = []
    if missing := resolver_implementation_ids() - registry.owned_implementation_ids:
        issues.append("unowned resolver implementation IDs: " + ", ".join(sorted(missing)))
    claims = Counter(implementation for descriptor in registry.descriptors()
                     for implementation in descriptor.owned_implementation_ids)
    if duplicates := sorted(implementation for implementation, count in claims.items() if count > 1):
        issues.append("duplicate leaf implementation IDs: " + ", ".join(duplicates))
    if PCP_SPARSE_PREFILL_LEAF not in registry.descriptors():
        issues.append(f"missing default leaf: {PCP_SPARSE_PREFILL_LEAF.family_name}")
    owners = [d for d in registry.descriptors() if ROTARY_MUL_ABI in d.owned_implementation_ids]
    if owners != [ROTARY_DESCRIPTOR]:
        issues.append(f"{ROTARY_MUL_ABI} must be owned by rotary")
    if registry.descriptor_for_family("triton").found:
        issues.append("legacy 'triton' pseudo-family must not be registered")
    expected_triton_owners = (
        ("vector", VECTOR_TRITON_KERNELS),
        ("rotary", ROTARY_TRITON_KERNELS),
        ("moe_routing", MOE_ROUTING_TRITON_KERNELS),
        ("attention", ATTENTION_TRITON_KERNELS),
        ("recurrent", RECURRENT_TRITON_KERNELS),
    )
    expected_family_by_impl: dict[str, str] = {}
    for family, kernels in expected_triton_owners:
        descriptor_lookup = registry.descriptor_for_family(family)
        if not descriptor_lookup.found:
            issues.append(f"missing Triton domain leaf: {family}")
            continue
        descriptor = descriptor_lookup.value
        if not descriptor.declared_feature_flags.issuperset(TRITON_BUFFER_FEATURE_FLAGS):
            issues.append(f"{family}: missing Triton buffer feature flags")
        if not descriptor.supports_periodic_waves:
            issues.append(f"{family}: must support periodic waves for Triton kernels")
        for kernel in kernels:
            expected_family_by_impl[kernel.value] = family
            if kernel.value not in descriptor.owned_implementation_ids:
                issues.append(f"{kernel.value}: must be owned by {family}")
    hw = resolve_hardware_env("a5")
    for implementation in sorted(kernel.value for kernel in TritonKernel):
        try:
            op, attrs = triton_witness(TritonKernel(implementation))
            op = leaf_occurrence(bind_triton_profile(op, attrs), registry)
            descriptor = registry.lookup(op)
            expected_family = expected_family_by_impl[implementation]
            if descriptor.family_name != expected_family:
                issues.append(f"{implementation}: routed to {descriptor.family_name}, expected {expected_family}")
            program = descriptor.kernel.build_program(op, hw)
            if program.family != expected_family:
                issues.append(f"{implementation}: program family {program.family}, expected {expected_family}")
            if (not program.tile_waves or program.total_work.hbm_read_bytes <= 0
                    or program.total_work.hbm_write_bytes <= 0):
                issues.append(f"{implementation}: Triton launch lacks physical read/write waves")
        except ValueError as exc:
            issues.append(f"{implementation}: {exc}")
    return tuple(issues)


def main() -> int:
    try:
        issues = check_closure(DefaultLeafFamilyRegistry())
    except ValueError as exc:
        issues = (str(exc),)
    if issues:
        for issue in issues:
            print(f"sim_abi_leaf_closure: {issue}", file=sys.stderr)
        return 1
    print(f"sim_abi_leaf_closure: PASS ({len(resolver_implementation_ids())} resolver IDs, "
          f"{len(TritonKernel)} Triton programs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
