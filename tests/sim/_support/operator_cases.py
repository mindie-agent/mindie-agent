# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared operator test-case builders replacing cross-test helper imports.

[Role] Centralize reusable raw-case, synthetic-hardware, and Engine-execution
  helpers previously imported across operator, spine, and serving test modules
  so domain tests stay orthogonal under ``TO006`` without cross-test imports.
[Invariants] Pure helper definitions; defines zero ``test_*`` functions, performs
  no host-path or environment mutation, and stays under 600 lines.
[Timeouts & Locks] In-memory builders and bounded fixture JSON reads; no locks.
[Side-Effect Policy] Read-only on repository example fixtures.
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from mindie_agent.sim import operator_costs, target_graphs
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    LayerQuantBinding,
    parse_dtype_code,
    validate_executable_abi,
)
from mindie_agent.sim.ir.domain_types import AbiPinBinding, KernelId, SymbolName
from mindie_agent.sim.ir.hub_contracts import StackBindingPolicy
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, ContextParallelParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.frontend.sparse_mla_builders import (
    IMPLEMENTATION as SPARSE_META_IMPL,
)
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.structure import parse_case

RECIPE_ID = "staged_gqa_decode"
MQSMLA_RECIPE = "aclnn_mixed_quant_sparse_flash_mla"
MQSMLA_FORMATS = {
    "window": {"dtype": "fp8_e4m3", "group_size": 32, "scale_dtype": "bf16"},
    "compressed_kv": {"dtype": "fp4_e2m1", "group_size": 16, "scale_dtype": "bf16"},
}
PAGED_MLA_IMPL = "ascend_paged_mla_decode_arch35"
PAGED_MLA_BUFFERS = {"l1": 516096, "l0a": 65536, "l0b": 65536, "l0c": 262144, "ub": 241920}

REPO_ROOT = Path(__file__).resolve().parents[2]
_PAGED_MLA_CASE = (
    REPO_ROOT
    / "examples/cases/high-concurrency-20261030/kimi-source/"
    "a5_kimi_tp8_e16_bf16_c1_p4k_source.json"
)
_MQSMLA_CASE = (
    REPO_ROOT
    / "examples/cases/high-concurrency-20261030/v41-dp8/"
    "a5_v41_fp8_tp1_dp8_ep8_tpot5ms_c1.json"
)
_INDEXED_QUANT_CASE = (
    REPO_ROOT
    / "examples/cases/high-concurrency-20261030/matrix-extension/"
    "a3_glm53flash_tp16_aclgraph_c32.json"
)


def resolve_attention_abi(hw, family, phase, *, symbol=None):
    """Resolve a sealed catalog entry for a synthetic operator fixture."""
    from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig

    node = LogicalOpNode(family, family, 0, phase, (), (), (), (), "attention")
    snapshot = load_cann_abi_snapshot(hw.soc_arch)
    policy = StackBindingPolicy(
        "operator_fixture", phase, "colocated", caller_pins=(AbiPinBinding(family, KernelId(symbol)),) if symbol else (),
    )
    query = None
    if symbol is not None:
        from mindie_agent.sim.backends.abi_registry import default_abi_registry
        entry = default_abi_registry().lookup(symbol, hw.soc_arch, available_only=False)[0]
        def _sig(token: str) -> OperandPortSig:
            parts = token.split(":")
            role = parts[0] if parts and parts[0] else "x"
            dtype = parts[1] if len(parts) > 1 and parts[1] else "bf16"
            layout = parts[2] if len(parts) > 2 and parts[2] else "ND"
            quant = parts[3] if len(parts) > 3 and parts[3] else "none"
            group = tuple(int(v) for v in parts[4].split("x") if v) if len(parts) > 4 and parts[4] else ()
            scale = parts[5] if len(parts) > 5 and parts[5] else "none"
            if role == "weight_uk":
                shape = (16, 128, 128)
            elif role in {"kv_cache_ref", "kr_cache_ref"}:
                shape = (1, 128, 512 if role == "kv_cache_ref" else 64)
            elif role == "query_out":
                shape = (1, 16, 128)
            else:
                shape = (1, 1024)
            return OperandPortSig.create(role, dtype, layout, False, shape, quant, group, scale, ())
        operands = tuple(_sig(tok) for tok in entry.dtype_tuple[0]) if entry.dtype_tuple else ()
        outputs = tuple(_sig(tok) for tok in entry.allowed_output_tuples[0]) if entry.allowed_output_tuples else ()
        ver = snapshot.cann_version
        query = AbiQueryKey.create(
            soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=symbol, graph_motif=entry.graph_motif,
            model_scope="target", draft_quant_mode="none", pr_track="shipping", operands=operands, outputs=outputs,
            rank_placement="local", world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
            reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False,
            has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0, top_k=0,
            moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False, pcp_size=1,
            kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
            enabled_stack_passes=frozenset(),
            stack_or_cann_version=ver if isinstance(ver, str) else ver.raw_version,
        )
    binding = DefaultAbiCapabilityResolver().resolve_abi(
        logical_op=node, hw=hw, cann_abi_snapshot=snapshot,
        stack_policy=policy, quant_binding=LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "curated_checkpoint"),
        requested_layout="PA_BSND", abi_query=Slot.of(query),
    )
    return validate_executable_abi(binding)


def hardware_case() -> dict:
    """Minimal synthetic 1-device case for mixed-precision and mechanism tests."""
    return {
        "machine": {
            "name": "arbitrary",
            "num_devices": 1,
            "device": {
                "memory_bytes": 1024**3,
                "compute_units": 4,
                "compute_peaks": {"bf16": 2e6, "fp32": 1e6},
                "rates": {"memory": 1e6, "vector": 1e6},
            },
        },
        "model": {
            "name": "geometry",
            "layers": 1,
            "hidden_size": 8,
            "num_heads": 1,
            "num_kv_heads": 1,
            "head_dim": 8,
            "intermediate_size": 16,
            "vocab_size": 16,
        },
        "workload": {"requests": [{"id": "r", "prompt_tokens": 1, "output_tokens": 1}]},
        "runtime": {},
    }


def declared_case(*, dp=1, tp=1, pp=1, ep=1, prompt=4, output=3, requests=None) -> dict:
    """Compact declared-device case shared by MLA and recurrent helpers."""
    ranks = dp * tp * pp
    return {
        "machine": {
            "name": "declared-gpu",
            "architecture": "declared",
            "num_devices": ranks,
            "device": {
                "memory_bytes": 1024**3,
                "compute_peaks": {"bf16": 1e9, "fp32": 1e9},
                "rates": {"memory": 1e9, "vector": 1e9},
                "compute_units": 4,
            },
            "links": [
                {
                    "name": "fabric",
                    "capacity_bytes_per_ms": 1000,
                    "members": list(range(ranks)),
                    "semantics": "shared",
                }
            ],
        },
        "model": {
            "name": "geometry",
            "layers": 2,
            "hidden_size": 32,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "vocab_size": 128,
        },
        "workload": {
            "requests": requests or [{"id": "r", "prompt_tokens": prompt, "output_tokens": output}]
        },
        "runtime": {"dp": dp, "tp": tp, "pp": pp, "ep": ep, "max_num_batched_tokens": 16},
    }


def mla_case() -> dict:
    """Compact analytical MLA decode case for structural and capacity tests."""
    raw = declared_case(prompt=4, output=3)
    raw["model"].update(
        layers=1,
        attention="mla",
        num_kv_heads=1,
        head_dim=48,
        mla={
            "q_lora_rank": 32,
            "kv_lora_rank": 256,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 32,
            "v_head_dim": 16,
        },
    )
    raw["runtime"]["kernels"] = {}
    return raw


def recurrent_case():
    """Single-layer GDN recurrent case derived from ``declared_case``."""
    parsed = parse_case(declared_case())
    layer = replace(
        parsed.model.layer_plans[0],
        attention="gdn",
        linear_key_heads=1,
        linear_value_heads=2,
        linear_heads=2,
        linear_key_head_dim=3,
        linear_head_dim=2,
        conv_kernel=3,
        recurrent_state_dtype="fp32",
    )
    return replace(
        parsed,
        model=replace(parsed.model, layers=1, layer_plans=(layer,)),
        runtime=replace(parsed.runtime, pp_layer_partition=Slot.of((1,))),
    )


def gqa_decode_hardware(*, units: int = 4) -> dict:
    """Synthetic hardware profile for staged GQA decode scheduling tests."""
    return {
        "machine": {
            "name": "synthetic-gqa-decode",
            "num_devices": 1,
            "device": {
                "memory_bytes": 1 << 30,
                "compute_units": units,
                "compute_peaks": {"bf16": 8e12, "fp32": 4e12},
                "rates": {"memory": 1e9, "vector": 1e9, "mte1": 1e9, "mte2": 1e9, "mte3": 1e9},
                "buffers": {
                    "l1": 1 << 20, "l0a": 1 << 18, "l0b": 1 << 18,
                    "l0c": 1 << 19, "ub": 1 << 20,
                },
                "buffer_units": {
                    "l1": units, "l0a": units, "l0b": units, "l0c": units, "ub": 2 * units,
                },
                "resource_units": {
                    "vector": 2 * units, "mte1": units, "mte2": units, "mte3": units,
                },
            },
        },
        "model": {
            "name": "geometry", "layers": 1, "hidden_size": 8,
            "num_heads": 1, "num_kv_heads": 1, "head_dim": 8,
            "intermediate_size": 16, "vocab_size": 16,
        },
        "workload": {"requests": [{"id": "r", "prompt_tokens": 1, "output_tokens": 1}]},
        "runtime": {},
    }


def gqa_decode_op(requests, *, heads=4, kv_heads=2, dim=8, recipe=RECIPE_ID,
                  query_dtype="bf16", kv_dtype="bf16", causal=True, window=0, cp=1):
    """Build a staged GQA decode operator from query and history lengths."""
    requests = tuple(requests)
    tokens = sum(query for query, _ in requests)
    length = max((context + query for query, context in requests), default=0)
    shape = (tokens, length, heads, dim)
    geometry = AttentionKernelSpec(
        variant="gqa_decode", phase="decode", batch_size=len(requests), query_tokens=tokens,
        num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim, v_head_dim=dim,
        sequences=tuple((query, context + query) for query, context in requests),
        query_dtype=parse_dtype_code(query_dtype), kv_dtype=parse_dtype_code(kv_dtype), causal=causal, window_size=window,
        cp=Slot.of(ContextParallelParams(1, cp)) if cp > 1 else Slot(),
    )
    dtype_code = parse_dtype_code(query_dtype)
    tensor = TensorSpec("x", shape, dtype_code, tokens * max(1, length) * heads * dim * 2)
    return LogicalOpNode(
        op_id="gqa_decode",
        semantic_kind="attention",
        layer_idx=0,
        role="decode",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="attention",
        requests=tuple(f"r{index}" for index in range(len(requests))),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(implementation=Slot.of(recipe)),
            attention=OpAttentionContract(attention_contract=Slot.of(NativeAttentionContract(
                SymbolName("aclnnFusedInferAttentionScore"), geometry,
            ))),
        ),
    )


def paged_mla_case(splits: int = 1) -> dict:
    """Load the paged MLA example case with explicit ``kv_splits``."""
    raw = json.loads(_PAGED_MLA_CASE.read_text(encoding="utf-8"))
    raw["runtime"]["kernels"]["lowerings"]["paged_mla_attention"] = {
        "implementation": PAGED_MLA_IMPL,
        "options": {"kv_splits": splits},
    }
    return raw


def paged_mla_attention(raw, batch: int = 1, context: int = 4096):
    """Select the paged MLA operator and layer graph from ``raw``."""
    graph = target_graphs(
        raw, scope="body", phase="decode", tokens=1, sequences=batch, context=context
    )[0]
    return next(o for o in graph if o.recipe == PAGED_MLA_IMPL), graph


def paged_mla_execute(raw, op):
    """Execute one paged MLA op and assert zero pre-input service and drained buffers."""
    row = operator_costs(raw, [op], input_ready_ms=7)["operators"][0]
    assert not row["service_before_input"] and row["live_tasks"] == 0
    assert all(abs(n) < 1e-7 for n in row["remaining_buffers"].values())
    return row


def mqsmla_case():
    """Load the mixed-quant sparse MLA case with explicit cache representations."""
    raw = json.loads(_MQSMLA_CASE.read_text(encoding="utf-8"))
    raw["model"].setdefault("metadata", {})["cache_representations"] = deepcopy(MQSMLA_FORMATS)
    raw["runtime"]["kernels"].setdefault("lowerings", {})["mqsmla_attention"] = MQSMLA_RECIPE
    return parse_case(raw)


def mqsmla_attention(ops, layer: int = 2):
    """Select the bound MQSMLA attention operator at ``layer``."""
    return next(op for op in ops if op.layer == layer and op.recipe == MQSMLA_RECIPE)


def indexed_quant_case(compact: bool = True) -> dict:
    """Load the packed INT8 indexed-attention example case."""
    raw = json.loads(_INDEXED_QUANT_CASE.read_text(encoding="utf-8"))
    raw["model"]["layers"] = 4
    raw["runtime"]["kernels"]["programs"]["indexed_attention"] = {
        "kind": "indexed_attention_packed_int8",
        "scratch_policy": "offchip",
        "compact": compact,
    }
    return raw


def indexed_quant_ops(raw, batch: int = 1, query: int = 1, context: int = 4096):
    """Extract indexed-attention program ops from ``raw``."""
    return [
        op
        for op in target_graphs(
            raw, scope="body", phase="decode", tokens=query, context=context, sequences=batch
        )[0]
        if op.execution.lowering.program_kind.value_or(None) == "indexed_attention"
    ]


def sparse_mla_metadata_raw_case() -> dict:
    """Build the sparse MLA metadata caller case with explicit AI_CPU lowering."""
    return {
        "model": {
            "catalog_key": "glm-5.3",
            "layers": 1,
            "layer_overrides": {"0": {"qk_rope_head_dim": 0}},
        },
        "machine": {"backend": "ascend", "sku": "Ascend950DT_9582", "num_devices": 8},
        "runtime": {
            "tp": 8,
            "kernels": {
                "programs": {
                    "indexed_attention": {
                        "kind": "indexed_attention_pipeline",
                        "scratch_policy": "offchip",
                        "operand_modes": False,
                        "compact": True,
                        "rope0_analytic": True,
                    }
                },
                "lowerings": {
                    "sparse_mla_metadata": {
                        "implementation": SPARSE_META_IMPL,
                        "options": {"layer_groups": [[0]]},
                    }
                },
            },
        },
        "workload": {"requests": [{"id": "r", "prompt_tokens": 1, "output_tokens": 1}]},
    }


__all__ = [
    "Engine",
    "Geometry",
    "LogicalOpNode",
    "PAGED_MLA_BUFFERS",
    "RecipeContext",
    "Resource",
    "declared_case",
    "gqa_decode_hardware",
    "gqa_decode_op",
    "hardware_case",
    "indexed_quant_case",
    "indexed_quant_ops",
    "mla_case",
    "mqsmla_attention",
    "mqsmla_case",
    "paged_mla_attention",
    "paged_mla_case",
    "paged_mla_execute",
    "recurrent_case",
    "resolve_attention_abi",
    "sparse_mla_metadata_raw_case",
]
