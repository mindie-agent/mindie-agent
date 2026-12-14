# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared raw cases and probes shared by collective / communication tests.

[Role] Single definition of the small declared-GPU raw case, the explicit
  ``exchange`` collective operator, parsed ``Topology`` builders, the cross-DP
  pairwise cohort case, the HCCL source-expansion case and the joint native
  service case, so collective and caller tests never import ``test_*`` modules.
[Invariants] Every builder returns a fresh mutable raw mapping or immutable
  schema record; no catalog scan, file I/O or device access at construction.
[Timeouts & Locks] Pure in-memory construction; no I/O, sleeps or locks.
[Side-Effect Policy] Side-effect-free; zero global mutation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from itertools import combinations
from typing import Literal

from mindie_agent.sim import target_graphs
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_SHARDING_CONTRACT
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.topology import Topology

from _support.hardware import hardware_case


def case(*, dp=1, tp=1, pp=1, ep=1, prompt=4, output=3, requests=None):
    """Declared ``dp*tp*pp``-rank GPU with one shared 1000 B/ms fabric link."""
    ranks = dp * tp * pp
    return {
        "machine": {
            "name": "declared-gpu", "architecture": "declared", "num_devices": ranks,
            "device": {"memory_bytes": 1024 ** 3, "compute_peaks": {"bf16": 1e9, "fp32": 1e9},
                       "rates": {"memory": 1e9, "vector": 1e9}, "compute_units": 4},
            "links": [{"name": "fabric", "capacity_bytes_per_ms": 1000,
                       "members": list(range(ranks)), "semantics": "shared"}],
        },
        "model": {
            "name": "geometry", "layers": 2, "hidden_size": 32, "num_heads": 4,
            "num_kv_heads": 2, "head_dim": 8, "intermediate_size": 64, "vocab_size": 128,
        },
        "workload": {"requests": requests or [
            {"id": "r", "prompt_tokens": prompt, "output_tokens": output}]},
        "runtime": {"dp": dp, "tp": tp, "pp": pp, "ep": ep, "max_num_batched_tokens": 16},
    }


def exchange(volume, *, family="alltoall", axis="tp", stage=0, sharding=EMPTY_OP_SHARDING_CONTRACT):
    """One explicit collective of ``volume`` per-rank link bytes on ``axis``."""
    sem_kind: Literal["allreduce", "alltoall"] = "allreduce" if family == "allreduce" else "alltoall"
    tensor = TensorSpec("x", (1,), DTypeCode.BF16, 2)
    return LogicalOpNode(
        op_id="exchange",
        semantic_kind=sem_kind,
        layer_idx=0,
        role="prefill",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role=sem_kind,
        semantics=Slot.of(CollectiveSemantics(collective_kind=family, comm_domain=axis, ordered_group_ranks=())),
        sharding=replace(sharding, group_axis=Slot.of(AxisName(axis)), wire_bytes=Slot.of(float(volume))),
        stage=stage,
    )


def topology(raw):
    parsed = parse_case(raw)
    return Topology(parsed.machine, parsed.runtime.parallel)


def per_pair_topology(ranks, *, capacity=1, latency_us=0, framing=None):
    """A complete direct graph so every ordered pair owns one directed link."""
    raw = case(tp=ranks)
    raw["model"].update(num_heads=2 * ranks, num_kv_heads=2)
    raw["machine"]["links"] = [
        {"name": f"p{source}{destination}", "members": [source, destination],
         "semantics": "per_pair", "capacity_bytes_per_ms": capacity,
         "latency_us": latency_us, **(framing or {})}
        for source, destination in combinations(range(ranks), 2)
    ]
    return topology(raw)


def ready_events(engine, delays):
    return {rank: engine.submit(f"ready{rank}", latency=delay)
            for rank, delay in enumerate(delays)}


def cohort_case(count):
    """``count`` DP replicas joined by an EP MoE pairwise per-pair 1 B/ms fabric."""
    raw = case(dp=count, ep=count)
    raw["model"].update(ffn="moe", num_experts=count * 2, top_k=2,
                        moe_intermediate_size=32)
    raw["machine"]["links"][0].update(
        semantics="per_pair", capacity_bytes_per_ms=1)
    raw["runtime"]["kernels"] = {"families": {
        "alltoall": {"kind": "pairwise_collective"},
        "expert_dispatch": {"kind": "pairwise_collective"},
        "expert_combine": {"kind": "pairwise_collective"},
    }}
    return raw


def wire(report):
    """Nonzero serviced link bytes of an execution report."""
    return {key: value for key, value in report["execution"]["serviced"].items()
            if key.startswith("link:") and value}


def declared(expansion="AIV", template="mesh_oneshot", *, ranks=2, blocks=64):
    """TP allreduce case whose HCCL source expansion and template are declared."""
    raw = case(tp=ranks)
    raw["machine"]["device"].update(
        rates={"memory": 1e9, "vector": 1e9, "mte2_aiv": 1e9, "mte2_aic": 1e9, "mte3": 1e9},
        buffers={"ub": 256 * 1024},
        resource_units={"vector": 64, "mte2_aiv": 64, "mte3": 64},
        buffer_units={"ub": 64})
    raw["machine"]["links"][0].update(capacity_bytes_per_ms=1e6, latency_us=5)
    raw["runtime"]["kernels"] = {"hccl": {"allreduce": {
        "expansion": expansion, "template": template,
        **({"block_limit": blocks} if expansion == "AIV" else {})}}}
    return raw


def isolated_calls(raw):
    """Decode body ops with a bound HCCL protocol, deps restricted to the kept set."""
    graphs = target_graphs(raw, phase="decode", tokens=1, context=16, scope="body")
    selected = {}
    for rank, ops in graphs.items():
        keep = [op for op in ops if op.execution.transport.present
                and op.execution.transport.value.collective.present
                and op.execution.transport.value.collective.value.protocol.present]
        ids = {op.op_id for op in keep}
        selected[rank] = tuple(replace(op, deps=tuple(d for d in op.deps if d in ids))
                               for op in keep)
    return selected


def copy_op(work=2000, **changes):
    """Contiguous bf16 copy of ``work`` HBM bytes with implementation ``copy``."""
    tensor = TensorSpec("x", (work // 2,), DTypeCode.BF16, work)
    node = LogicalOpNode(
        op_id="copy",
        semantic_kind="tensor_copy",
        layer_idx=0,
        role="prefill",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="tensor_copy",
        requests=("r",),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                implementation=Slot.of("copy"),
                resource_work=Slot.of(ResourceWorkTerms(hbm_read_bytes=float(work) / 2, hbm_write_bytes=float(work) / 2)),
            ),
        ),
    )
    return replace(node, **changes) if changes else node


def joint_case():
    """One-device case whose copy recipe is served by a joint native queue."""
    rule = {"id": "observed-copy", "match": {"recipe": "copy"},
            "coordinates": {"bytes": {"path": "work.hbm"}},
            "domain": {"bytes": {"min": 1000, "max": 4000}},
            "response": {"fixed_us": 2000},
            "provenance": {"kind": "synthetic_causal_control"},
            "execution": {"kind": "joint_native", "resource": "observed_copy",
                          "reference_rate": 1e9, "native_kernel": "DeclaredNativeCopy"}}
    raw = deepcopy(hardware_case())
    raw.setdefault("runtime", {}).setdefault("kernels", {})["service_regimes"] = [rule]
    device = raw["machine"]["device"]
    device["rates"]["observed_copy"] = 1e9
    device["work_units"] = {"observed_copy": "busy_ns"}
    device["resource_units"] = {"observed_copy": 1}
    return raw
