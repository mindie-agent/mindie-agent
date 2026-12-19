# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regressions for Sub-Wave C3b ports cleanup and typed-first collective geometry."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.ops import _comm_logical
from mindie_agent.sim.hub.lowering import contraction_operands
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_enums import ScaleFormat, parse_scale_format
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpMemoryContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.sharding import (
    ports_geometry,
    ports_projection,
    sequence_parallel,
)
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from scripts.ci.sim._arch_governance_ratchet import _scan_ag023, _scan_ag025
from tests.sim.prediction._helpers import compose_pred_case, evaluate_pred_step

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_RANKS_4 = 4
_RANKS_2 = 2
_ROWS_8 = 8
_ROWS_16 = 16
_ROWS_32 = 32
_ROWS_64 = 64
_WIDTH_64 = 64
_WIDTH_128 = 128
_HIDDEN_3584 = 3584
_HIDDEN_4096 = 4096
_HIDDEN_5120 = 5120
_SCALE_GROUPS_64 = 64
_SCALE_GROUPS_112 = 112
_SCALE_GROUPS_128 = 128
_SCALE_PACK_2 = 2
_BF16_BYTES = 2
_FP32_BYTES = 4
_INT32_BYTES = 4
_FP8_BYTES = 1
_MRS_DIR_BYTES_32_5120_TP4 = (_RANKS_4 - 1) * _ROWS_8 * _HIDDEN_5120 * _BF16_BYTES
_RETIRED_DEAD_SYMBOLS = frozenset({
    "_combine_mx_reshard_actions",
    "_OrderedMoeRoute",
    "_token_route_from_op",
    "_WeightBaseByte",
    "_WeightVersion",
    "_COMPOSITE_MX_PAYLOAD_BITS",
    "_WEIGHT_ID_KEYS",
    "_MX_GROUP_SIZE",
})


def test_fusion_ports_shim_deleted_and_callers_import_schema_operators() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    shim_path = repo_root / "mindie_agent/sim/prediction/fusion/ports.py"
    assert not shim_path.exists()
    for rel_path in (
        "mindie_agent/sim/prediction/collectives/port_geometry.py",
        "mindie_agent/sim/prediction/collectives/reshard_projection.py",
        "mindie_agent/sim/prediction/sharding/ports_geometry.py",
        "mindie_agent/sim/prediction/sharding/ports_projection.py",
    ):
        source = (repo_root / rel_path).read_text(encoding="utf-8")
        assert "fusion.ports" not in source


def test_dead_ports_geometry_deleted_and_hygiene_zero() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for rel in (
        "mindie_agent/sim/prediction/collectives/port_geometry.py",
        "mindie_agent/sim/prediction/collectives/reshard_projection.py",
        "mindie_agent/sim/prediction/sharding/ports_geometry.py",
        "mindie_agent/sim/prediction/sharding/ports_projection.py",
    ):
        ports_path = repo_root / rel
        ports_tree = ast.parse(ports_path.read_text(encoding="utf-8"))
        defined = {
            node.name
            for node in ports_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        assigned = {
            target.id
            for node in ports_tree.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        } | {
            node.target.id
            for node in ports_tree.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        assert not (_RETIRED_DEAD_SYMBOLS & (defined | assigned))
    assert not (_RETIRED_DEAD_SYMBOLS & set(vars(ports_geometry)))
    assert not (_RETIRED_DEAD_SYMBOLS & set(vars(ports_projection)))

    ag023_hits = _scan_ag023(repo_root)
    assert ag023_hits == []
    shapes, opspecs = _scan_ag025(repo_root)
    shape_counts = Counter(item.path.as_posix() for item in shapes)
    op_counts = Counter(item.path.as_posix() for item in opspecs)
    for rel in (
        "mindie_agent/sim/prediction/collectives/port_geometry.py",
        "mindie_agent/sim/prediction/collectives/reshard_projection.py",
        "mindie_agent/sim/prediction/sharding/ports_geometry.py",
        "mindie_agent/sim/prediction/sharding/ports_projection.py",
    ):
        assert (shape_counts[rel], op_counts[rel]) == (0, 0)


def test_typed_geometry_collective_reshard_without_legacy_input_output_shape() -> None:
    parallel_local = ParallelSpec(tp=1, dp=_RANKS_4, ep=_RANKS_4)

    # 1. Local-TP vocab collectives (allgather, reduce_scatter, alltoall) with typed ports only.
    ag_typed = _comm_logical(
        op_id="embedding_vocab_gather", deps=("embedding_pad",), stage=0, layer=-1, requests=("req",),
        family="allgather", phase="decode", dtype="int32",
        shape=(_ROWS_32, 1),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("local_tp")), comm_group_size=Slot.of(_RANKS_4),
            local_tp_applied=Slot.of(True),
        ),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT32), Slot.of((_ROWS_8, 1))),),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((_ROWS_32, 1))),),
        ),
    )
    assert ports_geometry._resolve_collective_shape_logical(ag_typed, _RANKS_4) == (_ROWS_32, 1)
    assert ports_geometry._resolve_allgather_shard_dim_logical(ag_typed, (_ROWS_32, 1)) == 0
    ag_action = ports_projection._reshard_for_collective_node_logical(ag_typed, parallel_local)
    assert ag_action is not None
    assert (ag_action.kind, ag_action.axis, ag_action.group_width) == ("allgather", "local_tp", _RANKS_4)
    assert ag_action.directional_bytes_per_rank == (_RANKS_4 - 1) * _ROWS_8 * _INT32_BYTES

    rs_typed = _comm_logical(
        op_id="embedding_vocab_scatter", deps=("embedding",), stage=0, layer=-1, requests=("req",),
        family="reduce_scatter", phase="decode", dtype="bf16",
        shape=(_ROWS_8, _WIDTH_64),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("local_tp")), comm_group_size=Slot.of(_RANKS_4),
            local_tp_applied=Slot.of(True),
        ),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_32, _WIDTH_64))),),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_8, _WIDTH_64))),),
        ),
    )
    assert ports_geometry._resolve_collective_shape_logical(rs_typed, _RANKS_4) == (_ROWS_32, _WIDTH_64)
    rs_action = ports_projection._reshard_for_collective_node_logical(rs_typed, parallel_local)
    assert rs_action is not None
    assert (rs_action.kind, rs_action.axis, rs_action.group_width) == ("reduce_scatter", "local_tp", _RANKS_4)
    assert rs_action.directional_bytes_per_rank == (_RANKS_4 - 1) * _ROWS_8 * _WIDTH_64 * _BF16_BYTES

    a2a_no_flag = _comm_logical(
        op_id="logits_vocab_gather", deps=("logits",), stage=0, layer=-1, requests=("req",),
        family="alltoall", phase="decode", dtype="bf16",
        shape=(_ROWS_8, _RANKS_4 * _WIDTH_128),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("local_tp")), comm_group_size=Slot.of(_RANKS_4),
        ),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_32, _WIDTH_128))),),
            tensor_outputs=(
                TensorGeometry(
                    PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_8, _RANKS_4 * _WIDTH_128)),
                ),
            ),
        ),
    )
    assert ports_geometry._resolve_collective_shape_logical(a2a_no_flag, _RANKS_4) == (
        _ROWS_32, _RANKS_4 * _WIDTH_128,
    )
    a2a_action = ports_projection._reshard_for_collective_node_logical(a2a_no_flag, parallel_local)
    assert a2a_action is not None
    assert (a2a_action.kind, a2a_action.axis, a2a_action.group_width) == ("alltoall", "local_tp", _RANKS_4)
    assert a2a_action.directional_bytes_per_rank == (_RANKS_4 - 1) * _ROWS_8 * _WIDTH_128 * _BF16_BYTES

    # 2. PCP KV allgather with typed ports only.
    pcp_typed = _comm_logical(
        op_id="s0.l0.kv_gather", deps=("s0.l0.rope",), stage=0, layer=0, requests=("req",),
        family="allgather", phase="prefill", dtype="bf16",
        shape=(_ROWS_64 * _RANKS_2, _WIDTH_128),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pcp")), comm_axis=Slot.of(AxisName("pcp")),
            comm_group_size=Slot.of(_RANKS_2),
        ),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_64, _WIDTH_128))),),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_64 * _RANKS_2, _WIDTH_128))),),
        ),
    )
    assert ports_geometry._resolve_collective_shape_logical(pcp_typed, _RANKS_2) == (_ROWS_64 * _RANKS_2, _WIDTH_128)
    assert ports_geometry._resolve_allgather_shard_dim_logical(pcp_typed, (_ROWS_64 * _RANKS_2, _WIDTH_128)) == 0
    pcp_action = ports_projection._reshard_for_collective_node_logical(
        pcp_typed, ParallelSpec(tp=_RANKS_2, pcp=_RANKS_2),
    )
    assert pcp_action is not None
    assert (pcp_action.kind, pcp_action.axis, pcp_action.group_width) == ("allgather", "pcp", _RANKS_2)
    assert pcp_action.directional_bytes_per_rank == _ROWS_64 * _WIDTH_128 * _BF16_BYTES

    # 3. Column-sharded allgather resolves shard dim=1 purely from typed tensor_inputs/tensor_outputs.
    col_ag = _comm_logical(
        op_id="s0.l0.typed_col_gather", deps=("s0.l0.src",), stage=0, layer=0, requests=("req",),
        family="allgather", phase="decode", dtype="bf16",
        shape=(_ROWS_8, _RANKS_4 * _WIDTH_64),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(_RANKS_4)),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_8, _WIDTH_64))),),
            tensor_outputs=(
                TensorGeometry(
                    PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_8, _RANKS_4 * _WIDTH_64)),
                ),
            ),
        ),
    )
    assert ports_geometry._resolve_allgather_shard_dim_logical(col_ag, (_ROWS_8, _RANKS_4 * _WIDTH_64)) == 1

    # 4. Padded output_layout.storage_shape takes precedence over logical view shape for wire transport.
    padded_ag = _comm_logical(
        op_id="s0.l0.padded_gather", deps=("s0.l0.src",), stage=0, layer=0, requests=("req",),
        family="allgather", phase="decode", dtype="bf16",
        shape=(_ROWS_32, _WIDTH_128),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(_RANKS_2)),
        ports=OpPortContract(
            output_layout=Slot.of(
                TensorLayoutDeclaration(
                    shape=Slot.of((_ROWS_8, _WIDTH_64)),
                    storage_shape=Slot.of((_ROWS_32, _WIDTH_128)),
                )
            ),
        ),
    )
    assert ports_geometry._resolve_collective_shape_logical(padded_ag, _RANKS_2) == (_ROWS_32, _WIDTH_128)

    # 5. matmul_reduce_scatter resolves (M, N) (not activation (M, K) from tensor_inputs[0]).
    mrs = _comm_logical(
        op_id="s0.l0.mc2_mrs", deps=("s0.l0.act",), stage=0, layer=0, requests=("req",),
        family="matmul_reduce_scatter", phase="decode", dtype="bf16",
        shape=(_ROWS_32, _HIDDEN_5120, _HIDDEN_3584),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(_RANKS_4)),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_32, _HIDDEN_3584))),),
            tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((_ROWS_8, _HIDDEN_5120))),
            ),
        ),
    )
    assert ports_geometry._resolve_collective_shape_logical(mrs, _RANKS_4) == (_ROWS_32, _HIDDEN_5120)
    mrs_action = ports_projection._reshard_for_collective_node_logical(mrs, ParallelSpec(tp=_RANKS_4))
    assert mrs_action is not None
    assert mrs_action.directional_bytes_per_rank == _MRS_DIR_BYTES_32_5120_TP4

    # Post-scatter output fallback scales dim 0 by width when neither input_shape nor 3D shape is set.
    mrs_out_only = replace(mrs, logical_outputs=())
    assert ports_geometry._resolve_collective_shape_logical(mrs_out_only, _RANKS_4) == (_ROWS_32, _HIDDEN_5120)
    mrs_out_action = ports_projection._reshard_for_collective_node_logical(mrs_out_only, ParallelSpec(tp=_RANKS_4))
    assert mrs_out_action is not None
    assert mrs_out_action.directional_bytes_per_rank == _MRS_DIR_BYTES_32_5120_TP4


def test_explicit_ssa_scale_ports_and_l0_quant_format_reshard() -> None:
    parallel_tp4 = ParallelSpec(tp=_RANKS_4)

    # 1. Explicit SSA pair-packed E8M0 scale port drives L0 QuantFormatSpec directly (including steps).
    ssa_mxfp8_ag = _comm_logical(
        op_id="s0.l0.ssa_mxfp8_ag", deps=("s0.l0.quant",), stage=0, layer=0, requests=("req",),
        family="allgather", phase="decode", dtype="fp8_e4m3",
        shape=(_ROWS_32, _HIDDEN_4096),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(_RANKS_4)),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(PortName("x"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((_ROWS_8, _HIDDEN_4096))),
                TensorGeometry(
                    PortName("scales"), Slot.of(DTypeCode.FP8_E8M0),
                    Slot.of((_ROWS_8, _SCALE_GROUPS_64, _SCALE_PACK_2)),
                ),
            ),
            tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((_ROWS_32, _HIDDEN_4096))),
                TensorGeometry(
                    PortName("scales"), Slot.of(DTypeCode.FP8_E8M0),
                    Slot.of((_ROWS_32, _SCALE_GROUPS_64, _SCALE_PACK_2)),
                ),
            ),
        ),
    )
    ssa_action = ports_projection._reshard_for_collective_node_logical(ssa_mxfp8_ag, parallel_tp4)
    assert ssa_action is not None
    expected_mxfp8_dir = (_RANKS_4 - 1) * _ROWS_8 * (_HIDDEN_4096 * _FP8_BYTES + _SCALE_GROUPS_128)
    assert ssa_action.directional_bytes_per_rank == expected_mxfp8_dir
    assert ssa_action.steps
    assert all(edge.scale_bytes > 0 for step in ssa_action.steps for edge in step.directed_transfers)

    # 2. Explicit SSA per-row FP32 scale port drives exact payload + FP32 row scale bytes.
    ssa_w8a8_rs = _comm_logical(
        op_id="s0.l0.ssa_w8a8_rs", deps=("s0.l0.quant",), stage=0, layer=0, requests=("req",),
        family="reduce_scatter", phase="decode", dtype="int8",
        shape=(_ROWS_8, _HIDDEN_4096),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(_RANKS_4)),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((_ROWS_32, _HIDDEN_4096))),
                TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((_ROWS_32,))),
            ),
            tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT8), Slot.of((_ROWS_8, _HIDDEN_4096))),
                TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((_ROWS_8,))),
            ),
        ),
    )
    w8a8_action = ports_projection._reshard_for_collective_node_logical(ssa_w8a8_rs, parallel_tp4)
    assert w8a8_action is not None
    assert w8a8_action.directional_bytes_per_rank == (_RANKS_4 - 1) * _ROWS_8 * (_HIDDEN_4096 + _FP32_BYTES)

    # 3. Composite mxfp8 / mxfp4 collectives route via L0 QuantFormatSpec and match SP bytes exactly.
    sp_plan = sequence_parallel.SequenceParallelPlan(
        implementation="vllm_ascend", tokens_global=_ROWS_32, tokens_local=_ROWS_8,
        cohort_tokens=_ROWS_32, source_partitions=1, tp=_RANKS_4, ep=1, dp=1,
        phases=("decode",), source=(), assumptions=(), padding="none", input_rows=_ROWS_32,
    )
    for dt in ("mxfp8", "mxfp4"):
        for family in ("allgather", "reduce_scatter"):
            _, expected_wire = sequence_parallel._collective_bytes(
                sp_plan, _ROWS_32, _HIDDEN_4096, dt, collective=family, op_id=f"sp_{dt}_{family}",
            )
            sp_node = (
                sequence_parallel.allgather_logical(
                    plan=sp_plan, op_id=f"sp_{dt}_ag", deps=("src",), stage=0, layer=0,
                    requests=("req",), phase="decode", width=_HIDDEN_4096, dtype=dt,
                )
                if family == "allgather"
                else sequence_parallel.reduce_scatter_logical(
                    plan=sp_plan, op_id=f"sp_{dt}_rs", deps=("src",), stage=0, layer=0,
                    requests=("req",), phase="decode", width=_HIDDEN_4096, dtype=dt,
                )
            )
            action = ports_projection._reshard_for_collective_node_logical(sp_node, parallel_tp4)
            assert action is not None
            assert action.directional_bytes_per_rank == expected_wire
            assert action.steps


def test_ep_payload_spec_prefers_explicit_ssa_scale_ports_and_typed_scale_shape() -> None:
    # 1. Standalone scale-only SSA TensorGeometry resolves without recipe/payload_kind string sniff.
    scale_only = _comm_logical(
        op_id="s0.l0.ssa_scale_ep", deps=("s0.l0.q",), stage=0, layer=0, requests=("req",),
        family="alltoall", phase="decode", dtype="bf16",
        shape=(_ROWS_16, _SCALE_GROUPS_128),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(
                    PortName("activation_scales"), Slot.of(DTypeCode.FP8_E8M0),
                    Slot.of((_ROWS_16, _SCALE_GROUPS_64, _SCALE_PACK_2)),
                ),
            ),
        ),
    )
    assert ports_projection._resolve_ep_payload_spec_logical(
        scale_only, shape=(_ROWS_16, _SCALE_GROUPS_128), is_combine=False,
    ) == (float(_FP8_BYTES), _SCALE_GROUPS_128, 0.0, 0, 0)

    # 2. Paired SSA (output + activation_scales) resolves without row_bytes back-solving.
    paired_ep = _comm_logical(
        op_id="s0.l0.paired_ep", deps=("s0.l0.q",), stage=0, layer=0, requests=("req",),
        family="mc2_protocol", phase="decode", dtype="bf16",
        shape=(_ROWS_8, _HIDDEN_3584),
        ports=OpPortContract(
            tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT8), Slot.of((_ROWS_64, _HIDDEN_3584))),
                TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((_ROWS_64,))),
            ),
        ),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(_RANKS_4)),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                peer_counts=Slot.of((
                    (0, 1, 1, 1),
                    (1, 0, 1, 1),
                    (1, 1, 0, 1),
                    (1, 1, 1, 0),
                )),
                peer_rank=Slot.of(0),
            ),
        ),
    )
    assert ports_projection._resolve_ep_payload_spec_logical(
        paired_ep, shape=(_ROWS_8, _HIDDEN_3584), is_combine=False,
    ) == (float(_FP8_BYTES), _HIDDEN_3584, float(_FP32_BYTES), 1, 0)
    ep_action = ports_projection.project_ep_exchange_action_logical(paired_ep, ParallelSpec(ep=_RANKS_4), source_rank=0)
    assert ep_action.directional_bytes_per_rank == (_RANKS_4 - 1) * (_HIDDEN_3584 + _FP32_BYTES)

    # 3. Typed quant.activation_scale_shape resolves without needing row_bytes arithmetic.
    typed_scale_ep = _comm_logical(
        op_id="s0.l0.typed_scale_ep", deps=("s0.l0.q",), stage=0, layer=0, requests=("req",),
        family="mc2_protocol", phase="decode", dtype="bf16",
        shape=(_ROWS_32, _HIDDEN_4096),
        quant_contract=OpQuantContract(
            payload_dtype=Slot.of(DTypeCode.FP8_E4M3),
            scale_dtype=Slot.of(DTypeCode.FP8_E8M0),
            activation_scale_shape=Slot.of((_ROWS_32, _SCALE_GROUPS_64, _SCALE_PACK_2)),
        ),
        execution=OpExecutionContract(memory=OpMemoryContract()),
    )
    assert ports_projection._resolve_ep_payload_spec_logical(
        typed_scale_ep, shape=(_ROWS_32, _HIDDEN_4096), is_combine=False,
    ) == (float(_FP8_BYTES), _HIDDEN_4096, float(_FP8_BYTES), _SCALE_GROUPS_128, 0)

    # 4. Every ScaleFormat literal normalizes cleanly without raising unsupported_dtype in dtype_bytes().
    scale_formats: tuple[ScaleFormat, ...] = (*DTypeCode, "none")
    for scale_fmt in scale_formats:
        resolved = ports_geometry._scale_dtype_text(OpQuantContract(activation_scale_format=Slot.of(scale_fmt)))
        if scale_fmt == "none":
            assert resolved == ""
        elif scale_fmt is DTypeCode.HF32:
            assert resolved == "hf32"
        else:
            assert dtype_bytes(resolved) > 0.0
    assert (
        ports_geometry._scale_dtype_text(
            OpQuantContract(activation_scale_format=Slot.of(parse_scale_format("ue8m0"))),
        )
        == "fp8_e8m0"
    )
    fmt_tokens: tuple[ScaleFormat, ...] = ("none", DTypeCode.FP8_E8M0)
    for fmt_token in fmt_tokens:
        fmt_ep = replace(
            typed_scale_ep,
            quant=OpQuantContract(
                payload_dtype=Slot.of(DTypeCode.FP8_E4M3),
                activation_scale_format=Slot.of(fmt_token),
                activation_scale_shape=Slot.of((_ROWS_32, _SCALE_GROUPS_64, _SCALE_PACK_2)),
            ),
        )
        assert ports_projection._resolve_ep_payload_spec_logical(
            fmt_ep, shape=(_ROWS_32, _HIDDEN_4096), is_combine=False,
        ) == (float(_FP8_BYTES), _HIDDEN_4096, float(_FP8_BYTES), _SCALE_GROUPS_128, 0)

    # 5. Mixed node with tensor_inputs=(x, scales) and tensor_outputs=(scales,) is NOT misclassified as scale-only.
    mixed_ep = _comm_logical(
        op_id="s0.l0.mixed_ep", deps=("s0.l0.q",), stage=0, layer=0, requests=("req",),
        family="alltoall", phase="decode", dtype="fp8_e4m3",
        shape=(_ROWS_8, _HIDDEN_3584),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(PortName("x"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((_ROWS_8, _HIDDEN_3584))),
                TensorGeometry(PortName("scales"), Slot.of(DTypeCode.FP8_E8M0), Slot.of((_ROWS_8, _SCALE_GROUPS_112))),
            ),
            tensor_outputs=(
                TensorGeometry(PortName("scales"), Slot.of(DTypeCode.FP8_E8M0), Slot.of((_ROWS_8, _SCALE_GROUPS_112))),
            ),
        ),
    )
    assert ports_projection._resolve_ep_payload_spec_logical(
        mixed_ep, shape=(_ROWS_8, _HIDDEN_3584), is_combine=False,
    ) == (float(_FP8_BYTES), _HIDDEN_3584, float(_FP8_BYTES), _SCALE_GROUPS_112, 0)


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("model", "sku", "kind"), [
    ("glm-5.3-flash", _A5, "local_tp_mxfp8"),
    ("kimi-k3.1-pro-w4a8-mxfp", _A5, "dcp2_c8kv"),
    ("kimi-k3.1", _A3, "dspark"),
])
def test_live_glm53_and_k31_models_compile_evaluate_and_project_reshards(
    model: str,
    sku: str,
    kind: str,
) -> None:
    if kind == "local_tp_mxfp8":
        case = compose_pred_case(model, sku, options={
            "admission_mode": _PROBE, "layers": 4, "dp": _RANKS_4, "tp": 1, "ep": _RANKS_4,
            "quant": "w8a8_mxfp8", "scoped_tp_config": {"embedding_tp": _RANKS_4, "lmhead_tp": _RANKS_4},
        })
        step = StepRequest("decode", 1, 512, _RANKS_4, scope="model", admission_mode=_PROBE)
    elif kind == "dcp2_c8kv":
        case = compose_pred_case(model, sku, options={
            "admission_mode": _PROBE, "layers": 4, "tp": _RANKS_2, "dp": 1, "ep": _RANKS_2, "dcp": _RANKS_2,
            "kv_cache_dtype": "fp8", "indexer_kv_dtype": "fp8",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "none",
        })
        step = StepRequest("decode", 1, 1024, _RANKS_4, scope="model", admission_mode=_PROBE)
    else:
        case = compose_pred_case(model, sku, options={
            "admission_mode": _PROBE, "layers": 4, "tp": _RANKS_4, "ep": _RANKS_4, "quant": "bf16",
            "graph_capture_mode": "none", "spec_method": "dspark",
            "mtp_proposal_tokens": 6, "mtp_acceptance_length": 4.0,
        })
        step = StepRequest("decode", 1, 1024, 1, scope="model", admission_mode=_PROBE)
    result = evaluate_pred_step(case, step)
    inv = result.invocation
    plan = result.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    evaluated = result.evaluated_origin
    assert evaluated.summary.step_span_ns > 0.0
    rank0_nodes = inv.logical_graph.nodes_by_rank[0][1]
    actions = ports_projection.project_rank_reshard_actions_logical(rank0_nodes, parallel=case.runtime.parallel)
    assert actions
    assert plan.semantic_regions
    contraction_nodes = tuple(
        node for node in rank0_nodes
        if all(geom.dtype.present for geom in node.ports.tensor_outputs)
    )
    assert contraction_operands.bind_contraction_operands_logical(contraction_nodes)
