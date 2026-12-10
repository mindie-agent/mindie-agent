# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sub-Wave C3a regression tests verifying retired ``declared_work`` / ``OpSpec`` scalar reads."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.cache_abi import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    GdnParams,
    HyperConnKernelSpec,
    KdaParams,
    LeafKernelSpec,
    MhcParams,
    MlaParams,
    MoeRoutingKernelSpec,
    PagedAttentionParams,
    RecurrentKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    EMPTY_LOGICAL_OP_ATTRIBUTES,
    LogicalOpAttributes,
    MatrixEpilogueContract,
)
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.physical_plan import (
    HC_COMBINE,
    HC_COMBINE_FINAL,
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.hyper_connections.leaf import (
    HYPER_CONNECTIONS_DESCRIPTOR,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    LINEAR_ATTENTION_DESCRIPTOR,
)
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import MatrixEpilogue
from mindie_agent.sim.prediction.operators.mla.leaf import (
    MLA_DESCRIPTOR,
    PAIRED_SFA_FLOAT_LEAF,
    PCP_SPARSE_PREFILL,
    PCP_SPARSE_PREFILL_LEAF,
)
from mindie_agent.sim.prediction.operators.moe_routing.leaf import MoeRoutingLeaf
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_EMPTY_WORK = ResourceWorkTerms()
_BOGUS_WORK = ResourceWorkTerms(
    aic_flops=(("bf16", 987_654_321.0),),
    aiv_ops=876_543_210,
    mte2_aiv_bytes=765_432_100.0,
    mte3_bytes=654_321_000.0,
    hbm_read_bytes=543_210_000.0,
    hbm_write_bytes=432_100_000.0,
    hccl_bytes=321_000_000.0,
)


def _port(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(code))
    return TensorPortContract(name, "ND", code, shape, shape, size, size)


def _tensor(tid: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> PhysicalTensorLayout:
    code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(code))
    return PhysicalTensorLayout(tid, shape, shape, "ND", code, size, size)


def _op(
    family: KernelFamily,
    impl: str,
    symbol: str,
    spec: LeafKernelSpec,
    *,
    inputs: tuple[PhysicalTensorLayout, ...] = (),
    outputs: tuple[PhysicalTensorLayout, ...] = (),
    input_ports: tuple[TensorPortContract, ...] = (),
    output_ports: tuple[TensorPortContract, ...] = (),
    logical_attrs: LogicalOpAttributes = EMPTY_LOGICAL_OP_ATTRIBUTES,
    flags: frozenset[str] = frozenset(),
    group: Slot[HcclCommGroup] = EMPTY_SLOT,
    launch: str = "aclnn",
    declared_work: ResourceWorkTerms = _EMPTY_WORK,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(
        impl,
        symbol,
        True,
        EMPTY_SLOT,
        "triton" if launch == "triton" else "aclnn",
        "caller",
        EMPTY_SLOT,
        active_feature_flags=flags,
    )
    return PhysicalKernelOp(
        (0, 0, 0, impl),
        (impl,),
        family,
        abi,
        inputs,
        outputs,
        spec,
        0,
        group,
        0,
        "eager",
        (),
        (),
        declared_work=declared_work,
        input_ports=input_ports,
        output_ports=output_ports,
        logical_attrs=logical_attrs,
    )


def test_hyper_connections_split_sinkhorn_and_aux_ignore_declared_work() -> None:
    hw = resolve_hardware_env(_A3)

    # Split Sinkhorn reads sinkhorn_iters purely from HyperConnKernelSpec.mhc.
    sinkhorn = _op(
        "hyper_connections",
        "hc_sinkhorn",
        "hc_sinkhorn",
        HyperConnKernelSpec(
            variant="mhc_sinkhorn",
            tokens=8,
            hidden_size=256,
            dtype=DTypeCode.BF16,
            mhc=Slot.of(MhcParams(hc_mult=4, n_mix=24, sinkhorn_iters=15)),
        ),
        inputs=(_tensor("mix", (8, 24), DTypeCode.FP32),),
        outputs=(_tensor("out", (8, 24), DTypeCode.FP32),),
        input_ports=(_port("mix", (8, 24), DTypeCode.FP32),),
        output_ports=(_port("out", (8, 24), DTypeCode.FP32),),
    )
    clean_sk = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(sinkhorn, hw)
    mutated_sk = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(replace(sinkhorn, declared_work=_BOGUS_WORK), hw)
    assert clean_sk == mutated_sk
    assert any(stage.stage_id == "sinkhorn_inputs" for stage in clean_sk.stages)
    assert clean_sk.total_work.total_aiv_ops > 0

    aux_cases = (
        _op(
            "hyper_connections",
            cann_symbols.Mean,
            cann_symbols.Mean,
            HyperConnKernelSpec(
                variant="mhc_post_mix",
                tokens=8,
                hidden_size=128,
                dtype=DTypeCode.BF16,
                mhc=Slot.of(MhcParams(hc_mult=4)),
            ),
            inputs=(_tensor("x", (8, 512), DTypeCode.BF16),),
            outputs=(_tensor("y", (8, 128), DTypeCode.BF16),),
            input_ports=(_port("x", (8, 512), DTypeCode.BF16),),
            output_ports=(_port("y", (8, 128), DTypeCode.BF16),),
        ),
        _op(
            "hyper_connections",
            HC_COMBINE,
            HC_COMBINE,
            HyperConnKernelSpec(
                variant="mhc_pre_mix",
                tokens=8,
                hidden_size=128,
                dtype=DTypeCode.BF16,
                mhc=Slot.of(MhcParams(hc_mult=4)),
            ),
            inputs=(_tensor("x", (8, 4, 128), DTypeCode.BF16),),
            outputs=(_tensor("y", (8, 128), DTypeCode.BF16),),
        ),
        _op(
            "hyper_connections",
            HC_COMBINE_FINAL,
            HC_COMBINE_FINAL,
            HyperConnKernelSpec(
                variant="mhc_post_mix",
                tokens=8,
                hidden_size=128,
                dtype=DTypeCode.BF16,
                mhc=Slot.of(MhcParams(hc_mult=4)),
            ),
            inputs=(_tensor("x", (8, 4, 128), DTypeCode.BF16),),
            outputs=(_tensor("y", (8, 128), DTypeCode.BF16),),
        ),
        _op(
            "hyper_connections",
            HC_COMBINE_FINAL,
            HC_COMBINE_FINAL,
            HyperConnKernelSpec(
                variant="mhc_post_mix",
                tokens=8,
                hidden_size=128,
                dtype=DTypeCode.BF16,
                mhc=Slot.of(MhcParams(hc_mult=4)),
            ),
            inputs=(
                _tensor("h", (8, 4, 128), DTypeCode.BF16),
                _tensor("u", (8, 128), DTypeCode.BF16),
                _tensor("g", (8, 4), DTypeCode.BF16),
            ),
            outputs=(_tensor("y", (8, 4, 128), DTypeCode.BF16),),
        ),
        _op(
            "hyper_connections",
            "hc_inv_rms",
            "hc_inv_rms",
            VectorNormKernelSpec(rows=8, width=512, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32),
            inputs=(_tensor("x", (8, 512), DTypeCode.BF16),),
            outputs=(_tensor("r", (8,), DTypeCode.FP32),),
        ),
        _op(
            "hyper_connections",
            "hc_affine",
            "hc_affine",
            VectorNormKernelSpec(rows=8, width=24, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
            inputs=(_tensor("x", (8, 24), DTypeCode.FP32),),
            outputs=(_tensor("y", (8, 24), DTypeCode.FP32),),
        ),
        _op(
            "hyper_connections",
            "_engram_gate_kernel",
            "_engram_gate_kernel",
            VectorNormKernelSpec(rows=32, width=128, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
            inputs=(_tensor("h", (8, 4, 128), DTypeCode.BF16),),
            outputs=(_tensor("y", (8, 4, 128), DTypeCode.BF16),),
        ),
        _op(
            "hyper_connections",
            "_engram_gate_kernel",
            "_engram_gate_kernel",
            VectorNormKernelSpec(rows=8, width=128, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
            inputs=(_tensor("x", (8, 128), DTypeCode.BF16),),
            outputs=(_tensor("y0", (8, 128), DTypeCode.BF16), _tensor("y1", (8, 128), DTypeCode.BF16)),
        ),
    )
    for case_op in aux_cases:
        clean = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(case_op, hw)
        mutated = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(replace(case_op, declared_work=_BOGUS_WORK), hw)
        assert clean == mutated
        assert clean.total_work.total_aiv_ops > 0
        assert clean.total_work.hbm_read_bytes > 0
        assert clean.total_work.hbm_write_bytes > 0

    # 3-input HC_COMBINE_FINAL without an "injection" port name still derives injected combine work.
    injected_final = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(aux_cases[3], hw)
    assert injected_final.total_work.total_aiv_ops == 8 * 128 * 4 * 2
    assert injected_final.total_work.hbm_write_bytes == 8 * 4 * 128 * 2

    # Decode PLE gate: in=(4, 10240), out=(4, 16384) -> hc_hidden=8192, hidden=2048, hc_mult=4.
    ple_decode = _op(
        "hyper_connections",
        "_engram_gate_kernel",
        "_engram_gate_kernel",
        VectorNormKernelSpec(rows=4, width=16384, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
        inputs=(_tensor("kv", (4, 10240), DTypeCode.BF16),),
        outputs=(_tensor("out", (4, 16384), DTypeCode.BF16),),
    )
    dec_clean = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(ple_decode, hw)
    assert dec_clean == HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(replace(ple_decode, declared_work=_BOGUS_WORK), hw)
    assert dec_clean.total_work.hbm_read_bytes == (2 * 4 + 1) * 2048 * 4 * 2
    assert dec_clean.total_work.total_aiv_ops == 4 * 4 * 2048 * 6
    assert dec_clean.total_work.hbm_write_bytes == 2 * 4 * 2048 * 4 * 2

    # Prefill PLE gate: 2 outputs (3D conv_input + 2D gate_residual) must NOT enter 3D Engram branch.
    ple_prefill = _op(
        "hyper_connections",
        "_engram_gate_kernel",
        "_engram_gate_kernel",
        VectorNormKernelSpec(rows=128, width=16384, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
        inputs=(_tensor("kv", (128, 10240), DTypeCode.BF16),),
        outputs=(
            _tensor("conv_input", (2, 64, 8192), DTypeCode.BF16),
            _tensor("gate_residual", (128, 8192), DTypeCode.BF16),
        ),
    )
    pre_clean = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(ple_prefill, hw)
    assert pre_clean == HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(replace(ple_prefill, declared_work=_BOGUS_WORK), hw)
    assert pre_clean.total_work.hbm_read_bytes == (2 * 4 + 1) * 2048 * 128 * 2
    assert pre_clean.total_work.total_aiv_ops == 128 * 4 * 2048 * 6
    assert pre_clean.total_work.hbm_write_bytes == 2 * 4 * 2048 * 128 * 2


def test_linear_attention_standalone_gdn_and_port_backed_transfer_ignore_declared_work() -> None:
    hw = resolve_hardware_env(_A5)
    gdn32 = RecurrentKernelSpec(
        variant="gdn_prefill_chunk32",
        lengths=(128, 128),
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        gdn=Slot.of(GdnParams(16, 16, 48, 128, 128, chunk_size=32, bt=32)),
    )
    gdn64 = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64",
        lengths=(128,),
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        gdn=Slot.of(GdnParams(16, 16, 48, 128, 128, chunk_size=64, bt=64)),
    )
    kda64 = RecurrentKernelSpec(
        variant="kda_chunk_prefill",
        lengths=(128,),
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        kda=Slot.of(KdaParams(48, 48, 128, 128, chunk_size=64)),
    )
    cases = (
        ("gdn_prepare", gdn32, 234_881_024.0, 52_441_088, 12_656_640.0, 2_965_504.0),
        ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", gdn32, 805_306_368.0, 31_457_280, 29_409_280.0, 22_020_096.0),
        ("chunk_fwd_kernel_o", gdn32, 603_979_776.0, 10_616_832, 17_874_944.0, 3_145_728.0),
        ("chunk_scaled_dot_kkt_fwd_kernel", gdn64, 100_663_296.0, 1_572_864, 3_145_728.0, 1_572_864.0),
        ("merge_16x16_to_64x64_inverse_kernel", gdn64, 16_777_216.0, 786_432, 1_572_864.0, 786_432.0),
        (cann_symbols.TriangularSolve, kda64, 12_582_912.0, 100_663_296, 12_582_912.0, 12_582_912.0),
        ("recompute_w_u_fwd_kernel", gdn64, 201_326_592.0, 0, 3_932_160.0, 3_145_728.0),
        ("recompute_w_u_fwd_kernel", kda64, 201_326_592.0, 9_437_184, 7_864_320.0, 6_291_456.0),
        ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", gdn64, 402_653_184.0, 4_730_880, 11_010_048.0, 7_864_320.0),
        ("chunk_fwd_kernel_o", gdn64, 402_653_184.0, 393_216, 11_010_048.0, 1_572_864.0),
    )
    for impl, spec, exp_flops, exp_vec, exp_read, exp_write in cases:
        op = _op("linear_attention", impl, impl, spec)
        clean = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)
        mutated = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(replace(op, declared_work=_BOGUS_WORK), hw)
        assert clean == mutated
        assert clean.total_work.total_aic_flops == exp_flops
        assert clean.total_work.total_aiv_ops == exp_vec
        assert clean.total_work.hbm_read_bytes == exp_read
        assert clean.total_work.mte2_aiv_bytes == exp_read
        assert clean.total_work.hbm_write_bytes == exp_write

    # Port-backed state transfer derives bytes from bound ports and ignores declared_work.
    transfer = _op(
        "linear_attention",
        "_gather_ssm_states_kernel",
        "_gather_ssm_states_kernel",
        VectorNormKernelSpec(),
        input_ports=(_port("src", (4, 128), DTypeCode.FP32),),
        output_ports=(_port("dst", (4, 128), DTypeCode.FP32),),
        launch="triton",
    )
    clean_tx = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(transfer, hw)
    mutated_tx = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(replace(transfer, declared_work=_BOGUS_WORK), hw)
    assert clean_tx == mutated_tx
    assert clean_tx.total_work.hbm_read_bytes == 2048.0
    assert clean_tx.total_work.hbm_write_bytes == 2048.0


def test_matrix_epilogue_ignores_opspec_vector_and_mte2_scalars() -> None:
    quant = OpQuantContract(
        activation_format=Slot.of(DTypeCode.INT8),
        packed_weight_bytes=Slot.of(64 * 128 + 64 * 4),
        matrix_epilogue=Slot.of(MatrixEpilogueContract(16 * 4, 64 * 4, 2.0)),
    )
    op = OpSpec(
        "gemm",
        "gemm",
        "decode",
        0,
        0,
        ("r0",),
        (16, 64, 128),
        (16, 64, 128),
        (16, 64, 128),
        (16, 64, 128),
        recipe="w8a8",
        dtype="bf16",
        vector_ops=0.0,
        mte2_bytes=0.0,
        quant=quant,
    )
    mutated = replace(op, vector_ops=999_999.0, mte2_bytes=888_888.0)
    ep_clean = MatrixEpilogue.from_op(op)
    ep_mutated = MatrixEpilogue.from_op(mutated)
    assert ep_clean == ep_mutated
    assert ep_clean.operands(op) == ep_mutated.operands(mutated) == (16 * 128.0, 64 * 128.0)

    bad_weight = replace(op, quant=replace(quant, packed_weight_bytes=Slot.of(16)))
    with pytest.raises(ModelingError, match="matrix_epilogue_scales_exceed_declared_inputs"):
        ep_clean.operands(bad_weight)


def test_mla_sparse_envelope_and_dcp_ignore_declared_work() -> None:
    hw = resolve_hardware_env(_A3)
    mla_params = MlaParams(
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        absorbed=True,
    )
    sparse_spec = AttentionKernelSpec(
        variant="mla_prefill",
        phase="prefill",
        batch_size=1,
        query_tokens=64,
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=576,
        v_head_dim=512,
        sequences=((64, 128),),
        return_lse=True,
        mla=Slot.of(mla_params),
        paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(32))),
        cp=Slot.of(ContextParallelParams(pcp_degree=2, dcp_degree=2)),
    )
    attrs = LogicalOpAttributes(
        attention_local_pairs=Slot.of(2048),
        selection_index_read_bytes=Slot.of(16_384.0),
    )
    pcp_op = _op(
        "pcp_sparse_mla_prefill",
        PCP_SPARSE_PREFILL,
        PCP_SPARSE_PREFILL,
        sparse_spec,
        input_ports=(_port("sparse_indices", (64, 32), DTypeCode.INT32),),
        output_ports=(_port("out", (64, 16, 512), DTypeCode.BF16),),
        logical_attrs=attrs,
    )
    clean_pcp = PCP_SPARSE_PREFILL_LEAF.kernel.build_program(pcp_op, hw)
    mutated_pcp = PCP_SPARSE_PREFILL_LEAF.kernel.build_program(replace(pcp_op, declared_work=_BOGUS_WORK), hw)
    assert clean_pcp == mutated_pcp
    assert clean_pcp.total_work.total_aic_flops == 2 * 2048 * 16 * (576 + 512)
    assert clean_pcp.total_work.total_aiv_ops == 5 * 2048 * 16

    # paired_sfa_attention_batch (mla_decode, PA_BSND, lse_merge_enabled=False) under DCP=2 & DCP=4:
    # writes 2 FP32 LSE words per (row, head), ignores bogus declared flops/writes, retains DCP-sharded read bytes.
    for dcp_degree in (2, 4):
        paired_batch_spec = replace(
            sparse_spec,
            variant="mla_decode",
            kv_layout="PA_BSND",
            mla=Slot.of(replace(mla_params, lse_merge_enabled=False)),
            cp=Slot.of(ContextParallelParams(pcp_degree=1, dcp_degree=dcp_degree)),
        )
        sharded_read = float(1_234_560 // dcp_degree)
        paired_op = _op(
            "paired_mla_attention_analytic",
            PAIRED_SFA_FLOAT_RECIPE,
            PAIRED_SFA_FLOAT_RECIPE,
            paired_batch_spec,
            output_ports=(_port("out", (64, 16, 512), DTypeCode.BF16),),
            logical_attrs=attrs,
            declared_work=ResourceWorkTerms(
                aic_flops=(("bf16", 999.0),),
                aiv_ops=999,
                hbm_read_bytes=sharded_read,
                hbm_write_bytes=999.0,
            ),
        )
        clean_paired = PAIRED_SFA_FLOAT_LEAF.kernel.build_program(paired_op, hw)
        assert clean_paired.total_work.total_aic_flops == 2 * 2048 * 16 * (576 + 512)
        assert clean_paired.total_work.total_aiv_ops == 5 * 2048 * 16
        assert clean_paired.total_work.hbm_read_bytes == sharded_read
        # Paired SFA batch writes 2 FP32 LSE words per (row, head).
        assert clean_paired.total_work.hbm_write_bytes - clean_pcp.total_work.hbm_write_bytes == 64 * 16 * 4

        # bind_restored_sparse_decode (paged_mla, PACKED_LATENT, lse_merge_enabled=True) writes 1 FP32 LSE word.
        restored_spec = replace(
            sparse_spec,
            variant="paged_mla",
            kv_layout="PACKED_LATENT",
            mla=Slot.of(replace(mla_params, lse_merge_enabled=True)),
            cp=Slot.of(ContextParallelParams(pcp_degree=1, dcp_degree=dcp_degree)),
        )
        restored_op = _op(
            "paired_mla_attention_analytic",
            PAIRED_SFA_FLOAT_RECIPE,
            PAIRED_SFA_FLOAT_RECIPE,
            restored_spec,
            output_ports=(_port("out", (64, 16, 512), DTypeCode.BF16),),
            logical_attrs=attrs,
            declared_work=ResourceWorkTerms(hbm_read_bytes=sharded_read, hbm_write_bytes=999.0),
        )
        clean_restored = PAIRED_SFA_FLOAT_LEAF.kernel.build_program(restored_op, hw)
        assert clean_restored.total_work.hbm_read_bytes == sharded_read
        assert clean_restored.total_work.hbm_write_bytes == clean_pcp.total_work.hbm_write_bytes

    # DCP communication derives payload from query_bytes * (degree - 1), ignoring declared_work.hccl_bytes.
    dcp_spec = AttentionKernelSpec(
        variant="mla_decode",
        phase="decode",
        batch_size=2,
        query_tokens=2,
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=576,
        v_head_dim=512,
        sequences=((1, 128), (1, 128)),
        mla=Slot.of(mla_params),
        cp=Slot.of(ContextParallelParams(pcp_degree=1, dcp_degree=2)),
    )
    assert hw.fabric.present
    dcp_tier = hw.fabric.value.tiers[0].tier
    dcp_group = HcclCommGroup("dcp", (0, 1), "HCCS", fabric_tier=dcp_tier)
    dcp_op = _op(
        "mla",
        "mla_decode",
        cann_symbols.FusedInferAttentionScoreV2,
        dcp_spec,
        flags=frozenset({"universal_dcp_query_gather"}),
        group=Slot.of(dcp_group),
    )
    clean_dcp = MLA_DESCRIPTOR.kernel.build_program(dcp_op, hw)
    mutated_dcp = MLA_DESCRIPTOR.kernel.build_program(replace(dcp_op, declared_work=_BOGUS_WORK), hw)
    assert clean_dcp == mutated_dcp
    assert clean_dcp.total_work.hccl_bytes == 2 * 16 * 576 * 2


def test_moe_routing_topk_ignores_declared_work() -> None:
    hw = resolve_hardware_env(_A3)
    leaf = MoeRoutingLeaf()
    cases = (
        (
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=8, width=16, top_k=1, reduction_extent=48, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("scores", (2, 4, 48), DTypeCode.FP32),),
                output_ports=(_port("values", (2, 4, 16), DTypeCode.FP32), _port("indices", (2, 4, 16), DTypeCode.INT64)),
            ),
            1280,
        ),
        (
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=2, width=1, top_k=1, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("scores", (2, 128), DTypeCode.FP32),),
                output_ports=(_port("out", (2, 1), DTypeCode.FP32),),
                logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("router_group_score_top2")),
            ),
            762,
        ),
        (
            # 3D router_group_score_top2: (tokens=4, groups=8, experts_per_group=32) -> 256 experts total.
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=4, width=8, top_k=2, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("scores", (4, 8, 32), DTypeCode.FP32),),
                output_ports=(_port("out", (4, 8), DTypeCode.FP32),),
                logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("router_group_score_top2")),
            ),
            3 * 4 * (256 - 8),
        ),
        (
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=2, width=1, top_k=1, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("scores", (2, 1), DTypeCode.FP32),),
                output_ports=(_port("out", (2, 1), DTypeCode.FP32),),
                logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("router_group_topk")),
            ),
            4,
        ),
        (
            # DeepSeek-V3/V3.2 router_group_topk: 8 groups -> 4 selected must use group_topk (2 * rows * 8), not group_score.
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=4, width=4, top_k=4, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("group_scores", (4, 8), DTypeCode.FP32),),
                output_ports=(_port("out", (4, 4), DTypeCode.FP32),),
                logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("router_group_topk")),
            ),
            2 * 4 * 8,
        ),
        (
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=2, width=4, top_k=1, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.INT32),
                input_ports=(_port("scores", (2, 128), DTypeCode.FP32),),
                output_ports=(_port("out", (2, 4), DTypeCode.INT32),),
                logical_attrs=LogicalOpAttributes(top_k=Slot.of(4), source_recipe=Slot.of("router_expert_topk")),
            ),
            512,
        ),
        (
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=4, width=8, top_k=4, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("logits", (4, 64), DTypeCode.FP32),),
                output_ports=(_port("values", (4, 8), DTypeCode.FP32), _port("indices", (4, 8), DTypeCode.INT32)),
            ),
            768,
        ),
        (
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                MoeRoutingKernelSpec(tokens=4, num_experts=32, top_k=4, dtype=DTypeCode.FP32),
                input_ports=(_port("logits", (4, 32), DTypeCode.FP32),),
                output_ports=(_port("values", (4, 4), DTypeCode.FP32), _port("indices", (4, 4), DTypeCode.INT64)),
            ),
            128,
        ),
    )
    for op, expected_aiv in cases:
        clean = leaf.build_program(op, hw)
        mutated = leaf.build_program(replace(op, declared_work=_BOGUS_WORK), hw)
        assert clean == mutated
        assert clean.total_work.total_aiv_ops == expected_aiv


def test_sparse_indexer_metadata_write_derived_from_output_ports() -> None:
    hw = resolve_hardware_env(_A5)
    op = _op(
        "sparse_indexer",
        cann_symbols.SparseFlashMlaMetadata,
        cann_symbols.SparseFlashMlaMetadata,
        VectorNormKernelSpec(variant="attention_metadata", rows=0, width=0),
        output_ports=(_port("schedule", (1024,), DTypeCode.INT32),),
        declared_work=ResourceWorkTerms(hbm_read_bytes=72.0, hbm_write_bytes=999_999.0),
    )
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    by_stage = {stage.stage_id: stage.work for stage in program.stages}
    assert by_stage["publish_core_schedule"].hbm_write_bytes == 4096.0
    assert by_stage["read_sequence_lengths"].hbm_read_bytes == 72.0


def test_leaf_hard_line_caps() -> None:
    mla_lines = len((_REPO_ROOT / "mindie_agent/sim/prediction/operators/mla/leaf.py").read_text(encoding="utf-8").splitlines())
    indexer_lines = len((_REPO_ROOT / "mindie_agent/sim/prediction/operators/sparse_indexer/leaf.py").read_text(encoding="utf-8").splitlines())
    assert mla_lines <= 900
    assert indexer_lines <= 1800
