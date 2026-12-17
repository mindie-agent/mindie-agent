# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sub-Wave C3a regression tests verifying retired ``declared_work`` / legacy operator scalar reads."""

from __future__ import annotations

from dataclasses import fields, replace
from math import prod
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.cache_abi import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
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
    SparseIndexerKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    EMPTY_LOGICAL_OP_ATTRIBUTES,
    LogicalOpAttributes,
    MatrixEpilogueContract,
)
from mindie_agent.sim.ir.op_enums import AccessDirection, KernelFamily
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.physical_plan import (
    HC_COMBINE,
    HC_COMBINE_FINAL,
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalPort,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    GBSA_ABI,
)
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
from mindie_agent.sim.prediction.operators.recurrent.leaf import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_REPO_ROOT = Path(__file__).resolve().parents[3]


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
    assert all(f.name != "declared_work" for f in fields(PhysicalKernelOp))
    clean_sk = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(sinkhorn, hw)
    assert any(stage.stage_id == "sinkhorn_inputs" for stage in clean_sk.stages)
    assert clean_sk.total_work.total_aiv_ops > 0
    assert clean_sk.total_work.hbm_read_bytes > 0
    assert clean_sk.total_work.hbm_write_bytes > 0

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
        assert clean.stages
        assert clean.total_work.total_aiv_ops > 0
        assert clean.total_work.hbm_read_bytes > 0
        assert clean.total_work.hbm_write_bytes > 0

    # 3-input HC_COMBINE_FINAL without an "injection" port name still derives injected combine work.
    injected_final = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(aux_cases[3], hw)
    assert injected_final.total_work.total_aiv_ops == 8 * 128 * 4 * 2
    assert injected_final.total_work.hbm_write_bytes == 8 * 4 * 128 * 2
    assert injected_final.total_work.hbm_read_bytes > 0

    _assert_ple_gate_work(hw)


def _assert_ple_gate_work(hw: ResolvedHardwareEnv) -> None:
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
    assert dec_clean.stages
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
    assert pre_clean.stages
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
    # FLA 64: wy_fast casts A, K, V, beta and W/U, then scales by beta and exp(g).
    # chunk_delta_h decays the state, forms the value residual and exports h and v_new.
    # chunk_o performs the safe exponential, causal selection and scaled sum.
    rows, chunks = 128 * 48, 2 * 48
    wy_ops = rows * (64 + 4 * 128 + 1 + 3 * 128 + 1)
    state_ops = rows * (4 + 5 * 128) + chunks * (1 + 3 * 128 * 128)
    output_ops = rows * (64 * 8 + 5 * 128 + 1)
    cases = (
        ("gdn_prepare", gdn32, 234_881_024.0, 52_441_088, 7_340_032.0, 5_316_608.0, 2_965_504.0),
        ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", gdn32, 805_306_368.0, 31_457_280, 19_922_944.0, 9_486_336.0, 22_020_096.0),
        ("chunk_fwd_kernel_o", gdn32, 603_979_776.0, 10_616_832, 17_825_792.0, 49_152.0, 3_145_728.0),
        ("chunk_scaled_dot_kkt_fwd_kernel", gdn64, 100_663_296.0, 1_572_864, 1_572_864.0, 36_864.0, 1_572_864.0),
        ("merge_16x16_to_64x64_inverse_kernel", gdn64, 16_777_216.0, 786_432, 1_572_864.0, 0.0, 786_432.0),
        (cann_symbols.TriangularSolve, kda64, 12_582_912.0, 100_663_296, 12_582_912.0, 0.0, 12_582_912.0),
        ("recompute_w_u_fwd_kernel", gdn64, 201_326_592.0, wy_ops, 3_932_160.0, 36_864.0, 3_145_728.0),
        ("recompute_w_u_fwd_kernel", kda64, 201_326_592.0, 9_437_184, 7_864_320.0, 0.0, 6_291_456.0),
        ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", gdn64, 402_653_184.0, state_ops, 4_718_592.0, 3_170_304.0, 7_864_320.0),
        ("chunk_fwd_kernel_o", gdn64, 402_653_184.0, output_ops, 7_864_320.0, 24_576.0, 1_572_864.0),
    )
    for impl, spec, exp_flops, exp_vec, exp_aic_read, exp_aiv_read, exp_write in cases:
        op = _op("linear_attention", impl, impl, spec)
        clean = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)
        assert clean.total_work.total_aic_flops == exp_flops
        assert clean.total_work.total_aiv_ops == exp_vec
        assert clean.total_work.mte2_aic_bytes == exp_aic_read
        assert clean.total_work.mte2_aiv_bytes == exp_aiv_read
        assert clean.total_work.hbm_read_bytes == exp_aic_read + exp_aiv_read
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
    assert clean_tx.stages
    assert clean_tx.total_work.total_aic_flops == 0.0
    assert clean_tx.total_work.hbm_read_bytes == 2048.0
    assert clean_tx.total_work.hbm_write_bytes == 2048.0


def test_matrix_epilogue_ignores_opspec_vector_and_mte2_scalars() -> None:
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract

    quant = OpQuantContract(
        activation_format=Slot.of(DTypeCode.INT8),
        packed_weight_bytes=Slot.of(64 * 128 + 64 * 4),
        matrix_epilogue=Slot.of(MatrixEpilogueContract(16 * 4, 64 * 4, 2.0)),
    )
    tensor = TensorSpec("x", (16, 64, 128), DTypeCode.BF16, 16 * 64 * 2)
    op = LogicalOpNode(
        op_id="gemm",
        semantic_kind="gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="gemm",
        requests=("r0",),
        quant=quant,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                implementation=Slot.of("w8a8"),
                resource_work=Slot.of(ResourceWorkTerms(aiv_ops=0.0, mte2_aiv_bytes=0.0)),
            ),
            matrix=Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of((16, 64, 128)))),
        ),
    )
    mutated = replace(
        op,
        execution=replace(
            op.execution,
            lowering=replace(
                op.execution.lowering,
                resource_work=Slot.of(ResourceWorkTerms(aiv_ops=999_999.0, mte2_aiv_bytes=888_888.0)),
            ),
        ),
    )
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
    assert clean_pcp.stages
    assert clean_pcp.total_work.total_aic_flops == 2 * 2048 * 16 * (576 + 512)
    # One 32-key tile. Both reductions seed the first value, then
    # ProcessVec2 normalizes every output channel. Single LSE adds log+add.
    softmax_ops = (5 * 32 - 2) * 64 * 16
    normalize_ops = 64 * 16 * 512
    assert clean_pcp.total_work.total_aiv_ops == softmax_ops + normalize_ops + 2 * 64 * 16
    assert clean_pcp.total_work.hbm_read_bytes > 0
    assert clean_pcp.total_work.hbm_write_bytes > 0

    # paired_sfa_attention_batch (mla_decode, PA_BSND, lse_merge_enabled=False) under DCP=2 & DCP=4:
    # derives DCP-sharded KV read bytes purely from spec/cp/paged and ignores declared_work completely.
    for dcp_degree in (2, 4):
        paired_batch_spec = replace(
            sparse_spec,
            variant="mla_decode",
            kv_layout="PA_BSND",
            mla=Slot.of(replace(mla_params, lse_merge_enabled=False)),
            cp=Slot.of(ContextParallelParams(pcp_degree=1, dcp_degree=dcp_degree)),
        )
        kv_pairs = 64 * (32 // dcp_degree)
        expected_read = 64 * 16 * 576 * 2 + kv_pairs * 576 * 2 + max(16_384, kv_pairs * 4)
        paired_op = _op(
            "paired_mla_attention_analytic",
            PAIRED_SFA_FLOAT_RECIPE,
            PAIRED_SFA_FLOAT_RECIPE,
            paired_batch_spec,
            output_ports=(_port("out", (64, 16, 512), DTypeCode.BF16),),
            logical_attrs=attrs,
        )
        clean_paired = PAIRED_SFA_FLOAT_LEAF.kernel.build_program(paired_op, hw)
        assert clean_paired.stages
        assert clean_paired.total_work.total_aic_flops == 2 * 2048 * 16 * (576 + 512)
        assert clean_paired.total_work.total_aiv_ops == softmax_ops + normalize_ops
        assert clean_paired.total_work.hbm_read_bytes == expected_read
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
        )
        clean_restored = PAIRED_SFA_FLOAT_LEAF.kernel.build_program(restored_op, hw)
        assert clean_restored.stages
        assert clean_restored.total_work.total_aiv_ops == clean_pcp.total_work.total_aiv_ops
        assert clean_restored.total_work.hbm_read_bytes == expected_read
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
    assert clean_dcp.stages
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
            # 3D group_score with 1 group: (tokens=2, groups=1, experts_per_group=128) -> 128 experts total.
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=2, width=1, top_k=1, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("scores", (2, 1, 128), DTypeCode.FP32),),
                output_ports=(_port("out", (2, 1), DTypeCode.FP32),),
            ),
            762,
        ),
        (
            # 3D group_score: (tokens=4, groups=8, experts_per_group=32) -> 256 experts total.
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=4, width=8, top_k=2, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("scores", (4, 8, 32), DTypeCode.FP32),),
                output_ports=(_port("out", (4, 8), DTypeCode.FP32),),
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
            ),
            4,
        ),
        (
            # DeepSeek-V3/V3.2 group_topk: 8 groups -> 4 selected must use group_topk (2 * rows * 8), not group_score.
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=4, width=4, top_k=4, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("group_scores", (4, 8), DTypeCode.FP32),),
                output_ports=(_port("out", (4, 4), DTypeCode.FP32),),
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
                logical_attrs=LogicalOpAttributes(top_k=Slot.of(4)),
            ),
            512,
        ),
        (
            # select_expert_logits emits ("values", FP32) + ("ids", INT64) and selects expert_topk without shadowing ("values", "indices").
            _op(
                "moe_routing",
                cann_symbols.Topk,
                cann_symbols.Topk,
                VectorNormKernelSpec(rows=4, width=6, top_k=6, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
                input_ports=(_port("logits", (4, 64), DTypeCode.FP32),),
                output_ports=(_port("values", (4, 6), DTypeCode.FP32), _port("ids", (4, 6), DTypeCode.INT64)),
            ),
            round(4 * 64 * 2.584962500721156),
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
        assert clean.stages
        assert clean.total_work.total_aiv_ops == expected_aiv
        assert clean.total_work.hbm_read_bytes > 0


def test_sparse_indexer_metadata_and_keypool_ignore_declared_work() -> None:
    hw = resolve_hardware_env(_A5)
    meta_op = _op(
        "sparse_indexer",
        cann_symbols.SparseFlashMlaMetadata,
        cann_symbols.SparseFlashMlaMetadata,
        VectorNormKernelSpec(variant="attention_metadata", rows=0, width=0),
        input_ports=(_port("token_indices", (8, 2051), DTypeCode.INT32),),
        output_ports=(_port("schedule", (1024,), DTypeCode.INT32),),
    )
    clean_meta = SPARSE_INDEXER_LEAF.kernel.build_program(meta_op, hw)
    by_stage = {stage.stage_id: stage.work for stage in clean_meta.stages}
    assert by_stage["publish_core_schedule"].hbm_write_bytes == 4096.0
    assert by_stage["read_sequence_lengths"].hbm_read_bytes == 72.0
    assert clean_meta.total_work.hbm_write_bytes >= 4096.0

    keypool_op = _op(
        "key_pool",
        cann_symbols.KeyPool,
        cann_symbols.KeyPool,
        SparseIndexerKernelSpec(
            variant="dsa_indexer_prolog", query_tokens=1024, index_dim=128, scanned_rows=4096,
            compress_ratio=4, query_dtype=DTypeCode.BF16,
        ),
        input_ports=(_port("hidden", (1024, 4096), DTypeCode.BF16), _port("state", (2, 4, 256), DTypeCode.FP32)),
        output_ports=(_port("output", (258, 128), DTypeCode.BF16),),
    )
    clean_kp = SPARSE_INDEXER_LEAF.kernel.build_program(keypool_op, hw)
    ring_stage = next(stage for stage in clean_kp.stages if stage.stage_id == "advance_token_ring")
    # Only the final C distinct positions per request survive the ring.
    # Of 258 allocated output rows, the two complete 512-token streams write 256.
    writes = {a.operand_port.value.value: a.logical_bytes for a in ring_stage.hbm_accesses if a.direction == AccessDirection.WRITE.value}
    assert writes == {PhysicalPort.STATE.value: 2 * 4 * 256 * 4, PhysicalPort.OUTPUT.value: 256 * 128 * 2}
    assert clean_kp.total_work.hbm_write_bytes >= sum(writes.values())


def test_gbsa_recurrent_standalone_and_clipped_sigmoid_ignore_declared_work() -> None:
    hw = resolve_hardware_env(_A3)
    gbsa_spec = AttentionKernelSpec(
        variant="gqa_decode", phase="decode", batch_size=8, query_tokens=8, num_q_heads=64,
        num_kv_heads=4, head_dim=128, v_head_dim=128, sequences=((1, 4097),) * 8,
    )
    gbsa_abi = ResolvedAbiCapability(
        GBSA_GQA_IMPLEMENTATION, cann_symbols.BlockSparseAttention, True, EMPTY_SLOT, "aclnn", "caller",
        EMPTY_SLOT, abi_id=GBSA_ABI,
    )
    gbsa_op = replace(
        _op(
            "attention", GBSA_GQA_IMPLEMENTATION, cann_symbols.BlockSparseAttention, gbsa_spec,
            input_ports=(_port("q", (8, 68, 64), DTypeCode.BF16), _port("sel", (4, 8, 16), DTypeCode.INT32)),
            output_ports=(_port("out", (8, 64, 128), DTypeCode.BF16),),
            logical_attrs=LogicalOpAttributes(attention_local_pairs=Slot.of(16_384)),
        ),
        abi_binding=gbsa_abi,
    )
    clean_gbsa = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(gbsa_op, hw)
    assert clean_gbsa.total_work.total_aic_flops > 0
    assert clean_gbsa.total_work.hbm_read_bytes == 33_687_552
    assert clean_gbsa.total_work.hbm_write_bytes == 131_072

    # Speculative decode (q=4/req) shares selected KV blocks across the Q tile and strips QSA residual slots.
    qsa_spec = AttentionKernelSpec(
        variant="gqa_decode", phase="decode", batch_size=4, query_tokens=16, num_q_heads=16,
        num_kv_heads=2, head_dim=256, v_head_dim=256, sequences=((4, 4100),) * 4,
    )
    qsa_op = replace(
        _op(
            "attention", GBSA_GQA_IMPLEMENTATION, cann_symbols.BlockSparseAttention, qsa_spec,
            input_ports=(_port("query", (16, 4096), DTypeCode.BF16), _port("output", (16, 515), DTypeCode.INT32)),
            output_ports=(_port("output", (16, 16, 256), DTypeCode.BF16),),
            logical_attrs=LogicalOpAttributes(attention_local_pairs=Slot.of(32_768)),
        ),
        abi_binding=gbsa_abi,
    )
    qsa_prog = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(qsa_op, hw)
    assert qsa_prog.total_work.total_aic_flops > 0
    assert qsa_prog.total_work.hbm_read_bytes == 16_941_056
    assert qsa_prog.total_work.hbm_write_bytes == 131_072

    gdn_spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=(128,), dtype=DTypeCode.BF16, state_dtype=DTypeCode.FP32,
        gdn=Slot.of(GdnParams(16, 16, 48, 128, 128, chunk_size=64, bt=64)),
    )
    for impl, out_ports in (
        ("gdn_recurrent_output", (_port("out", (128, 48, 128), DTypeCode.BF16),)),
        ("pcp_gdn_hupdate", (_port("phi", (1, 48, 128, 128), DTypeCode.FP32),)),
        ("pcp_gdn_prefix_scan", (_port("state", (3, 1, 48, 128, 128), DTypeCode.FP32),)),
    ):
        rec_op = _op("recurrent", impl, impl, gdn_spec, output_ports=out_ports, launch="triton")
        clean_rec = RECURRENT_DESCRIPTOR.kernel.build_program(rec_op, hw)
        assert clean_rec.total_work.total_aic_flops > 0
        assert clean_rec.total_work.hbm_read_bytes > 0
        assert clean_rec.total_work.hbm_write_bytes > 0

    sig_sem = NormPointwiseSemantics(
        "pointwise", EMPTY_SLOT, 0.0, False, False, "none", "none", EMPTY_SLOT,
        ActivationScalarSpec("clipped_swiglu", alpha=1.702), EMPTY_SLOT,
    )
    sig_op = replace(
        _op(
            "vector", cann_symbols.Sigmoid, cann_symbols.Sigmoid,
            VectorNormKernelSpec(rows=8, width=128, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
            input_ports=(_port("x", (8, 128), DTypeCode.BF16),),
            output_ports=(_port("y", (8, 128), DTypeCode.BF16),),
        ),
        semantics=Slot.of(sig_sem),
    )
    sig_prog = VECTOR_DESCRIPTOR.kernel.build_program(sig_op, hw)
    assert sig_prog.total_work.total_aiv_ops > 0
    assert sig_prog.total_work.hbm_read_bytes >= 8 * 128 * 2
    assert sig_prog.total_work.hbm_write_bytes >= 8 * 128 * 2


def test_leaf_hard_line_caps() -> None:
    mla_lines = len((_REPO_ROOT / "mindie_agent/sim/prediction/operators/mla/leaf.py").read_text(encoding="utf-8").splitlines())
    indexer_lines = len((_REPO_ROOT / "mindie_agent/sim/prediction/operators/sparse_indexer/leaf.py").read_text(encoding="utf-8").splitlines())
    assert mla_lines <= 900
    assert indexer_lines <= 1800


def test_b4_dense_leaf_and_paged_mla_pure_ssa_contracts() -> None:
    """Dense matrix epilogue and paged MLA dispatch run natively on LogicalOpNode and PhysicalKernelOp."""
    from mindie_agent.sim.ir.bindings import PortName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_domain_contracts import (
        LogicalMatrixGeometry,
        NativeCallDeclaration,
        TensorGeometry,
    )
    from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract
    from mindie_agent.sim.prediction.operators.matrix.dense_leaf import weight_scale_shape
    from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
        FIA_ABI,
        FLASH_ABI,
        resolve_paged_mla_native_abi,
        resolve_paged_mla_sync_contract,
    )

    # W8A8 node whose output is BF16 must still resolve INT8 compute dtype via quant/input and not skip typed scales.
    native_call = NativeCallDeclaration(
        inputs=(
            TensorGeometry(PortName("pertoken_scale"), Slot.of(DTypeCode.FP32), Slot.of((16,))),
            TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((64,))),
        ),
    )
    w8a8_quant = OpQuantContract(
        compute_format=Slot.of(DTypeCode.INT8),
        activation_format=Slot.of(DTypeCode.INT8),
        activation_scale_format=Slot.of(DTypeCode.FP32),
        activation_scale_bytes=Slot.of(16.0 * 4.0),
        activation_scale_shape=Slot.of((16,)),
        weight_scale_format=Slot.of(DTypeCode.FP32),
        weight_scale_bytes=Slot.of(4.0),
        weight_scale_shape=Slot.of((64,)),
        int8_weight_metadata=Slot.of("scale_only"),
        packed_weight_bytes=Slot.of(64 * 128 + 64 * 4),
        matrix_epilogue=Slot.of(MatrixEpilogueContract(16 * 4, 64 * 4, 2.0)),
    )
    w8a8_node = LogicalOpNode(
        "w8a8_gemm", "matmul", 0, "decode",
        (TensorSpec("x", (16, 128), DTypeCode.INT8, 16 * 128),),
        (TensorSpec("y", (16, 64), DTypeCode.BF16, 16 * 64 * 2),),
        (), (), "matmul",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(16, 64, 128))),
        quant=w8a8_quant,
        execution=OpExecutionContract(lowering=OpLoweringContract(native_call=Slot.of(native_call))),
    )
    assert weight_scale_shape(w8a8_node, 64) == (64,)
    ep = MatrixEpilogue.from_op(w8a8_node)
    assert ep.row_scale_bytes == 64.0 and ep.column_scale_bytes == 256.0
    assert ep.operands(w8a8_node) == (16 * 128.0, 64 * 128.0)

    # Also verify input-dtype fallback when compute_format/activation_format are empty and output is BF16.
    input_fallback_node = replace(
        w8a8_node,
        quant=replace(w8a8_quant, compute_format=EMPTY_SLOT, activation_format=EMPTY_SLOT),
    )
    assert weight_scale_shape(input_fallback_node, 64) == (64,)

    # Paged MLA native ABI & sync contract on pure LogicalOpNode and PhysicalKernelOp.
    mla_logical = LogicalOpNode(
        "mla_0", "paged_mla", 0, "decode", (), (), (), (), "attention",
        quant=OpQuantContract(compute_format=Slot.of(DTypeCode.BF16)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(abi_id=Slot.of(FLASH_ABI)),
        ),
    )
    assert resolve_paged_mla_native_abi(mla_logical, arch_id="A3") == FLASH_ABI
    sync_logical = resolve_paged_mla_sync_contract(mla_logical, arch_id="A3")
    assert sync_logical.score_slots == 1

    mla_phys = _op(
        "paged_mla", FIA_ABI, FIA_ABI,
        AttentionKernelSpec(
            variant="paged_mla", phase="decode", batch_size=1, query_tokens=1,
            num_q_heads=16, num_kv_heads=1, head_dim=576, v_head_dim=512, sequences=((1, 128),),
        ),
    )
    assert resolve_paged_mla_native_abi(mla_phys, arch_id="A3") == FIA_ABI
    sync_phys = resolve_paged_mla_sync_contract(mla_phys, arch_id="A3")
    assert sync_phys.score_slots == 2

    from mindie_agent.sim.schema.common import UnmodeledCapabilityError

    with pytest.raises(UnmodeledCapabilityError, match="paged_mla"):
        resolve_paged_mla_native_abi(mla_logical, arch_id="A3", requested_abi=FIA_ABI)
    with pytest.raises(UnmodeledCapabilityError, match="paged_mla"):
        resolve_paged_mla_sync_contract(mla_logical, arch_id="A3", requested_abi="unsupported.mla.abi")


def test_b4_l3_operators_ast_purity_lock() -> None:
    """L3 operator files must not import L4 modules, query_ports, or retired legacy operator helpers."""
    import ast

    l4_forbidden = ("fusion_regions", "graph_rewrite", "frontend.iteration")
    op_files = (
        "mindie_agent/sim/prediction/operators/matrix/dense_leaf.py",
        "mindie_agent/sim/prediction/operators/mc2/tp_mc2.py",
        "mindie_agent/sim/prediction/operators/paged_mla/paged_mla_dispatch.py",
    )
    for rel in op_files:
        text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "query_ports" not in text, f"{rel} must not reference query_ports"
        l4_hits = [
            node.module
            for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.ImportFrom) and node.module and any(bad in node.module for bad in l4_forbidden)
        ]
        assert not l4_hits, f"{rel} illegally imports L4 {l4_hits}"
    mla_imports = {
        alias.name
        for node in ast.walk(ast.parse((_REPO_ROOT / op_files[2]).read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "operator_choice" not in mla_imports
    assert "schema.operators" not in (_REPO_ROOT / op_files[1]).read_text(encoding="utf-8")
