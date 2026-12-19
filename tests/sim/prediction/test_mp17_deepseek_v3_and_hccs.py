# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""DeepSeek MLA dispatch and switched HCCS conservation regressions."""


import pytest
from mindie_agent.contracts import lookup_abi_signature
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.npu_checkpoints import normalize_model_key
from mindie_agent.sim.catalog.weights import stage_parameter_placement_table
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import (
    CaptureEligibility,
    HcclCommGroup,
    PhysicalKernelOp,
    implicit_weight_scale_demand,
    kernel_work_totals,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives import CollectiveLeaf
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import DenseMatrixLeaf
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_host_v2 import (
    FIA_DECODE_KEY_TILE,
    source_dispatch,
)
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    resolve_pred_scenario,
)

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _standalone(hw, family, symbol, spec, *, tier="d2d_intra_node", ranks=4, implementation=None):
    topology = hw.fabric.value.tier(tier).value
    group = HcclCommGroup(
        "tp:standalone", tuple(range(ranks)), "RoCE" if tier == "d2d_inter_node" else "HCCS",
        fabric_tier=tier, link_semantics=topology.semantics,
        effective_rank_peak_gbps=topology.aggregate_physical_peak_gbps(ranks),
    )
    abi = ResolvedAbiCapability(
        implementation or family, symbol, True, Slot(),
        "aclnn" if isinstance(spec, MoeDispatchKernelSpec) else "hccl", "caller", Slot(),
        hccl_expansion_mode=Slot.of("CCU_SCHED" if hw.soc_arch == "A5" else "AIV"),
    )
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, abi, (), (), spec, 0, Slot.of(group), 0, "aclgraph_full", (), (),
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )


def test_a3_static_mla_preprocess_selects_mlapo():
    scenario = resolve_pred_scenario("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "quant": "w8a8", "tp": 8, "ep": 1, "mlapo": True,
    })
    registry = resolve_abi_registry()
    (preprocess,) = registry.lookup("MlaPreprocess", "A3")
    (norm,) = registry.lookup("AddRmsNormBias", "A3")
    quantize = lookup_abi_signature(name="AscendQuantV2")
    assert preprocess.symbol_or_kernel == "aclnnMlaPreprocess"
    assert preprocess.graph_motif == "mla_preprocess" and norm.graph_motif == "add_rmsnorm_bias"
    assert quantize is not None and quantize.abi_id == "aclnnAscendQuantV3"
    assert scenario.moe_comm.mlapo_enabled is True


@pytest.mark.parametrize(("index_dtype", "symbol"), [
    ("bf16", symbols.LightningIndexer),
    ("fp8_e4m3", symbols.QuantLightningIndexerV2),
])
def test_a5_fp8_model_binds_indexer_by_index_operand_precision(index_dtype, symbol):
    case = compose_pred_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 8, "ep": 1,
        "quant": "fp8", "indexer_kv_dtype": index_dtype,
    })
    request = StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE)
    _, _, _, physical = compile_pred_step(case, request)
    physical.validate_executable_abis()
    _, ops = physical.kernels_by_rank[0]
    (indexer,) = (op for op in ops if op.abi_binding.aclnn_symbol == symbol)
    assert indexer.abi_binding.abi_verification_basis == "verified_shipping"
    assert isinstance(indexer.spec, SparseIndexerKernelSpec)
    assert indexer.spec.query_dtype == indexer.spec.cache_dtype == index_dtype
    (writer,) = resolve_abi_registry().lookup(symbols.KvRmsNormRopeCacheV2, "A5")
    assert writer.symbol_or_kernel == "aclnnKvRmsNormRopeCacheV2"
    assert all("fp8" not in item for row in writer.dtype_tuple for item in row)


def test_terminus_resolves_catalog_and_mx_absorption():
    model = normalize_model_key("deepseek-v3.1-terminus")
    assert model == "deepseek-v3.1"
    case = compose_pred_case(model, _A5, options={
        "admission_mode": _PROBE, "layers": 1, "quant": "w4a4_mxfp4", "tp": 8, "ep": 1,
    })
    request = StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE)
    _, environment, _, physical = compile_pred_step(case, request)
    ports = dict(environment.runtime_quant_plan.value.port_abis)
    for owner in ("self_attn", "mla"):
        assert ports[("target", 0, f"{owner}.kv_b_proj")].weight_dtype == "bf16"
        assert ports[("target", 0, f"{owner}.q_a_proj")].weight_dtype == "fp4_e2m1"
    _, ops = physical.kernels_by_rank[0]
    (absorption,) = (op for op in ops if op.occurrence_key[-1].endswith(".q_absorb"))
    assert absorption.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
    assert absorption.abi_binding.abi_verification_basis == "verified_shipping"
    (expansion,) = (op for op in ops if op.occurrence_key[-1].endswith(".v_expand"))
    assert expansion.abi_binding.aclnn_symbol == absorption.abi_binding.aclnn_symbol
    # The loader splits the unquantized kv_b_proj into W_UK_T and W_UV.
    # Together the two BMM weights must exactly exhaust its rank-local allocation.
    placement = stage_parameter_placement_table(case.model, case.runtime.parallel, ranks=Slot.of((0,)))
    resident = {row.parameter_id: row for row in placement.entries}
    uk, uv = absorption.input_ports[-1], expansion.input_ports[-1]
    assert uk.dtype == uv.dtype == DTypeCode.BF16
    assert uk.logical_shape == (16, 128, 512)
    assert uv.logical_shape == (16, 512, 128)
    assert uk.scale_bytes == uv.scale_bytes == 0
    assert resident["body:l0:kv_b"].backing_extent_bytes == uk.payload_bytes + uv.payload_bytes
    for role in ("q_a", "q_b", "kv_a", "o_proj"):
        (op,) = (k for k in ops if k.occurrence_key[-1].endswith(f".{role}"))
        assert op.abi_binding.aclnn_symbol == "aclnnQuantMatmulV5"
        x, scales, weight = op.input_ports
        assert x.dtype == weight.dtype == DTypeCode.FP4_E2M1
        assert scales.dtype == weight.scale_dtype == DTypeCode.FP8_E8M0
        rows, width = weight.logical_shape
        assert scales.payload_bytes == width // 32
        assert weight.payload_bytes == rows * width // 2
        assert weight.scale_bytes == rows * width // 32
        allocation = resident[f"body:l0:{role}"]
        assert allocation.physical_shape == weight.logical_shape
        assert allocation.backing_extent_bytes == weight.payload_bytes + weight.scale_bytes


def test_a3_switched_hccs_small_allreduce_pulls_every_rank():
    case = compose_pred_case("deepseek-r1", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "quant": "w8a8", "tp": 8, "ep": 8,
    })
    hw = resolve_hardware_env(_A3)
    payload = case.model.hidden_size * 2
    peers = case.runtime.parallel.tp - 1
    spec = CollectiveKernelSpec(collective="allreduce", payload_bytes=payload)
    op = _standalone(hw, "allreduce", "HcclAllReduce", spec, ranks=case.runtime.parallel.tp)
    tier = hw.fabric.value.tier(op.hccl_group.value.fabric_tier).value
    assert tier.protocol == "HCCS_SW"
    leaf = CollectiveLeaf().build_program(op, hw)
    stages = {stage.stage_id: stage for stage in leaf.stages}
    assert tuple(stages) == ("publish_operand", "wait_rank_flags", "exchange.0", "arrival.exchange.0", "reduce.0")
    assert stages["publish_operand"].work.hbm_write_bytes == 2 * payload
    assert {term.counter_id: term.amount for term in stages["exchange.0"].deliveries} == {
        "hccl_tx_bytes": peers * payload, "hccl_rx_bytes": peers * payload,
    }
    exchange, arrival, reduce = stages["exchange.0"], stages["arrival.exchange.0"], stages["reduce.0"]
    assert exchange.coupled
    assert arrival.latency_ms * 1000 == pytest.approx(tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us)
    # A switched port is shared by all peers. Sealed P18 AIV collective
    # observations cap the switched cut below nominal tier service bandwidth.
    from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
        bind_collective_service,
        resolve_fabric_route,
    )

    bound = bind_collective_service(hw, resolve_fabric_route(hw, op.hccl_group.value, local_die=0), "aiv", "allreduce")
    assert bound.endpoint_service_gbps < tier.service_bw_gbps
    cap = next(c.max_rate for c in exchange.caps if c.pipe == "hccl")
    assert cap == pytest.approx(bound.endpoint_service_gbps * 1e6)
    assert {w.pipe: w.amount for w in exchange.work.extended} == {
        "hccl_tx": peers * payload, "hccl_rx": peers * payload,
    }
    assert not leaf.total_work.total_aiv_ops
    assert {d.counter_id: d.amount for d in reduce.deliveries} == {"hccl_reduce_elements": peers * payload // 2}
    assert reduce.work.hbm_write_bytes == peers * payload
    atomic = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value
    assert next(c.max_rate for c in reduce.caps if c.pipe == "hbm_w") == atomic / 1000


def test_a5_transpose_batchmatmul_reads_activation_and_implicit_weight_scales():
    spec = MatrixKernelSpec(
        m=1, n=512, k=192, dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3, compute_dtype=DTypeCode.FP8_E4M3,
        layout_a="ND", layout_b="ND", transpose_b=True,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
    )
    symbol = "torch_npu.npu_transpose_batchmatmul"
    binding = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "torch_npu", "caller", EMPTY_SLOT)
    activation = TensorPortContract("input", "ND", DTypeCode.FP8_E4M3, (1, 192), (1, 192), 192, 192)
    activation_scales = TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, (1, 6), (1, 6), 6, 6)
    weight = TensorPortContract("weight", "ND", DTypeCode.FP8_E4M3, (512, 192), (512, 192), 98_304, 98_304)
    op = PhysicalKernelOp(
        (0, 0, 0, "s0.l0.q_absorb"), ("s0.l0.q_absorb",), "matrix", binding,
        (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (), input_ports=(activation, activation_scales, weight),
    )
    demand = implicit_weight_scale_demand(op, weight).value.required_physical_scale_bytes
    assert demand == 3072
    leaf = DenseMatrixLeaf().build_program(op, resolve_hardware_env(_A5))
    scale_bytes: dict[str, int] = {}
    for stage, repeats in leaf.stage_runs():
        for access in stage.hbm_accesses:
            port = access.operand_port.value.value if access.operand_port.present else ""
            if "scale" in port:
                scale_bytes[port] = scale_bytes.get(port, 0) + repeats * access.logical_bytes
    assert scale_bytes["scale_b"] >= demand
    assert scale_bytes["activation_scales"] >= activation_scales.physical_bytes


def test_a3_v2_lite_128k_default_uses_source_split_core():
    case = compose_pred_case("deepseek-v2-lite", _A3, options={
        "admission_mode": _PROBE, "quant": "bf16", "tp": 2, "layers": 1,
        "runtime_stack": "vllm_ascend",
    })
    context = 128 * 1024
    request = StepRequest("decode", 1, context, 2, scope="model", admission_mode=_PROBE)
    _, _, _, physical = compile_pred_step(case, request)
    _, ops = physical.kernels_by_rank[0]
    # Both pins call FIA for direct-Q MLA. The retired paged_mla_attention
    # lowering's split flag cannot certify the native FIA tiling.
    (attention,) = (op for op in ops if isinstance(op.spec, AttentionKernelSpec))
    spec = attention.spec
    assert isinstance(spec, AttentionKernelSpec)
    assert attention.abi_binding.aclnn_symbol == "aclnnFusedInferAttentionScore"
    assert attention.abi_binding.abi_verification_basis == "verified_shipping"
    assert spec.variant == "mla_decode" and spec.kv_layout == "PA_BBND"
    assert spec.mla.value.absorbed and spec.mla.value.q_lora_rank == 0
    assert (spec.num_q_heads, spec.num_kv_heads) == (8, 1)
    assert (spec.head_dim, spec.v_head_dim) == (512 + 64, 512)
    assert spec.sequences == ((1, context + 1),) * 2
    head_pairs = 2 * (context + 1) * spec.num_q_heads
    assert kernel_work_totals(attention) == (2 * (576 + 512) * head_pairs, 5 * head_pairs)

    # Check the source host assignment independently. Include the last tile
    # containing the current token and cover every merged head exactly once.
    cores = physical.hardware_env.microarch.value.aic_count
    dispatch = source_dispatch((context, context), spec.num_q_heads, cores)
    assert 2 < dispatch["native_host"]["used_aic"] <= cores
    for seq in range(2):
        tiles = [
            tile for owner in dispatch["aic_owner_segments"]
            for request_id, start, length in owner if request_id == seq
            for tile in range(start, start + length)
        ]
        assert tiles == list(range(context // FIA_DECODE_KEY_TILE + 1))
        heads = [
            head for request_id, start, length in dispatch["aiv_merge_segments"] if request_id == seq
            for head in range(start, start + length)
        ]
        assert heads == list(range(spec.num_q_heads))


@pytest.mark.live_npu
@pytest.mark.case_timeout(45)
def test_live_kv_rmsnorm_rope_cache_writes_selected_slot():
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    dtype = torch.bfloat16
    kv = torch.ones((1, 1, 1, 576), dtype=dtype, device=device)
    gamma = torch.ones(512, dtype=dtype, device=device)
    cos = torch.ones((1, 1, 1, 64), dtype=dtype, device=device)
    sin = torch.zeros_like(cos)
    slots = torch.tensor([1], dtype=torch.int64, device=device)
    rope_cache = torch.zeros((1, 128, 1, 64), dtype=dtype, device=device)
    latent_cache = torch.zeros((1, 128, 1, 512), dtype=dtype, device=device)
    torch_npu.npu_kv_rmsnorm_rope_cache(kv, gamma, cos, sin, slots, rope_cache, latent_cache, cache_mode="PA")
    assert torch.count_nonzero(rope_cache[:, 0]).item() == torch.count_nonzero(latent_cache[:, 0]).item() == 0
    torch.testing.assert_close(rope_cache[:, 1], torch.ones_like(rope_cache[:, 1]))
    torch.testing.assert_close(latent_cache[:, 1], torch.ones_like(latent_cache[:, 1]))
