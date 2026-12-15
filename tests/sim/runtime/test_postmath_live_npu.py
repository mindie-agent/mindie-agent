# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Gate-1 launch parity and work conservation on an assigned Ascend SKU."""

import os
import shutil
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.frontend import FrontendCompiledStep, admit_and_compile_step
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.ir.leaf_specs import (
    CollectiveKernelSpec,
    MoeDispatchKernelSpec,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan, kernel_work_totals
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import Scope
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    VerifyRequest,
    WorkloadSpec,
)

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(45),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]

_A3 = "Ascend910_9362"
_A3_INDEXER_WITNESS = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_MOE_LAYER = "s0.l3."
_ROUTED_OPS = {"dispatch", "expert_up", "expert_act", "expert_swiglu", "expert_down.quantize",
               "expert_down_quant", "expert_down", "combine", "unpack", "pack.quantize"}


def _compile(
    model: str, hardware: str, *, scope: Scope = "body", context: int = 512, dp: int = 1, **options,
) -> tuple[PhysicalKernelPlan, FrontendCompiledStep]:
    del scope
    ep = int(options.get("ep", 1))
    tp = int(options.get("tp", 1))
    providers = (
        frozenset(str(p) for p in options["installed_providers"])
        if "installed_providers" in options
        else UNSET
    )
    scoped_raw = options.get("scoped_tp_config")
    scoped_tp = tuple(sorted((str(k), int(v)) for k, v in scoped_raw.items())) if scoped_raw else UNSET
    cap_raw = options.get("graph_capture_mode")
    graph_capture = "eager" if cap_raw == "none" else (cap_raw if cap_raw is not None else UNSET)
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=hardware, num_devices=max(dp * tp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, scoped_tp=scoped_tp),
        env=RuntimeEnv(installed_providers=providers),
        opt=OptimizationSpec(
            quant=options.get("quant", UNSET),
            kv_cache_dtype=options.get("kv_cache_dtype", UNSET),
            indexer_kv_dtype=options.get("indexer_kv_dtype", UNSET),
            graph_capture=graph_capture,
            torch_compile=bool(options["enable_torch_compile"]) if "enable_torch_compile" in options else UNSET,
            moe_comm_mode=options.get("moe_comm_mode", UNSET),
            fused_mc2=int(options["enable_fused_mc2"]) if "enable_fused_mc2" in options else UNSET,
        ),
        speculation=SpeculationSpec(
            method=options.get("spec_method", UNSET),
            proposal_tokens=int(options["mtp_proposal_tokens"]) if "mtp_proposal_tokens" in options else UNSET,
            acceptance_length=float(options["mtp_acceptance_length"]) if "mtp_acceptance_length" in options else UNSET,
        ),
        workload=WorkloadSpec(prompt_tokens=context, output_tokens=8, concurrency=dp),
        expert=ExpertOverrides(layers=int(options["layers"]) if "layers" in options else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    proposals = scenario.speculation.proposal_tokens
    step_req = (
        VerifyRequest(bs=1, ctx=context, proposal_tokens=proposals)
        if proposals > 0
        else DecodeRequest(bs=1, ctx=context)
    )
    compiled = admit_and_compile_step(resolve_step(scenario, step_req), evaluate=False)
    plan = compiled.physical_plan
    assert plan.hardware_env.canonical_sku == hardware
    plan.validate_executable_abis()
    receipt = plan.verify_work_conservation().value
    assert receipt.is_clean and receipt.checked_entries > 0
    return plan, compiled


def _check_moe(a3: str, a5: str) -> None:
    for hardware, quant, dp, mode, symbol, anchor in (
        (a3, "w8a8", 4, 1, "_C_ascend.dispatch_ffn_combine", "unpack"),
        (a3, "w8a8", 4, 2, None, ""),
        (a5, "mxfp8", 2, 2, symbols.MegaMoe, "unpack"),
        (a5, "mxfp8", 2, 3, symbols.MegaMoe, "join"),
    ):
        has_provider = hardware == a5
        plan, _ = _compile(
            "deepseek-v3.2", hardware, layers=4, dp=dp, ep=dp, quant=quant,
            moe_comm_mode="dynamic", enable_fused_mc2=mode,
            enable_torch_compile=mode == 1,
            installed_providers=["cann_ops_transformer"] if has_provider else [],
            config_package_evidence={"cann_ops_transformer": has_provider},
        )
        assert len(plan.kernels_by_rank) == dp
        assert ("cann_ops_transformer" in plan.hardware_env.runtime_env.value.installed_providers) == has_provider
        for _, kernels in plan.kernels_by_rank:
            layer_ops = {
                kernel.occurrence_key[-1].removeprefix(_MOE_LAYER): kernel for kernel in kernels
                if kernel.occurrence_key[-1].startswith(_MOE_LAYER)
            }
            fused = tuple(
                kernel for kernel in kernels if isinstance(kernel.spec, MoeDispatchKernelSpec)
                and kernel.spec.stage == "fused_dispatch_ffn_combine"
            )
            if symbol is not None:
                (launch,) = fused
                assert launch is layer_ops[anchor]
                assert launch.abi_binding.aclnn_symbol == symbol
                assert launch.spec.fused_mc2_mode == mode
                assert not ((_ROUTED_OPS - {anchor}) & layer_ops.keys())
                assert all(kernel.abi_binding.aclnn_symbol != "HcclAlltoAll" for kernel in layer_ops.values())
                continue

            assert not fused
            assert {"dispatch", "expert_up", "expert_down"} <= layer_ops.keys()
            assert any("Combine" in kernel.abi_binding.aclnn_symbol for kernel in layer_ops.values())
            assert {"expert_swiglu", "expert_down_quant"} & layer_ops.keys()
            owner = layer_ops["expert_up"].occurrence_key[:3]
            ledger = plan.pre_contraction_demand.value
            assert any(entry.required_aiv_ops > 0 for entry in ledger.demand_for(*owner, _MOE_LAYER + "expert_swiglu"))
            for name in ("expert_up", "expert_down", "shared.gate_up", "shared.down"):
                demand = ledger.demand_for(*owner, _MOE_LAYER + name)
                assert sum(entry.required_aic_flops for entry in demand) == kernel_work_totals(layer_ops[name])[0] > 0
    for model in ("qwen3.6-35b-a3b", "deepseek-v4.1-flash"):
        plan, _ = _compile(model, a5, layers=4, dp=2, ep=2, quant="fp8",
                           installed_providers=["cann_ops_transformer"])
        for _, kernels in plan.kernels_by_rank:
            launches = {kernel.abi_binding.aclnn_symbol for kernel in kernels}
            assert {symbols.MoeDistributeDispatchV3, symbols.MoeDistributeCombineV3} <= launches
            assert symbols.MegaMoe not in launches


def _check_indexer(a3: str) -> None:
    for hardware in dict.fromkeys((a3, _A3_INDEXER_WITNESS)):
        _check_indexer_schedule(hardware, 48 if hardware == _A3_INDEXER_WITNESS else 40)


def _check_indexer_schedule(hardware: str, aiv_count: int) -> None:
    timings = []
    for context in (4096, 32768, 131072):
        plan, _ = _compile(
            "deepseek-v3.2", hardware, layers=2, quant="w8a8", context=context - 1,
            kv_cache_dtype="c8", indexer_kv_dtype="bf16", graph_capture_mode="none",
        )
        ((_, kernels),) = plan.kernels_by_rank
        indexers = tuple(
            (kernel, kernel.spec) for kernel in kernels if isinstance(kernel.spec, SparseIndexerKernelSpec)
        )
        assert len(indexers) == 2
        for indexer, spec in indexers:
            assert indexer.abi_binding.aclnn_symbol in {symbols.LightningIndexer, "npu_lightning_indexer"}
            assert indexer.abi_binding.device_kernel_expansion == ("LightningIndexer",)
            assert (spec.query_dtype, spec.cache_dtype) == ("bf16", "bf16")
        assert not any("index" in kernel.occurrence_key[-1] and kernel.family == "quantize" for kernel in kernels)

        indexer, spec = indexers[0]
        assert (spec.batch_size, spec.query_tokens, spec.scanned_rows) == (1, 1, context)
        hw = plan.hardware_env
        leaf = SPARSE_INDEXER_LEAF.kernel.build_program(indexer, hw)
        scan, = (stage for stage in leaf.stages if stage.stage_id == "scan_score_tiles")
        merge, = (stage for stage in leaf.stages if stage.stage_id == "merge_index_topk")
        assert hw.microarch.value.aiv_count == aiv_count
        used = min(context // 512, hw.microarch.value.aic_count)
        placement = {entry.pipe: entry.units for entry in scan.placement}
        assert placement["aic"] == tuple(range(used))
        assert placement["aiv"] == tuple(range(0, used * 2, 2))
        assert len(merge.placement[0].units) == 1
        assert 0 < leaf.total_work.hbm_write_bytes < 65536
        engine = _typed_engine(hw, (indexer,))
        done = lower_leaf_program(leaf, hw).start(engine, "index", engine.submit("ready"))
        engine.advance()
        assert done.time is not None
        timings.append(done.time)
    assert 0 < timings[0] < timings[1] < timings[2], timings


def _check_logits(hardware: str) -> None:
    plan, compiled = _compile(
        "deepseek-v3.2", hardware, layers=4, dp=2, ep=2, scope="model", quant="bf16",
        moe_comm_mode="alltoall", scoped_tp_config={"lmhead_tp": 2}, spec_method="mtp",
        mtp_proposal_tokens=1, mtp_acceptance_length=1.5,
    )
    graph = compiled.verified_program.graph
    for _, kernels in plan.kernels_by_rank:
        replica = kernels[0].occurrence_key[0]
        logical = dict(graph.nodes_by_rank)[replica]
        logical_by_id = {node.op_id: node for node in logical}
        assert {
            kernel.occurrence_key[-1] for kernel in kernels
            if kernel.occurrence_key[-1] in {"lm_head", "logits", "draft0.proposals", "draft0.logits"}
        } == {"lm_head", "draft0.proposals"}
        for prefix, head_name in (("", "lm_head"), ("draft0.", "proposals")):
            tail_ids = (f"{prefix}logits_hidden_gather", f"{prefix}{head_name}", f"{prefix}logits_vocab_gather")
            tail = tuple(kernel for kernel in kernels if kernel.occurrence_key[-1] in tail_ids)
            assert tuple(kernel.occurrence_key[-1] for kernel in tail) == tail_ids
            assert tuple(kernel.abi_binding.aclnn_symbol for kernel in tail) == (
                "HcclAllGather", symbols.Matmul, "HcclAlltoAll",
            )
            gather, head, restore = tail
            assert tail_ids[0] in head.data_deps and tail_ids[1] in restore.data_deps
            rows, local_vocab = head.output_ports[0].logical_shape
            assert gather.output_ports[0].logical_shape[0] == rows
            output, = restore.output_ports
            assert output.port_name == "logits"
            assert output.logical_shape == (rows // 2, 2 * local_vocab)
            node = logical_by_id[tail_ids[-1]]
            assert node.is_component_exit
            assert (replica, node.op_id) in graph.boundary_roots
            logical_output, = node.logical_outputs
            assert logical_output.shape == output.logical_shape
            if not prefix:
                publications = tuple(
                    (source, port, shape) for source, _, _, port, shape in graph.published_outputs
                    if source[0] == replica and port == "logits"
                )
                assert publications == (((replica, node.op_id), "logits", output.logical_shape),)


def _check_transpose_matmul(a5: str) -> PhysicalKernelPlan:
    for model, layers, ep, names in (
        ("deepseek-v3.2", 1, 1, ("v_expand",)),
        ("deepseek-v4.1-flash", 3, 2, ("grouped_output_a",)),
    ):
        plan, _ = _compile(model, a5, layers=layers, dp=2, ep=ep, quant="w8a8")
        expected = {f"s0.l{layer}.{name}" for layer in range(layers) for name in names}
        for _, kernels in plan.kernels_by_rank:
            by_id = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
            launches = {op_id for op_id in by_id if op_id.rsplit(".", 1)[-1] in names}
            assert launches == expected
            for op_id in sorted(launches):
                kernel = by_id[op_id]
                assert kernel.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
                assert kernel.abi_binding.device_kernel_expansion == (
                    symbols.TransposeBatchMatMul.removeprefix("aclnn"),
                )
                assert tuple(port.dtype for port in kernel.input_ports) == ("bf16", "bf16")
                assert tuple(port.dtype for port in kernel.output_ports) == ("bf16",)
                assert all(by_id[dep].family != "quantize" for dep in kernel.data_deps)
    return plan


def _check_invalid_supply(plan: PhysicalKernelPlan) -> None:
    first, (rank, kernels) = plan.kernels_by_rank
    matrix = next(kernel for kernel in kernels if kernel.spec.kind == "matrix"
                  and kernel_work_totals(kernel)[0] > 0)
    assert plan.pre_contraction_demand.value.demand_for(*matrix.occurrence_key)
    for mutated, reason in (
        (replace(matrix, spec=replace(matrix.spec, m=0)),
         "post_lowering_work_conservation_violation:semantic_work_deficit:"),
        (replace(matrix, spec=CollectiveKernelSpec()),
         "post_lowering_work_conservation_violation:ineligible_compute_supply:"),
    ):
        changed = tuple(mutated if kernel is matrix else kernel for kernel in kernels)
        with pytest.raises(ModelingError, match=f"^{reason}"):
            replace(plan, kernels_by_rank=(first, (rank, changed))).verify_work_conservation()


def test_postmath_gate1_on_live_npu() -> None:
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    a3, a5 = (_A3, sku) if sku.startswith("Ascend950") else (sku, _A5)
    assert torch_npu.npu.device_count() >= 2, "publication parity requires two assigned NPU devices"
    devices = ("npu:0", "npu:1")
    lhs = torch.ones((32, 64), device=devices[0], dtype=torch.bfloat16)
    rhs = torch.ones((64, 32), device=devices[0], dtype=torch.bfloat16)
    multiplied = lhs @ rhs
    assert multiplied.device.index == 0 and multiplied.dtype == torch.bfloat16
    assert multiplied.shape == (32, 32) and (multiplied == 64).all().item()
    if hasattr(torch_npu, "npu_quant_matmul"):
        scale = torch.ones(32, device=devices[0], dtype=torch.float32)
        quantized = torch_npu.npu_quant_matmul(
            lhs.to(torch.int8), rhs.to(torch.int8), scale, pertoken_scale=scale, output_dtype=torch.bfloat16,
        )
        assert quantized.device.index == 0 and quantized.dtype == torch.bfloat16
        assert torch.equal(quantized, multiplied)
    else:
        quantized, _ = torch_npu.npu_dynamic_quant(lhs)
        assert quantized.device.index == 0 and quantized.dtype == torch.int8
        assert torch.equal((quantized.to(torch.bfloat16) / 127) @ rhs, multiplied)

    if sku == a3:
        _live_bf16_indexer(devices[0])
    else:
        _live_transpose_bmm(devices[0])
    for ordinal in range(len(devices)):
        torch_npu.npu.synchronize(ordinal)

    _check_moe(a3, a5)
    _check_indexer(a3)
    for hardware in (a3, a5):
        _check_logits(hardware)
    _check_invalid_supply(_check_transpose_matmul(a5))


def _live_bf16_indexer(device: str) -> None:
    import torch
    import torch_npu

    indexer = getattr(torch_npu, "npu_lightning_indexer", None)
    assert callable(indexer), "coverage gap: native BF16 LightningIndexer is unavailable on this A3 build"
    key_rows = 128
    keys = torch.arange(key_rows, device=device, dtype=torch.int32).to(torch.bfloat16)
    keys = keys.view(key_rows, 1, 1).expand(-1, 1, 128).contiguous()
    query = torch.ones((1, 64, 128), device=device, dtype=torch.bfloat16)
    weights = torch.ones((1, 64), device=device, dtype=torch.bfloat16)
    result = indexer(
        query, keys, weights, layout_query="TND", layout_key="TND", sparse_count=1, sparse_mode=0,
        actual_seq_lengths_query=torch.tensor([1], device=device, dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([key_rows], device=device, dtype=torch.int32),
    )
    indices = result[0] if isinstance(result, tuple) else result
    assert indices.device.index == 0 and indices.dtype == torch.int32
    assert indices.item() == key_rows - 1


def _live_transpose_bmm(device: str) -> None:
    import torch
    import torch_npu

    transpose_bmm = getattr(torch_npu, "npu_transpose_batchmatmul", None)
    assert callable(transpose_bmm), "coverage gap: native transpose BatchMatMul is unavailable on this A5 build"
    lhs = torch.ones((4, 2, 64), device=device, dtype=torch.bfloat16)
    rhs = torch.ones((2, 64, 32), device=device, dtype=torch.bfloat16)
    output = transpose_bmm(lhs, rhs, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2))
    assert output.device.index == 0 and output.dtype == torch.bfloat16
    assert output.shape == (4, 2, 32) and (output == 64).all().item()


def test_native_fused_moe_on_assigned_pair() -> None:
    try:
        result = run_owned(ProcessSpec(
            (sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", str(Path(__file__).resolve())),
            Deadline.from_timeout(29, cleanup_grace_s=3),
        ))
    finally:
        for directory in Path(os.environ["TMPDIR"]).glob("torchelastic_*/"):
            shutil.rmtree(directory)
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    assert result.stdout.count(b"native logits and fused MoE completed") == 2


def _run_native_moe_rank() -> None:
    import torch
    import torch.distributed as dist
    import torch_npu

    rank = int(os.environ["LOCAL_RANK"])
    assert torch_npu.npu.device_count() >= 2
    torch_npu.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=12))
    try:
        _live_logits_pair(device, rank)
        if torch_npu.npu.get_device_name(rank).startswith("Ascend950"):
            _native_a5_moe(device, rank)
        else:
            _native_a3_moe(device, rank)
        torch_npu.npu.synchronize(rank)
        print("native logits and fused MoE completed", flush=True)
    finally:
        dist.destroy_process_group()


def _live_logits_pair(device, rank: int) -> None:
    import torch
    import torch.distributed as dist

    peers = dist.get_world_size()
    assert peers == 2
    local_tokens, hidden, vocab_shard = 16, 64, 32
    shard = torch.full((local_tokens, hidden), rank + 1, device=device, dtype=torch.bfloat16)
    gathered = torch.empty((peers * local_tokens, hidden), device=device, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(gathered, shard)
    weight = torch.full((hidden, vocab_shard), rank + 1, device=device, dtype=torch.bfloat16)
    logits = gathered @ weight
    assert logits.shape == (peers * local_tokens, vocab_shard)
    received = torch.empty_like(logits)
    dist.all_to_all_single(received, logits)
    restored = torch.cat(received.split(local_tokens), dim=1)
    assert restored.device.index == rank and restored.shape == (local_tokens, peers * vocab_shard)
    for peer, columns in enumerate(restored.split(vocab_shard, dim=1)):
        assert (columns == hidden * (rank + 1) * (peer + 1)).all().item()


def _native_a3_moe(device, rank: int) -> None:
    import torch
    import torch.distributed as dist
    import torch_npu

    try:
        from vllm_ascend.utils import enable_custom_op
    except ImportError as error:
        raise AssertionError("coverage gap: vllm-ascend dispatch_ffn_combine provider is unavailable") from error
    assert enable_custom_op(), "coverage gap: vllm-ascend custom operators failed to load"
    dispatch = getattr(torch.ops._C_ascend, "dispatch_ffn_combine", None)
    assert callable(dispatch), "coverage gap: dispatch_ffn_combine is unavailable on this A3 build"
    group = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
    tokens, hidden, gate_width, experts = 16, 1024, 1024, 8
    inputs = torch.ones((tokens, hidden), device=device, dtype=torch.bfloat16)
    ids = torch.full((tokens, 1), (1 - rank) * experts, device=device, dtype=torch.int32)
    probs = torch.ones((tokens, 1), device=device, dtype=torch.float32)
    torch_npu.npu.config.allow_internal_format = True
    for dtype in (torch.int8, torch.int32, torch.bfloat16):
        packed = 8 if dtype == torch.int32 else 1
        weights = tuple(
            [torch_npu.npu_format_cast(torch.zeros((experts, cols, width // packed), device=device, dtype=dtype), 29)]
            for cols, width in ((hidden, gate_width), (gate_width // 2, hidden))
        )
        scales = tuple(
            [torch.ones((experts, width), dtype=torch.float32).view(torch.int32).to(torch.int64).to(device)]
            for width in (gate_width, hidden)
        )
        biases = tuple(
            [torch.zeros((experts, width), device=device, dtype=torch.float32)] if packed > 1 else []
            for width in (gate_width, hidden)
        )
        output = torch.full_like(inputs, float("nan"))
        counts = torch.zeros(experts, device=device, dtype=torch.int32)
        dispatch(
            x=inputs, weight1=weights[0], weight2=weights[1], expert_idx=ids, probs=probs, group=group,
            scale1=scales[0], scale2=scales[1], bias1=biases[0], bias2=biases[1],
            max_output_size=512, world_size=2, out=output, expert_token_nums=counts,
            x_active_mask=torch.ones(tokens, device=device, dtype=torch.bool),
        )
        assert output.device.index == rank and (output == 0).all().item()
        assert counts.sum().item() == tokens


def _native_a5_moe(device, rank: int) -> None:
    import torch
    import torch.distributed as dist
    import torch_npu

    try:
        from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe
    except ImportError as error:
        raise AssertionError("coverage gap: cann_ops_transformer MegaMoE is unavailable on this A5 build") from error
    assert callable(getattr(torch_npu, "npu_dynamic_mx_quant", None)), "coverage gap: MXFP8 quantization is unavailable"
    tokens, hidden, intermediate, experts = 16, 512, 256, 8
    inputs = torch.ones((tokens, hidden), device=device, dtype=torch.bfloat16)
    ids = torch.full((tokens, 1), (1 - rank) * experts, device=device, dtype=torch.int32)
    probs = torch.ones((tokens, 1), device=device, dtype=torch.float32)
    torch_npu.npu.config.allow_internal_format = True
    bank = []
    for cols, width in ((2 * intermediate, hidden), (hidden, intermediate)):
        dense = torch.zeros((experts, cols, width), device=device, dtype=torch.bfloat16)
        payload, scales = torch_npu.npu_dynamic_mx_quant(dense, dst_type=torch.float8_e4m3fn)
        bank.append(([torch_npu.npu_format_cast(payload.transpose(1, 2).contiguous(), 29)], [scales]))
    buffer = get_symm_buffer_for_mega_moe(
        dist.group.WORLD, 2 * experts, tokens, 1, hidden=hidden, intermediate_hidden=intermediate,
        dispatch_quant_mode=4, dispatch_quant_out_dtype=torch.float8_e4m3fn,
    )
    for shared in (False, True):
        shared_args = dict(
            shared_l1_weights=bank[0][0][0][0], shared_l2_weights=bank[1][0][0][0],
            shared_l1_weights_sf=bank[0][1][0][0], shared_l2_weights_sf=bank[1][1][0][0],
        ) if shared else {}
        output, counts = mega_moe(
            inputs, ids, probs, bank[0][0], bank[1][0], buffer,
            l1_weights_sf=bank[0][1], l2_weights_sf=bank[1][1], **shared_args,
        )
        assert output.device.index == rank and output.shape == inputs.shape and (output == 0).all().item()
        assert counts.sum().item() == tokens


if __name__ == "__main__":
    _run_native_moe_rank()
