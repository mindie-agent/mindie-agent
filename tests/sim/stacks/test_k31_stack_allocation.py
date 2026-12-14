# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""K3.1 deployment ingress and startup cache allocation regressions."""

import gzip
import json
import math
import os
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import pytest
from mindie_agent.contracts.ir.capability import QualificationContext, ResolvedDeploymentBinding
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.paired_sfa import minimum_block_size, paired_sfa_group_descriptors
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.op_execution_contracts import OpRuntimeContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter
from mindie_agent.sim.stacks.vllm_ascend.config_solver import (
    VllmAscendResolvedConfig,
    resolve_vllm_ascend_config,
)
from scripts.dev.kimi_k31_ordered_oracle import _positive_input, _stack, bind_capture_runtime
from tests.profiler.live_npu_bench_support import require_live_npu

_RC1 = StackReleasePin.ASCEND_V0340RC1
_NIGHTLY = StackReleasePin.ASCEND_NIGHTLY
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_KV_WITNESS = "V4C-A3-9382-KIMIK31-13L-BF16-SWEEP-RC1-BS1-CTX4K"
_POOL_WITNESSES = (
    (_KV_WITNESS, 2069),
    ("V4C-EXP-A3-KIMIK31-13L-BF16-RC1-BS1-CTX4K", 2272),
    ("V4C-A3-9382-KIMIK31-13L-BF16-QUIET-NIGHTLY-R2", 2451),
    ("V4C-A3-KIMIK31-13L-BF16-QUIET-RC1", 2451),
    ("V4C-EXP-A3-KIMIK31-13L-BF16-FC1-DP1TP4EP4-NIGHTLY-BSPD1-CTX4K", 1203),
)
_QKV_WITNESS = "V4B-A5-KIMIK31-13L-W4A8MXFP-PD-GPROJ-OPROJ-MLP-QKVIPROJ-RC1__ts_clean"
_RECOVER_WITNESSES = (
    "V4B-A5-KIMIK31-13L-W4A8MXFP-RECOVERSSM-DSPARK-MRV2-RC1__ts_clean",
    "V4B-A3-KIMIK31-12L-BF16-PD-RECOVERSSM-NIGHTLY",
)
_ARCHIVE = Path(os.environ.get("MINDIE_K31_ORACLE", "k31_oracle/k31_u133_ordered_silicon.json.gz"))
_SFA_PAGE_TOKENS = 128
pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def captures():
    path = _ARCHIVE
    if not path.is_file():
        pytest.skip("ordered K3.1 silicon capture archive is unavailable")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {entry["pool_entry_id"]: entry for entry in json.load(stream)["entries"]}


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


def _shape(shape):
    return tuple(map(int, shape.strip('"').split(",")))


def _capture_spine(entry):
    meta = entry["capture_meta"]
    options, step = _positive_input(entry, meta, {})
    case = compose_case(entry["model_key"], entry["hw_sku"], options=options)
    return CanonicalOriginSpine(bind_capture_runtime(case, meta, _stack(entry, meta))), step


def test_nightly_memcache_launch_override_sets_physical_cache_pages(captures):
    witness = captures["V4B-A5-KIMIK31-13L-W4A8MXFP-MEMCACHE-NIGHTLY"]
    spine, step = _capture_spine(witness)
    environment = spine.resolve_environment(step)
    abi = next(abi for abi in environment.cache_state_abis if abi.component_role == "mla_latent")
    assert abi.kv_pool_num_blocks.value == 24
    page_shape = next(
        _shape(launch["out_shapes"]) for launch in witness["trace"]["occurrences"]
        if launch["type"] == "AsStrided" and launch["out_shapes"] == '"288,128,1,512"'
    )
    assert abi.physical_key_view_pages(abi.kv_pool_num_blocks.value) == page_shape[0]
    invocation = spine.resolve_invocation(step)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    _, kernels = plan.kernels_by_rank[0]
    observed = Counter(launch["type"] for launch in witness["trace"]["occurrences"])
    predicted = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)
    assert predicted["AsStrided"] == observed["AsStrided"] == 16
    assert predicted["MlaPrologV3"] == observed["MlaPrologV3"] == 3
    assert predicted["QuantBatchMatmulV3"] == observed["QuantBatchMatmulV3"] == 63


@pytest.mark.case_timeout(60)
def test_nightly_pp2_sp_shards_conserve_work_across_stage_boundary(captures):
    witness = captures["V4B-A3-KIMIK31-12L-BF16-PP2-NIGHTLY"]
    spine, step = _capture_spine(witness)
    assert spine.case.runtime.pp_layer_partition.value == (7, 6)
    assert spine.case.runtime.gpu_memory_utilization == 0.45
    invocation = spine.resolve_invocation(step)
    stage_zero_mla = next(
        abi for abi in invocation.environment.cache_state_abis
        if abi.component_role == "mla_latent" and abi.placement.pp_stage == 0
    )
    sfa = next(row for row in witness["trace"]["occurrences"] if row["type"] == "SparseFlashAttentionVllm")
    observed_pages = _shape(sfa["in_shapes"].split(";")[1])[0]
    assert observed_pages == stage_zero_mla.physical_key_view_pages(2050)
    assert abs(stage_zero_mla.kv_pool_num_blocks.value - 2050) / 2050 <= 0.03
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    shards = {witness.occurrence for witness in plan.structural_aliases if witness.occurrence[-1].endswith("sp_shard")}
    assert {stage for _, stage, _, _ in shards} == {0, 1}


@pytest.mark.parametrize("stack", ("vllm-ascend", "raw-eager"))
def test_private_solver_config_projects_to_neutral_step_state(stack):
    assert isinstance(resolve_vllm_ascend_config({"enable_cpu_binding": False}), VllmAscendResolvedConfig)
    case = compose_case("qwen3-30b-a3b", "Ascend950DT_9582", options={
        "layers": 1, "tp": 4, "ep": 4, "runtime_stack": stack, "admission_mode": _PROBE,
        "graph_capture_mode": "none",
    })
    environment = CanonicalOriginSpine(case).resolve_environment(StepRequest("decode", admission_mode=_PROBE))
    state = environment.stack_state
    assert isinstance(state, SealedStackState)
    assert state.stack.value.value == stack
    assert state.model.value.value == case.model.name
    assert state.capture.value == environment.feature_plan.essence.capture
    assert state.speculation.value == environment.feature_plan.essence.speculative
    assert state.sequence_parallel.value == environment.feature_plan.essence.sequence_parallel
    assert {item.name for item in fields(state)} == {
        "model", "stack", "stack_revision", "capture", "speculation", "sequence_parallel",
    }
    assert {"runtime_env", "va_env", "stack_extra_config", "va_profile"}.isdisjoint(
        item.name for item in fields(OpRuntimeContract)
    )
    if stack == "vllm-ascend":
        adapter = VllmAscendStackAdapter()
        catalog = adapter.capability_catalog(state.stack_revision.value)
        context = QualificationContext(
            catalog.stack_id, catalog.stack_revision, "shipping", "decode", "colocated", "A5", (("tp", 4), ("ep", 4)),
            model_facts=(("is_moe", case.model.num_experts > 0),), raw_eager_baseline=True,
        )
        qualified = adapter.qualify_policy(environment.feature_plan.essence, context)
        binding = adapter.resolve_deployment_binding(qualified, context)
        assert isinstance(binding, ResolvedDeploymentBinding)
        assert binding.stack_id.replace("_", "-") == state.stack.value.value
        assert binding.stack_revision == state.stack_revision.value


def _a3_allocation(witness):
    meta = witness["capture_meta"]
    launch = meta["serve_argv"]
    scaling = meta["scaling_receipt"]
    workload = meta["sweep_point"] if "sweep_point" in meta else meta["effective_runtime_config"]["workload"]
    capture = json.loads(_arg(launch, "--compilation-config"))
    stack = _NIGHTLY if witness["image_track"].startswith("nightly") else _RC1
    case = compose_case(witness["model_key"], witness["hw_sku"], options={
        "admission_mode": _PROBE, "quant": "bf16", "kv_cache_dtype": meta["kv_dtype"],
        "layers": scaling["scaled_layers"], "n_routed_experts": scaling["scaled_experts"],
        "tp": int(_arg(launch, "--tensor-parallel-size")), "ep": scaling["ep_size"],
        "prompt_tokens": workload["prompt_tokens"], "output_tokens": workload["max_tokens"],
        "max_num_seqs": int(_arg(launch, "--max-num-seqs")),
        "max_num_batched_tokens": int(_arg(launch, "--max-num-batched-tokens")),
        "max_model_len": int(_arg(launch, "--max-model-len")),
        "enable_force_eplb": meta["enable_force_eplb"],
        "graph_capture_mode": "full",
    })
    case = replace(case, runtime=replace(
        case.runtime, gpu_memory_utilization=float(_arg(launch, "--gpu-memory-utilization")),
        stack_version=stack.value, graph_capture_keys=tuple(capture["cudagraph_capture_sizes"]),
    ))
    spine = CanonicalOriginSpine(case)
    environment = spine.resolve_environment(StepRequest(
        "decode", 1, workload["prompt_tokens"], workload["concurrency"], admission_mode=_PROBE,
    ))
    return witness, spine.case, environment


@pytest.fixture
def a3_allocation(captures):
    return _a3_allocation(captures[_KV_WITNESS])


def test_9382_pool_layout_and_silicon_page_expansion(a3_allocation):
    witness, case, environment = a3_allocation
    abis = environment.cache_state_abis
    mla = next(abi for abi in abis if abi.component_role == "mla_latent")
    index = next(abi for abi in abis if abi.component_role == "index_k")
    recurrent = next(abi for abi in abis if abi.component_role == "recurrent_state")
    binding = environment.checkpoint_quant.cache_state_abi
    assert mla.kv_pool_num_blocks == index.kv_pool_num_blocks == recurrent.kv_pool_num_blocks == binding.kv_pool_num_blocks
    assert recurrent.pool_region.value.block_stride_bytes == mla.pool_region.value.block_stride_bytes
    assert index.pool_region.value.offset_bytes_per_pool_block == 3 * mla.pool_region.value.block_stride_bytes
    assert mla.pool_region.value in binding.kv_pool_regions
    assert mla.expand_manager_blocks((1,)) == tuple(range(12, 24))
    assert binding.kv_block_size_tokens == case.runtime.kv_block_size == 1536

    trace = witness["trace"]["occurrences"]
    conv = next(row for row in trace if row["type"] == "CausalConv1d")
    sfa = next(row for row in trace if row["type"] == "SparseFlashAttentionVllm")
    manager_blocks = _shape(conv["in_shapes"].split(";")[3])[0]
    kernel_blocks, kernel_size = _shape(sfa["in_shapes"].split(";")[1])[:2]
    assert (manager_blocks, kernel_blocks, kernel_size) == (2069, 24828, _SFA_PAGE_TOKENS)
    assert mla.physical_key_view_pages(manager_blocks) == kernel_blocks


def test_paired_sfa_reads_materialize_the_resolved_pool(a3_allocation):
    witness, case, environment = a3_allocation
    sweep = witness["capture_meta"]["sweep_point"]
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest(
        "decode", 1, sweep["prompt_tokens"], sweep["concurrency"], admission_mode=_PROBE,
    ))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    _, kernels = plan.kernels_by_rank[0]
    readers = [
        (index, kernel) for index, kernel in enumerate(kernels)
        if kernel.abi_binding.device_kernel_expansion == ("SparseFlashAttentionVllm",)
    ]
    assert readers
    mla = next(abi for abi in environment.cache_state_abis if abi.component_role == "mla_latent")
    pages = mla.physical_key_view_pages(mla.kv_pool_num_blocks.value)
    for index, reader in readers:
        copies = kernels[index - 3:index]
        assert [copy.abi_binding.device_kernel_expansion for copy in copies] == [("Slice",)] * 3
        ports = {port.port_name: port for port in reader.input_ports}
        for name, copy in zip(("key", "value", "key_rope"), copies, strict=True):
            port = ports[name]
            assert port.producer_op_id == copy.occurrence_key[-1]
            assert port.logical_shape[:2] == (pages, _SFA_PAGE_TOKENS)
            assert copy.inputs[0].affine_view.value.shape == port.logical_shape


@pytest.mark.parametrize(("entry_id", "expected_blocks"), _POOL_WITNESSES)
def test_a3_first_principles_pool_count(captures, entry_id, expected_blocks):
    witness = captures[entry_id]
    spine, step = _capture_spine(witness)
    environment = spine.resolve_environment(step)
    case = spine.case
    meta = witness["capture_meta"]
    runtime = case.runtime
    full_layers = meta["scaling_receipt"]["hf_overrides"]["linear_attn_config.full_attn_layers"]
    mla = next(layer for layer in case.model.layer_plans if layer.attention == "mla")
    state = next(layer for layer in case.model.layer_plans if layer.attention == "kda")
    state_bytes = (state.recurrent_state_elements * 4 + state.conv_state_elements * 2) // runtime.parallel.tp
    mla_row = 2 * (mla.kv_lora_rank + mla.qk_rope_head_dim)
    manager_tokens = math.ceil(state_bytes / (mla_row * _SFA_PAGE_TOKENS)) * _SFA_PAGE_TOKENS
    pool_stride = len(full_layers) * manager_tokens * (mla_row + 2 * mla.index_dim)

    assert all(die.hbm_bytes == 64 * 1024**3 and die.aclrt_total_hbm_bytes == 65_798_000_000
               for die in case.machine.dies)
    binding = environment.checkpoint_quant.cache_state_abi
    predicted = binding.kv_pool_num_blocks.value
    assert pool_stride == binding.kv_pool_regions[0].slab_bytes_per_pool_block
    sfa = next(row for row in witness["trace"]["occurrences"] if row["type"] == "SparseFlashAttentionVllm")
    observed_pages = _shape(sfa["in_shapes"].split(";")[1])[0]
    assert observed_pages == expected_blocks * manager_tokens // _SFA_PAGE_TOKENS
    assert abs(predicted - expected_blocks) / expected_blocks <= 0.03


def test_a5_sweep_startup_pool_count(captures):
    witness = captures["V4-A5-KIMIK31-13L-W4A8MXFP-SWEEP-RC1__bs1_ctx4k"]
    spine, step = _capture_spine(witness)
    environment = spine.resolve_environment(step)
    die = spine.case.machine.dies[0]
    assert die.hbm_bytes == 96 * 1024**3
    assert die.aclrt_total_hbm_bytes == 98_515_812_352
    mla = next(abi for abi in environment.cache_state_abis if abi.component_role == "mla_latent")
    predicted_pages = mla.physical_key_view_pages(mla.kv_pool_num_blocks.value)
    sfa = next(row for row in witness["trace"]["occurrences"] if row["type"] == "SparseFlashAttentionVllm")
    observed_pages = _shape(sfa["in_shapes"].split(";")[1])[0]
    assert observed_pages == 57_540
    assert abs(predicted_pages - observed_pages) / observed_pages <= 0.04


@pytest.mark.live_npu
def test_paired_sfa_device_slab_with_explicit_manager_blocks():
    torch, _torch_npu = require_live_npu()
    case = compose_case("kimi-k3.1", "Ascend910_9382", options={
        "admission_mode": _PROBE, "quant": "bf16", "kv_cache_dtype": "bf16", "layers": 4,
        "n_routed_experts": 64, "tp": 4, "ep": 4,
    })
    blocks = 2
    runtime = replace(
        case.runtime,
        execution_overrides=replace(case.runtime.execution_overrides, num_gpu_blocks_override=Slot.of(blocks)),
    )
    env = CanonicalOriginSpine(replace(case, runtime=runtime)).resolve_environment(StepRequest(
        "decode", admission_mode=_PROBE,
    ))
    binding = env.checkpoint_quant.cache_state_abi
    assert binding.kv_pool_num_blocks.value == blocks
    mla = next(abi for abi in env.cache_state_abis if abi.component_role == "mla_latent")
    state = next(abi for abi in env.cache_state_abis if abi.component_role == "recurrent_state")
    index = next(abi for abi in env.cache_state_abis if abi.component_role == "index_k")
    mla_region, state_region, index_region = (abi.pool_region.value for abi in (mla, state, index))
    slab = torch.zeros((blocks * mla_region.slab_bytes_per_pool_block,), device="npu", dtype=torch.uint8)
    mla_pages = slab.narrow(0, blocks * mla_region.offset_bytes_per_pool_block, blocks * mla_region.block_stride_bytes)
    mla_pages = mla_pages.view(mla.physical_key_view_pages(blocks), -1)
    recurrent_block = slab.narrow(0, blocks * state_region.offset_bytes_per_pool_block, state_region.block_stride_bytes)
    index_pages = slab.narrow(0, blocks * index_region.offset_bytes_per_pool_block, blocks * index_region.block_stride_bytes)
    recurrent_block.fill_(9)
    assert int(mla_pages[mla.pages_per_manager_block - 1, -1].item()) == 9
    assert int(mla_pages[mla.pages_per_manager_block, 0].item()) == 0
    assert int(index_pages.sum().item()) == 0


@pytest.mark.parametrize("entry_id", _RECOVER_WITNESSES)
def test_recoverssm_reserves_compact_overlay_and_keeps_guard(captures, entry_id):
    witness = captures[entry_id]
    meta = witness["capture_meta"]
    effective = meta["effective_runtime_config"]
    mesh = effective.get("d_parallel", effective.get("parallel"))
    launch = meta.get("d_argv", meta.get("serve_argv"))
    revision = _NIGHTLY if "nightly" in witness["image_track"] else _RC1
    proposals = meta["speculative_config"]["num_speculative_tokens"]
    case = compose_case(witness["model_key"], witness["hw_sku"], options={
        "admission_mode": _PROBE, "layers": meta["scaling"]["scaled_layers"],
        "n_routed_experts": meta["scaling"]["scaled_experts"], "quant": (
            "bf16" if meta["quant"] == "BF16" else "w4a8_mxfp"
        ),
        "kv_cache_dtype": meta["kv_dtype"], "tp": mesh["tp"], "dp": mesh["dp"], "ep": mesh["ep_size"],
        "role": "pd_decode" if "d_argv" in meta else "colocated", "recover_ssm": True,
        "block_size": int(_arg(launch, "--block-size")), "spec_method": "dspark",
        "mtp_proposal_tokens": proposals, "mtp_acceptance_length": 3,
        "prompt_tokens": 4096, "output_tokens": 24, "graph_capture_mode": "full",
    })
    case = replace(case, runtime=replace(case.runtime, stack_version=revision.value))
    runtime = replace(
        case.runtime,
        recover_ssm=True,
        speculative_input=replace(
            case.runtime.speculative_input,
            num_speculative_state_blocks=Slot.of(proposals),
        ),
    )
    block = minimum_block_size(
        case.model, proposals=proposals, runtime=Slot.of(runtime), kernel_block_size=Slot.of(_SFA_PAGE_TOKENS),
    )
    env = CanonicalOriginSpine(case).resolve_environment(StepRequest("decode", 1, 4096, 1, admission_mode=_PROBE))
    assert env.feature_plan.speculative.recover_ssm_enabled
    assert env.checkpoint_quant.cache_state_abi.kv_block_size_tokens == block
    draft = [abi.pool_region.value for abi in env.cache_state_abis if abi.scope == "draft" and abi.pool_region.present]
    index = [abi.pool_region.value for abi in env.cache_state_abis if abi.component_role == "index_k"]
    assert draft and index
    assert min(region.offset_bytes_per_pool_block for region in draft) >= max(
        region.offset_bytes_per_pool_block + region.block_stride_bytes for region in index
    )
    runtime = replace(runtime, kv_block_size=block)
    stages = dict.fromkeys(range(case.model.layers), 0)
    group = paired_sfa_group_descriptors(replace(case, runtime=runtime), stages, proposals + 1)[0]
    assert group.overlay_region == "mla_kda_overlay"
    assert group.index_pages_per_manager_block * group.index_kernel_block_size == block
    with pytest.raises(ModelingError, match="paired_sfa_block_too_small_for_recurrent_page"):
        paired_sfa_group_descriptors(
            replace(case, runtime=replace(runtime, recover_ssm=False)), stages, proposals + 1,
        )
    with pytest.raises(ModelingError, match="paired_sfa_block_too_small_for_recurrent_page"):
        paired_sfa_group_descriptors(
            replace(case, runtime=replace(runtime, kv_block_size=block - _SFA_PAGE_TOKENS)), stages, proposals + 1,
        )


def test_rc1_kimi_qkv_tp_matches_silicon_and_nightly_rejects(captures):
    witness = captures[_QKV_WITNESS]
    meta = witness["capture_meta"]
    assert _RC1.value.endswith(witness["vllm_ascend_git_sha"][:8])
    launch = meta["d_argv"]
    mesh = meta["effective_runtime_config"]["d_parallel"]
    assert json.loads(_arg(launch, "--kv-transfer-config"))["kv_role"] == "kv_consumer"
    options = {
        "stack_version": _RC1.value,
        "additional_config": json.loads(_arg(launch, "--additional-config")),
        "compilation_config": json.loads(_arg(launch, "--compilation-config")),
        "max_num_seqs": int(_arg(launch, "--max-num-seqs")),
        "max_num_batched_tokens": int(_arg(launch, "--max-num-batched-tokens")),
    }
    case = compose_case(witness["model_key"], witness["hw_sku"], options={
        "admission_mode": _PROBE, "layers": meta["scaling"]["scaled_layers"],
        "n_routed_experts": meta["scaling"]["scaled_experts"], "quant": "w4a8_mxfp",
        "tp": mesh["tp"], "dp": mesh["dp"], "ep": mesh["ep_size"], "role": "pd_decode",
        "prompt_tokens": 4096, "output_tokens": 8,
    })
    adapter = VllmAscendStackAdapter()
    resolved = adapter.resolve_options(
        case.model, case.machine, case.runtime.parallel, role="pd_decode", track="shipping",
        requested_options=options, field_origins={},
    )
    widths = dict(dict(resolved.effective_mechanisms)["scoped_tp_config"])
    assert widths["qkv_iproj_tp"] == 2
    assert witness["trace"]["csv_file"].endswith("kernel_details_decode_rank0.csv")
    layer = next(layer for layer in case.model.layer_plans if layer.attention == "kda")
    qkv_width = 3 * layer.linear_heads * layer.linear_head_dim // widths["qkv_iproj_tp"]
    qkv = next(row for row in witness["trace"]["occurrences"] if row["type"] == "QuantBatchMatmulV3")
    assert _shape(qkv["out_shapes"])[-1] == qkv_width == 18432
    with pytest.raises(ModelingError, match="GLM-5.3-Flash only"):
        adapter.resolve_options(
            case.model, case.machine, case.runtime.parallel, role="pd_decode", track="shipping",
            requested_options={**options, "stack_version": _NIGHTLY.value}, field_origins={},
        )
    composed = compose_case(witness["model_key"], witness["hw_sku"], options={
        "admission_mode": _PROBE, "layers": meta["scaling"]["scaled_layers"],
        "n_routed_experts": meta["scaling"]["scaled_experts"], "quant": "w4a8_mxfp",
        "tp": mesh["tp"], "dp": mesh["dp"], "ep": mesh["ep_size"], "role": "pd_decode",
        "prompt_tokens": 4096, "output_tokens": 8, "graph_capture_mode": "full",
        "max_num_seqs": options["max_num_seqs"], "max_num_batched_tokens": options["max_num_batched_tokens"],
        "scoped_tp_config": widths,
    })
    step = StepRequest("decode", 1, 4096, 1, admission_mode=_PROBE)
    assert composed.runtime.parallel.linear_sharding.width("linear_attention") == widths["qkv_iproj_tp"]
    assert CanonicalOriginSpine(composed).resolve_environment(step).stack_state.stack_revision.value == _RC1.value
    nightly = replace(composed, runtime=replace(composed.runtime, stack_version=_NIGHTLY.value))
    with pytest.raises(ModelingError, match="GLM-5.3-Flash only"):
        CanonicalOriginSpine(nightly).resolve_environment(step)
