# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A5 SKU registration, native attention and KDA binding, and HBM admission."""

from __future__ import annotations

import json
from inspect import getclosurevars

import pytest
from mindie_agent.profiler.__main__ import main
from mindie_agent.profiler.bench import campaign_runner, env_fingerprint, l0_presets, timing
from mindie_agent.profiler.bench.operators import build_operator_enqueue
from mindie_agent.profiler.bench.operators_recurrent_state import _build_chunk_kda
from mindie_agent.profiler.bench.subgraph_runtime import OperatorExecutor
from mindie_agent.profiler.bench.timing_ring import resolve_l2_bytes
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    admit_live_npu_context,
    live_env_fingerprint,
    live_operator_executor,
    seal_raw_bench_plan,
)

A5_SKUS = ("Ascend950DT_9572", "Ascend950DT_9581", "Ascend950DT_9582", "Ascend950PR_9579", "Ascend950PR_958b")


def _protocol(context):
    return timing.MeasurementProtocol(context["runtime"], warmups=0, trials=1, repeats=2)


def _operands(enqueue):
    # Inspect the real closure's already allocated operands before launching the native operator.
    return getclosurevars(getclosurevars(enqueue).nonlocals["step_fn"]).nonlocals


def _budget_receipt(case, tmp_path, cap):
    executor = OperatorExecutor(None, {"budget": {"cap_bytes": cap}})
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(None), warmups=0, trials=1, repeats=1)
    manifest = campaign_runner.run_campaign(
        _v1_plan(case), campaign_dir=tmp_path,
        env_fingerprint=env_fingerprint.probe_env_fingerprint(sku="Ascend950DT_9582", environ={}),
        executor=executor, protocol=protocol,
    )
    assert manifest["cases"] == []
    assert executor.built == executor.outputs == {}
    return manifest["blocked_cases"][0]


def _v1_plan(case: dict, *, sku: str = "Ascend950DT_9582") -> dict:
    node = {
        "node_id": "n0",
        "kind": "operator",
        "builder": case["builder"],
        "op": case.get("op", case["builder"]),
        "dtype": case.get("dtype", "bf16"),
        "shape": dict(case["shape"]),
        **({k: case[k] for k in ("causal", "paged", "block_size") if k in case}),
    }
    return seal_raw_bench_plan({
        "schema": "mindie-bench-subgraph-plan/1",
        "plan_id": "rc2-unit",
        "sku": sku,
        "execution_modes": ["eager"],
        "cases": [{
            "warmup": 0, "iterations": 2, "timing_mode": "eager",
            **case,
            "nodes": [node],
            "edges": [],
            "timed_boundary": {"include": ["n0"]},
        }],
    })


@pytest.mark.parametrize("hardware", A5_SKUS)
def test_a5_sku_registered_end_to_end(hardware, capsys):
    assert hardware in l0_presets.A5_SKUS and hardware in l0_presets.SUPPORTED_SKUS
    assert resolve_l2_bytes(None, sku=hardware) == (112 if hardware == "Ascend950PR_958b" else 128) * timing.MIB
    argv = ["bench", "sku", "--sku", hardware, "--dry-run", "--domain", "5", "--dtype", "bf16"]
    assert main(argv) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "dry_run"
    assert output["sku"] == hardware
    assert output["case_count"] > 0


def _causal_prefill():
    return {
        "case_id": "causal.768", "builder": "fusion_attention", "op": "npu_fusion_attention",
        "dtype": "bf16", "split": "heldout", "phase": "prefill", "causal": True,
        "shape": {"tokens": 768, "seq_len": 768, "heads": 8, "kv_heads": 2, "head_dim": 128},
    }


def test_causal_prefill_budget_counts_compressed_mask(tmp_path):
    case = _causal_prefill()
    qkv_bytes = 768 * (8 + 2 * 2) * 128 * 2
    mask_bytes = 2048 ** 2
    assert timing.estimate_working_set_bytes(case) == qkv_bytes + mask_bytes
    refused = _budget_receipt(case, tmp_path / "refused", qkv_bytes + mask_bytes - 1)
    assert refused["status"] == "over_budget"
    assert refused["stats_us"] is None and refused["measured_ns"] is None


@pytest.mark.live_npu
def test_causal_prefill_binds_compressed_mask_and_reports_triangular_pairs(tmp_path):
    torch, context, executor = live_operator_executor(l2_bytes=None)
    case = _causal_prefill()
    context["_actual_shape"] = {}
    enqueue = build_operator_enqueue(torch, case, context)
    bound = _operands(enqueue)
    q, k = bound["q_ring"][0], bound["k_ring"][0]
    launch = bound["causal_kwargs"]
    assert q.shape[0] * k.shape[0] == 589_824
    assert bound["actual_seq_q"] == bound["actual_seq_kv"] == [768]
    assert launch["sparse_mode"] == 2
    mask = launch["atten_mask"]
    assert mask.shape == (2048, 2048) and mask.nbytes == 2048 ** 2
    assert mask.device == q.device and mask.dtype is torch.uint8
    assert torch.equal(mask[:3, :3].cpu(), torch.ones((3, 3), dtype=torch.uint8).triu(1))
    executed = campaign_runner.run_campaign(
        _v1_plan(case), campaign_dir=tmp_path / "ok", env_fingerprint=live_env_fingerprint(),
        executor=executor, protocol=_protocol(context),
    )
    assert executed["blocked_cases"] == [], executed
    [record] = executed["cases"]
    assert record["status"] == "ok"
    assert record["actual_executed_shape"]["query_key_pairs"] == 295_296
    assert record["actual_executed_shape"]["sparse_mode"] == 2


def _compact_chunk_kda(dtype):
    return {
        "builder": "chunk_kda_fwd", "op": "chunk_kda_fwd", "dtype": dtype,
        "shape": {"tokens": 64, "seq_len": 64, "heads": 2, "head_dim": 128, "state_dtype": "fp32"},
    }


@pytest.fixture(scope="module")
def chunk_kda_runtime(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        cache = tmp_path_factory.mktemp("chunk-kda-triton")
        env.setenv("TRITON_CACHE_DIR", str(cache))
        torch, _, context = admit_live_npu_context(l2_bytes=None)
        module = pytest.importorskip("vllm_ascend.ops.triton.kda.kda")
        # Compile the two dtype signatures once. Each test still launches its actual provider entry point.
        for dtype in ("bf16", "fp16"):
            _build_chunk_kda(torch, _compact_chunk_kda(dtype), context, module.chunk_kda_fwd)()
        torch.npu.synchronize()
        yield torch, context, module


@pytest.mark.live_npu
@pytest.mark.parametrize("provider", ("chunk_kda_fwd", "chunk_kda"))
@pytest.mark.parametrize("dtype", ("bf16", "fp16"))
def test_chunk_kda_calls_provider_with_fp32_initial_state(provider, dtype, chunk_kda_runtime):
    torch, admitted, module = chunk_kda_runtime
    context = dict(admitted)
    case = _compact_chunk_kda(dtype)
    context["_actual_shape"] = {}
    op = getattr(module, provider)
    enqueue = _build_chunk_kda(torch, case, context, op)
    bound = _operands(enqueue)
    assert bound["op"] is op
    assert bound["scale"] == pytest.approx(128 ** -0.5)
    assert bound["state"].dtype is torch.float32
    actual = context["_actual_shape"]
    assert actual["state_dtype"] == "fp32"
    beta_dtype = "fp32" if dtype == "fp16" else dtype
    for operand, label in zip(("q", "k", "v", "gate", "beta", "state"),
                              (dtype, dtype, dtype, "fp32", beta_dtype, "fp32"), strict=True):
        name = "g" if operand == "gate" else operand
        tensor = bound[operand][0] if operand in ("q", "k", "v") else bound[operand]
        assert actual[f"{name}_shape"] == list(tensor.shape)
        assert actual[f"{name}_dtype"] == label
    output, final_state = enqueue()
    assert output.shape == (1, 64, 2, 128)
    assert final_state is None
    torch.npu.synchronize()


def _chunk_kda_case():
    return {
        "case_id": "kda.768", "builder": "chunk_kda_fwd", "op": "chunk_kda_fwd",
        "dtype": "bf16", "split": "heldout", "phase": "prefill",
        "shape": {"tokens": 768, "seq_len": 768, "heads": 2, "head_dim": 128, "state_dtype": "fp32"},
    }


@pytest.mark.parametrize("cap_bytes", (2_100_224, 5_639_167, 5_639_168))
def test_chunk_kda_checks_provider_peak_before_allocating(tmp_path, cap_bytes):
    case = _chunk_kda_case()
    peak = 5_639_168
    assert timing.estimate_working_set_bytes(case) == peak
    assert timing.case_over_budget(case, {"cap_bytes": cap_bytes}) is (cap_bytes < peak)
    if cap_bytes < peak:
        result = _budget_receipt(case, tmp_path / "kda-refused", cap_bytes)
        assert result["status"] == "over_budget"
        assert result["stats_us"] is None
        assert result["measured_ns"] is None


@pytest.mark.live_npu
def test_chunk_kda_builder_refuses_before_native_allocation():
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    provider = pytest.importorskip("vllm_ascend.ops.triton.kda.kda").chunk_kda_fwd
    context["budget"] = {"cap_bytes": 5_639_167}
    before = torch.npu.memory_allocated()
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        _build_chunk_kda(torch, _chunk_kda_case(), context, provider)
    assert torch.npu.memory_allocated() == before


@pytest.mark.live_npu
@pytest.mark.parametrize("builder", ("fused_infer_attention", "absorbed_mla"))
@pytest.mark.parametrize(("batch", "q_len"), ((4, 1), (1, 8)))
def test_paged_decode_passes_batch_and_query_shape_to_kernel(builder, batch, q_len):
    case = {
        "builder": builder, "op": builder, "dtype": "bf16", "paged": True, "block_size": 128,
        "shape": {
            "tokens": batch * q_len, "sequences": batch, "q_len": q_len,
            "seq_len": 256, "heads": 8, "kv_heads": 1, "head_dim": 128, "block_size": 128,
        },
    }
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    context["_actual_shape"] = {}
    enqueue = build_operator_enqueue(torch, case, context)
    bound = _operands(enqueue)
    assert bound["block_table"].shape == (batch, 2)
    assert bound["block_table"].cpu().flatten().tolist() == list(range(batch * 2))
    assert bound["actual_seq_q"] == list(range(q_len, batch * q_len + 1, q_len))
    kv_key = "actual_seq_kv" if builder == "absorbed_mla" else "kv_lens"
    assert bound[kv_key] == [256] * batch
    actual = context["_actual_shape"]
    assert actual["sequences"] == batch and actual["q_len"] == q_len
    output = enqueue()[0]
    assert output.device.type == "npu"
    assert output.numel() == batch * q_len * 8 * (512 if builder == "absorbed_mla" else 128)
    torch.npu.synchronize()


@pytest.mark.live_npu
@pytest.mark.parametrize("builder", ("recurrent_gated_delta_rule", "fused_recurrent_kda"))
def test_recurrent_cases_execute_the_planned_batch_queries_and_state(builder):
    case = {
        "builder": builder, "op": builder, "dtype": "bf16",
        "shape": {"tokens": 16, "sequences": 4, "q_len": 4, "state_len": 32, "heads": 2, "head_dim": 128},
    }
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    context["_actual_shape"] = {}
    enqueue = build_operator_enqueue(torch, case, context)
    bound = _operands(enqueue)
    kda = builder == "fused_recurrent_kda"
    assert bound["state"].shape == (32, 2, 128, 128)
    if kda:
        assert bound["offsets"].cpu().tolist() == [0, 4, 8, 12, 16]
        assert bound["state_idx"].shape == (4, 4)
        assert bound["q"][0].shape == (1, 16, 2, 128)
    else:
        values = [0, 4, 4, 4, 4] if bound["op"].__module__.startswith("fla_npu") else [4] * 4
        assert bound["lengths"].cpu().tolist() == values
        assert bound["state_idx"].shape == (16,)
        assert bound["q"][0].shape == (16, 2, 128)
    enqueue()
    torch.npu.synchronize()


def _indexed_kda_case():
    return {
        "case_id": "indexed.kda", "builder": "fused_recurrent_kda", "op": "fused_recurrent_kda",
        "dtype": "bf16", "split": "train", "phase": "decode",
        "shape": {"tokens": 256, "sequences": 64, "q_len": 4, "state_len": 512, "heads": 8, "head_dim": 128},
    }


def test_indexed_kda_refuses_before_allocating_at_original_byte_cap(tmp_path):
    case = _indexed_kda_case()
    assert timing.estimate_working_set_bytes(case) == 271_587_588
    result = _budget_receipt(case, tmp_path / "ikda-refused", 270_008_320)
    assert result["status"] == "over_budget"
    assert result["measured_ns"] is None and result["stats_us"] is None


@pytest.mark.live_npu
def test_indexed_kda_builder_refuses_before_native_allocation():
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    context["budget"] = {"cap_bytes": 270_008_320}
    before = torch.npu.memory_allocated()
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        build_operator_enqueue(torch, _indexed_kda_case(), context)
    assert torch.npu.memory_allocated() == before


@pytest.mark.live_npu
@pytest.mark.parametrize("builder", ("fusion_attention", "dcp_lse_attention_merge"))
def test_long_shapes_execute_full_dimensions_without_clamping(builder):
    case = {
        "builder": builder, "op": builder, "dtype": "bf16",
        "shape": {"tokens": 262144, "seq_len": 262144, "heads": 32, "kv_heads": 8, "head_dim": 128},
    }
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    context.update(budget={"cap_bytes": 8 * 1024 ** 3}, _actual_shape={})
    enqueue = build_operator_enqueue(torch, case, context)
    assert context["_actual_shape"]["heads"] == 32
    assert context["_actual_shape"]["tokens"] == 262144
    bound = _operands(enqueue)
    tensor = bound["q_ring"][0] if builder == "fusion_attention" else bound["outs"][0][0]
    assert tensor.shape == (262144, 32, 128)


@pytest.mark.live_npu
def test_failed_timing_invocation_records_blocked_status(tmp_path):
    # Deliberately request a DSA head width that the native SparseFlashAttention ABI rejects.
    case = {
        "case_id": "fail.timing", "builder": "sparse_flash_attention", "op": "sparse_flash_attention",
        "dtype": "bf16", "split": "train", "phase": "prefill",
        "shape": {"tokens": 4, "heads": 8, "kv_heads": 1, "head_dim": 128, "seq_len": 128},
    }
    _, context, executor = live_operator_executor(l2_bytes=None)
    protocol = _protocol(context)
    result = campaign_runner.run_campaign(
        _v1_plan(case), campaign_dir=tmp_path / "fail-camp", env_fingerprint=live_env_fingerprint(),
        executor=executor, protocol=protocol,
    )
    [blocked] = result["blocked_cases"]
    assert blocked["status"] == "failed"
    assert "aclnnSparseFlashAttention" in blocked["reason"]
    assert result["cases"] == []
    assert result["executed_case_count"] == 1
    assert blocked["measured_ns"] is None
