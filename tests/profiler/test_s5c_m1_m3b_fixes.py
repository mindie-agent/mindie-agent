# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S5C dispatch and same-stream collective timing regressions."""

import sys
from contextlib import contextmanager
from datetime import timedelta
from inspect import getclosurevars

import pytest
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.campaign_runner import _execute_measured_case
from mindie_agent.profiler.bench.campaign_store import canonical_key_digest, normalize_canonical_key
from mindie_agent.profiler.bench.fabric_probe_script_template import PROBE_TEMPLATE
from mindie_agent.profiler.bench.observations import ObservationJournal, _emit_case_observations
from mindie_agent.profiler.bench.operators_recurrent_mhc import (
    _conv1d_aligned_dims,
    _unflatten_vocab_embedding_dims,
    build_strided_gather,
    build_vector_pack_indices,
)
from mindie_agent.profiler.bench.planner import BackendCapabilities, compile_wire_case
from mindie_agent.profiler.bench.subgraph_runtime import (
    OperatorExecutor,
    TorchJointRuntime,
    _capture_and_time_graph,
    _make_collective_rendezvous,
    _make_probe_reducer,
    rank_call,
)
from mindie_agent.profiler.bench.timing import (
    COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
    MeasurementProtocol,
    StreamBlocker,
    TorchTimingRuntime,
    calibrate_blocker,
)
from mindie_agent.profiler.bench.timing_ring import make_blocker_unit_op
from tests.profiler.live_npu_bench_support import require_live_npu

RENDEZVOUS = COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE


@pytest.fixture(scope="module")
def triton_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("triton-cache")


@pytest.fixture
def npu(tmp_path, monkeypatch, triton_cache):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_cache))
    torch, torch_npu = require_live_npu()
    return torch, {"torch_npu": torch_npu, "device": {"ordinal": 0}, "soc_arch": "A5"}


@pytest.fixture
def hccl(npu, tmp_path):
    torch, base = npu
    dist = torch.distributed
    dist.init_process_group(
        "hccl",
        store=dist.FileStore(str(tmp_path / "hccl"), 1),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=4),
    )
    runtime = TorchJointRuntime(torch)
    runtime.dist, runtime.initialized = dist, dist.is_initialized()
    ctx = {**base, "dist": dist, "dist_initialized": True, "rank": 0, "world_size": 1}
    try:
        yield torch, ctx, runtime, OperatorExecutor(torch, ctx)
    finally:
        runtime.close()


@contextmanager
def _observe_calls(*functions):
    codes = {func.__code__: func.__name__ for func in functions}
    seen = []
    previous = sys.getprofile()

    def observe(frame, event, _arg):
        if event == "call" and frame.f_code in codes:
            seen.append(
                (
                    codes[frame.f_code],
                    {
                        key: value
                        for key, value in frame.f_locals.items()
                        if key in {"phase", "event", "stream"}
                    },
                )
            )

    sys.setprofile(observe)
    try:
        yield seen
    finally:
        sys.setprofile(previous)


def _blocker(torch, runtime, *, target_ms=2.5):
    unit = make_blocker_unit_op(torch, 0, size=4096)
    state = calibrate_blocker(
        runtime, unit, blocker=StreamBlocker(target_ms=target_ms, max_repeats=512)
    )
    return state.build_arm(unit), state.receipt()


@pytest.mark.live_npu
def test_m3b_event_timer_calls_rendezvous_after_blocker_wait_and_before_start_record(hccl):
    torch, _, runtime, executor = hccl
    rt = TorchTimingRuntime(torch)
    proto = MeasurementProtocol(rt, warmups=1, trials=1, repeats=2)
    # The profile callback adds host work around event record and rendezvous.
    # Give that observation enough calibrated device hold time.
    arm, receipt = _blocker(torch, rt, target_ms=6.0)
    stream = rt.new_stream()
    rendezvous = _make_collective_rendezvous(runtime, executor)
    target = torch.zeros(2048, dtype=torch.bfloat16, device="npu:0")

    def enqueue():
        return torch.distributed.all_reduce(target)

    options = {
        "stream": stream,
        "blocker": arm,
        "blocker_ms": receipt["estimated_ms"],
        "blocker_net_hold_ms": receipt["effective_hold_ms"],
        "blocker_stream": proto.blocker_stream,
        "blocker_done": proto.blocker_done,
        "rendezvous": rendezvous,
    }
    assert receipt["calibrated"] is True
    assert callable(rendezvous)
    with rt.stream_context(stream):
        rendezvous()
        enqueue()
    rt.synchronize()
    proto.timer.measure(enqueue, **options)
    with _observe_calls(rt.record, rt.wait_event, rendezvous, enqueue, rank_call) as calls:
        sample = proto.timer.measure(enqueue, **options)
    names = [name for name, _ in calls]
    assert names == [
        "record",
        "wait_event",
        "_rendezvous",
        "rank_call",
        "record",
        "enqueue",
        "record",
    ]
    assert calls[1][1]["event"] is proto.blocker_done
    assert calls[4][1]["event"] is proto.timer.start
    assert calls[6][1]["event"] is proto.timer.end
    assert calls[4][1]["stream"] is stream
    assert calls[3][1]["phase"] == "hccl_barrier_wait"
    assert sample["duration_us"] > 0
    assert sample["stream_saturated_qualified"] is True, sample

    with _observe_calls(rt.record, rt.wait_event, rendezvous, enqueue) as calls:
        burst = proto.timer.measure_burst(enqueue, 2, **options)
    assert [name for name, _ in calls] == [
        "record",
        "wait_event",
        "_rendezvous",
        "record",
        "enqueue",
        "record",
        "record",
        "enqueue",
        "record",
    ]
    assert len(burst["durations_us"]) == 2
    assert all(duration > 0 for duration in burst["durations_us"])


@pytest.mark.live_npu
def test_m3b_measurement_protocol_stamps_collective_rendezvous_and_runs_lockstep(hccl, tmp_path):
    torch, _, runtime, executor = hccl
    rt = TorchTimingRuntime(torch)
    proto = MeasurementProtocol(rt, warmups=1, trials=1, repeats=3)
    arm, receipt = _blocker(torch, rt)
    rendezvous = _make_collective_rendezvous(runtime, executor)
    target = torch.zeros(2048, dtype=torch.bfloat16, device="npu:0")

    def enqueue():
        torch.distributed.all_reduce(target)
        return target

    with _observe_calls(rendezvous) as calls:
        payload = proto.run(
            enqueue,
            case_id="m3b-live",
            kind="collective",
            nbytes=4096,
            blocker=arm,
            blocker_receipt=receipt,
            collective_rendezvous=rendezvous,
            collective_rendezvous_kind=RENDEZVOUS,
            probe_reduce=_make_probe_reducer(runtime, executor),
            world_size=1,
        )
    assert payload["collective_rendezvous"] == RENDEZVOUS
    assert payload["stream_saturated"] is True
    assert payload["spmd_lockstep"] is True
    assert len(calls) == 7
    assert payload["minimum_ms"] > 0
    plain = proto.run(target.zero_, case_id="m3b-plain", kind="operator", nbytes=4096)
    assert plain["collective_rendezvous"] is None

    journal = ObservationJournal(tmp_path / "obs.jsonl")
    _emit_case_observations(
        journal,
        {"plan_id": "m3b", "sku": "Ascend950DT_9582"},
        _collective_case([0]),
        {"status": "ok", "eager": payload, "validated": True},
        "m3b-run",
        "s1_joint",
        rank=0,
    )
    *rows, complete = journal.records()
    assert len(rows) == 6
    assert all(row["collective_rendezvous"] == RENDEZVOUS for row in rows)
    assert all(row["identity"]["execution"]["collective_rendezvous"] == RENDEZVOUS for row in rows)
    assert complete["summary"]["collective_rendezvous"] == RENDEZVOUS


@pytest.mark.live_npu
def test_m3b_execute_joint_case_keeps_rendezvous_out_of_aclgraph_capture(hccl):
    torch, _, runtime, executor = hccl
    rt = TorchTimingRuntime(torch)
    proto = MeasurementProtocol(rt, warmups=1, trials=1, repeats=2)
    arm, receipt = _blocker(torch, rt)
    rendezvous = _make_collective_rendezvous(runtime, executor)
    target = torch.zeros(2048, dtype=torch.bfloat16, device="npu:0")
    output = torch.empty_like(target)
    node = {"node_id": "n0", "kind": "collective", "builder": "all_reduce"}

    def launch():
        output.copy_(target)
        torch.distributed.all_reduce(output)
        return [output]

    with _observe_calls(runtime.capture, runtime.replay, rendezvous, launch) as calls:
        timing, capture, agree, qualified = _capture_and_time_graph(
            executor,
            runtime,
            proto,
            {"case_id": "m3b-graph"},
            [node],
            launch,
            {
                "kind": "collective",
                "nbytes": 4096,
                "blocker": arm,
                "blocker_receipt": receipt,
                "collective_rendezvous": rendezvous,
                "collective_rendezvous_kind": RENDEZVOUS,
            },
        )
    assert capture["status"] == "captured", capture
    assert agree is True
    assert qualified is True
    assert timing["collective_rendezvous"] == RENDEZVOUS
    names = [name for name, _ in calls]
    start = names.index("capture")
    replay = names.index("replay", start)
    assert names[start:replay] == ["capture", "launch"]
    assert names.index("_rendezvous", replay) < len(names) - 1
    assert names[names.index("_rendezvous", replay) + 1] == "replay"


def _collective_case(ranks):
    key = normalize_canonical_key(
        {
            "kind": "collective",
            "sku": "Ascend950DT_9582",
            "bench_builder": "all_reduce",
            "upstream_abi": "hcclAllReduce",
            "abi_backend": "hccl",
            "capture_mode": "eager",
            "residency": "warm_l2",
            "dtypes": {"input": "bf16"},
            "ordered_rank_placement": ranks,
            "op_attrs": {"tier": "intra_node", "op": "all_reduce"},
        }
    )
    return {
        "case_id": "m3b-runner",
        "acquisition_uid": "acq-m3b",
        "canonical_key_digest": canonical_key_digest(key),
        "canonical_key": key,
        "level": "L1",
        "phase": "prefill",
        "capture_mode": "eager",
        "residency": "warm_l2",
        "work_bytes": 4096,
        "nodes": [
            {
                "node_id": "n0",
                "kind": "collective",
                "op": "all_reduce",
                "builder": "all_reduce",
                "dtype": "bf16",
                "nbytes": 4096,
                "shape": {"bytes": 4096},
            }
        ],
    }


def test_m3b_campaign_runner_and_fabric_probe_emit_collective_rendezvous():
    plan = compile_wire_case(
        _collective_case([0, 1]), 2, stage="s1_joint", caps=BackendCapabilities()
    )
    assert plan.case_ranks == (0, 1)
    assert len(plan.create_order) == 1
    assert plan.create_order[0].ordered_ranks == (0, 1)
    assert "def _begin(timer, saturated, rendezvous=None):" in PROBE_TEMPLATE
    assert '"collective_rendezvous": rendezvous_kind' in PROBE_TEMPLATE
    assert 'rendezvous_kind = "same_stream_all_reduce"' in PROBE_TEMPLATE


@pytest.mark.live_npu
def test_m3b_campaign_runner_real_single_die_observations(hccl):
    torch, ctx, runtime, executor = hccl
    timing = TorchTimingRuntime(torch)
    protocol = MeasurementProtocol(timing, warmups=1, trials=1, repeats=3)
    arm, receipt = _blocker(torch, timing)
    ctx.update(blocker=arm, blocker_receipt=receipt)
    case = _collective_case([0])
    compiled = compile_wire_case(case, 1, stage="s1_joint", caps=BackendCapabilities())
    executor.context.update(
        ctx, groups={group.id: torch.distributed.group.WORLD for group in compiled.create_order}
    )
    entry, rows, bucket = _execute_measured_case(
        case,
        execution_plan=compiled,
        executor=executor,
        protocol=protocol,
        runtime=runtime,
        stage="s1_joint",
        soc_arch="A5",
        rank=0,
        world_size=1,
        campaign_id="m3b",
        run_id="run-m3b",
        env_id="env-m3b",
        observed_clock_mhz=1650,
        clock_source="npu_smi",
        nominal_clock_mhz=1650,
        baseline_clock_mhz=1650,
        l2_bytes=None,
    )
    assert bucket == "cases", entry
    assert entry["status"] == "ok", entry
    assert "collective_rendezvous" not in entry
    assert rows
    assert all("collective_rendezvous" not in row for row in rows)
    assert all("collective_rendezvous" not in row["identity"]["execution"] for row in rows)


def _build(npu, case):
    torch, base = npu
    ctx = {**base, "_actual_shape": {}}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    return enqueue, getclosurevars(step).nonlocals, ctx["_actual_shape"]


def _run(npu, enqueue):
    out = enqueue()
    npu[0].npu.synchronize()
    return out


def test_m1_1_prefill_builder_resolution():
    rows, width = _conv1d_aligned_dims(36700160, 1)
    assert rows * width == 36700160
    assert width > 1
    assert ops.resolve_builder_strict(
        family="short_convolution", recipe="short_convolution", impl="", meta={"phase": "prefill"}
    ) == ("causal_conv1d_fn", "aclnnCausalConv1d")
    assert ops.resolve_builder_strict(
        family="short_convolution", recipe="short_convolution", impl="", meta={"phase": "decode"}
    ) == ("causal_conv1d_update", "aclnnCausalConv1dUpdate")


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "phase,abi,tokens,width,state_rows",
    [
        ("prefill", "aclnnCausalConv1d", 16384, 1, 1),
        ("decode", "CausalConv1dUpdate", 8, 1024, 8),
    ],
)
def test_m1_1_prefill_causal_conv1d_dispatches_to_causal_conv1d_fn(
    npu, phase, abi, tokens, width, state_rows
):
    case = {
        "builder": "causal_conv1d_update",
        "upstream_abi": abi,
        "phase": phase,
        "dtype": "bf16",
        "shape": {"tokens": tokens, "width": width},
    }
    enqueue, args, actual = _build(npu, case)
    x = args["x_ring"][0]
    assert x.numel() == tokens * width
    assert args["weight"].shape == (4, x.shape[-1])
    assert args["st_ring"][0].shape == (state_rows, 4, x.shape[-1])
    assert args["q_start"].tolist() == (
        [0, x.shape[0]] if phase == "prefill" else list(range(state_rows + 1))
    )
    assert actual["conv_mode"] == ("prefill" if phase == "prefill" else "update")
    from fla_npu.ops import ascendc

    provider = ascendc.causal_conv1d_fn if phase == "prefill" else ascendc.causal_conv1d_update
    assert args["op"] is provider
    assert actual["conv_kernel"] == provider.__name__
    assert _run(npu, enqueue).shape == x.shape


@pytest.mark.live_npu
def test_m1_2_add_rms_norm_quant_prefers_dynamic_quant(npu):
    torch, _ = npu
    enqueue, args, actual = _build(
        npu,
        {"builder": "add_rms_norm_quant", "dtype": "bf16", "shape": {"tokens": 16, "width": 5120}},
    )
    assert args["op"].__name__ == "npu_add_rms_norm_dynamic_quant"
    assert actual["width"] == 5120
    output, *_aux = _run(npu, enqueue)
    assert output.shape == (16, 5120)
    assert output.dtype == torch.int8


@pytest.mark.parametrize(
    "case,effective",
    [
        ({"aclgraph_padded_bucket": 128, "shape": {"tokens": 4718592, "width": 1}}, (768, 6144)),
        ({"hidden_size_hint": 4096, "shape": {"tokens": 8192 * 4096, "width": 1}}, (8192, 4096)),
        ({"shape": {"tokens": 512, "width": 6144, "vocab_size": 151936}}, (512, 6144)),
    ],
)
def test_m1_3_vocab_embedding_unflattens_and_spreads_indices(case, effective):
    shape = case["shape"]
    tokens, width = shape["tokens"], shape["width"]
    actual = _unflatten_vocab_embedding_dims(case, shape, tokens, width)
    assert actual == effective
    assert actual[0] * actual[1] == tokens * width


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "shape,attrs,rows,width",
    [
        (
            {"tokens": 4718592, "width": 1, "vocab_size": 2048},
            {"aclgraph_padded_bucket": 128},
            768,
            6144,
        ),
        (
            {"tokens": 32 * 4096, "width": 1, "vocab_size": 2048},
            {"hidden_size_hint": 4096},
            32,
            4096,
        ),
        ({"tokens": 16, "width": 6144, "vocab_size": 2048}, {}, 16, 6144),
    ],
)
def test_m1_3_real_vocab_embedding_indices(npu, shape, attrs, rows, width):
    case = {"builder": "vocab_embedding", "dtype": "bf16", "shape": shape, **attrs}
    enqueue, args, actual = _build(npu, case)
    assert args["idx"].shape == (rows,)
    assert args["table"][0].shape == (2048, width)
    assert args["idx"].tolist() == [i * (2048 // rows) for i in range(rows)]
    assert actual["tokens"] == shape["tokens"]
    assert actual["width"] == shape["width"]
    if shape["width"] == 1:
        assert actual["eff_tokens"] == rows
        assert actual["eff_width"] == width
    else:
        assert "eff_tokens" not in actual
    out = _run(npu, enqueue)
    assert out.shape == (rows, width)


def test_m1_4_vector_pack_registry_matches_gather_and_kernel_boundaries():
    assert ops.OPERATOR_BUILDERS["vector_pack_indices"] is build_vector_pack_indices
    assert ops.OPERATOR_BUILDERS["vector_pack_indices"] is not build_strided_gather
    assert ops.resolve_builder_strict(family="elementwise", recipe="candidate_pack", impl="") == (
        "strided_gather",
        "aclnnIndexSelect",
    )
    assert ops.resolve_builder_strict(
        family="elementwise",
        recipe="candidate_pack",
        impl="_pack_sorted_candidates",
    ) == ("vector_pack_indices", "_pack_sorted_candidates")


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "kernel,rows", [("_prepare_local_sort_inputs", 16), ("_pack_sorted_candidates", 32)]
)
def test_m1_4_vector_pack_indices_dispatches_real_sharded_indexer(npu, kernel, rows):
    from vllm_ascend.ops.triton import sharded_indexer, triton_utils

    enqueue, args, actual = _build(
        npu,
        {
            "builder": "vector_pack_indices",
            "upstream_abi": kernel,
            "dtype": "bf16",
            "shape": {"tokens": rows, "width": 2048},
        },
    )
    assert args["op"] is getattr(sharded_indexer, kernel)
    assert args["programs"] == min(rows, triton_utils.get_vectorcore_num())
    assert args["indices_ring"][0].shape == (rows, 1, 2048)
    assert args["scores_ring"][0].shape == (rows, 1, 2048)
    assert actual["pack_kernel"] == kernel
    out = _run(npu, enqueue)
    if kernel == "_prepare_local_sort_inputs":
        assert [tensor.shape for tensor in out] == [(rows, 1, 2048)] * 2
    else:
        assert out.shape == (rows, 2048, 2)
        assert args["score_bits"] == 16


@pytest.mark.live_npu
@pytest.mark.parametrize("builder", ["mhc_stream_mix", "kda_chunk_products", "kda_chunk_output"])
def test_mhc_stream_mix_4x_width_and_kda_canonical_hd_128(npu, builder):
    if builder == "mhc_stream_mix":
        enqueue, args, actual = _build(
            npu,
            {
                "builder": builder,
                "dtype": "bf16",
                "shape": {"tokens": 32, "width": 4096},
            },
        )
        assert args["x_ring"][0].shape == (32, 16384)
        assert args["gate_ring"][0].shape == (32, 16384)
        assert args["hc_count"] == 4
        assert actual["group_dim"] == 4096
        assert actual["hc_input_dim"] == 16384
        assert _run(npu, enqueue).shape == (32, 4096)
    else:
        enqueue, args, actual = _build(
            npu,
            {
                "builder": builder,
                "dtype": "bf16",
                "shape": {"tokens": 128, "width": 64, "heads": 8},
            },
        )
        query = args["q_ring"] if builder == "kda_chunk_products" else args["qg"]
        assert query[0].shape[-1] == 128
        assert actual["eff_head_dim"] == 128
        assert args["op"].__name__ == (
            "npu_chunk_kda_fwd_prepare"
            if builder == "kda_chunk_products"
            else "npu_chunk_kda_fwd_finalize"
        )
        assert _run(npu, enqueue) is not None
