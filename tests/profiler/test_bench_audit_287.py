# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for bench subgraph and timing audits using CPU-only device stand-ins."""

import json
import sys
from types import SimpleNamespace

import pytest
from mindie_agent.profiler.bench import campaign_runner, env_fingerprint, subgraph_runtime, timing
from mindie_agent.profiler.bench.l0_presets import DAV_2201
from mindie_agent.profiler.bench.operators import (
    BenchUnmodeledOperatorError,
    build_operator_enqueue,
)
from mindie_agent.profiler.bench.operators_common import (
    rotary_query_input,
    shape_evidence_problem,
    upstream_2d_input,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_archetype_subgraphs import FakeJointRuntime, _case, _node, _plan, sub
from tests.profiler.test_bench_operators import FakeBackend, FakeDtype, FakeTensor
from tests.profiler.test_bench_sku_rc2 import TimingProtocol
from tests.profiler.test_bench_timing_protocol import FakeTorch


def _operator(node_id, builder, **shape):
    return {**_node(node_id, op=builder, builder=builder), "dtype": "bf16", "shape": shape}


class _NamedFakeDtype(FakeDtype):
    """Distinguish equal-width dtypes while keeping FakeTensor's byte arithmetic."""

    def __eq__(self, other):
        if isinstance(other, FakeDtype):
            return self.name == other.name
        return super().__eq__(other)

    def __ne__(self, other):
        if isinstance(other, FakeDtype):
            return self.name != other.name
        return super().__ne__(other)


@pytest.mark.parametrize(("builder", "requested", "actual"), [
    ("rms_norm", {"tokens": 32768, "width": 32768}, {"tokens": 256, "width": 128}),
    ("indexer_topk", {"tokens": 4, "width": 16, "top_k": 1024}, {"tokens": 4, "width": 16, "top_k": 16}),
])
def test_sku_receipts_report_resolved_dimensions_and_refuse_mismatched_timing(tmp_path, builder, requested, actual):
    backend = FakeBackend()
    context = {"torch": backend.torch, **backend.context(_actual_shape={})}
    case = {**_operator("node", builder, **requested), "case_id": builder, "domain": 1, "split": "train"}
    enqueue = build_operator_enqueue(backend.torch, case, context)
    assert {key: context["_actual_shape"][key] for key in actual} == actual
    assert shape_evidence_problem(requested, context["_actual_shape"]) == "mismatch"
    enqueue()
    _, args, _ = backend.calls[-1]
    assert args[0].shape == (actual["tokens"], actual["width"])
    if builder == "indexer_topk":
        assert args[1] == actual["top_k"]
    plan = _plan([_case(nodes=[_operator("n0", builder, **requested)], edges=[])])
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku=DAV_2201, soc_arch="A2", observed_clock_mhz=1650.0, clock_source="test",
    )
    manifest = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "camp",
        env_fingerprint=env_fp,
        executor=sub.OperatorExecutor(backend.torch, backend.context()),
        protocol=TimingProtocol(),
    )
    rec = manifest["blocked_cases"][0]
    assert rec["qualified"] is False
    assert "bench_subgraph_actual_shape_mismatch" in rec["reason"]


def test_matmul_rejects_zero_m_instead_of_fabricating_a_dimension():
    backend = FakeBackend()
    case = _operator("node", "matmul", m=0, n=8, k=16)
    with pytest.raises(ProfilerUsageError, match="bench_dimension_invalid: m=0"):
        build_operator_enqueue(backend.torch, case, backend.context())
    assert backend.calls == []


@pytest.mark.parametrize(("width", "seq_len", "paging", "cache_shape", "actual_seq_len"), [
    (8, 2, {"block_size": 16}, (1, 16, 1, 128), 4),
    (512, 17, {"block_size": 8}, (3, 8, 1, 608), 17),
])
def test_kv_compress_epilog_records_resolved_cache_dimensions_and_dtype(
    width, seq_len, paging, cache_shape, actual_seq_len,
):
    backend = FakeBackend()
    context = backend.context(_actual_shape={})
    case = _operator("node", "kv_compress_epilog", tokens=4, width=width, seq_len=seq_len, **paging)
    case["dtype"] = "fp16"
    assert build_operator_enqueue(backend.torch, case, context)() is None
    name, (cache, x, slot_mapping), kwargs = backend.calls[-1]
    assert name == "npu_kv_compress_epilog" and not kwargs
    assert cache.shape == cache_shape and cache.dtype is backend.torch.uint8
    assert x.shape == (4, width) and x.dtype is backend.torch.float16
    assert slot_mapping.shape == (4,) and slot_mapping.dtype is backend.torch.int32
    assert backend.tensor_values == [(0, 1, 2, 3)]
    assert context["_actual_shape"] == {"tokens": 4, "width": width, "seq_len": actual_seq_len, "dtype": "fp16", "block_size": paging["block_size"]}


def test_swiglu_records_resolved_dimensions_and_dtype():
    backend = FakeBackend()
    context = backend.context(_actual_shape={})
    case = {**_operator("node", "swiglu", tokens=4, width=8), "dtype": "fp16"}
    build_operator_enqueue(backend.torch, case, context)()
    _, (source,), _ = backend.calls[-1]
    assert source.shape == (4, 16) and source.dtype is backend.torch.float16
    assert context["_actual_shape"] == {
        "tokens": 4, "width": 8, "dtype": "fp16", "actual_executed_shape": [4, 16],
    }


@pytest.mark.parametrize(("dtype", "input_name", "weight_name"), [
    ("bf16", "bf16", "bf16"),
    ("int8", "int8", "int8"),
    ("w4a8", "int8", "int32"),
])
def test_grouped_matmul_records_dispatched_input_and_weight_dtypes(dtype, input_name, weight_name):
    backend = FakeBackend()
    context = backend.context(_actual_shape={})
    case = {**_operator("node", "grouped_matmul", m=4, n=8, k=16, e=2), "dtype": dtype}
    build_operator_enqueue(backend.torch, case, context)()
    _, ([source], weights), _ = backend.calls[-1]
    dtype_attr = {"bf16": "bfloat16", "int8": "int8", "int32": "int32"}
    assert source.dtype is getattr(backend.torch, dtype_attr[input_name])
    assert all(weight.dtype is getattr(backend.torch, dtype_attr[weight_name]) for weight in weights)
    assert context["_actual_shape"] == {
        "m": 4, "n": 8, "k": 16, "e": 2, "matrix_groups": 2,
        "dtype": input_name, "weight_dtype": weight_name,
    }


@pytest.mark.parametrize("include", [[], ["typo"], ["first", "typo"]])
def test_both_stages_reject_invalid_timed_node_selections(include):
    case = _case(nodes=[_node("first")], edges=[], boundary={"include": include})
    ordered = sub.topological_order(case)
    for cut in (sub.plan_timed_cut, sub._joint_split):
        with pytest.raises(ValueError, match="timed_window_empty|include_unknown"):
            cut(case, ordered)
    backend = FakeBackend()
    with pytest.raises(ValueError, match="timed_window_empty|include_unknown"):
        sub.run_plan(_plan([case]), protocol=TimingProtocol(),
                     executor=sub.OperatorExecutor(backend.torch, backend.context()))


def test_duplicate_node_ids_are_rejected_before_execution():
    case = _case(nodes=[_node("same"), _node("same")], edges=[])
    with pytest.raises(ValueError, match="duplicate_node_id"):
        sub.validate_plan(_plan([case]))


def test_all_gather_queries_the_selected_group_on_injected_dist():
    backend = FakeBackend()
    group = backend.dist.group
    sizes = []

    def world_size(selected):
        sizes.append(selected)
        return 4 if selected is group else 16

    backend.dist.get_world_size = world_size
    context = backend.context(_actual_shape={})
    build_operator_enqueue(backend.torch, {
        "op": "all_gather", "group": "tp", "nbytes": 4096, "dtype": "bf16",
    }, context)()
    _, (out, inp), kwargs = backend.calls[-1]
    assert sizes == [group] and kwargs["group"] is group
    assert inp.shape == (2048,) and out.shape == (8192,)
    assert context["_actual_shape"]["group_size"] == 4


@pytest.mark.parametrize(("l2_mib", "plan_qualified", "required_mib", "qualified"), [
    pytest.param(96, None, 288, False, id="insufficient-touched-bytes"),
    pytest.param(64, False, 192, False, id="unqualified-ring-plan"),
    pytest.param(64, True, 192, True, id="qualified-coverage"),
])
def test_all_reduce_cold_coverage_qualifies_receipt_and_all_samples(
    tmp_path, l2_mib, plan_qualified, required_mib, qualified,
):
    backend = FakeBackend()
    mib = timing.MIB
    plan = timing.cold_ring_plan(l2_mib * mib)
    if plan_qualified is not None:
        plan["qualified"] = plan_qualified
    ring = timing.ColdRing(backend.torch, plan, ordinal=0).allocate()
    clock = FakeTorch()
    all_reduce = backend.dist.all_reduce

    def timed_all_reduce(*args, **kwargs):
        clock.clock.ms += 0.1
        return all_reduce(*args, **kwargs)

    backend.dist.all_reduce = timed_all_reduce
    backend.dist.get_world_size = lambda group: 1
    handle = object()
    joint = SimpleNamespace(dist=backend.dist, initialized=True, synchronize=lambda: None,
                            rank=0, world_size=1, groups={"hccl@0": handle})
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(clock), warmups=0, trials=2, repeats=2)
    context = backend.context(torch=backend.torch, protocol=protocol, ring=ring,
                              budget={"cap_bytes": 500 * mib}, groups=joint.groups)
    node = {
        "node_id": "n0", "kind": "operator", "builder": "all_reduce", "op": "all_reduce",
        "dtype": "bf16", "shape": {"bytes": 96 * mib},
    }
    plan = {
        "schema": "mindie-bench-subgraph-plan/1",
        "plan_id": "cold-cov-test",
        "timing_protocol": {"warmups": 0, "trials": 2, "repeats_per_trial": 2},
        "sku": DAV_2201,
        "execution_modes": ["eager"],
        "cases": [{
            "case_id": "all_reduce.96mib", "split": "train", "phase": "decode",
            "residency": "cold_hbm", "work_bytes": 96 * mib,
            "nodes": [node], "edges": [], "timed_boundary": {"include": ["n0"]},
        }],
    }
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku=DAV_2201, soc_arch="A2", observed_clock_mhz=1650.0, clock_source="test",
    )
    camp_dir = tmp_path / "campaign"
    manifest = campaign_runner.run_campaign(
        plan,
        campaign_dir=camp_dir,
        env_fingerprint=env_fp,
        executor=sub.OperatorExecutor(backend.torch, context),
        protocol=protocol,
        runtime=joint,
    )
    receipt = manifest["cases"][0]
    assert receipt["status"] == "ok"
    assert receipt["qualified"] is qualified
    assert receipt["cold_coverage_verified"] is qualified
    assert receipt["cold_coverage"] == {
        "touched_bytes": 192 * mib,
        "required_bytes": required_mib * mib,
        "qualified": qualified,
        "cold_coverage_verified": qualified,
    }
    assert "_cold_coverage" not in context  # cleared on executor.reset() so no stale leak
    shard_path = camp_dir / "buckets" / env_fp["env_fingerprint_id"] / manifest["observations_jsonl"]
    rows = [json.loads(line) for line in shard_path.read_text(encoding="utf-8").splitlines()]
    samples = [row for row in rows if row["record_type"] == "observation"]
    assert len(samples) == 4
    assert all(row["qualified"] is qualified for row in samples)


@pytest.mark.parametrize("stage", ["s0_local", "s1_joint"])
def test_subgraph_journal_keeps_every_node_shape_and_marks_the_unblocked_wall_span(tmp_path, stage):
    from tests.profiler.test_bench_timing_protocol import FakeTensor as ClockTensor

    torch = FakeTorch()
    torch.ones = lambda *shape, **_kwargs: ClockTensor(shape)
    calls = []

    def rms(x, *_args):
        torch.clock.ms += 0.01 if len(calls) % 2 == 0 else 0.11
        output = ClockTensor(x.shape)
        calls.append((x, output))
        return output, None

    executor = sub.OperatorExecutor(torch, {"op_overrides": {"rms_norm": rms}})
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(torch), warmups=0, trials=1, repeats=2)
    dims = {"tokens": 4, "width": 8}
    nodes = [_operator(node, "rms_norm", **dims) for node in ("first", "second")]
    case = {**_case(nodes=nodes, edges=[{"from": "first", "to": "second", "kind": "data"}]), "phase": "prefill"}
    journal = tmp_path / "gap.jsonl"
    result = sub.run_plan(_plan([case], stage=stage), runtime=FakeJointRuntime(),
                          protocol=protocol, executor=executor, observations=journal)
    record = result["records"][0]
    assert record["minimum_ms"] == pytest.approx(0.12)
    assert all(calls[i][1] is calls[i + 1][0] for i in range(0, len(calls), 2))
    expected_node = {**dims, "actual_executed_shape": [dims["tokens"], dims["width"]]}
    expected = {"first": expected_node, "second": expected_node}
    assert record["node_shapes"] == expected and record["status"] == "unqualified"
    assert (record.get("timing") or record["eager"])["modes"]["eager"]["qualified"] is False
    first, second, done = [json.loads(line) for line in journal.read_text().splitlines()]
    for row in (first, second):
        assert row["node_shapes"] == expected
        assert row["boundary"] == row["identity"]["boundary"] == "host_submission_span"
        assert row["qualified"] is False
    assert done["summary"]["node_shapes"] == expected


@pytest.mark.parametrize(("captured", "wait_works"), [(True, False), (False, True), (False, False)])
def test_multi_op_protocol_qualifies_a_capture_or_a_verified_wait(captured, wait_works):
    torch = FakeTorch()
    runtime = timing.TorchTimingRuntime(torch)
    if not wait_works:
        runtime.wait_event = lambda *_args: False
    protocol = timing.MeasurementProtocol(runtime, warmups=0, trials=1, repeats=1)

    def enqueue():
        torch.clock.ms += 0.02

    kwargs = {} if captured else {
        "blocker": lambda: None, "blocker_receipt": {"calibrated": True, "estimated_ms": 2.5},
    }
    receipt = protocol.run(enqueue, case_id="two_ops", multi_op=True, captured=captured, **kwargs)
    assert receipt["qualified"] is (captured or wait_works)
    assert receipt["minimum_ms"] == pytest.approx(0.02)
    assert set(receipt["modes"]) == {"eager" if captured else "stream_saturated"}


def test_subgraph_requires_shape_evidence_for_each_timed_node(monkeypatch):

    backend = FakeBackend()
    real_builder = subgraph_runtime.build_operator_enqueue

    def build(torch, node, context, **kwargs):
        if node["node_id"] == "unknown":
            context = {**context, "_actual_shape": None}
        return real_builder(torch, node, context, **kwargs)

    monkeypatch.setattr(subgraph_runtime, "build_operator_enqueue", build)
    nodes = [_operator(name, "rms_norm", tokens=4, width=8) for name in ("known", "unknown")]
    record = sub.execute_local_case(sub.OperatorExecutor(backend.torch, backend.context()),
                                    _case(nodes=nodes, edges=[]), TimingProtocol(), execution_modes=["eager"])
    assert record["status"] == "unqualified" and record["qualified"] is False
    assert record["reason"] == "bench_subgraph_actual_shape_missing:unknown"
    assert set(record["node_shapes"]) == {"known"}


@pytest.mark.parametrize("builder", ["rms_norm", "add_rms_norm"])
@pytest.mark.parametrize("shape", [(32,), (2, 2, 8)])
def test_normalization_reuses_compatible_upstream_storage(builder, shape):
    backend = FakeBackend()
    executor = sub.OperatorExecutor(backend.torch, backend.context())
    source = FakeTensor(shape, dtype=backend.torch.bfloat16)
    executor.launch(_operator("consumer", builder, tokens=4, width=8), [source])
    _, args, _ = backend.calls[-1]
    assert args[0].shape == (4, 8) and args[0].addr == source.addr


@pytest.mark.parametrize(("builder", "kernel"), [
    ("l2_norm", "npu_l2_norm"),
    ("rms_norm_gated", "npu_rms_norm_gated"),
    ("add_rms_norm_quant", "npu_add_rms_norm_quant"),
    ("add_rms_norm_quant", "npu_add_rms_norm_dynamic_quant"),
    ("add_rms_norm", "npu_add_rms_norm"),
    ("rms_norm_quant", "npu_rms_norm_quant"),
    ("rms_norm_quant", "npu_rms_norm_dynamic_quant"),
])
def test_normalization_consumes_declared_rms_norm_output(builder, kernel, monkeypatch):
    backend = FakeBackend()
    source = FakeTensor((4, 8), dtype=backend.torch.bfloat16)
    if kernel == "npu_add_rms_norm_dynamic_quant":
        monkeypatch.setattr(backend.torch.npu, "npu_add_rms_norm_quant", None)
    context = backend.context(op_overrides={
        "npu_rms_norm": lambda *_args: (source, None),
        kernel: backend._record(kernel),
    })
    executor = sub.OperatorExecutor(backend.torch, context)
    case = _case(
        nodes=[_operator("producer", "rms_norm", tokens=4, width=8),
               _operator("consumer", builder, tokens=4, width=8)],
        edges=[{"from": "producer", "to": "consumer", "kind": "data"}],
    )
    sub.execute_local_case(executor, case, TimingProtocol(), execution_modes=["eager"])
    name, args, _ = backend.calls[-1]
    assert name == kernel
    assert args[0] is source


@pytest.mark.parametrize("upstream", [
    FakeTensor((8, 4)), FakeTensor((2, 4, 4)), FakeTensor((31,)), (), (None,), object(),
])
def test_add_rms_norm_rejects_incompatible_upstream_input(upstream):
    backend = FakeBackend()
    executor = sub.OperatorExecutor(backend.torch, backend.context())
    consumer = _operator("consumer", "add_rms_norm", tokens=4, width=8)
    with pytest.raises(ProfilerUsageError, match="bench_norm_input_shape_mismatch"):
        executor.launch(consumer, [upstream])
    assert backend.calls == []


@pytest.mark.parametrize(("builder", "kernel"), [
    ("add_rms_norm", "npu_add_rms_norm"),
    ("add_rms_norm_quant", "npu_add_rms_norm_quant"),
    ("add_rms_norm_quant", "npu_add_rms_norm_dynamic_quant"),
    ("rms_norm_gated", "npu_rms_norm_gated"),
])
def test_binary_normalization_binds_producers_in_data_edge_order(builder, kernel, monkeypatch):
    backend = FakeBackend()
    if kernel == "npu_add_rms_norm_dynamic_quant":
        monkeypatch.setattr(backend.torch.npu, "npu_add_rms_norm_quant", None)
        monkeypatch.setattr(backend.torch.npu, kernel, backend._record(kernel), raising=False)
    executor = sub.OperatorExecutor(backend.torch, backend.context())
    nodes = [
        _operator("a_residual", "rms_norm", tokens=4, width=8),
        _operator("b_input", "rms_norm", tokens=4, width=8),
        _operator("consumer", builder, tokens=4, width=8),
    ]
    case = _case(nodes=nodes, edges=[
        {"from": producer, "to": "consumer", "kind": "data"}
        for producer in ("b_input", "a_residual")
    ])
    sub.execute_local_case(executor, case, TimingProtocol(), execution_modes=["eager"])
    name, args, kwargs = backend.calls[-1]
    assert name == kernel
    assert args[0] is executor.outputs["b_input"]
    residual = kwargs["z"] if builder == "rms_norm_gated" else args[1]
    assert residual is executor.outputs["a_residual"]


def test_add_rms_norm_validates_residual_shape_and_rejects_extra_inputs():
    backend = FakeBackend()
    executor = sub.OperatorExecutor(backend.torch, backend.context())
    consumer = _operator("consumer", "add_rms_norm", tokens=4, width=8)
    x, compatible_residual = FakeTensor((4, 8)), FakeTensor((2, 2, 8))
    with pytest.raises(ProfilerUsageError, match="bench_norm_input_shape_mismatch"):
        executor.launch(consumer, [x, FakeTensor((8, 4))])
    with pytest.raises(ProfilerUsageError, match="bench_norm_input_count_mismatch"):
        executor.launch(consumer, [x, compatible_residual, x])
    assert backend.calls == []
    executor.launch(consumer, [x, (compatible_residual, None)])
    _, (_, residual, *_), _ = backend.calls[-1]
    assert residual.shape == (4, 8) and residual.addr == compatible_residual.addr


@pytest.mark.parametrize(("producer_builder", "builder", "kernel", "error", "shape"), [
    ("matmul", "swiglu", "npu_swiglu", "bench_swiglu_input_mismatch", {"tokens": 4, "width": 8}),
    ("matmul", "swiglu_oai", "npu_clipped_swiglu", "bench_swiglu_input_mismatch", {"tokens": 4, "width": 8}),
    ("rms_norm", "kv_compress_epilog", "npu_kv_compress_epilog", "bench_kv_input_mismatch", {"tokens": 4, "width": 16, "block_size": 16}),
    ("rms_norm", "scatter_pa_kv_cache", "npu_scatter_pa_kv_cache", "bench_kv_input_mismatch", {"tokens": 4, "width": 16, "kv_heads": 1, "block_size": 128}),
    ("rms_norm", "key_pool", "npu_key_pool", "bench_kv_input_mismatch", {"tokens": 4, "width": 16}),
    ("rms_norm", "grouped_matmul", "npu_grouped_matmul", "bench_grouped_matmul_input_mismatch", {"m": 4, "n": 8, "k": 16, "e": 2}),
])
@pytest.mark.parametrize("scenario", ["compatible", "wrong_shape", "wrong_dtype", "extra_edge", "no_edge"])
def test_2d_consumers_bind_declared_producer(producer_builder, builder, kernel, error, shape, scenario):
    backend = FakeBackend()
    backend.torch.float16 = _NamedFakeDtype("float16", 2)

    def rms_norm(x, *_args):
        return FakeTensor(x.shape, dtype=x.dtype), None

    executor = sub.OperatorExecutor(backend.torch, backend.context(op_overrides={"npu_rms_norm": rms_norm}))
    tokens, width = (16, 4) if scenario == "wrong_shape" else (4, 16)
    producer_shape = (
        {"m": tokens, "n": width, "k": 8} if producer_builder == "matmul"
        else {"tokens": tokens, "width": width}
    )
    producer = _operator("producer", producer_builder, **producer_shape)
    if scenario == "wrong_dtype":
        producer["dtype"] = "fp16"
    consumer = _operator("consumer", builder, **shape)
    nodes = [producer, consumer]
    edges = [] if scenario == "no_edge" else [{"from": "producer", "to": "consumer", "kind": "data"}]
    if scenario == "extra_edge":
        nodes.append({**producer, "node_id": "second"})
        edges.append({"from": "second", "to": "consumer", "kind": "data"})
    case = _case(nodes=nodes, edges=edges)
    scatter = builder == "scatter_pa_kv_cache"
    if scenario in {"wrong_shape", "wrong_dtype"} or (scenario == "extra_edge" and not scatter):
        with pytest.raises(ProfilerUsageError, match=f"^{error}$"):
            sub.execute_local_case(executor, case, TimingProtocol(), execution_modes=["eager"])
        assert all(name != kernel for name, _, _ in backend.calls)
        return

    sub.execute_local_case(executor, case, TimingProtocol(), execution_modes=["eager"])
    (args,) = [args for name, args, _ in backend.calls if name == kernel]
    source_index = 1 if builder == "kv_compress_epilog" else 0
    source = args[0][0] if builder == "grouped_matmul" else args[source_index]
    produced = executor.outputs["producer"]
    if producer_builder == "rms_norm":
        produced, _ = produced
    if builder == "kv_compress_epilog":
        cache, _, slot_mapping = args
        assert cache.shape == (1, 16, 1, 128) and cache.dtype is backend.torch.uint8
        assert cache.addr != produced.addr
        assert slot_mapping.shape == (4,) and slot_mapping.dtype is backend.torch.int32
    if scatter:
        _, value, key_cache, value_cache, slot_mapping = args
        assert value.shape == (4, 1, 16) and value.dtype is backend.torch.bfloat16
        assert key_cache.shape == value_cache.shape == (1, 128, 1, 16)
        assert key_cache.dtype is value_cache.dtype is backend.torch.bfloat16
        assert slot_mapping.shape == (4,) and slot_mapping.dtype is backend.torch.int32
        assert all(name != "_npu_paged_attention" for name, _, _ in backend.calls)
        if scenario == "extra_edge":
            assert value.addr == executor.outputs["second"][0].addr
        else:
            assert value.addr not in {produced.addr, source.addr}
    assert source.shape == ((4, 1, 16) if scatter else (4, 16))
    assert source.dtype is backend.torch.bfloat16
    if scenario == "no_edge":
        assert source.addr != produced.addr
        executor.launch(consumer)
        _, args, _ = backend.calls[-1]
        assert source is (args[0][0] if builder == "grouped_matmul" else args[source_index])
    elif scatter:
        assert source.addr == produced.addr
    else:
        assert source is produced


@pytest.mark.parametrize(("head_shape", "expected"), [
    ({"kv_heads": 2, "head_dim": 8}, (2, 8)),
    ({"head_dim": 4}, (4, 4)),
    ({"kv_heads": 2}, (2, 8)),
])
def test_scatter_pa_kv_cache_uses_resolved_heads_and_pages(head_shape, expected):
    backend = FakeBackend()
    context = backend.context(_actual_shape={})
    case = {
        "family": "cache_store", "recipe": "kv_store", "dtype": "bf16",
        "shape": {"tokens": 4, "width": 16, "seq_len": 9, "block_size": 4, **head_shape},
    }
    build_operator_enqueue(backend.torch, case, context)()
    name, (key, value, key_cache, value_cache, slot_mapping), kwargs = backend.calls[-1]
    assert name == "npu_scatter_pa_kv_cache" and kwargs == {"cache_mode": "Norm"}
    assert key.shape == value.shape == (4, *expected)
    assert key_cache.shape == value_cache.shape == (3, 4, *expected)
    assert key_cache.addr != value_cache.addr and key.addr != value.addr
    assert slot_mapping.shape == (4,) and slot_mapping.dtype is backend.torch.int32
    assert backend.tensor_values == [(0, 1, 2, 3)]
    assert context["_actual_shape"] == {
        "tokens": 4, "width": 16, "seq_len": 9, "dtype": "bf16", "block_size": 4,
        **{key: value for key, value in zip(("kv_heads", "head_dim"), expected, strict=True) if key in head_shape},
    }


@pytest.mark.parametrize("head_dim,error", [
    (4, "bench_scatter_head_geometry_conflict"),
    (7, "bench_scatter_head_geometry_conflict"),
    (0, "bench_dimension_invalid: head_dim=0"),
])
def test_scatter_pa_kv_cache_rejects_invalid_head_geometry(head_dim, error):
    backend = FakeBackend()
    case = _operator("node", "scatter_pa_kv_cache", tokens=4, width=16,
                     kv_heads=2, head_dim=head_dim, block_size=4)
    with pytest.raises(ProfilerUsageError, match=error):
        build_operator_enqueue(backend.torch, case, backend.context())
    assert backend.calls == []


def test_scatter_pa_kv_cache_validates_both_producer_operands():
    backend = FakeBackend()
    executor = sub.OperatorExecutor(backend.torch, backend.context())
    consumer = _operator("consumer", "scatter_pa_kv_cache", tokens=4, width=16, kv_heads=2, head_dim=8, block_size=128)
    key = FakeTensor((2, 2, 16), dtype=backend.torch.bfloat16)
    value = FakeTensor((64,), dtype=backend.torch.bfloat16)
    for inputs in (
        [key, FakeTensor((8, 8), dtype=backend.torch.bfloat16)],
        [key, FakeTensor((4, 16), dtype=backend.torch.float32)],
        [key, value, value],
    ):
        with pytest.raises(ProfilerUsageError, match="^bench_kv_input_mismatch$"):
            executor.launch(consumer, inputs)
    assert backend.calls == []
    executor.launch(consumer, [key, (value, None)])
    _, (bound_key, bound_value, *_), _ = backend.calls[-1]
    assert bound_key.shape == bound_value.shape == (4, 2, 8)
    assert (bound_key.addr, bound_value.addr) == (key.addr, value.addr)


def test_scatter_pa_kv_cache_fails_closed_with_only_paged_attention(monkeypatch):
    backend = FakeBackend()
    torch_npu = SimpleNamespace(_npu_paged_attention=backend.torch.npu._npu_paged_attention)
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    context = backend.context(torch_npu=torch_npu, extra_modules={"cann_ops_transformer": SimpleNamespace()})
    case = _operator("node", "scatter_pa_kv_cache", tokens=4, width=16)
    with pytest.raises(BenchUnmodeledOperatorError, match="missing_kernel:npu_scatter_pa_kv_cache") as exc:
        build_operator_enqueue(SimpleNamespace(npu=torch_npu), case, context)
    assert exc.value.payload["upstream_abi"] == "aclnnScatterPaKvCache"
    assert exc.value.payload["candidates_checked"] == [
        "npu_scatter_pa_kv_cache", "npu_reshape_and_cache", "scatter_pa_kv_cache",
    ]
    assert backend.calls == []


@pytest.mark.parametrize("shape", [(64,), (2, 2, 16)])
def test_2d_upstream_input_views_compatible_producer_storage(shape):
    source = FakeTensor(shape)
    result = upstream_2d_input({"_node_inputs": [source]}, None, (4, 16))
    assert result.shape == (4, 16) and result.addr == source.addr


@pytest.mark.parametrize("width", [8, 4])
def test_rotary_embedding_uses_rms_norm_query_and_rejects_incompatible_width(width):
    backend = FakeBackend()
    outputs = []

    def rms_norm(x, *_args):
        output = FakeTensor(x.shape, dtype=x.dtype)
        outputs.append(output)
        return output, None

    executor = sub.OperatorExecutor(backend.torch, backend.context(op_overrides={"rms_norm": rms_norm}))
    nodes = [
        _operator("norm", "rms_norm", tokens=4, width=width),
        _operator("rope", "rotary_embedding", tokens=4, heads=2, head_dim=4),
    ]
    case = _case(nodes=nodes, edges=[{"from": "norm", "to": "rope", "kind": "data"}])
    if width == 4:
        with pytest.raises(ProfilerUsageError, match="bench_rotary_query_shape_mismatch"):
            sub.execute_local_case(executor, case, TimingProtocol(), execution_modes=["eager"])
        assert backend.calls == []
        return
    sub.execute_local_case(executor, case, TimingProtocol(), execution_modes=["eager"])
    assert len(backend.calls) == len(outputs)
    for (name, (query, _, _), _), output in zip(backend.calls, outputs, strict=False):
        assert name == "npu_rotary_mul"
        assert query.shape == (1, 4, 2, 4) and query.addr == output.addr


@pytest.mark.parametrize("shape", [(1, 4, 2, 128), (4, 2, 128), (4, 256)])
def test_rotary_embedding_binds_compatible_query_through_cached_builder(shape):
    backend = FakeBackend()
    executor = sub.OperatorExecutor(backend.torch, backend.context())
    rotary = _operator("rope", "rotary_embedding", tokens=4, heads=2, head_dim=128)
    executor.launch(rotary)
    for _ in range(2):
        source = FakeTensor(shape)
        executor.launch(rotary, [source])
        _, (query, _, _), _ = backend.calls[-1]
        assert query.shape == (1, 4, 2, 128) and query.addr == source.addr
    with pytest.raises(ProfilerUsageError, match="bench_rotary_query_shape_mismatch"):
        executor.launch(rotary, [FakeTensor((4, 4, 64))])
    assert len(backend.calls) == 3


def test_rotary_query_input_validates_dtype_when_requested():
    torch = FakeBackend().torch
    source = FakeTensor((1, 4, 2, 128), dtype=torch.float32)
    context = {"_node_inputs": [source]}
    assert rotary_query_input(context, None, source.shape) is source
    assert rotary_query_input(context, None, source.shape, dtype=torch.float32) is source
    with pytest.raises(ProfilerUsageError, match="^bench_rotary_query_shape_mismatch$"):
        rotary_query_input(context, None, source.shape, dtype=torch.bfloat16)


@pytest.mark.parametrize("clone_oom", [False, True])
def test_graph_snapshot_never_aliases_mutated_replay_output(clone_oom):
    backend = FakeBackend()

    class Result:
        value = 1

        def detach(self):
            return self

        def clone(self):
            if clone_oom:
                raise RuntimeError("NPU out of memory cloning snapshot")
            snapshot = Result()
            snapshot.value = self.value
            return snapshot

    output = Result()
    backend.torch.allclose = lambda lhs, rhs, **_kwargs: lhs.value == rhs.value
    context = backend.context(op_overrides={"rms_norm": lambda *_args: output})

    class MutatingReplay(FakeJointRuntime):
        def replay(self, captured):
            output.value = 999
            return super().replay(captured)

    case = _case(nodes=[_operator("norm", "rms_norm", tokens=1, width=8)], edges=[])
    runtime = MutatingReplay()
    result = sub.execute_joint_case(sub.OperatorExecutor(backend.torch, context), case, TimingProtocol(),
                                    runtime, execution_modes=["aclgraph"])
    assert result["outputs_agree"] is False and result["qualified"] is False
    assert result["capture"]["status"] == ("snapshot_failed" if clone_oom else "captured")
    assert runtime.captures == (0 if clone_oom else 1)


def test_hot_resize_charge_includes_old_storage_kept_by_views():
    backend = FakeBackend()
    mib = timing.MIB
    ring = timing.ColdRing(backend.torch, timing.cold_ring_plan(96 * mib), ordinal=0).allocate()
    ledger = {"peak_bytes": ring.allocated_bytes}
    old, _ = ring.slice_hot(128 * mib, ledger=ledger, cap_bytes=513 * mib)
    with pytest.raises(ProfilerUsageError, match="hot control buffer exceeds S0 cap"):
        ring.slice_hot(188 * mib, ledger=ledger, cap_bytes=513 * mib)
    assert ring.allocated_bytes == 416 * mib and ledger["peak_bytes"] == 416 * mib
    new, _ = ring.slice_hot(188 * mib, ledger=ledger, cap_bytes=604 * mib)
    assert new.addr != old.addr and ledger["peak_bytes"] == 604 * mib

