# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for bench subgraphs, operator inputs, and timing receipts."""

import json
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import campaign_runner, planner, subgraph_runtime, timing
from mindie_agent.profiler.bench.observations import ObservationJournal, _emit_case_observations
from mindie_agent.profiler.bench.operators import (
    BenchUnmodeledOperatorError,
    build_operator_enqueue,
)
from mindie_agent.profiler.bench.operators_common import (
    rotary_query_input,
    shape_evidence_problem,
    upstream_2d_input,
    verify_cold_eviction,
    view_upstream_operand,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_env_fingerprint,
    live_operator_executor,
    require_live_npu,
    seal_raw_bench_plan,
)


@pytest.fixture
def cpu_torch(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    return pytest.importorskip("torch")


@pytest.fixture(scope="module")
def cann_cache(tmp_path_factory):
    from pwd import getpwuid

    source = Path(getpwuid(os.getuid()).pw_dir) / ".cache" / "torch_extensions"
    target = tmp_path_factory.getbasetemp() / "cann-op-builds"
    target.mkdir(exist_ok=True)
    for fingerprint in source.glob("*.compile.fprint"):
        name = fingerprint.name.removesuffix(".compile.fprint")
        builds = sorted(source.glob(f"py*/{name}/{name}.so"))
        if len(builds) == 1 and not (target / name).exists():
            output = target / name
            output.mkdir()
            shutil.copy2(builds[0], output / builds[0].name)
            shutil.copy2(fingerprint, target / fingerprint.name)
    return target


@pytest.fixture
def live(monkeypatch, tmp_path_factory, cann_cache):
    toolkit = os.environ.get("ASCEND_TOOLKIT_LATEST_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if toolkit:
        monkeypatch.syspath_prepend(str(Path(toolkit) / "python" / "site-packages"))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(cann_cache))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "triton"))
    monkeypatch.setenv(
        "TORCHINDUCTOR_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "torchinductor")
    )
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    torch, ctx, executor = live_operator_executor(
        allocate=False, allowed_phy_ids=(visible_live_phy_ids()[0],),
    )
    ctx["soc_arch"] = "A5"
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    try:
        yield torch, ctx, executor, protocol, runtime
    finally:
        executor.reset()
        runtime.close()
        timing.close_context(ctx)


@contextmanager
def _trace_operands(torch):
    from torch.utils._python_dispatch import TorchDispatchMode

    class OperatorTrace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            keywords = kwargs or {}
            if func.namespace in {"npu", "_C_ascend", "cann_ops_transformer"}:
                calls.append((func._schema.name.split("::", 1)[1], args, keywords))
            return func(*args, **keywords)

    calls = []
    with OperatorTrace():
        yield calls
    torch.npu.synchronize()


@contextmanager
def _trace_upstream_views():
    """Observe the real operand views returned to Python and Triton bindings."""
    previous = sys.getprofile()
    views = []

    def observe(frame, event, value):
        if event == "return" and frame.f_code is view_upstream_operand.__code__:
            views.append(value)
        if previous is not None:
            previous(frame, event, value)

    sys.setprofile(observe)
    try:
        yield views
    finally:
        sys.setprofile(previous)


def _case(nodes, edges=None, boundary=None):
    return {
        "case_id": "audit",
        "kind": "subgraph",
        "phase": "decode",
        "split": "train",
        "nodes": nodes,
        "edges": edges or [],
        "timed_boundary": boundary or {},
    }


def _plan(cases, *, stage="s0_local"):
    return {
        "schema": campaign_runner.SUBGRAPH_PLAN_SCHEMA,
        "plan_id": "audit-287",
        "stage": stage,
        "world_size": 1,
        "timing_protocol": {"warmups": 0, "trials": 1, "repeats_per_trial": 2},
        "sku": "Ascend950DT_9582",
        "execution_modes": ["eager"],
        "cases": cases,
    }


def _operator(node_id, builder, **shape):
    return {
        "node_id": node_id,
        "kind": "operator",
        "op": builder,
        "builder": builder,
        "dtype": "bf16",
        "shape": shape,
    }


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("builder", "requested", "actual"),
    [
        ("rms_norm", {"tokens": 32768, "width": 32768}, {"tokens": 256, "width": 128}),
        (
            "indexer_topk",
            {"tokens": 4, "width": 16, "top_k": 1024},
            {"tokens": 4, "width": 16, "top_k": 16},
        ),
    ],
)
def test_sku_receipts_report_resolved_dimensions_and_refuse_mismatched_timing(
    tmp_path, live, builder, requested, actual
):
    torch, context, executor, protocol, _ = live
    context["_actual_shape"] = {}
    node = _operator("n0", builder, **requested)
    enqueue = build_operator_enqueue(torch, node, context)
    observed = context["_actual_shape"]
    assert {key: observed[key] for key in actual} == actual
    assert shape_evidence_problem(requested, observed) == "mismatch"
    enqueue()
    torch.npu.synchronize()
    raw = _plan([_case(nodes=[node], edges=[])])
    result = campaign_runner.run_campaign(
        seal_raw_bench_plan(raw),
        campaign_dir=tmp_path / "campaign",
        env_fingerprint=live_env_fingerprint(),
        executor=executor,
        protocol=protocol,
    )
    receipt = result["blocked_cases"][0]
    assert receipt["qualified"] is False
    assert "bench_subgraph_actual_shape_mismatch" in receipt["reason"]
    assert receipt["status"] == "abi_unsupported"


@pytest.mark.live_npu
def test_matmul_rejects_zero_m_instead_of_fabricating_a_dimension(live):
    _, context, executor, _, _ = live
    case = _operator("node", "matmul", m=0, n=8, k=16)
    with pytest.raises(ProfilerUsageError, match="bench_dimension_invalid: m=0"):
        executor.build(case)
    assert context.get("_actual_shape", {}) == {}
    assert executor.built == {}


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("width", "seq_len", "paging", "cache_shape", "actual_seq_len"),
    [
        (128, 2, {"block_size": 16}, (1, 16, 1, 224), 4),
        (512, 17, {"block_size": 8}, (3, 8, 1, 608), 17),
    ],
)
def test_kv_compress_epilog_records_resolved_cache_dimensions_and_dtype(
    width,
    seq_len,
    paging,
    cache_shape,
    actual_seq_len,
    live,
):
    torch, context, executor, protocol, _ = live
    context["_actual_shape"] = {}
    case = _operator("node", "kv_compress_epilog", tokens=4, width=width, seq_len=seq_len, **paging)
    case["dtype"] = "fp16"
    with _trace_operands(torch) as calls:
        output = build_operator_enqueue(torch, case, context)()
    name, (cache, x, slot_mapping), kwargs = calls[-1]
    assert name == "kv_compress_epilog" and not kwargs
    assert output.data_ptr() == cache.data_ptr()
    assert cache.shape == cache_shape and cache.dtype is torch.uint8
    assert x.shape == (4, width) and x.dtype is torch.float16
    assert slot_mapping.shape == (4,) and slot_mapping.dtype is torch.int32
    assert slot_mapping.cpu().tolist() == [0, 1, 2, 3]
    assert context["_actual_shape"] == {
        "tokens": 4,
        "width": width,
        "seq_len": actual_seq_len,
        "dtype": "fp16",
        "block_size": paging["block_size"],
    }


@pytest.mark.live_npu
def test_swiglu_records_resolved_dimensions_and_dtype(live):
    torch, context, executor, protocol, _ = live
    context["_actual_shape"] = {}
    case = {**_operator("node", "swiglu", tokens=4, width=8), "dtype": "fp16"}
    with _trace_operands(torch) as calls:
        build_operator_enqueue(torch, case, context)()
    _, (source,), _ = calls[-1]
    assert source.shape == (4, 16) and source.dtype is torch.float16
    assert context["_actual_shape"] == {
        "tokens": 4,
        "width": 8,
        "dtype": "fp16",
        "actual_executed_shape": [4, 16],
    }


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("dtype", "input_name", "weight_name"),
    [
        ("bf16", "bf16", "bf16"),
        ("int8", "int8", "int8"),
        ("w4a8", "int8", "int32"),
    ],
)
def test_grouped_matmul_records_dispatched_input_and_weight_dtypes(
    dtype, input_name, weight_name, live
):
    torch, context, executor, protocol, _ = live
    context["_actual_shape"] = {}
    k, n = (256, 256) if dtype == "w4a8" else (16, 8)
    case = {**_operator("node", "grouped_matmul", m=4, n=n, k=k, e=2), "dtype": dtype}
    with _trace_operands(torch) as calls:
        build_operator_enqueue(torch, case, context)()
    _, args, _ = calls[-1]
    ([source], weights) = args[:2]
    dtype_attr = {"bf16": "bfloat16", "int8": "int8", "int32": "int32"}
    assert source.dtype is getattr(torch, dtype_attr[input_name])
    assert all(weight.dtype is getattr(torch, dtype_attr[weight_name]) for weight in weights)
    assert context["_actual_shape"] == {
        "m": 4,
        "n": n,
        "k": k,
        "e": 2,
        "matrix_groups": 2,
        "dtype": input_name,
        "weight_dtype": weight_name,
    }


@pytest.mark.parametrize("include", [[], ["typo"], ["first", "typo"]])
def test_both_stages_reject_invalid_timed_node_selections(include):
    case = _case(nodes=[_operator("first", "rms_norm")], edges=[], boundary={"include": include})
    ordered = subgraph_runtime.topological_order(case)
    for cut in (subgraph_runtime.plan_timed_cut, subgraph_runtime._joint_split):
        with pytest.raises(ValueError, match="timed_window_empty|include_unknown"):
            cut(case, ordered)
    for stage in ("s0_local", "s1_joint"):
        with pytest.raises(ValueError, match="timed_window_empty|include_unknown"):
            campaign_runner.run_subgraph_plan(_plan([case], stage=stage))


def test_duplicate_node_ids_are_rejected_before_execution():
    case = _case(nodes=[_operator("same", "rms_norm"), _operator("same", "rms_norm")], edges=[])
    with pytest.raises(ValueError, match="duplicate_node_id"):
        campaign_runner.validate_subgraph_plan(_plan([case]))


def test_all_gather_queries_the_selected_group_on_injected_dist():
    node = dict(
        _operator("comm", "all_gather", bytes=4096, group_size=4),
        kind="collective",
        group="tp",
        group_ranks=[4, 5, 6, 7],
    )
    plan = planner.compile_wire_case(
        {**_case([node]), "canonical_key": {}},
        16,
        stage="s1_joint",
        caps=planner.BackendCapabilities(),
    )
    leaf = planner.timed_leaf_for_rank(plan, 4)
    assert leaf.member_ranks == (4, 5, 6, 7)
    assert planner.node_group_for_rank(plan, "comm", 7) == leaf.group_id
    assert planner.timed_leaf_for_rank(plan, 0) is None


@pytest.mark.parametrize(
    ("l2_mib", "slots", "required_mib", "qualified"),
    [
        (96, 2, 192, False),
        (64, 1, 128, False),
        (64, 2, 128, True),
    ],
)
def test_all_reduce_cold_coverage_qualifies_receipt_and_all_samples(
    l2_mib, slots, required_mib, qualified
):
    mib = timing.MIB
    coverage = verify_cold_eviction(96 * mib, slots, l2_mib * mib)
    assert coverage["qualified"] is qualified
    assert coverage["cold_coverage_verified"] is qualified
    assert coverage["required_bytes"] == required_mib * mib
    assert coverage["touched_bytes"] == slots * 96 * mib
    assert coverage["explicit_l2_flush"] is False
    flushed = verify_cold_eviction(96 * mib, slots, l2_mib * mib, explicit_l2_flush=True)
    assert flushed["qualified"] is True
    assert flushed["cold_coverage_verified"] is True


@pytest.mark.live_npu
@pytest.mark.parametrize("stage", ["s0_local", "s1_joint"])
def test_subgraph_journal_keeps_every_node_shape_and_marks_the_unblocked_wall_span(
    tmp_path, stage, live
):
    _, context, executor, protocol, runtime = live
    dims = {"tokens": 4, "width": 128}
    nodes = [_operator(node, "rms_norm", **dims) for node in ("first", "second")]
    case = dict(_case(nodes, [{"from": "first", "to": "second", "kind": "data"}]), phase="prefill")
    journal = ObservationJournal(tmp_path / "gap.jsonl")
    assert context.get("blocker") is None
    if stage == "s0_local":
        record = subgraph_runtime.execute_local_case(
            executor, case, protocol, execution_modes=["eager"]
        )
        measured = record["timing"]
    else:
        record = subgraph_runtime.execute_joint_case(
            executor, case, protocol, runtime, execution_modes=["eager"]
        )
        measured = record["eager"]
    expected_node = {**dims, "actual_executed_shape": [4, 128]}
    expected = {"first": expected_node, "second": expected_node}
    assert record["minimum_ms"] > 0
    assert record["node_shapes"] == expected
    assert record["status"] == "unqualified"
    assert measured["modes"]["eager"]["qualified"] is False
    plan = _plan([case], stage=stage)
    _emit_case_observations(journal, plan, case, record, "unblocked", stage)
    first, second, done = [json.loads(line) for line in journal.path.read_text().splitlines()]
    for row in (first, second):
        assert row["node_shapes"] == expected
        assert row["boundary"] == row["identity"]["boundary"] == "host_submission_span"
        assert row["qualified"] is False
    assert done["summary"]["node_shapes"] == expected


@pytest.mark.live_npu
@pytest.mark.parametrize(("captured", "wait_works"), [(True, False), (False, True), (False, False)])
def test_multi_op_protocol_qualifies_a_capture_or_a_verified_wait(captured, wait_works, live):
    torch, ctx, _, protocol, runtime = live
    source = torch.ones((32, 128), device="npu")

    def enqueue():
        return (source + 1) * 2

    if captured:
        graph, receipt = runtime.capture(enqueue, "two-ops")
        assert receipt["status"] == "captured"
        try:
            result = protocol.run(
                lambda: runtime.replay(graph), case_id="two-ops", multi_op=True, captured=True
            )
        finally:
            runtime.release_graph(graph)
    elif wait_works:
        campaign_runner._calibrate_context_blocker(ctx, auto_unit_op=True)
        result = protocol.run(
            enqueue,
            case_id="two-ops",
            multi_op=True,
            blocker=ctx["blocker"],
            blocker_receipt=ctx["blocker_receipt"],
        )
    else:
        result = protocol.run(enqueue, case_id="two-ops", multi_op=True)
    assert result["qualified"] is (captured or wait_works)
    assert result["minimum_ms"] > 0
    assert set(result["modes"]) == {"stream_saturated" if wait_works else "eager"}


def test_subgraph_requires_shape_evidence_for_each_timed_node():
    known, unknown = [
        _operator(name, "rms_norm", tokens=4, width=8) for name in ("known", "unknown")
    ]
    executor = subgraph_runtime.OperatorExecutor(
        None,
        {
            "_actual_shape": {"node_shapes": {"known": {"tokens": 4, "width": 8}}},
        },
    )
    record = subgraph_runtime._with_node_shapes(
        executor,
        [known, unknown],
        {
            "status": "ok",
            "qualified": True,
            "timed_nodes": ["known", "unknown"],
        },
    )
    assert record["status"] == "unqualified" and record["qualified"] is False
    assert record["reason"] == "bench_subgraph_actual_shape_missing:unknown"
    assert set(record["node_shapes"]) == {"known"}


@pytest.mark.live_npu
@pytest.mark.parametrize("builder", ["rms_norm", "add_rms_norm"])
@pytest.mark.parametrize("shape", [(32,), (2, 2, 8)])
def test_normalization_reuses_compatible_upstream_storage(builder, shape, live):
    torch, context, executor, protocol, _ = live
    source = torch.ones(shape, dtype=torch.bfloat16, device="npu")
    with _trace_operands(torch) as calls:
        executor.launch(_operator("consumer", builder, tokens=4, width=8), [source])
    _, args, _ = calls[-1]
    assert args[0].shape == (4, 8) and args[0].data_ptr() == source.data_ptr()


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "builder", ["l2_norm", "rms_norm_gated", "add_rms_norm_quant", "add_rms_norm", "rms_norm_quant"]
)
def test_normalization_consumes_declared_rms_norm_output(builder, live):
    _, _, executor, protocol, _ = live
    nodes = [
        _operator("producer", "rms_norm", tokens=4, width=128),
        _operator("consumer", builder, tokens=4, width=128),
    ]
    case = _case(nodes, [{"from": "producer", "to": "consumer", "kind": "data"}])
    with _trace_upstream_views() as views:
        subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
    output = executor.outputs["producer"][0]
    assert views
    assert views[-1].data_ptr() == output.data_ptr()
    assert views[-1].shape == output.shape
    assert executor.outputs["consumer"] is not None


@pytest.mark.live_npu
@pytest.mark.parametrize("shape", [(8, 4), (2, 4, 4), (31,), (), None])
def test_add_rms_norm_rejects_incompatible_upstream_input(shape, live):
    torch, _, executor, _, _ = live
    node = _operator("consumer", "add_rms_norm", tokens=4, width=8)
    source = torch.ones(shape, dtype=torch.bfloat16, device="npu") if shape is not None else (None,)
    with pytest.raises(ProfilerUsageError, match="bench_norm_input_shape_mismatch"):
        executor.launch(node, [source])
    assert "consumer" not in executor.outputs


@pytest.mark.live_npu
@pytest.mark.parametrize("builder", ["add_rms_norm", "add_rms_norm_quant", "rms_norm_gated"])
def test_binary_normalization_binds_producers_in_data_edge_order(builder, live):
    _, _, executor, protocol, _ = live
    nodes = [
        _operator(name, op, tokens=4, width=128)
        for name, op in (
            ("a_residual", "rms_norm"),
            ("b_input", "rms_norm"),
            ("consumer", builder),
        )
    ]
    case = _case(
        nodes, [{"from": k, "to": "consumer", "kind": "data"} for k in ("b_input", "a_residual")]
    )
    with _trace_upstream_views() as views:
        subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
    x, residual = views[-2:]
    assert x.data_ptr() == executor.outputs["b_input"][0].data_ptr()
    assert residual.data_ptr() == executor.outputs["a_residual"][0].data_ptr()


@pytest.mark.live_npu
def test_add_rms_norm_validates_residual_shape_and_rejects_extra_inputs(live):
    torch, context, executor, protocol, _ = live
    consumer = _operator("consumer", "add_rms_norm", tokens=4, width=8)
    x, compatible_residual = (
        torch.ones((4, 8), dtype=torch.bfloat16, device="npu"),
        torch.ones((2, 2, 8), dtype=torch.bfloat16, device="npu"),
    )
    with pytest.raises(ProfilerUsageError, match="bench_norm_input_shape_mismatch"):
        executor.launch(consumer, [x, torch.ones((8, 4), dtype=torch.bfloat16, device="npu")])
    with pytest.raises(ProfilerUsageError, match="bench_norm_input_count_mismatch"):
        executor.launch(consumer, [x, compatible_residual, x])
    assert not executor.outputs
    with _trace_operands(torch) as calls:
        executor.launch(consumer, [x, (compatible_residual, None)])
    _, (_, residual, *_), _ = calls[-1]
    assert residual.shape == (4, 8) and residual.data_ptr() == compatible_residual.data_ptr()


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("producer_builder", "builder", "kernel", "error", "shape"),
    [
        (
            "matmul",
            "swiglu",
            "npu_swiglu",
            "bench_swiglu_input_mismatch",
            {"tokens": 4, "width": 8},
        ),
        (
            "matmul",
            "swiglu_oai",
            "npu_clipped_swiglu",
            "bench_swiglu_input_mismatch",
            {"tokens": 4, "width": 8},
        ),
        (
            "rms_norm",
            "kv_compress_epilog",
            "kv_compress_epilog",
            "bench_kv_input_mismatch",
            {"tokens": 4, "width": 128, "block_size": 16},
        ),
        (
            "rms_norm",
            "scatter_pa_kv_cache",
            "npu_scatter_pa_kv_cache",
            "bench_kv_input_mismatch",
            {"tokens": 4, "width": 16, "kv_heads": 1, "block_size": 128},
        ),
        (
            "rms_norm",
            "key_pool",
            "key_pool",
            "bench_kv_input_mismatch",
            {"tokens": 4, "width": 1024},
        ),
        (
            "rms_norm",
            "grouped_matmul",
            "npu_grouped_matmul",
            "bench_grouped_matmul_input_mismatch",
            {"m": 4, "n": 8, "k": 16, "e": 2},
        ),
    ],
)
@pytest.mark.parametrize(
    "scenario", ["compatible", "wrong_shape", "wrong_dtype", "extra_edge", "no_edge"]
)
def test_2d_consumers_bind_declared_producer(
    producer_builder, builder, kernel, error, shape, scenario, live
):
    torch, _, executor, protocol, _ = live
    producer_width = {"key_pool": 1024, "kv_compress_epilog": 128}.get(builder, 16)
    tokens, width = (producer_width, 4) if scenario == "wrong_shape" else (4, producer_width)
    producer_shape = (
        {"m": tokens, "n": width, "k": 8}
        if producer_builder == "matmul"
        else {"tokens": tokens, "width": width}
    )
    producer = _operator("producer", producer_builder, **producer_shape)
    if scenario == "wrong_dtype":
        producer["dtype"] = "fp16"
    consumer = _operator("consumer", builder, **shape)
    nodes = [producer, consumer]
    edges = (
        [] if scenario == "no_edge" else [{"from": "producer", "to": "consumer", "kind": "data"}]
    )
    if scenario == "extra_edge":
        nodes.append({**producer, "node_id": "second"})
        edges.append({"from": "second", "to": "consumer", "kind": "data"})
    case = _case(nodes=nodes, edges=edges)
    scatter = builder == "scatter_pa_kv_cache"
    if scenario in {"wrong_shape", "wrong_dtype"} or (scenario == "extra_edge" and not scatter):
        with pytest.raises(ProfilerUsageError, match=f"^{error}$"):
            subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
        assert "consumer" not in executor.outputs
        return

    with _trace_operands(torch) as calls:
        subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
    args = [args for name, args, _ in calls if name == kernel][-1]
    source_index = 1 if builder == "kv_compress_epilog" else 0
    source = args[0][0] if builder == "grouped_matmul" else args[source_index]
    produced = executor.outputs["producer"]
    if producer_builder == "rms_norm":
        produced, _ = produced
    if builder == "kv_compress_epilog":
        cache, _, slot_mapping = args
        assert cache.shape == (1, 16, 1, 224) and cache.dtype is torch.uint8
        assert cache.data_ptr() != produced.data_ptr()
        assert slot_mapping.shape == (4,) and slot_mapping.dtype is torch.int32
    if scatter:
        _, value, key_cache, value_cache, slot_mapping = args
        assert value.shape == (4, 1, 16) and value.dtype is torch.bfloat16
        assert key_cache.shape == value_cache.shape == (1, 128, 1, 16)
        assert key_cache.dtype is value_cache.dtype is torch.bfloat16
        assert slot_mapping.shape == (4,) and slot_mapping.dtype is torch.int32
        assert all(name != "_npu_paged_attention" for name, _, _ in calls)
        if scenario == "extra_edge":
            assert value.data_ptr() == executor.outputs["second"][0].data_ptr()
        else:
            assert value.data_ptr() not in {produced.data_ptr(), source.data_ptr()}
    assert source.shape == ((4, 1, 16) if scatter else (4, producer_width))
    assert source.dtype is torch.bfloat16
    if scenario == "no_edge":
        assert source.data_ptr() != produced.data_ptr()
        with _trace_operands(torch) as rerun:
            executor.launch(consumer)
        _, args, _ = rerun[-1]
        assert source is (args[0][0] if builder == "grouped_matmul" else args[source_index])
    elif scatter:
        assert source.data_ptr() == produced.data_ptr()
    else:
        assert source is produced


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("head_shape", "expected"),
    [
        ({"kv_heads": 2, "head_dim": 8}, (2, 8)),
        ({"head_dim": 4}, (4, 4)),
        ({"kv_heads": 2}, (2, 8)),
    ],
)
def test_scatter_pa_kv_cache_uses_resolved_heads_and_pages(head_shape, expected, live):
    torch, context, executor, protocol, _ = live
    context["_actual_shape"] = {}
    case = {
        "family": "cache_store",
        "recipe": "kv_store",
        "dtype": "bf16",
        "shape": {"tokens": 4, "width": 16, "seq_len": 9, "block_size": 4, **head_shape},
    }
    with _trace_operands(torch) as calls:
        build_operator_enqueue(torch, case, context)()
    name, (key, value, key_cache, value_cache, slot_mapping), kwargs = calls[-1]
    assert name == "npu_scatter_pa_kv_cache" and kwargs == {"cache_mode": "Norm"}
    assert key.shape == value.shape == (4, *expected)
    assert key_cache.shape == value_cache.shape == (3, 4, *expected)
    assert key_cache.data_ptr() != value_cache.data_ptr() and key.data_ptr() != value.data_ptr()
    assert slot_mapping.shape == (4,) and slot_mapping.dtype is torch.int32
    assert slot_mapping.cpu().tolist() == [0, 1, 2, 3]
    assert context["_actual_shape"] == {
        "tokens": 4,
        "width": 16,
        "seq_len": 9,
        "dtype": "bf16",
        "block_size": 4,
        **{
            key: value
            for key, value in zip(("kv_heads", "head_dim"), expected, strict=True)
            if key in head_shape
        },
    }


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "head_dim,error",
    [
        (4, "bench_scatter_head_geometry_conflict"),
        (7, "bench_scatter_head_geometry_conflict"),
        (0, "bench_dimension_invalid: head_dim=0"),
    ],
)
def test_scatter_pa_kv_cache_rejects_invalid_head_geometry(head_dim, error, live):
    torch, context, executor, protocol, _ = live
    case = _operator(
        "node",
        "scatter_pa_kv_cache",
        tokens=4,
        width=16,
        kv_heads=2,
        head_dim=head_dim,
        block_size=4,
    )
    with pytest.raises(ProfilerUsageError, match=error):
        build_operator_enqueue(torch, case, context)
    assert not executor.outputs


@pytest.mark.live_npu
def test_scatter_pa_kv_cache_validates_both_producer_operands(live):
    torch, context, executor, protocol, _ = live
    consumer = _operator(
        "consumer",
        "scatter_pa_kv_cache",
        tokens=4,
        width=16,
        kv_heads=2,
        head_dim=8,
        block_size=128,
    )
    key = torch.ones((2, 2, 16), dtype=torch.bfloat16, device="npu")
    value = torch.ones((64,), dtype=torch.bfloat16, device="npu")
    for inputs in (
        [key, torch.ones((8, 8), dtype=torch.bfloat16, device="npu")],
        [key, torch.ones((4, 16), dtype=torch.float32, device="npu")],
        [key, value, value],
    ):
        with pytest.raises(ProfilerUsageError, match="^bench_kv_input_mismatch$"):
            executor.launch(consumer, inputs)
    assert not executor.outputs
    with _trace_operands(torch) as calls:
        executor.launch(consumer, [key, (value, None)])
    _, (bound_key, bound_value, *_), _ = calls[-1]
    assert bound_key.shape == bound_value.shape == (4, 2, 8)
    assert (bound_key.data_ptr(), bound_value.data_ptr()) == (key.data_ptr(), value.data_ptr())


def test_scatter_pa_kv_cache_fails_closed_with_only_paged_attention():
    # A disabled device binding must fail closed, regardless of the requested recipe.
    case = _operator("node", "scatter_pa_kv_cache", tokens=4, width=16)
    with pytest.raises(
        BenchUnmodeledOperatorError, match="missing_kernel:npu_scatter_pa_kv_cache"
    ) as exc:
        build_operator_enqueue(None, case, {"allow_cpu_smoke": True})
    assert exc.value.payload["upstream_abi"] == "aclnnScatterPaKvCache"
    checked = exc.value.payload["candidates_checked"]
    assert checked[0] == "npu_scatter_pa_kv_cache"
    assert "scatter_pa_kv_cache" in checked
    assert "paged_attention" not in checked


@pytest.mark.parametrize("shape", [(64,), (2, 2, 16)])
def test_2d_upstream_input_views_compatible_producer_storage(shape, cpu_torch):
    source = cpu_torch.ones(shape)
    result = upstream_2d_input({"_node_inputs": [source]}, None, (4, 16))
    assert result.shape == (4, 16) and result.data_ptr() == source.data_ptr()


@pytest.mark.live_npu
@pytest.mark.parametrize("width", [256, 128])
def test_rotary_embedding_uses_rms_norm_query_and_rejects_incompatible_width(width, live):
    torch, _, executor, protocol, _ = live
    nodes = [
        _operator("norm", "rms_norm", tokens=4, width=width),
        _operator("rope", "rotary_embedding", tokens=4, heads=2, head_dim=128),
    ]
    case = _case(nodes, [{"from": "norm", "to": "rope", "kind": "data"}])
    if width == 128:
        with pytest.raises(ProfilerUsageError, match="bench_rotary_query_shape_mismatch"):
            subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
        assert "rope" not in executor.outputs
        return
    with _trace_operands(torch) as calls:
        subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
    rotary = [(name, args) for name, args, _ in calls if name == "npu_rotary_mul"]
    assert rotary
    _, (query, *_) = rotary[-1]
    output = executor.outputs["norm"][0]
    assert query.shape == (1, 4, 2, 128) and query.data_ptr() == output.data_ptr()


@pytest.mark.live_npu
@pytest.mark.parametrize("shape", [(1, 4, 2, 128), (4, 2, 128), (4, 256)])
def test_rotary_embedding_binds_compatible_query_through_cached_builder(shape, live):
    torch, context, executor, protocol, _ = live
    rotary = _operator("rope", "rotary_embedding", tokens=4, heads=2, head_dim=128)
    with _trace_operands(torch) as calls:
        executor.launch(rotary)
    for _ in range(2):
        source = torch.ones(shape, dtype=torch.bfloat16, device="npu")
        with _trace_operands(torch) as current:
            executor.launch(rotary, [source])
        calls.extend(current)
        _, (query, _, _), _ = current[-1]
        assert query.shape == (1, 4, 2, 128) and query.data_ptr() == source.data_ptr()
    with pytest.raises(ProfilerUsageError, match="bench_rotary_query_shape_mismatch"):
        executor.launch(rotary, [torch.ones((4, 4, 64), dtype=torch.bfloat16, device="npu")])
    assert len(calls) == 3


def test_rotary_query_input_validates_dtype_when_requested(cpu_torch):
    torch = cpu_torch
    source = torch.ones((1, 4, 2, 128), dtype=torch.float32)
    context = {"_node_inputs": [source]}
    assert rotary_query_input(context, None, source.shape) is source
    assert rotary_query_input(context, None, source.shape, dtype=torch.float32) is source
    with pytest.raises(ProfilerUsageError, match="^bench_rotary_query_shape_mismatch$"):
        rotary_query_input(context, None, source.shape, dtype=torch.bfloat16)


@pytest.mark.live_npu
def test_graph_snapshot_never_aliases_mutated_replay_output():
    torch, _ = require_live_npu()
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    source = torch.ones(32, device="npu")
    graph, receipt = runtime.capture(lambda: source * 2, "snapshot")
    assert receipt["status"] == "captured"
    try:
        output = runtime.replay(graph)
        runtime.synchronize()
        snapshot = subgraph_runtime._detach(output)
        source.fill_(3)
        runtime.replay(graph)
        runtime.synchronize()
        assert snapshot.data_ptr() != output.data_ptr()
        assert torch.equal(snapshot, torch.full_like(source, 2))
        assert torch.equal(output, torch.full_like(source, 6))
        assert subgraph_runtime._same_outputs(snapshot, output, torch) is False
        del output
    finally:
        runtime.release_graph(graph)


@pytest.mark.live_npu
def test_hot_resize_charge_includes_old_storage_kept_by_views(live):
    torch, context, executor, protocol, _ = live
    mib = 1024
    ring = timing.ColdRing(
        torch, timing.cold_ring_plan(96 * mib, slot_bytes=96 * mib), ordinal=0
    ).allocate()
    ledger = {"peak_bytes": ring.allocated_bytes}
    old, _ = ring.slice_hot(128 * mib, ledger=ledger, cap_bytes=513 * mib)
    with pytest.raises(ProfilerUsageError, match="hot control buffer exceeds S0 cap"):
        ring.slice_hot(188 * mib, ledger=ledger, cap_bytes=513 * mib)
    assert ring.allocated_bytes == 416 * mib and ledger["peak_bytes"] == 416 * mib
    old.fill_(7)
    new, _ = ring.slice_hot(188 * mib, ledger=ledger, cap_bytes=604 * mib)
    assert new.data_ptr() != old.data_ptr() and ledger["peak_bytes"] == 604 * mib
    assert old[0].item() == 7
    ring.close()
    assert ring.allocated_bytes == 0
