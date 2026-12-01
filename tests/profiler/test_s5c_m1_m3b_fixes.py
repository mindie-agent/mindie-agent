# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C M3b & M1-1..M1-4 (+ mHC 4x width & KDA hd=128) pure-CPU unit tests.

[Role]
  Verify M3b same-stream collective rendezvous across EventTimer, MeasurementProtocol,
  execute_joint_case, campaign_runner, and fabric_probe_script_template, plus M1-1
  (prefill aclnnCausalConv1d), M1-2 (add_rms_norm_quant dynamic-first), M1-3
  (vocab_embedding un-flattening & spread indices), M1-4 (sharded_indexer
  build_vector_pack_indices), mhc_stream_mix (4*width), and kda_chunk_{products,output}
  (canonical K=V=128).

[Invariants]
  * Pure CPU in-memory execution using lightweight doubles; zero live NPU contexts.
  * Never touches host home or external directories.

[Timeouts & Locks]
  Runs in < 2 s; no locks or subprocesses.

[Side-Effect Policy]
  Pure in-memory assertions only.
"""

from __future__ import annotations

import contextlib
import types
from typing import Any

from tests.profiler.test_bench_builder_silicon_fixes import (
    _DT_INT32,
    _GridKernel,
    _StubTensor,
    _StubTorch,
)
from tests.profiler.test_bench_campaign_spine import _compile_case, _group_handles
from tests.profiler.test_prof_ops_attn_rec_s5c import _live_like_torch

from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.campaign_runner import _execute_measured_case
from mindie_agent.profiler.bench.fabric_probe_script_template import PROBE_TEMPLATE
from mindie_agent.profiler.bench.operators_recurrent_mhc import (
    build_strided_gather,
    build_vector_pack_indices,
)
from mindie_agent.profiler.bench.subgraph_runtime import (
    OperatorExecutor,
    execute_joint_case,
)
from mindie_agent.profiler.bench.timing import (
    COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
    EventTimer,
    MeasurementProtocol,
    TorchTimingRuntime,
)


class _OrderedEventRuntime(TorchTimingRuntime):
    """Fake device-event runtime recording exact stream/event ordering."""

    def __init__(self, log: list[str], *, duration_us: float = 15.0) -> None:
        self.torch = None
        self.npu = None
        self.available = True
        self.allow_cpu_smoke = False
        self.source = "torch.npu.Event(enable_timing=True)"
        self.log = log
        self._duration_us = float(duration_us)
        self._ev_counter = 0

    def new_event(self) -> Any:
        self._ev_counter += 1
        return f"ev{self._ev_counter}"

    def new_stream(self) -> Any:
        return "blocker_stream"

    def current_stream(self) -> Any:
        return "measured_stream"

    def stream_context(self, stream: Any) -> Any:
        log = self.log
        label = stream or "measured_stream"

        @contextlib.contextmanager
        def _ctx():
            log.append(f"enter:{label}")
            try:
                yield
            finally:
                log.append(f"exit:{label}")

        return _ctx()

    def record(self, event: Any, stream: Any = None) -> None:
        self.log.append(f"record:{event}@{stream or 'measured_stream'}")

    def wait_event(self, stream: Any, event: Any) -> bool:
        self.log.append(f"wait_event:{stream or 'measured_stream'}<-{event}")
        return True

    def synchronize_event(self, event: Any) -> None:
        self.log.append(f"sync_event:{event}")

    def query_event(self, event: Any) -> bool | None:
        return False

    def elapsed_us(self, start: Any, end: Any) -> float:
        return self._duration_us

    def synchronize(self) -> None:
        self.log.append("sync_device")


def test_m3b_event_timer_calls_rendezvous_after_blocker_wait_and_before_start_record() -> None:
    log: list[str] = []
    rt = _OrderedEventRuntime(log)
    timer = EventTimer(rt)
    sample = timer.measure(
        lambda: log.append("target_collective"),
        stream="measured_stream",
        blocker=lambda: log.append("blocker_op"),
        blocker_ms=2.5,
        blocker_stream="blocker_stream",
        blocker_done="blocker_done",
        rendezvous=lambda: log.append("same_stream_rendezvous"),
    )
    assert sample["stream_saturated_qualified"] is True
    idx_wait = log.index("wait_event:measured_stream<-blocker_done")
    idx_rdzv = log.index("same_stream_rendezvous")
    idx_start = log.index(f"record:{timer.start}@measured_stream")
    idx_target = log.index("target_collective")
    idx_end = log.index(f"record:{timer.end}@measured_stream")
    assert idx_wait < idx_rdzv < idx_start < idx_target < idx_end
    assert log[idx_rdzv - 1] == "enter:measured_stream"
    assert log[idx_rdzv + 1] == "exit:measured_stream"

    # Also verify measure_burst invokes rendezvous after wait_event and before burst start.
    log.clear()
    burst = timer.measure_burst(
        lambda: log.append("burst_collective"),
        2,
        stream="measured_stream",
        blocker=lambda: log.append("blocker_op"),
        blocker_ms=2.5,
        blocker_stream="blocker_stream",
        blocker_done="blocker_done",
        rendezvous=lambda: log.append("same_stream_rendezvous"),
    )
    assert len(burst["durations_us"]) == 2
    b_wait = log.index("wait_event:measured_stream<-blocker_done")
    b_rdzv = log.index("same_stream_rendezvous")
    b_target = log.index("burst_collective")
    assert b_wait < b_rdzv < b_target


def test_m3b_measurement_protocol_stamps_collective_rendezvous_and_runs_lockstep() -> None:
    log: list[str] = []
    rt = _OrderedEventRuntime(log, duration_us=18.0)
    proto = MeasurementProtocol(rt, warmups=1, trials=1, repeats=3)
    rdzv_calls = [0]

    def _rdzv() -> None:
        rdzv_calls[0] += 1
        log.append("rdzv")

    payload = proto.run(
        lambda: log.append("target"),
        case_id="c-m3b",
        kind="collective",
        nbytes=4096,
        blocker=lambda: log.append("blk"),
        blocker_receipt={"calibrated": True, "estimated_ms": 2.5},
        probe_reduce=lambda v: v,
        collective_rendezvous=_rdzv,
        collective_rendezvous_kind=COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
        world_size=2,
    )
    assert payload["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    assert payload["stream_saturated"] is True
    # 1 probe + 3 eager + 3 stream_saturated repeats = 7 rendezvous calls
    assert rdzv_calls[0] == 7

    # Without rendezvous callable, metadata stays None.
    plain = proto.run(
        lambda: None, case_id="c-plain", kind="operator", nbytes=4096,
    )
    assert plain["collective_rendezvous"] is None


def test_m3b_execute_joint_case_keeps_rendezvous_out_of_aclgraph_capture() -> None:
    events: list[str] = []
    rt = _OrderedEventRuntime(events, duration_us=14.0)
    proto = MeasurementProtocol(rt, warmups=1, trials=1, repeats=2)

    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            events.append("graph_replay")

    class _FakeJointRuntime:
        def __init__(self) -> None:
            self.world_size = 2
            self.rank = 0
            self.initialized = True
            self.groups: dict[str, Any] = {}
            self.capturing = False
            self.dist = types.SimpleNamespace(
                ReduceOp=types.SimpleNamespace(MAX="MAX"),
                all_reduce=self._all_reduce,
            )

        def _all_reduce(self, tensor: Any, op: Any = None, group: Any = None) -> None:
            if op == "MAX":
                events.append("probe_reduce")
                return
            is_rdzv_buf = tensor.numel() == 1 and tensor.dtype == _DT_INT32
            if is_rdzv_buf:
                if self.capturing:
                    events.append("BAD_RENDEZVOUS_INSIDE_CAPTURE")
                else:
                    events.append("rdzv_all_reduce")
            else:
                events.append("target_all_reduce")

        def synchronize(self) -> None:
            events.append("rt_sync")

        def capture(self, fn: Any, case_id: str) -> tuple[Any, dict[str, Any]]:
            self.capturing = True
            events.append("capture_begin")
            try:
                out = fn()
            finally:
                events.append("capture_end")
                self.capturing = False
            return (_FakeGraph(), out), {"status": "captured", "case_id": case_id, "mode": "aclgraph"}

        def replay(self, captured: Any) -> Any:
            graph, out = captured
            graph.replay()
            return out

    stub_torch = _StubTorch()
    jrt = _FakeJointRuntime()
    ctx = {
        "torch": stub_torch,
        "torch_npu": stub_torch.npu,
        "dist": jrt.dist,
        "dist_initialized": True,
        "rank": 0,
        "world_size": 2,
        "groups": {},
        "device": {"ordinal": 0},
        "soc_arch": "A5",
    }
    executor = OperatorExecutor(stub_torch, ctx)
    case = {
        "case_id": "k2-m3b-ag",
        "phase": "decode",
        "capture_mode": "aclgraph",
        "work_bytes": 4096,
        "nodes": [{
            "node_id": "n0", "kind": "collective", "op": "all_reduce", "builder": "all_reduce",
            "dtype": "bf16", "nbytes": 4096, "shape": {"bytes": 4096},
        }],
    }
    compiled = _compile_case(case, 2)
    ctx["groups"] = _group_handles([compiled], 0)
    rec = execute_joint_case(
        executor, case, proto, jrt,
        execution_plan=compiled,
        execution_modes=["aclgraph"],
        blocker=lambda: events.append("blk"),
        blocker_receipt={"calibrated": True, "estimated_ms": 2.5},
    )
    assert rec["status"] == "ok"
    assert rec["aclgraph"]["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    # Critical invariant: rendezvous NEVER fired during NPUGraph capture!
    assert "BAD_RENDEZVOUS_INSIDE_CAPTURE" not in events
    # Rendezvous DID fire before replay during timed measurement!
    cap_end_idx = events.index("capture_end")
    assert "rdzv_all_reduce" in events[cap_end_idx:]
    assert "graph_replay" in events[cap_end_idx:]


def test_m3b_campaign_runner_and_fabric_probe_emit_collective_rendezvous() -> None:
    events: list[str] = []
    rt = _OrderedEventRuntime(events, duration_us=12.5)
    proto = MeasurementProtocol(rt, warmups=1, trials=1, repeats=2)
    stub_torch = _StubTorch()

    class _MinJointRt:
        world_size = 2
        rank = 0
        initialized = True
        groups: dict[str, Any] = {}
        dist = types.SimpleNamespace(
            ReduceOp=types.SimpleNamespace(MAX="MAX"),
            all_reduce=lambda tensor, op=None, group=None: events.append(
                "probe" if op == "MAX" else "rdzv"
            ),
            all_gather_object=lambda out, payload, group=None: (
                out.__setitem__(0, (0, payload[1])),
                out.__setitem__(1, (1, payload[1])),
            ),
        )

        def synchronize(self) -> None:
            return None

    jrt = _MinJointRt()
    ctx = {
        "torch": stub_torch,
        "torch_npu": stub_torch.npu,
        "dist": jrt.dist,
        "dist_initialized": True,
        "rank": 0,
        "world_size": 2,
        "groups": {},
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "blocker": lambda: None,
        "blocker_receipt": {"calibrated": True, "estimated_ms": 2.5},
    }
    executor = OperatorExecutor(stub_torch, ctx)
    case = {
        "case_id": "k2-m3b-runner",
        "acquisition_uid": "acq-m3b",
        "canonical_key_digest": "sha256:m3b",
        "canonical_key": {
            "kind": "collective",
            "sku": "Ascend950DT_9582",
            "bench_builder": "all_reduce",
            "upstream_abi": "hcclAllReduce",
            "abi_backend": "hccl",
            "capture_mode": "eager",
            "residency": "warm_reuse",
            "dtypes": {"input": "bf16"},
            "ordered_rank_placement": [0, 1],
            "op_attrs": {"tier": "intra_node", "op": "all_reduce"},
        },
        "level": "L1",
        "phase": "prefill",
        "capture_mode": "eager",
        "residency": "warm_reuse",
        "work_bytes": 4096,
        "nodes": [{
            "node_id": "n0", "kind": "collective", "op": "all_reduce", "builder": "all_reduce",
            "dtype": "bf16", "nbytes": 4096, "shape": {"bytes": 4096},
        }],
    }
    compiled = _compile_case(case, 2)
    ctx["groups"] = _group_handles([compiled], 0)
    entry, obs_rows, bucket = _execute_measured_case(
        case,
        execution_plan=compiled,
        executor=executor,
        protocol=proto,
        runtime=jrt,
        stage="s1_joint",
        soc_arch="A5",
        rank=0,
        world_size=2,
        campaign_id="camp-m3b",
        run_id="run-m3b",
        env_id="env-m3b",
        observed_clock_mhz=1650.0,
        clock_source="npu_smi",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=None,
    )
    assert bucket == "cases"
    assert entry["status"] == "ok"
    assert entry["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    assert obs_rows
    assert all(r.get("collective_rendezvous") == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE for r in obs_rows)
    assert all(
        (r.get("identity") or {}).get("execution", {}).get("collective_rendezvous")
        == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        for r in obs_rows
    )

    # Fabric probe template includes same-stream rendezvous before start.record and stamps metadata.
    assert "def _begin(timer, saturated, rendezvous=None):" in PROBE_TEMPLATE
    assert '"collective_rendezvous": rendezvous_kind' in PROBE_TEMPLATE
    assert 'rendezvous_kind = "same_stream_all_reduce"' in PROBE_TEMPLATE


def test_m1_1_prefill_causal_conv1d_dispatches_to_causal_conv1d_fn() -> None:
    assert ops.resolve_builder_strict(
        family="short_convolution", recipe="short_convolution", impl="", meta={"phase": "prefill"}
    ) == ("causal_conv1d_fn", "aclnnCausalConv1d")
    assert ops.resolve_builder_strict(
        family="short_convolution", recipe="short_convolution", impl="", meta={"phase": "decode"}
    ) == ("causal_conv1d_update", "aclnnCausalConv1dUpdate")

    fn_calls: list[tuple[Any, ...]] = []
    upd_calls: list[tuple[Any, ...]] = []

    def _fla_conv1d_fn(x: Any, weight: Any, bias: Any, st: Any, q_start: Any, **kw: Any) -> Any:
        fn_calls.append((x.shape, weight.shape, st.shape, q_start.values, kw))
        return x

    _fla_conv1d_fn.__module__ = "fla_npu.ops.ascendc"

    def _fla_conv1d_upd(x: Any, st: Any, weight: Any, **kw: Any) -> Any:
        upd_calls.append((x.shape, st.shape, weight.shape, kw))
        return x

    _fla_conv1d_upd.__module__ = "fla_npu.ops.ascendc"

    fla_mod = types.SimpleNamespace(
        causal_conv1d_fn=_fla_conv1d_fn,
        causal_conv1d_update=_fla_conv1d_upd,
    )
    torch = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"fla_npu.ops.ascendc": fla_mod},
        "_actual_shape": {},
    }
    # Legacy compiled plan case: builder="causal_conv1d_update" with upstream_abi="aclnnCausalConv1d" prefill
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "causal_conv1d_update",
            "upstream_abi": "aclnnCausalConv1d",
            "phase": "prefill",
            "dtype": "bf16",
            "shape": {"tokens": 36700160, "width": 1},
        },
        ctx,
    )()
    assert len(fn_calls) == 1
    assert upd_calls == []
    x_shape, w_shape, st_shape, q_vals, kw = fn_calls[0]
    assert x_shape[0] * x_shape[1] == 36700160
    assert w_shape == (4, x_shape[1])
    assert st_shape == (1, 4, x_shape[1])  # single sequence state, NOT (tokens, 4, width)!
    assert q_vals == [0, x_shape[0]]
    assert ctx["_actual_shape"]["conv_mode"] == "prefill"

    # Decode CausalConv1dUpdate continues to call causal_conv1d_update.
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "causal_conv1d_update",
            "upstream_abi": "CausalConv1dUpdate",
            "phase": "decode",
            "dtype": "bf16",
            "shape": {"tokens": 32, "width": 8192},
        },
        ctx,
    )()
    assert len(upd_calls) == 1
    assert upd_calls[0][1] == (32, 4, 8192)
    assert ctx["_actual_shape"]["conv_mode"] == "update"


def test_m1_2_add_rms_norm_quant_prefers_dynamic_quant() -> None:
    calls: list[str] = []
    torch = _live_like_torch(
        npu_attrs={
            "npu_add_rms_norm_dynamic_quant": lambda *a, **k: (calls.append("dynamic"), a[0])[1],
            "npu_add_rms_norm_quant": lambda *a, **k: (calls.append("static"), a[0])[1],
        }
    )
    ctx = {"device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {"builder": "add_rms_norm_quant", "dtype": "bf16", "shape": {"tokens": 64, "width": 5120}},
        ctx,
    )()
    assert calls == ["dynamic"]


def test_m1_3_vocab_embedding_unflattens_and_spreads_indices() -> None:
    emb_calls: list[tuple[Any, Any]] = []
    torch = _live_like_torch(
        npu_attrs={
            "npu_embedding": lambda idx, table: (emb_calls.append((idx, table)), table)[1],
        }
    )
    ctx = {"device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}}

    # Flattened MTP/spec decode case: 4718592 = 768 * 6144 with bucket=128 (must NOT choose width=36864!)
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "vocab_embedding",
            "dtype": "bf16",
            "aclgraph_padded_bucket": 128,
            "shape": {"tokens": 4718592, "width": 1},
        },
        ctx,
    )()
    idx, table = emb_calls[-1]
    assert idx.shape == (768,)
    assert table.shape == (32768, 6144)
    assert ctx["_actual_shape"]["tokens"] == 4718592
    assert ctx["_actual_shape"]["width"] == 1
    assert ctx["_actual_shape"]["eff_tokens"] == 768
    assert ctx["_actual_shape"]["eff_width"] == 6144

    # Explicit hidden_size_hint disambiguates prefill cases without aclgraph_padded_bucket.
    ctx_hint = {"device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "vocab_embedding",
            "dtype": "bf16",
            "hidden_size_hint": 4096,
            "shape": {"tokens": 8192 * 4096, "width": 1},
        },
        ctx_hint,
    )()
    idx_h, table_h = emb_calls[-1]
    assert idx_h.shape == (8192,)
    assert table_h.shape == (32768, 4096)
    assert ctx_hint["_actual_shape"]["eff_tokens"] == 8192
    assert ctx_hint["_actual_shape"]["eff_width"] == 4096

    # Normal 2D case preserves exact (tokens, width) without re-factoring.
    ctx2 = {"device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "vocab_embedding",
            "dtype": "bf16",
            "shape": {"tokens": 512, "width": 6144, "vocab_size": 151936},
        },
        ctx2,
    )()
    idx2, table2 = emb_calls[-1]
    assert idx2.shape == (512,)
    assert table2.shape == (151936, 6144)
    assert "eff_tokens" not in ctx2["_actual_shape"]


def test_m1_4_vector_pack_indices_dispatches_real_sharded_indexer() -> None:
    assert ops.OPERATOR_BUILDERS["vector_pack_indices"] is build_vector_pack_indices
    assert ops.OPERATOR_BUILDERS["vector_pack_indices"] is not build_strided_gather
    assert ops.resolve_builder_strict(family="elementwise", recipe="candidate_pack", impl="") == (
        "strided_gather", "aclnnIndexSelect",
    )
    assert ops.resolve_builder_strict(
        family="elementwise", recipe="candidate_pack", impl="_pack_sorted_candidates",
    ) == ("vector_pack_indices", "_pack_sorted_candidates")

    prep_calls: list[tuple[Any, tuple[Any, ...]]] = []
    pack_calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def _record_prepare(grid: Any, *args: Any) -> None:
        prep_calls.append((grid, args))

    def _record_pack(grid: Any, *args: Any, **kwargs: Any) -> None:
        pack_calls.append((grid, args, kwargs))

    def _unexpected_composite(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("device-kernel candidate pack called the composite wrapper")

    si_mod = types.SimpleNamespace(
        get_vectorcore_num=lambda: 32,
        _prepare_local_sort_inputs=_GridKernel(_record_prepare),
        _pack_sorted_candidates=_GridKernel(_record_pack),
        pack_local_candidates=_unexpected_composite,
    )
    torch = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "vllm_ascend.ops.triton.sharded_indexer": si_mod,
            "vllm_ascend.ops.triton.triton_utils": None,
        },
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "vector_pack_indices",
            "upstream_abi": "_prepare_local_sort_inputs",
            "dtype": "bf16",
            "shape": {"tokens": 32, "width": 2048},
        },
        ctx,
    )()
    [(prep_grid, prep_args)] = prep_calls
    assert prep_grid == (32,)
    assert [arg.shape for arg in prep_args[:4]] == [(32, 1, 2048)] * 4
    assert ctx["_actual_shape"]["pack_kernel"] == "_prepare_local_sort_inputs"

    ops.build_operator_enqueue(
        torch,
        {
            "builder": "vector_pack_indices",
            "upstream_abi": "_pack_sorted_candidates",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 2048},
        },
        ctx,
    )()
    grid, args, kwargs = pack_calls[0]
    assert len(pack_calls) == 1
    assert grid[0] > 0
    assert args[0].shape == args[1].shape == (64, 1, 2048)
    assert args[2].shape == (64, 2048, 2)
    assert kwargs == {"SCORE_BITS": 16, "multibuffer": False}
    assert ctx["_actual_shape"]["pack_kernel"] == "_pack_sorted_candidates"


def test_mhc_stream_mix_4x_width_and_kda_canonical_hd_128() -> None:
    gate_calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    hc_mod = types.SimpleNamespace(
        hc_gate_mix=lambda x, g, hc: (gate_calls.append((x.shape, g.shape, hc)), x)[1],
    )
    torch = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"vllm_ascend.ops.triton.qwen4_exp.hc": hc_mod},
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        torch,
        {"builder": "mhc_stream_mix", "dtype": "bf16", "shape": {"tokens": 192, "width": 4096}},
        ctx,
    )()
    assert gate_calls == [((192, 16384), (192, 16384), 4)]
    assert ctx["_actual_shape"]["group_dim"] == 4096
    assert ctx["_actual_shape"]["hc_input_dim"] == 16384

    # KDA chunk_products & chunk_output enforce K=V=128 even when shape width=64 (chunk BT).
    kda_calls: list[tuple[str, tuple[int, ...]]] = []
    fla_mod = types.SimpleNamespace(
        npu_chunk_kda_fwd_prepare=lambda q, k, *a, **kw: (kda_calls.append(("prepare", q.shape)), q)[1],
        npu_chunk_kda_fwd_finalize=lambda q, k, *a, **kw: (kda_calls.append(("finalize", q.shape)), q)[1],
    )
    kda_ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"fla_npu.ops.ascendc": fla_mod},
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        torch,
        {"builder": "kda_chunk_products", "dtype": "bf16", "shape": {"tokens": 4096, "width": 64, "heads": 32}},
        kda_ctx,
    )()
    ops.build_operator_enqueue(
        torch,
        {"builder": "kda_chunk_output", "dtype": "bf16", "shape": {"tokens": 4096, "width": 64, "heads": 32}},
        kda_ctx,
    )()
    assert len(kda_calls) == 2
    assert kda_calls[0][0] == "prepare" and kda_calls[0][1][-1] == 128
    assert kda_calls[1][0] == "finalize" and kda_calls[1][1][-1] == 128
    assert kda_ctx["_actual_shape"]["eff_head_dim"] == 128
