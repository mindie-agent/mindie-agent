# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5R2b stack admission, reference outcomes, and public bridge tests."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import fields, replace
from itertools import product

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.api import compose_case
from mindie_agent.sim.compose.inputs import _resolve_model_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    CANONICAL_WIRE_VERSION,
    BatchGeometry,
    RequestTokenSpan,
    canonical_json_value,
    canonical_sha256,
)
from mindie_agent.sim.ir.total_values import JsonNull, Slot
from mindie_agent.sim.schema.case import ScopedTpOverride
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.vllm_ascend.adapter import (
    VllmAscendStackAdapter,
    resolve_qwen4_exp_length_sync,
)
from mindie_agent.sim.stacks.vllm_ascend.config_solver import (
    AscendConfigContext,
    AscendConfigEnvironment,
    AscendModelFacts,
    AscendSpeculativeFacts,
    AscendTransferFacts,
    ConfigCapabilityGap,
    ConversionError,
    PackageEvidence,
    RejectedConfigError,
    RuntimeConversionEvent,
    RuntimeReplay,
    VllmAscendResolvedConfig,
    resolve_vllm_ascend_config,
)
from mindie_agent.sim.stacks.vllm_ascend.config_solver_rules import (
    EplbConfig,
    ExpertOffloadConfig,
    MC2Algorithm,
    SparseKVOffloadConfig,
    VllmWriteBacks,
)
from mindie_agent.sim.stacks.vllm_ascend.speculative import mtp_lm_head_allgather

pytestmark = pytest.mark.tier0

_CANN = "cann_ops_transformer"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_BASELINE = VllmAscendResolvedConfig(sparse_kv_offload_config=SparseKVOffloadConfig(topk_buffer_size=2048))


def test_stage_zero_exact_types_and_bounds() -> None:
    calls: list[str] = []

    class CallbackMeta(type):
        def __hash__(cls) -> int:
            calls.append("class hash")
            raise AssertionError

    class ActiveInt(int, metaclass=CallbackMeta):
        def __bool__(self) -> bool:
            calls.append("bool")
            raise AssertionError

    class ActiveStr(str):
        def __eq__(self, other: object) -> bool:
            calls.append("equality")
            raise AssertionError

    class ActiveDict(dict[str, object]):
        def items(self) -> object:
            calls.append("items")
            raise AssertionError

    class ActiveList(list[object]):
        def __iter__(self) -> object:
            calls.append("iteration")
            raise AssertionError

    for bad in (ActiveInt(1), ActiveStr("1"), ActiveDict(enabled=True), ActiveList([1]), {1}):
        error = resolve_vllm_ascend_config({"pa_shape_list": [bad]})
        assert isinstance(error, RejectedConfigError)
        assert (error.stage, error.error_type) == ("0", "TypeError")
    assert not calls
    limit = 2**63 - 1
    good = resolve_vllm_ascend_config({"pa_shape_list": [None, False, -limit, limit, 2.0, "x", b"x", ({1: []},)]})
    assert isinstance(good, VllmAscendResolvedConfig)
    assert good.pa_shape_list[0] is JsonNull.NULL
    for bad in (limit + 1, -limit - 1):
        error = resolve_vllm_ascend_config({"pa_shape_list": [bad]})
        assert isinstance(error, RejectedConfigError) and (error.stage, error.error_type) == ("0", "ValueError")
    leaf: object = 1
    for _ in range(63):
        leaf = [leaf]
    assert isinstance(resolve_vllm_ascend_config({"pa_shape_list": leaf}), VllmAscendResolvedConfig)
    error = resolve_vllm_ascend_config({"pa_shape_list": [leaf]})
    assert isinstance(error, RejectedConfigError) and error.stage == "0"
    cycle: list[object] = []
    cycle.append(cycle)
    error = resolve_vllm_ascend_config({"pa_shape_list": cycle})
    assert isinstance(error, RejectedConfigError) and error.stage == "0"


def test_stage_one_order_and_forwarding() -> None:
    for raw, stage, expected in (
        ({"refresh": "bad", "rl_config": {"enabled": "invalid"}, "weight_nz_mode": 3}, "1a-pre", "refresh"),
        ({"refresh": False, "rl_config": {"enabled": "bad"}}, "1a-pre", "rl_config.enabled"),
        ({"refresh": b"true", "rl_config": {"enabled": "bad"}}, "1c", "rl_config"),
        ({"runtime_config_hot_reload": "bad", "scheduler_config": 1}, "1a", "hot_reload"),
        ({"weight_nz_mode": 3, "enable_fused_mc2": 3}, "1b", "weight_nz_mode"),
        ({"finegrained_tp_config": {"oproj_tensor_parallel_size": -1}}, "1d", "oproj_tensor_parallel_size"),
        ({"shared_engram": {"backend": "a2", "endpoint": "host:0"}}, "1d", "endpoint"),
        ({"dump_config": {}, "dump_config_path": "x"}, "1b", "Only one"),
    ):
        rejection = resolve_vllm_ascend_config(raw)
        assert isinstance(rejection, RejectedConfigError)
        assert rejection.stage == stage and expected in rejection.detail
    gap = resolve_vllm_ascend_config({"refresh": True, "rl_config": {"enabled": "bad"}, "unknown": 1})
    assert isinstance(gap, ConfigCapabilityGap)
    assert (gap.stage, gap.package) == ("1c", "vllm_omni")
    explicit = resolve_vllm_ascend_config(
        {
            "enable_balance_scheduling": "invalid",
            "scheduler_config": {"enable_balance_scheduling": "true"},
            "megamoe_shared_expert_fusion": True,
            "dump_config": {"msg": "你好"},
            "shared_engram": {"backend": "a2", "endpoint": "owner:0001"},
            "finegrained_tp_config": {"mlp_tensor_parallel_size": "0"},
            "unknown": 42,
        },
        AscendConfigContext(hardware="a5", shutdown_timeout=20),
        packages=PackageEvidence(vllm_omni=True),
    )
    assert isinstance(explicit, VllmAscendResolvedConfig)
    assert explicit.scheduler_config.enable_balance_scheduling
    assert explicit.megamoe_shared_expert_fusion and not explicit.mega_moe_supported
    assert explicit.dump_config_path == ".vllm_ascend/msprobe/msprobe_dump_config.json"
    assert explicit.accepted_bytes == len(json.dumps({"msg": "你好"}, ensure_ascii=False, indent=2).encode())
    assert explicit.vllm_write_backs.worker_shutdown_timeout_seconds == "120"
    assert explicit.finegrained_tp_config.mlp_tensor_parallel_size == 0


@pytest.mark.parametrize("reference", [False, True])
def test_invalid_weight_nz_precedes_unobserved_omni(reference: bool) -> None:
    assert resolve_vllm_ascend_config(
        {"weight_nz_mode": 3, "unknown": 1},
        packages=PackageEvidence(vllm_omni=None),
        reference=reference,
    ) == RejectedConfigError("ValueError", "1b", "weight_nz_mode must be one of 0, 1, or 2")


def test_stage_two_order_and_effective_mc2() -> None:
    a5 = AscendConfigContext(hardware="a5", tp=4, expert_parallel=True, model=AscendModelFacts(quantization="w8a8"))
    config = {
        "enable_fused_mc2": 3, "mc2_comm_alg": "hierarchy", "expert_offload_config": {
            "enabled": True, "num_device_experts": 4,
        },
        "finegrained_tp_config": {"lmhead_tensor_parallel_size": 2},
    }
    ctx = replace(a5, enable_batch_sharded_sampling=True, pcp=2)
    error = resolve_vllm_ascend_config(config, ctx)
    assert isinstance(error, RejectedConfigError) and error.stage == "2.0" and "tensor_parallel_size=1" in error.detail
    del config["expert_offload_config"]
    error = resolve_vllm_ascend_config(config, ctx)
    assert isinstance(error, RejectedConfigError) and error.stage == "2.0" and "lmhead_tensor_parallel_size" in error.detail
    del config["finegrained_tp_config"]
    error = resolve_vllm_ascend_config(config, ctx)
    assert isinstance(error, RejectedConfigError) and error.stage == "2.0" and "pcp_embedding" in error.detail
    assert resolve_vllm_ascend_config(config, a5) == ConfigCapabilityGap(_CANN, "2a", "package availability was not observed")
    supported = PackageEvidence(cann_ops_transformer=True)
    fused = resolve_vllm_ascend_config({"enable_fused_mc2": 2}, a5, packages=supported)
    assert isinstance(fused, VllmAscendResolvedConfig) and fused.mc2_method == "FUSED_MC2"
    hierarchy = resolve_vllm_ascend_config(config, a5, packages=supported)
    assert isinstance(hierarchy, RejectedConfigError) and hierarchy.stage == "2c-2d"
    wider = replace(a5, model=replace(a5.model, hidden_size=4352))
    plain = resolve_vllm_ascend_config(config, wider, packages=supported)
    assert isinstance(plain, VllmAscendResolvedConfig) and plain.mc2_method == "MC2"
    assert plain.mc2_comm_alg == "hierarchy"
    a3 = replace(a5, hardware="a3")
    modeled = resolve_vllm_ascend_config({"enable_fused_mc2": 3}, a3, packages=supported)
    assert isinstance(modeled, VllmAscendResolvedConfig) and modeled.mc2_method == "FUSED_MC2"
    fusion = resolve_vllm_ascend_config({"enable_fused_mc2": 3}, a3, packages=supported, reference=True)
    assert isinstance(fusion, RejectedConfigError)
    assert (fusion.stage, fusion.error_type) == ("2e", "NotImplementedError")
    comm_before_fusion = resolve_vllm_ascend_config({
        "enable_fused_mc2": 3, "mc2_comm_alg": "hierarchy",
    }, a3, packages=supported, reference=True)
    assert isinstance(comm_before_fusion, RejectedConfigError) and comm_before_fusion.stage == "2c-2d"


def test_stage_three_order_and_writebacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "1")
    config = {
        "enable_flashcomm1": False, "quantized_all_reduce_config": {"enable": True},
        "rl_config": {"enabled": True, "enable_batch_invariant": True},
        "finegrained_tp_config": {"lmhead_tensor_parallel_size": 2},
        "xlite_graph_config": {"enabled": True},
    }
    context = AscendConfigContext(tp=16, dp=3, expert_parallel=True)
    no_env = resolve_vllm_ascend_config(config, context)
    assert no_env == RejectedConfigError("ValueError", "3a", "additional_config.quantized_all_reduce_config supports tensor_parallel_size <= 8")
    flash = AscendConfigEnvironment(VLLM_ASCEND_ENABLE_FLASHCOMM1="1")
    bad_dp = resolve_vllm_ascend_config(config, context, environment=flash)
    assert isinstance(bad_dp, RejectedConfigError) and (bad_dp.stage, bad_dp.error_type) == ("3c", "AssertionError")
    context = replace(context, dp=4)
    good = resolve_vllm_ascend_config(config, context, environment=flash)
    assert isinstance(good, VllmAscendResolvedConfig)
    assert good.weight_nz_mode == 0 and not good.quantized_all_reduce_config.enable
    assert good.vllm_write_backs.disable_expandable_segments and good.vllm_write_backs.batch_invariant
    for method, detail in (("eagle3", "sequential causal chain"), ("extract_hidden_states", "intermediate hidden states")):
        xlite = resolve_vllm_ascend_config(
            config, replace(context, speculative=AscendSpeculativeFacts(method)), environment=flash,
        )
        assert isinstance(xlite, RejectedConfigError)
        assert (xlite.stage, xlite.error_type) == ("3d", "RuntimeError") and detail in xlite.detail


@pytest.mark.parametrize(("field", "capture"), tuple(product(
    ("oproj_tensor_parallel_size", "mlp_tensor_parallel_size"), (None, 7, 8),
)))
def test_finegrained_body_tp_capture_bound(field: str, capture: int | None) -> None:
    context = AscendConfigContext(dp=2, graph_mode="full_decode_only", transfer=AscendTransferFacts(consumer=True),
                                  max_num_seqs=8, max_num_batched_tokens=8, capture_bound=capture)
    rejected = resolve_vllm_ascend_config({"finegrained_tp_config": {field: 2}}, context)
    assert isinstance(rejected, RejectedConfigError) and rejected.stage == "3c" and "recompute" in rejected.detail
    resolved = resolve_vllm_ascend_config(
        {"finegrained_tp_config": {field: 2}, "recompute_scheduler_enable": True}, context,
    )
    assert isinstance(resolved, VllmAscendResolvedConfig)
    assert getattr(resolved.finegrained_tp_config, field) == (2 if capture == 8 else 1)


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("conversion", ["unobserved", "ValueError", "ModuleNotFoundError"])
def test_dump_replay_preserves_probe_bytes_and_replays_close(prefix: bool, conversion: str) -> None:
    start, tail = (10_013, 11) if prefix else (0, 12)
    dump = {"xxx": "a" * 10_000, "yyy": 10**10_000} if prefix else {"xxxx": 10**10_000}
    runtime = RuntimeReplay(conversions=(RuntimeConversionEvent(
        "json_encode", "dump_config", "unobserved" if conversion == "unobserved" else ConversionError(conversion),
        minimum_digits=4_301,
    ),), dump_close_error="recorded close failure")
    writes: list[int] = []
    outcome = resolve_vllm_ascend_config({"dump_config": dump}, replay=runtime, reference=True, on_dump_write=writes.append)
    if conversion == "unobserved":
        assert isinstance(outcome, ConfigCapabilityGap) and (outcome.stage, outcome.accepted_bytes) == ("1b", start)
        assert writes == ([11, start] if start else [])
    else:
        assert outcome == RejectedConfigError("OSError", "1b", "recorded close failure")
        assert writes[-1] == start + tail


def test_conversion_wrapping_bootstrap_recovery_and_long_decimal() -> None:
    giant = -(10**10_000)
    for raw, site, stage in (
        ({"batch_job_sched_config": {"max_jobs": giant}}, "batch_job_sched_config.max_jobs", "1b"),
        ({"finegrained_tp_config": {"oproj_tensor_parallel_size": giant}}, "finegrained_tp_config.oproj_tensor_parallel_size", "1d"),
    ):
        result = resolve_vllm_ascend_config(raw, reference=True, replay=RuntimeReplay(conversions=(
            RuntimeConversionEvent("str_or_repr", site, ConversionError("ValueError")),)))
        assert isinstance(result, RejectedConfigError)
        assert (result.error_type, result.stage) == ("ValidationError", stage)
    raw_runtime = {"runtime_config": {"ascend_log": {"debug": [giant]}}, "runtime_dump_dir": "dumps"}
    recovery = resolve_vllm_ascend_config(raw_runtime, reference=True, replay=RuntimeReplay(conversions=(
        RuntimeConversionEvent("str_or_repr", "runtime_config.ascend_log", ConversionError("ModuleNotFoundError")),)))
    assert isinstance(recovery, VllmAscendResolvedConfig)
    assert recovery.runtime_config.recovered_defaults and not recovery.runtime_config.ascend_log_debug
    assert recovery.runtime_config.dump_dir == "dumps"
    gap = resolve_vllm_ascend_config(raw_runtime, reference=True, replay=RuntimeReplay(conversions=(
        RuntimeConversionEvent("str_or_repr", "runtime_config.ascend_log", "unobserved"),)))
    assert isinstance(gap, ConfigCapabilityGap) and gap.stage == "1a"
    port = {"shared_engram": {"backend": "a2", "endpoint": "host:" + "0" * 10_000 + "1"}}
    context = AscendConfigContext(shutdown_timeout=1)
    parsed = resolve_vllm_ascend_config(port, context, reference=True, replay=RuntimeReplay(int_max_str_digits=0))
    assert isinstance(parsed, VllmAscendResolvedConfig) and parsed.shared_engram is not None
    limited = resolve_vllm_ascend_config(port, context, reference=True)
    assert isinstance(limited, RejectedConfigError) and (limited.stage, limited.error_type) == ("1d", "ValidationError")
    missing = resolve_vllm_ascend_config(port, context, reference=True, replay=RuntimeReplay(conversions=(
        RuntimeConversionEvent("decimal_parse", "shared_engram.endpoint", ConversionError("ModuleNotFoundError")),)))
    assert isinstance(missing, RejectedConfigError) and missing.error_type == "ModuleNotFoundError"


def _matrix_expected(
    request: int, package: bool | None, context: AscendConfigContext, algorithm: MC2Algorithm, deprecated: bool,
    shared_fusion: bool | None, overlap: bool, offload: bool, flash: bool, eplb: EplbConfig,
) -> VllmAscendResolvedConfig | tuple[str, str] | ConfigCapabilityGap:
    """Expected observations from the pinned CPU matrix and guard boundaries."""
    if request < 0 or request > 3:
        return ("ValidationError", "1d")
    if request >= 2 and package is None:
        return ConfigCapabilityGap(_CANN, "1d", "package availability was not observed")
    support = request >= 2 and package is True
    initial_fusion = bool(shared_fusion) if request < 2 else request == 3
    if offload and (context.hardware != "a5" or request != 0 or overlap):
        return ("ValueError", "2.0")
    if request and not support and context.model.architectures[0].startswith("MiniMaxM3"):
        return ("AssertionError", "2b")
    width = context.model.routed_expert_hidden_size or context.model.hidden_size
    level = int(request > 0 and (not support or (width == 2048 or width == 4096) and context.model.num_experts % 4 == 0))
    if algorithm == "fullmesh_v2" and not deprecated and context.hardware != "a3":
        return ("NotImplementedError", "2c-2d")
    if deprecated or algorithm == "hierarchy":
        algorithm = "hierarchy"
        if context.hardware == "a5":
            return ("NotImplementedError", "2c-2d")
        if level or context.model.num_experts + (eplb.num_redundant_experts if eplb.dynamic_eplb else 0) > 512:
            return ("ValueError", "2c-2d")
    if initial_fusion and (context.hardware != "a5" or context.model.routed_expert_hidden_size is not None):
        return ("NotImplementedError", "2e")
    return replace(
        _BASELINE, multistream_engram_overlap=context.hardware == "a5",
        enable_fused_mc2=level, mega_moe_supported=support, megamoe_shared_expert_fusion=initial_fusion,
        enable_mc2_hierarchy_comm=deprecated, mc2_comm_alg=algorithm,
        multistream_overlap_shared_expert=overlap and request == 0, eplb_config=eplb,
        expert_offload_config=ExpertOffloadConfig(offload, 4 if offload else None),
        vllm_write_backs=VllmWriteBacks(all2all_backend="allgather_reducescatter" if flash else "flashinfer_all2allv"),
    )


def _matrix_case(
    request: int, package: bool | None, board: str, algorithm: MC2Algorithm, deprecated: bool,
    shared_fusion: bool | None, overlap: bool, width: int, minimax: bool, routed: int | None, flash: bool,
    *, offload: bool = False, experts: int = 64, redundant: int = 0, dynamic: bool = False,
) -> str:
    context = AscendConfigContext(
        hardware=board, tp=1 if offload else 4, expert_parallel=not offload,
        model=AscendModelFacts(
            hidden_size=width, routed_expert_hidden_size=routed, num_experts=experts, supports_mla=not minimax,
            architectures=("MiniMaxM3SparseForCausalLM" if minimax else "DeepseekV3ForCausalLM",),
        ),
    )
    raw = {
        "enable_fused_mc2": request, "mc2_comm_alg": algorithm, "enable_mc2_hierarchy_comm": deprecated,
        "multistream_overlap_shared_expert": overlap, "enable_flashcomm1": flash,
    }
    if shared_fusion is not None:
        raw["megamoe_shared_expert_fusion"] = shared_fusion
    if offload:
        raw["expert_offload_config"] = {"enabled": True, "num_device_experts": 4}
    if dynamic or redundant:
        raw["eplb_config"] = {"dynamic_eplb": dynamic, "num_redundant_experts": redundant}
    expected = _matrix_expected(
        request, package, context, algorithm, deprecated, shared_fusion, overlap, offload, flash,
        EplbConfig(dynamic_eplb=dynamic, num_redundant_experts=redundant),
    )
    outcome = resolve_vllm_ascend_config(
        raw, context, environment=AscendConfigEnvironment(DYNAMIC_EPLB="true"),
        packages=PackageEvidence(cann_ops_transformer=package), reference=True,
    )
    if isinstance(expected, tuple):
        assert isinstance(outcome, RejectedConfigError), (raw, context, outcome)
        assert (outcome.error_type, outcome.stage) == expected, (raw, context, outcome)
        return "rejected"
    assert outcome == expected, (raw, context, package, outcome, expected)
    return "gap" if isinstance(outcome, ConfigCapabilityGap) else "accepted"


_BOARD = ("a2", "a3", "a5")
_PACKAGE = (False, True, None)
_BOOL = (False, True)


def test_pinned_30960_config_matrix_including_4608_expert_offload_rows() -> None:
    assert len(fields(VllmAscendResolvedConfig)) - 3 == 59
    count = Counter(
        _matrix_case(req, pkg, board, alg, deprecated, fusion, overlap, width, minimax, routed, flash)
        for req, pkg, board, (alg, deprecated), fusion, overlap, width, minimax, routed, flash in product(
            range(-1, 5), _PACKAGE, _BOARD,
            (("", False), ("fullmesh", False), ("fullmesh_v2", False), ("hierarchy", False), ("fullmesh_v2", True)),
            (None, False, True), _BOOL, (4096, 4352), _BOOL, (None, 2048), _BOOL,
        )
    )
    offload = Counter(
        _matrix_case(req, pkg, board, alg, False, fusion, overlap, width, minimax, routed, flash, offload=True)
        for req, pkg, board, alg, fusion, overlap, width, minimax, routed, flash in product(
            range(4), _PACKAGE, _BOARD, ("", "hierarchy"), (None, True), _BOOL, (4096, 4352), _BOOL, (None, 2048), _BOOL,
        )
    )
    counts = Counter(
        _matrix_case(req, pkg, board, "hierarchy", False, False, True, 4096, False, None, False,
                     experts=experts, redundant=redundant, dynamic=dynamic)
        for req, pkg, board, experts, redundant, dynamic in product(range(4), _BOOL, _BOARD, (508, 512, 513), (0, 4, 5), _BOOL)
    )
    assert sum(offload.values()) == 4_608
    assert count + offload + counts == {"accepted": 4_284, "rejected": 23_028, "gap": 3_648}


def test_batch_geometry_canonical_wire_and_caller_padding() -> None:
    req = RequestTokenSpan("r0", 16, 8, 3)
    unpadded = BatchGeometry((req,), 8, (8, 5))
    padded = replace(unpadded, caller_forward_num_tokens=9)
    assert padded.total_query_tokens == padded.max_tokens_across_dp == 8
    assert padded.caller_forward_num_tokens == 9
    assert replace(padded, per_dp_rank_body_rows=()).max_tokens_across_dp == 9
    assert canonical_sha256(unpadded) != canonical_sha256(padded)
    raw = json.loads(json.dumps(canonical_json_value(padded)))
    assert raw["$type"].endswith(".BatchGeometry") and CANONICAL_WIRE_VERSION == "sim.canonical_wire/2"
    geometry = dict(raw["fields"])
    recovered = BatchGeometry(
        tuple(RequestTokenSpan(**dict(span["fields"])) for span in geometry["requests"]["$tuple"]),
        geometry["caller_forward_num_tokens"], tuple(geometry["per_dp_rank_body_rows"]["$tuple"]),
    )
    assert recovered == padded
    assert canonical_sha256(padded) == canonical_sha256(recovered)
    with pytest.raises(ValueError, match="nonnegative"):
        replace(req, spec_verify_len=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        replace(padded, per_dp_rank_body_rows=(-1,))


@pytest.mark.parametrize("eager", [{"feature_track": "eager"}, {"raw_eager": True}])
@pytest.mark.parametrize("comm", ["allgather", "mc2", "alltoall"])
def test_force_eplb_eager_public_gate(eager: dict[str, bool | str], comm: str) -> None:
    options = dict(tp=4, dp=1, ep=4, layers=1, enable_force_eplb=True, moe_comm_mode=comm, **eager)
    a3_case = compose_case("qwen3-30b-a3b", _A3, options=options)
    assert a3_case.runtime.sharding_overrides.force_eplb_mode == "dp_ep"
    assert a3_case.runtime.sharding_overrides.force_eplb_transport == comm
    assert a3_case.runtime.routing["policy"] == "balanced"
    case = compose_case("qwen3-30b-a3b", _A5, options=options)
    kernels = case.runtime.kernels
    assert case.runtime.sharding_overrides.force_eplb_mode == "mc2_tp"
    assert case.runtime.routing["policy"] == "balanced"
    if comm in {"allgather", "alltoall"}:
        assert kernels["force_eplb_source"]["kind"] == f"ascend_{comm}_force_eplb"
        assert "native_moe_protocol" not in kernels
    else:
        assert kernels["force_eplb_source"]["kind"] == "ascend_mc2_tp"
        assert kernels["native_moe_protocol"]["kind"] == "arch35_fullmesh"
        assert kernels["moe_token_partition"]["kind"] == "ascend_mc2_tp_slice"


@pytest.mark.parametrize(("method", "speculator", "branch", "skip"), [
    ("ngram", "NgramGPUSpeculator", "steady_copy_plus_wait", False),
    ("mtp", "AscendMTPSpeculator", "steady_eligible_no_copy_skip", True),
])
@pytest.mark.parametrize("hardware", [_A3, _A5])
def test_qwen4_exp_steady_selectors(hardware: str, method: str, speculator: str, branch: str, skip: bool) -> None:
    case = compose_case("qwen3.8-flash-next", hardware, options={
        "tp": 4, "ep": 4, "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2, "spec_method": method,
    })
    options = VllmAscendStackAdapter().resolve_options(
        case.model, case.machine, case.runtime.parallel, track="shipping", role="colocated",
        field_origins={}, requested_options=case.runtime.spine_contract.value.requested_options_dict(),
    )
    decision = dict(dict(options.effective_mechanisms)["qwen4_exp_length_sync"])
    assert decision == {
        "applies": True, "speculator_class": speculator, "can_skip_cpu_length_sync": skip,
        "init_sync_required": skip, "steady_branch": branch, "sparse_kv_offload_rejected_reason": "",
    }


def test_qwen4_exp_sparse_offload_rejection_and_builder_gates() -> None:
    for hw, reason in ((_A3, "requires_uncompressed_index_topk"), (_A5, "a2_a3_only")):
        with pytest.raises(ValueError, match=f"P-22:sparse_kv_offload_{reason}"):
            compose_case("qwen3.8-flash-next", hw, options={
                "tp": 4, "ep": 4, "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
                "spec_method": "mtp", "sparse_kv_offload": True,
            })
    model = _resolve_model_spec("qwen3.8-flash-next")
    for pcp, dcp, pp_exact, realtime, builders in ((1, 1, True, False, True), (2, 1, False, False, True),
                                                  (1, 2, False, False, True), (1, 1, False, True, True),
                                                  (1, 1, False, False, False)):
        decision = resolve_qwen4_exp_length_sync(
            model, hardware="a3", speculator_class="AscendMTPSpeculator", pcp=pcp, dcp=dcp,
            pp_exact_count_override=pp_exact, realtime_multimodal_encoder=realtime, eligible_builders=builders,
        )
        assert decision.applies and not decision.init_sync_required and not decision.can_skip_cpu_length_sync
        assert decision.steady_branch == "steady_copy_plus_wait"


def test_adapter_consumes_the_sealed_additional_config() -> None:
    case = compose_case("qwen3-30b-a3b", _A5, options={"tp": 4, "ep": 4, "layers": 1})
    adapter = VllmAscendStackAdapter()
    parallel = ParallelSpec(dp=4, tp=1, ep=4)
    options = adapter.resolve_options(
        case.model, case.machine, parallel, track="shipping", role="colocated", field_origins={},
        requested_options={
            "additional_config": {
                "finegrained_tp_config": {"lmhead_tensor_parallel_size": 4},
                "enable_shared_expert_dp": True,
            },
        },
    )
    effective = dict(options.effective_mechanisms)
    assert effective["lmhead_tensor_parallel_size"] == 4
    assert dict(effective["scoped_tp_config"]) == {
        "lmhead_tp": 4, "embedding_tp": 1, "oproj_tp": 1, "mlp_tp": 1,
    }
    assert effective["enable_shared_expert_dp"] is False
    with pytest.raises(ValueError, match="ascend_config_capability_gap:2a:cann_ops_transformer"):
        adapter.resolve_options(
            case.model, case.machine, case.runtime.parallel, track="shipping", role="colocated", field_origins={},
            requested_options={"additional_config": {"enable_fused_mc2": 2}},
        )


@pytest.mark.parametrize(
    ("extra", "embedding", "lmhead"),
    [({}, 1, 4), ({"finegrained_tp_config": {"embedding_tensor_parallel_size": 2}}, 2, 4),
     ({"finegrained_tp_config": {"lmhead_tensor_parallel_size": 2}}, 1, 2)],
)
def test_adapter_merges_scoped_tp_with_additional_config(extra, embedding, lmhead) -> None:
    case = compose_case("qwen3-30b-a3b", _A5, options={"tp": 1, "dp": 4, "ep": 4, "layers": 1})
    additional = {"weight_nz_mode": 1, **extra}
    options = VllmAscendStackAdapter().resolve_options(
        case.model, case.machine, case.runtime.parallel,
        track="shipping", role="colocated", field_origins={},
        requested_options={"scoped_tp_config": {"lmhead_tp": 4}, "additional_config": additional},
    )
    effective = dict(options.effective_mechanisms)
    assert effective["weight_nz_mode"] == 1
    assert dict(effective["scoped_tp_config"]) == {
        "embedding_tp": embedding, "lmhead_tp": lmhead, "oproj_tp": 1, "mlp_tp": 1,
    }
    assert additional == {"weight_nz_mode": 1, **extra}


@pytest.mark.parametrize(("quantization", "fused_mc2"), [
    ("W4A4", 0), ("w8a8", 2), ("w4a8", 2), ("bf16", 2), ("fp16", 2),
])
def test_adapter_enforces_a5_megamoe_quantization(quantization: str, fused_mc2: int) -> None:
    case = compose_case("qwen3-30b-a3b", _A5, options={"tp": 4, "ep": 4, "layers": 1})
    model = replace(case.model, quant=Slot.of(QuantSpec(quantization)))
    options = VllmAscendStackAdapter().resolve_options(
        model, case.machine, case.runtime.parallel, track="shipping", role="colocated", field_origins={},
        requested_options={
            "additional_config": {"enable_fused_mc2": 2},
            "config_package_evidence": {_CANN: True},
        },
    )
    assert dict(options.effective_mechanisms)["enable_fused_mc2"] == fused_mc2


def test_composition_projects_scoped_tp_and_dynamic_moe_policy() -> None:
    case = compose_case("qwen3-30b-a3b", _A5, options={
        "tp": 1, "dp": 4, "ep": 4, "layers": 1,
        "scoped_tp_config": {"lmhead_tp": 4},
    })
    assert case.runtime.sharding_overrides.scoped_tp_config == Slot.of(
        ScopedTpOverride(o_proj_tp_size=1, mlp_tp_size=1, lmhead_tp_size=4, embed_tp_size=1),
    )
    assert case.runtime.sharding_overrides.moe_dynamic_comm_enabled == Slot.of(True)
    assert case.runtime.sharding_overrides.moe_dynamic_default_max_seqs == 512


def test_composition_marks_dense_stack_sequence_parallel() -> None:
    case = compose_case("qwen3.5-27b", _A5, options={"tp": 2, "ep": 1, "sp": True, "layers": 1})
    declaration = case.runtime.kernels["sequence_parallel"]
    assert declaration["dense_sp_model_gated"] is True


def test_mtp_spec3_has_four_physical_tp_head_gathers() -> None:
    case = compose_case("qwen3.5-35b-a3b", _A5, options={
        "tp": 4, "ep": 4, "layers": 4, "prompt_tokens": 16, "output_tokens": 32,
        "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2, "spec_method": "mtp",
    })
    options = VllmAscendStackAdapter().resolve_options(
        case.model, case.machine, case.runtime.parallel, track="shipping", role="colocated",
        field_origins={}, requested_options=case.runtime.spine_contract.value.requested_options_dict(),
    )
    assert dict(options.effective_mechanisms)["mtp_lm_head_allgather_passes"] == 4
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", scope="model", admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE, requests=(
        RequestView("r0", 4, 16, True, "decode", draft_proposal_tokens=3, next_draft_proposal_tokens=Slot.of(3)),
    ))
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    for _, ops in plan.kernels_by_rank:
        head_gathers = [op for op in ops if op.occurrence_key[-1].endswith("logits_gather")]
        assert [op.occurrence_key[-1] for op in head_gathers] == [
            "logits_gather", "draft0.logits_gather", "draft1.logits_gather", "draft2.logits_gather",
        ]
        assert all(op.spec.collective == "allgather" and op.abi_binding.abi_id == "hcom_allGather" for op in head_gathers)
    assert mtp_lm_head_allgather("mtp", 3, tp=1, vocab_tp=4).value.total_passes == 4
    assert mtp_lm_head_allgather("mtp", 3, tp=1, vocab_tp=1).value.total_passes == 0
    assert not mtp_lm_head_allgather("eagle3", 3, tp=4).present
