# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project feasible solver winners onto static, independently decoded serving scripts."""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal, Protocol, TypeAlias

from mindie_agent.contracts.ir.capability import ResolvedDeploymentBinding
from mindie_agent.contracts.ir.spine import DType, Mode
from mindie_agent.contracts.ir.types import KvTransferProtocol
from mindie_agent.contracts.stage_e_admission import is_valid_nonzero_sha256

from .api import JsonScalar, PlainJsonValue

_WireValue: TypeAlias = JsonScalar | Mapping[str, "_WireValue"] | Sequence["_WireValue"]
_Record: TypeAlias = Mapping[str, _WireValue]
_Arch: TypeAlias = Literal["A2", "A3", "A5"]


class _Role(StrEnum):
    COLOCATED = "colocated"
    PREFILL = "prefill"
    DECODE = "decode"


class _LaunchCapture(StrEnum):
    """Capture modes accepted by the serving CLI round trip."""

    EAGER = "eager"
    PIECEWISE = "piecewise"
    FULL = "full"
    FULL_DECODE_ONLY = "full_decode_only"
    FULL_AND_PIECEWISE = "full_and_piecewise"


class _LaunchStack(StrEnum):
    VLLM_ASCEND = "vllm-ascend"


class _LaunchOption(StrEnum):
    QUANT = "quant"
    KV_CACHE_DTYPE = "kv_cache_dtype"


class _SolutionSchema(StrEnum):
    V1 = "mindie-sim.deployment-solution/1"
    V2 = "mindie-sim.deployment-solution/2"


_CHECKPOINT = "/weights/<CHECKPOINT>"
_PROXY = """#!/bin/sh
set -eu
: "${PREFILL_HOST:?Set PREFILL_HOST to the serving endpoint}"
: "${DECODE_HOST:?Set DECODE_HOST to the serving endpoint}"
: "${PD_PROXY:?Set PD_PROXY to the proxy executable accepting prefill and decode endpoints}"
exec "$PD_PROXY" "$PREFILL_HOST" "$DECODE_HOST"
"""


def _record(value: _WireValue, key: str) -> _Record:
    from mindie_agent.sim.schema.json_wire import is_json_record

    if not is_json_record(value) or not all(isinstance(name, str) for name in value):
        raise ValueError(f"launch_record_required:{key}")
    return value


def _positive(value: _WireValue, key: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"launch_positive_integer_required:{key}")
    return value


def _restore_arrays(value: _WireValue) -> _WireValue:
    from mindie_agent.sim.schema.json_wire import is_json_record

    # Canonical hashing distinguishes tuples in a binding from JSON lists.
    if isinstance(value, (list, tuple)):
        return tuple(_restore_arrays(item) for item in value)
    if is_json_record(value):
        return {key: _restore_arrays(item) for key, item in value.items()}
    return value


def _decode_bindings(rows: _WireValue, winning_rows: _WireValue) -> tuple[ResolvedDeploymentBinding, ...]:
    from mindie_agent.sim.ir.bindings import canonical_sha256

    if (
        not isinstance(rows, (list, tuple)) or not isinstance(winning_rows, (list, tuple))
        or canonical_sha256(_restore_arrays(rows)) != canonical_sha256(_restore_arrays(winning_rows))
    ):
        raise ValueError("launch_winner_binding_mismatch")
    bindings = []
    for row in rows:
        data = _record(_restore_arrays(row), "resolved_deployment_binding")
        try:
            binding = ResolvedDeploymentBinding.from_replay_row(data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("launch_invalid_deployment_binding") from exc
        if data["schema_version"] != binding.schema_version:
            raise ValueError("launch_invalid_deployment_binding")
        bindings.append(binding)
    return tuple(bindings)


@dataclass(frozen=True, slots=True)
class _Axes:
    tp: int
    dp: int
    pp: int
    ep: int
    pcp: int
    dcp: int

    @property
    def world_size(self) -> int:
        return self.tp * self.dp * self.pp * self.pcp


@dataclass(frozen=True, slots=True)
class _LaunchPool:
    role: _Role
    axes: _Axes
    ranks: tuple[int, ...]
    instances: int
    fleet_axes: _Axes

    def __post_init__(self) -> None:
        if (
            not self.ranks or any(type(rank) is not int or rank < 0 for rank in self.ranks)
            or len(set(self.ranks)) != len(self.ranks)
        ):
            raise ValueError("launch_pool_placement_mismatch")
        # The solver stores both per-instance axes and the replicated pool.
        if (
            self.fleet_axes != replace(self.axes, dp=self.axes.dp * self.instances)
            or self.fleet_axes.world_size != len(self.ranks)
        ):
            raise ValueError("launch_pool_parallelism_mismatch")


@dataclass(frozen=True, slots=True)
class _Process:
    role: _Role
    axes: _Axes
    hccl: str
    graph: _LaunchCapture
    max_seqs: int
    connector: str = ""
    visible_devices: tuple[int, ...] = ()
    port: int = 0

    @property
    def environment(self) -> dict[str, str]:
        env = {"HCCL_OP_EXPANSION_MODE": self.hccl}
        if self.visible_devices:
            env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, self.visible_devices))
        return env


@dataclass(frozen=True, slots=True)
class LaunchWinnerSpec:
    """All values needed for rendering after validating the winner and its bindings."""

    stack: _LaunchStack
    path: str
    length: int
    quant: str
    kv_dtype: str
    proposals: int
    processes: tuple[_Process, ...]


def _axes(parallel: _WireValue) -> _Axes:
    par = _record(parallel, "parallel")
    # Validate both spellings even when Python considers them equal (True == 1).
    widths = tuple(_positive(par[key], key) for key in ("cp", "dcp") if key in par)
    if not widths:
        raise ValueError("launch_positive_integer_required:dcp")
    if len(set(widths)) != 1:
        raise ValueError("launch_conflicting_decode_parallelism")
    match par:
        case {"tp": tp, "dp": dp, "pp": pp, "ep": ep, "pcp": pcp}:
            return _Axes(
                _positive(tp, "tp"), _positive(dp, "dp"), _positive(pp, "pp"),
                _positive(ep, "ep"), _positive(pcp, "pcp"), widths[0],
            )
        case _:
            raise ValueError("launch_parallel_axes_required")


def _decode_pool(winner: _Record, role: _Role) -> _LaunchPool:
    pool = _record(winner[f"{role}_pool"], role)
    instances = _positive(winner[f"{role}_instances"], "instances")
    match pool:
        case {"role": str(declared), "device_ids": [*ids], "parallel": raw_axes} if _Role(declared) is role:
            ranks: list[int] = []
            for rank in ids:
                if type(rank) is not int or rank < 0:
                    raise ValueError("launch_pool_placement_mismatch")
                ranks.append(rank)
        case _:
            raise ValueError("launch_pool_placement_mismatch")
    if "instances" in pool and _positive(pool["instances"], "instances") != instances:
        raise ValueError("launch_pool_parallelism_mismatch")
    if "num_devices" in pool and _positive(pool["num_devices"], "num_devices") != len(ranks):
        raise ValueError("launch_pool_placement_mismatch")
    match _record(raw_axes, "pool.parallel"):
        case {"entries": entries} if isinstance(entries, (tuple, list)) and len(entries) == 1:
            fleet_axes = _axes(entries[0])
        case _:
            raise ValueError("launch_pool_parallelism_required")
    return _LaunchPool(role, _axes(winner[f"{role}_parallel"]), tuple(ranks), instances, fleet_axes)


def _binding_value(pairs: tuple[tuple[str, str], ...], key: str) -> str:
    values = tuple(value for name, value in pairs if name == key)
    if len(values) != 1 or not isinstance(values[0], str) or not values[0]:
        raise ValueError(f"launch_invalid_deployment_binding:{key}")
    return values[0]


def _architecture(value: _WireValue) -> _Arch:
    match value:
        case "A2" | "A3" | "A5" as arch:
            return arch
        case _:
            raise ValueError(f"launch_unknown_architecture:{value}")


def _colocated_process(arch: _Arch, axes: _Axes, max_seqs: int) -> _Process:
    from mindie_agent.sim.resolve.modes import StackFramework
    from mindie_agent.sim.resolve.stack_rules import DEFAULT_STACK_PIN, resolve_stack_profile

    profile = resolve_stack_profile(StackFramework.VLLM_ASCEND, DEFAULT_STACK_PIN)
    return _Process(
        _Role.COLOCATED, axes, profile.default_hccl_mode(arch), _LaunchCapture(profile.default_graph_capture),
        _positive(max_seqs, "max_num_seqs"),
    )


def _pd_processes(
    arch: _Arch, prefill: _LaunchPool, decode: _LaunchPool,
    bindings: tuple[ResolvedDeploymentBinding, ...], plan_digest: str,
) -> tuple[_Process, ...]:
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.resolve.modes import StackFramework

    if tuple(Mode(binding.role) for binding in bindings) != (Mode.PREFILL, Mode.DECODE):
        raise ValueError("launch_pd_pair_required")
    if (prefill.role, decode.role) != (_Role.PREFILL, _Role.DECODE) or set(prefill.ranks).intersection(decode.ranks):
        raise ValueError("launch_pool_placement_mismatch")
    if canonical_sha256(tuple(item.binding_sha256 for item in bindings)) != plan_digest:
        raise ValueError("launch_serving_plan_binding_mismatch")
    processes = []
    for pool, binding in zip((prefill, decode), bindings, strict=True):
        if (
            binding.stack_id != StackFramework.VLLM_ASCEND
            or canonical_sha256(replace(binding, binding_sha256="")) != binding.binding_sha256
        ):
            raise ValueError("launch_invalid_deployment_binding")
        if binding.ordered_ranks != pool.ranks or any(type(rank) is not int for rank in binding.ordered_ranks):
            raise ValueError("launch_pool_placement_mismatch")
        if binding.hw_arch != arch or binding.kv_transfer_protocol not in (
            KvTransferProtocol.HCCS_DIRECT, KvTransferProtocol.UB_DIRECT, KvTransferProtocol.ROCE_RDMA,
        ):
            raise ValueError("launch_unsupported_pd_transport")
        processes.append(_Process(
            pool.role, pool.axes, _binding_value(binding.hccl_expansion_by_comm, "process"),
            _LaunchCapture(_binding_value(binding.capture_mode_by_phase, pool.role)),
            _positive(binding.operating_batch_size, "max_num_seqs"), "MooncakeConnectorV2",
        ))
    return tuple(processes)


def _option_json(fields: Mapping[str, str | int]) -> str:
    return json.dumps(fields)


def _render_process(
    process: _Process, *, path: str, length: int, quant: str, kv_dtype: str, proposals: int,
) -> tuple[str, list[str]]:
    from mindie_agent.sim.spec import from_launch
    from mindie_agent.sim.spec.overrides import resolve_or

    axes = process.axes
    argv = [
        "vllm", "serve", path, "--tensor-parallel-size", str(axes.tp),
        "--data-parallel-size", str(axes.dp), "--pipeline-parallel-size", str(axes.pp),
        "--prefill-context-parallel-size", str(axes.pcp), "--decode-context-parallel-size", str(axes.dcp),
        "--enable-expert-parallel" if axes.ep > 1 else "--no-enable-expert-parallel",
        "--max-model-len", str(length), "--max-num-seqs", str(process.max_seqs),
    ]
    if process.graph is _LaunchCapture.EAGER:
        argv.append("--enforce-eager")
    else:
        argv += ["--compilation-config", _option_json({"cudagraph_mode": process.graph.upper()})]
    if quant in {DType.BF16, DType.FP16}:
        argv += ["--dtype", "bfloat16" if quant == DType.BF16 else "float16"]
    elif quant:
        argv += ["--quantization", "ascend"]
    if kv_dtype:
        argv += ["--kv-cache-dtype", kv_dtype]
    if proposals:
        argv += ["--speculative-config", _option_json({"method": "mtp", "num_speculative_tokens": proposals})]
    if process.port:
        argv += ["--port", str(process.port)]
    if process.connector:
        argv += ["--kv-transfer-config", _option_json({
            "kv_connector": process.connector,
            "kv_role": "kv_producer" if process.role is _Role.PREFILL else "kv_consumer",
        })]
    exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in process.environment.items())
    script = f"#!/bin/sh\nset -eu\n{exports}{shlex.join(argv)}\n"
    spec, _ = from_launch(script, admission_tier="structural_probe")
    p, workload = spec.parallel, spec.workload
    if (
        spec.model != path or spec.env.hccl_op_expansion_mode != process.hccl
        or (p.tp, p.dp, p.pp, p.ep, p.pcp, p.dcp) != (axes.tp, axes.dp, axes.pp, axes.ep, axes.pcp, axes.dcp)
        or spec.opt.graph_capture != process.graph
        or _Role(resolve_or(workload.role, _Role.COLOCATED.value).removeprefix("pd_")) is not process.role
        or resolve_or(workload.pd_kv_transfer, "") != process.connector
        or workload.max_num_seqs != process.max_seqs or workload.max_model_len != length
        or (kv_dtype and spec.opt.kv_cache_dtype != kv_dtype)
        or resolve_or(spec.speculation.proposal_tokens, 0) != proposals
    ):
        raise ValueError(f"launch_codec_mismatch:{process.role}")
    return script, argv


def _option_value(value: _WireValue, key: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.startswith("-") or any(c in value for c in "\r\n\0"):
        raise ValueError(f"launch_invalid_optimization:{key}")
    return value


def _option(options: _Record, key: _LaunchOption) -> str:
    """An absent optimization emits no flag. A declared one must have a usable value."""
    from mindie_agent.sim.schema.json_wire import is_json_record

    if key not in options:
        return ""
    value = options[key]
    if key is _LaunchOption.QUANT and is_json_record(value):
        if "name" not in value:
            raise ValueError("launch_invalid_optimization:quant")
        value = value["name"]
    return _option_value(value, key)


def _validated_winner(
    stack: str, runtime: _Record, *, context: int, proposals: _WireValue, quant: str, kv_dtype: str,
    processes: tuple[_Process, ...],
) -> LaunchWinnerSpec:
    from mindie_agent.sim.schema.json_wire import WireFields, normalize_json_object

    try:
        launch_stack = _LaunchStack(stack)
    except ValueError as exc:
        raise ValueError(f"launch_unsupported_stack:{stack}") from exc
    if type(proposals) is not int or proposals < 0:
        raise ValueError("launch_invalid_optimization")

    fields = WireFields(normalize_json_object(runtime), "runtime")
    length = fields.integer("max_model_len", context, minimum=1)
    if length < context:
        raise ValueError("launch_context_exceeds_model_length")
    path = fields.text("model_path", _CHECKPOINT)
    if not path.strip() or path.startswith("-") or any(c in path for c in "\r\n\0"):
        raise ValueError("launch_invalid_checkpoint")
    if fields.declared("ASCEND_RT_VISIBLE_DEVICES").present or fields.declared("port").present:
        if len(processes) != 1:
            raise ValueError("launch_per_process_binding_required")
        process, = processes
        ranks: tuple[int, ...] = ()
        if fields.declared("ASCEND_RT_VISIBLE_DEVICES").present:
            ids = tuple(s.strip() for s in fields.text("ASCEND_RT_VISIBLE_DEVICES").split(","))
            if len(ids) != process.axes.world_size or not all(s.isascii() and s.isdecimal() for s in ids):
                raise ValueError("launch_pool_placement_mismatch")
            ranks = tuple(map(int, ids))
            if len(set(ranks)) != len(ranks):
                raise ValueError("launch_pool_placement_mismatch")
        port = fields.integer("port", minimum=1) if fields.declared("port").present else 0
        if port > 65535:
            raise ValueError("launch_invalid_port")
        processes = (replace(process, visible_devices=ranks, port=port),)
    return LaunchWinnerSpec(launch_stack, path, length, quant.lower(), kv_dtype, proposals, processes)


class _DeploymentReport(Protocol):
    """Read-only solver identity at the lazy integration boundary."""

    @property
    def feasible(self) -> bool: ...

    @property
    def deployment_mode(self) -> str: ...

    @property
    def resolved_deployment_bindings(self) -> tuple[ResolvedDeploymentBinding, ...]: ...


def launch_winner_from_report(
    report: _DeploymentReport, *, stack: str, runtime: _Record,
) -> LaunchWinnerSpec:
    """Use a materialized solver winner directly, without encoding or reading solver JSON."""
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.solve import SolvedDeploymentReport

    def axes(parallel: ParallelSpec) -> _Axes:
        return _Axes(parallel.tp, parallel.dp, parallel.pp, parallel.ep, parallel.pcp, parallel.cp)

    if not isinstance(report, SolvedDeploymentReport):
        raise ValueError("launch_solver_report_required")
    if not report.feasible or not report.best_configuration.present or not report.serving_plan.present:
        raise ValueError("launch_feasible_winner_required")
    best = report.best_configuration.value
    plan = report.serving_plan.value
    if (
        not best.feasible or best.deployment_mode != report.deployment_mode
        or report.recommended_deployment.deployment_mode != report.deployment_mode
        or not is_valid_nonzero_sha256(plan.winner_origin_sha256)
        or plan.winner_origin_sha256 != plan.representative_detail_ref.origin_receipt_sha256
        or not report.launch_options.present
    ):
        raise ValueError("launch_feasible_winner_required")
    options = report.launch_options.value
    arch = _architecture(options.architecture)
    processes: tuple[_Process, ...]
    mode = Mode(report.deployment_mode)
    if mode is Mode.COLOCATED:
        processes = (_colocated_process(arch, axes(best.parallel), best.configured_max_num_seqs),)
    elif mode is Mode.PD:
        if not best.pd_pools.present or not best.prefill_parallel.present:
            raise ValueError("launch_pd_pair_required")
        if best.bindings != report.resolved_deployment_bindings:
            raise ValueError("launch_winner_binding_mismatch")
        p, d = best.pd_pools.value
        if not p.parallel.present or not d.parallel.present:
            raise ValueError("launch_pool_parallelism_required")
        processes = _pd_processes(
            arch, _LaunchPool(_Role(p.role), axes(best.prefill_parallel.value), p.device_ids, p.instances, axes(p.parallel.value)),
            _LaunchPool(_Role(d.role), axes(best.parallel), d.device_ids, d.instances, axes(d.parallel.value)),
            best.bindings, plan.resolved_deployment_sha256,
        )
    else:
        raise ValueError(f"launch_unsupported_deployment:{report.deployment_mode}")
    return _validated_winner(
        stack, runtime, context=report.scenario.prompt_tokens + report.scenario.output_tokens,
        proposals=best.mtp_proposal_tokens, processes=processes,
        quant=_option_value(options.quant.value, "quant") if options.quant.present else "",
        kv_dtype=_option_value(options.kv_cache_dtype.value, "kv_cache_dtype") if options.kv_cache_dtype.present else "",
    )


def decode_launch_winner(
    solution: _Record, *, stack: str, runtime: _Record,
) -> LaunchWinnerSpec:
    """Validate the solution wire format once, before rendering any process."""
    from mindie_agent.sim.schema.json_wire import (
        WireFields,
        normalize_json_object,
        plain_json_object,
    )

    fields = WireFields(normalize_json_object(solution), "solution")
    if fields.declared("schema").present:
        try:
            _SolutionSchema(fields.text("schema"))
        except ValueError as exc:
            raise ValueError("launch_invalid_solution_schema") from exc
    solution = plain_json_object(fields.data)
    match solution:
        case {
            "feasible": True, "deployment_mode": str(raw_mode),
            "scenario": raw_scenario, "normalized_hardware": raw_hardware,
            "recommended_deployment": raw_recommendation, "serving_plan": raw_plan,
        }:
            mode = Mode(raw_mode)
            scenario = _record(raw_scenario, "scenario")
            recommendation = _record(raw_recommendation, "recommended_deployment")
            plan = _record(raw_plan, "serving_plan")
        case _:
            raise ValueError("launch_feasible_winner_required")
    match scenario:
        case {"prompt_tokens": prompt, "output_tokens": output}:
            context = _positive(prompt, "prompt_tokens") + _positive(output, "output_tokens")
        case _:
            raise ValueError("launch_scenario_required")
    match _record(raw_hardware, "normalized_hardware"):
        case {"architecture": architecture}:
            arch = _architecture(architecture)
        case _:
            raise ValueError("launch_architecture_required")
    match recommendation:
        case {"feasible": True, "best_configuration": raw_winner}:
            winner = _record(raw_winner, "best_configuration")
        case _:
            raise ValueError("launch_feasible_winner_required")
    match winner:
        case {"feasible": True, "deployment_mode": str(selected_mode), "mtp_proposal_tokens": proposals}:
            if (
                Mode(selected_mode) is not mode
                or any("deployment_mode" in row and row["deployment_mode"] != mode for row in (scenario, recommendation))
                or ("winner_mode" in recommendation and recommendation["winner_mode"] != mode)
            ):
                raise ValueError("launch_feasible_winner_required")
        case _:
            raise ValueError("launch_feasible_winner_required")
    match plan:
        case {
            "winner_origin_sha256": str(origin),
            "representative_detail_ref": {"origin_receipt_sha256": str(detail_origin)},
        } if is_valid_nonzero_sha256(origin) and origin == detail_origin:
            pass
        case _:
            raise ValueError("launch_feasible_winner_required")
    options = _record(solution["launch_options"], "launch_options") if "launch_options" in solution else {}
    processes: tuple[_Process, ...]
    try:
        if mode is Mode.COLOCATED:
            processes = (_colocated_process(
                arch, _axes(winner["parallel"]), _positive(winner["configured_max_num_seqs"], "max_num_seqs"),
            ),)
        elif mode is Mode.PD:
            digest = plan["resolved_deployment_sha256"]
            if not isinstance(digest, str):
                raise ValueError("launch_serving_plan_binding_mismatch")
            bindings = _decode_bindings(solution["resolved_deployment_bindings"], winner["resolved_deployment_bindings"])
            processes = _pd_processes(arch, _decode_pool(winner, _Role.PREFILL), _decode_pool(winner, _Role.DECODE), bindings, digest)
        else:
            raise ValueError(f"launch_unsupported_deployment:{mode}")
    except KeyError as exc:
        raise ValueError(f"launch_missing_field:{exc}") from exc
    except TypeError as exc:
        raise ValueError("launch_invalid_winner_structure") from exc
    return _validated_winner(
        stack, runtime, context=context, proposals=proposals, processes=processes,
        quant=_option(options, _LaunchOption.QUANT), kv_dtype=_option(options, _LaunchOption.KV_CACHE_DTYPE),
    )


def render_launch_winner(winner: LaunchWinnerSpec) -> dict[str, PlainJsonValue]:
    """Emit scripts from a validated, immutable specification."""
    scripts: dict[str, PlainJsonValue] = {}
    result: dict[str, PlainJsonValue] = {"schema": "mindie-sim.launch-config/2", "stack": winner.stack.value}
    for process in winner.processes:
        script, argv = _render_process(
            process, path=winner.path, length=winner.length, quant=winner.quant,
            kv_dtype=winner.kv_dtype, proposals=winner.proposals,
        )
        scripts[process.role.value] = script
        if process.role is _Role.COLOCATED:
            result["argv"] = list(argv)
            result["command"] = shlex.join(argv)
            result["env"] = dict(process.environment)
    if _Role.PREFILL in scripts:
        scripts["proxy"] = _PROXY
    result["scripts"] = scripts
    result["artifacts"] = {f"launch_{role}.sh": script for role, script in scripts.items()}
    result["codec_verified"] = True
    result["launch_status"] = "template" if winner.path == _CHECKPOINT or "proxy" in scripts else "verified"
    return result


def render_winner(
    solution: _Record, *, stack: str, runtime: _Record,
) -> dict[str, PlainJsonValue]:
    """Decode the public solver response and emit codec-verified launch scripts."""
    return render_launch_winner(decode_launch_winner(solution, stack=stack, runtime=runtime))
