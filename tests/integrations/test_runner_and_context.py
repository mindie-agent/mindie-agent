# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Exercise typed integration dispatch across all workload tiers.
[Invariants] Use the real router, executors and CLI workers with isolated inputs.
[Timeouts & Locks] Keep subprocesses deadline-bound and emulate remote lease I/O.
[Side-Effect Policy] Test processes use isolated homes and launch no live fleet jobs.
"""

from __future__ import annotations

import shlex
import sys
from functools import partial
from pathlib import Path

import pytest
from mindie_agent.coord.api import LeaseReceipt
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState, TimeoutBudgetError
from mindie_agent.core.platform import LocalRamCheckResult, PlatformKind
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.integrations.api import (
    IntegrationBudget,
    IntegrationOutcome,
    IntegrationRequest,
    IntegrationTarget,
)
from mindie_agent.integrations.context import placement_target
from mindie_agent.integrations.runner import run_typed
from mindie_agent.offload import executor, router
from mindie_agent.offload.api import OffloadDecision, OffloadReceipt
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.offload.router import LocalProbeSnapshot, OffloadRoutingError

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_CSV = REPO_ROOT / "tests" / "profiler" / "fixtures" / "r64_sfa_service" / "kernel_details.csv"


@pytest.fixture(autouse=True)
def _use_checkout_for_local_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


@pytest.mark.tier0
def test_expired_typed_budget_fails_before_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_route(*args: object, **kwargs: object) -> None:
        pytest.fail("An expired invocation must never reach the router")

    monkeypatch.setattr(router, "route_workload", unexpected_route)
    with pytest.raises(TimeoutBudgetError, match="expired before dispatch"):
        run_typed(
            IntegrationRequest("sim", ("catalog", "--quant")),
            placement_target("auto", force_local=False, tier="T0"),
            IntegrationBudget(Deadline.from_timeout(0)),
        )


@pytest.mark.tier1
def test_t0_uses_local_interpreter_even_with_a_remote_host(monkeypatch: pytest.MonkeyPatch) -> None:
    def local_run(spec: ProcessSpec) -> ProcessOutcome:
        assert spec.argv == (sys.executable, "-m", "mindie_agent.sim", "catalog", "--quant", "--format", "json")
        assert dict(spec.env_overrides)["MINDIE_SIM_ZERO_DEVICE_CTX"] == "1"
        return run_owned(spec)

    monkeypatch.setattr(executor, "run_owned", local_run)
    outcome = run_typed(
        IntegrationRequest("sim", ("catalog", "--quant", "--format", "json")),
        placement_target("unused-test-host", force_local=False, tier="T0"),
        IntegrationBudget(Deadline.from_timeout(12)),
    )
    assert outcome.outcome is OutcomeState.SUCCEEDED, outcome
    assert outcome.exit_code == ExitCode.OK
    assert outcome.parsed_json is not None
    assert outcome.parsed_json["schema"] == "mindie-sim.catalog/2"
    assert "bf16" in outcome.parsed_json["quant"]["presets"]


@pytest.mark.tier1
def test_t1_local_worker_propagates_cli_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def ram_check(*, min_available_bytes: int) -> LocalRamCheckResult:
        return LocalRamCheckResult(
            True, 16 * 1024**3, min_available_bytes, 32 * 1024**3, PlatformKind.LINUX
        )

    monkeypatch.setattr(
        router,
        "route_workload",
        partial(
            router.route_workload,
            machines=(),
            local_probe=LocalProbeSnapshot(cpu_count=8, total_ram_gib=32, available_ram_gib=16),
            ram_checker=ram_check,
        ),
    )
    outcome = run_typed(
        IntegrationRequest("profiler", ("analyze",)),
        placement_target("auto", force_local=True, tier="T1"),
        IntegrationBudget(Deadline.from_timeout(12)),
    )
    assert outcome.outcome is OutcomeState.FAILED, outcome
    assert outcome.exit_code == ExitCode.USAGE_ERROR
    assert outcome.error_code == "NONZERO_EXIT"
    assert outcome.stderr_tail is not None and "--root/--remote-root" in outcome.stderr_tail
    assert outcome.error_message is not None and "--root/--remote-root" in outcome.error_message
    assert outcome.parsed_json is None


@pytest.mark.tier1
@pytest.mark.parametrize("max_bytes", [4096, 64])
def test_t2_remote_python_executes_profiler_and_enforces_budget(
    monkeypatch: pytest.MonkeyPatch, max_bytes: int,
) -> None:
    argv = ("analyze", "--rollup", "--root", str(TRACE_CSV), "--full-range", "--source", "csv")
    target_env = (("MINDIE_PROFILER_READONLY_SQLITE", "1"),)
    calls: list[str] = []

    def remote_run(host: str, command: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        calls.append(host)
        tokens = shlex.split(command)
        env_tokens: list[str] = []
        while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
            env_tokens.append(tokens.pop(0))
        python_bin, *args = tokens
        assert "MINDIE_PROFILER_READONLY_SQLITE=1" in env_tokens
        assert (python_bin, *args) == ("python3", "-m", "mindie_agent.profiler", *argv)
        assert 0 < timeout_s <= 12
        result = run_owned(
            ProcessSpec(
                (sys.executable, "-B", *args), Deadline.from_timeout(timeout_s),
                cwd=Path(cwd) if cwd is not None else REPO_ROOT, env_overrides=target_env,
            )
        )
        assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode("utf-8", errors="replace")
        assert result.exit_code == ExitCode.OK
        return RemoteExecResult(True, result.exit_code, result.stdout.decode(), result.stderr.decode())

    monkeypatch.setattr(router, "route_workload", partial(router.route_workload, machines=()))
    monkeypatch.setattr(executor, "execute_offloaded", partial(executor.execute_offloaded, remote_runner=remote_run))
    outcome = run_typed(
        IntegrationRequest("profiler", argv),
        IntegrationTarget(host="trace-host", tier="T2", env=target_env),
        IntegrationBudget(Deadline.from_timeout(12), max_output_bytes=max_bytes),
    )
    assert calls == ["trace-host"]
    if max_bytes == 64:
        assert outcome.outcome is OutcomeState.FAILED
        assert outcome.exit_code == ExitCode.RUNTIME_ERROR
        assert outcome.error_code == "ZERO_RAW_PULL_EXCEEDED"
        assert outcome.error_message is not None and "64 bytes" in outcome.error_message
        assert outcome.parsed_json is None
    else:
        assert outcome.outcome is OutcomeState.SUCCEEDED, outcome
        assert outcome.exit_code == ExitCode.OK
        assert outcome.parsed_json is not None
        assert outcome.parsed_json["schema"] == "mindie-profile-analysis-rollup/1"
        assert outcome.parsed_json["top_kernels"][0]["name"] == "KvQuantSparseFlashAttention"


@pytest.mark.tier0
def test_t3_rejects_local_npu_execution() -> None:
    with pytest.raises(OffloadRoutingError) as rejected:
        run_typed(
            IntegrationRequest("profiler", ("capture",)),
            placement_target("local", force_local=False, tier="T3"),
            IntegrationBudget(Deadline.from_timeout(12)),
        )
    assert rejected.value.error_code == "T3_LOCAL_TARGET_FORBIDDEN"


@pytest.mark.tier0
def test_t3_auto_acquires_lease_before_submitting_remote_python(monkeypatch: pytest.MonkeyPatch) -> None:
    lease = LeaseReceipt(
        schema_version="mindie-lease-receipt/1", lease_id="integration-test-lease",
        mode="exclusive", state="active", owner="test", host="lease-host", host_alias="lease-host",
        container=None, canonical_host_id="alias:lease-host:22", coordination_epoch="test-epoch",
        fence_token=7, allowed_phy_ids=(5,), ascend_rt_visible_devices="5", service_ports=(),
        compile_budget=None, master_addr=None, master_port=None, nnodes=1, node_rank=0,
        gang=None, nodes=(), expires_at="2099-01-01T00:00:00Z", submission_state="confirmed",
        resources_released=False,
    )
    events: list[str] = []

    def acquire(*, host_alias: str, count: int, **kwargs: object) -> LeaseReceipt:
        assert host_alias == "lease-host"
        assert count == 1
        events.append("acquire")
        return lease

    def submit(
        decision: OffloadDecision, command: str, *, lease_receipt: LeaseReceipt, **kwargs: object,
    ) -> OffloadReceipt:
        events.append("submit")
        assert lease_receipt is lease
        assert decision.target_host == lease.host
        assert decision.use_subreaper_background
        assert decision.lease_injection is not None
        assert decision.lease_injection.allowed_phy_ids == (5,)
        assert decision.lease_injection.fence_token == 7
        assert shlex.split(command) == ["python3", "-m", "mindie_agent.profiler", "capture"]
        return OffloadReceipt(
            decision=decision, outcome=OutcomeState.SUCCEEDED, exit_code=ExitCode.OK,
            returned_bytes=0, peak_rss_mib=None, elapsed_ms=1, remote_job_id="integration-test-job",
        )

    monkeypatch.setattr(
        executor, "execute_with_auto_lease", partial(executor.execute_with_auto_lease, acquire_lease_fn=acquire)
    )
    monkeypatch.setattr(
        executor, "execute_offloaded", partial(executor.execute_offloaded, auto_sync_package=False)
    )
    monkeypatch.setattr(executor, "submit_t3_background_job", submit)
    outcome = run_typed(
        IntegrationRequest("profiler", ("capture",)),
        placement_target("lease-host", force_local=False, tier="T3"),
        IntegrationBudget(Deadline.from_timeout(12)),
    )
    assert events == ["acquire", "submit"]
    assert outcome == IntegrationOutcome(OutcomeState.SUCCEEDED, ExitCode.OK, None)
