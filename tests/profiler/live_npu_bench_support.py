# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-silicon NPU bench helpers for `@pytest.mark.live_npu` profiler tests.

[Role] Provide genuine `torch` + `torch_npu` device admission, timing protocol,
operator executor, and sealed plan builders with zero mocks or test doubles.
[Invariants] Only invoked inside `@pytest.mark.live_npu` tests after verifying
`torch_npu` is installed and visible via `ASCEND_RT_VISIBLE_DEVICES`.
[Timeouts & Locks] Uses bounded device operations; no global locks.
[Side-Effect Policy] Allocates tensors only on the assigned local NPU ordinal.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from mindie_agent.contracts.wire import canonical_sha256
from mindie_agent.profiler.bench import abi, campaign_runner, env_fingerprint, timing
from mindie_agent.profiler.bench.subgraph_runtime import OperatorExecutor

MIB = 1024 * 1024


def visible_live_phy_ids(*, min_count: int = 1) -> tuple[int, ...]:
    """Return assigned physical NPU die IDs from `ASCEND_RT_VISIBLE_DEVICES`, skipping if insufficient."""
    raw = os.environ.get(abi.VISIBLE_DEVICES_ENV, "").strip()
    if raw:
        dies = abi.parse_device_mask(raw)
        if len(dies) < min_count:
            pytest.skip(f"Requires >= {min_count} visible Ascend NPU die(s); got {dies!r}")
        return dies
    torch, _ = require_live_npu()
    count = int(torch.npu.device_count())
    if count < min_count:
        pytest.skip(f"Requires >= {min_count} visible Ascend NPU die(s); found {count}")
    return tuple(range(count))


def require_live_npu() -> tuple[Any, Any]:
    """Import real `torch` and `torch_npu` and bind local device ordinal 0."""
    from mindie_agent.profiler.bench.operators_common import bootstrap_vllm_ascend_custom_op_env

    bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)
    torch = pytest.importorskip("torch")
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.device_count() < 1:
        pytest.skip("No visible Ascend NPU device available for live_npu execution")
    torch.npu.set_device(0)
    return torch, torch_npu


def admit_live_npu_context(
    *,
    l2_bytes: int = 96 * MIB,
    lock: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Admit a real Ascend NPU bench context via `timing.admit_context`."""
    torch, torch_npu = require_live_npu()
    env = dict(os.environ)
    env.setdefault(abi.LOCAL_RANK_ENV, "0")
    ctx = timing.admit_context(
        torch=torch,
        torch_npu=torch_npu,
        environ=env,
        l2_bytes=l2_bytes,
        lock=lock,
        **kwargs,
    )
    if not ctx.get("soc_arch"):
        ordinal = int((ctx.get("device") or {}).get("ordinal", 0))
        dev_name = str(torch.npu.get_device_name(ordinal) or "").strip()
        inferred = env_fingerprint.infer_soc_arch(dev_name)
        if inferred and inferred.upper() != "UNKNOWN":
            ctx["soc_arch"] = inferred.upper()
    return torch, torch_npu, ctx


def live_operator_executor(
    *,
    l2_bytes: int = 96 * MIB,
    lock: bool = False,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any], OperatorExecutor]:
    """Return `(torch, ctx, OperatorExecutor)` backed by real Ascend silicon."""
    torch, _torch_npu, ctx = admit_live_npu_context(l2_bytes=l2_bytes, lock=lock, **kwargs)
    return torch, ctx, OperatorExecutor(torch, ctx)


def seal_raw_bench_plan(raw_plan: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical `plan_sha256` to a valid raw bench plan dictionary."""
    body = {k: v for k, v in dict(raw_plan).items() if k != "plan_sha256"}
    body["plan_sha256"] = canonical_sha256(body)
    campaign_runner.verify_bench_plan_wire(body)
    return body


def live_env_fingerprint(
    *,
    sku: str = "Ascend950DT_9582",
    soc_arch: str = "A5",
    explicit_va_commit: str = "live-a5-silicon",
    observed_clock_mhz: float = 1650.0,
) -> dict[str, Any]:
    """Build a deterministic real env fingerprint record without mocking."""
    return env_fingerprint.probe_env_fingerprint(
        sku=sku,
        soc_arch=soc_arch,
        explicit_va_commit=explicit_va_commit,
        observed_clock_mhz=observed_clock_mhz,
        clock_source="npu-smi_cur_freq_mhz",
        environ={},
    )


def summarize_live_case(
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Index campaign manifest case rows by `case_id` / `acquisition_uid`."""
    out: dict[str, Mapping[str, Any]] = {}
    for row in cases:
        key = str(row.get("case_id") or row.get("acquisition_uid") or "")
        if key:
            out[key] = row
    return out
