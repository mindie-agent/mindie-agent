# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wire projection and optional services for Sim-consuming profiler commands."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from mindie_agent.contracts.wire import SimCase, write_sim_case

from ..sources.errors import ProfilerUsageError

__all__ = ["export_blind_case", "export_sim_case"]


def export_blind_case(case: SimCase) -> bytes:
    """Serialize the five public fields using the bounded, blind wire codec."""
    return write_sim_case(case)


export_sim_case = export_blind_case


@dataclass(frozen=True, slots=True)
class SimExportServices:
    list_model_catalog: Callable[[], dict[str, Any]]
    compose_case: Callable[..., Any]
    export_structure: Callable[..., dict[str, Any]]
    compare_cohorts: Callable[..., dict[str, Any]]
    execution_environment: Callable[[], type]
    op_spec: Callable[[], type]
    simulate_native_call: Callable[..., dict[str, Any]]
    parse_launch: Callable[[str], Any] | None = None
    validate_case: Callable[[dict[str, Any]], Any] | None = None
    resolve_native_source: Callable[[Any], str | None] | None = None
    environment_contract: Literal["from_hardware/1"] = "from_hardware/1"


_services: ContextVar[SimExportServices | None] = ContextVar("sim_export_services", default=None)


@contextmanager
def use_sim_export_services(services: SimExportServices) -> Iterator[None]:
    token = _services.set(services)
    try:
        yield
    finally:
        _services.reset(token)


def current_sim_export_services() -> SimExportServices | None:
    return _services.get()


def require_sim_export_services() -> SimExportServices:
    services = _services.get()
    if services is None:
        raise ProfilerUsageError(
            "Use the product profiler entry point for Sim-backed operations: "
            "run 'mindie profiler export-sim-case ...' "
            "(or 'python3 -m mindie_agent profiler export-sim-case ...')"
        )
    return services
