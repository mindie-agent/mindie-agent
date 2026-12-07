# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based business-invariant tests for MCP wire budgets, schemas, adapters, and workflow contracts."""

from __future__ import annotations

import importlib
import io
import json
import random
import re
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.core.api import EffectState, ExitCode, MindieCoreError, RequestContext
from mindie_agent.core.net import EnterpriseNetError, EnterpriseNetworkError
from mindie_agent.integrations.api import StackAdapterUnshippedError
from mindie_agent.knowledge.api import QUERY_RESULT_SCHEMA, KbQueryRequest
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.api import (
    AdapterFamily,
    AdapterInputError,
    DialectVariant,
    KernelExecutor,
    KernelOp,
    KernelResult,
    SurfaceMode,
    ToolMetadata,
)
from mindie_agent.mcp.host_detect import EXPLICIT_HOST_MAP
from mindie_agent.mcp.router import InProcessKernelExecutor
from mindie_agent.mcp.schemas import (
    FORBIDDEN_HOST_CONTROLS,
    MAX_TOOLS_LIST_BYTES,
    MAX_WATCHDOG_HARD_S,
    build_tool_metadata,
    build_tool_schemas,
    compute_watchdog_budget_s,
    lookup_repair_hint,
)
from mindie_agent.mcp.server import _encode_workflow_cli_value, create_server
from mindie_agent.workflows import kernel as wf_kernel
from mindie_agent.workflows.api import (
    CampaignNotFoundError,
    CampaignSpec,
    CampaignState,
    FailureClass,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)

from ._pbt import for_all, gen_mcp_params, gen_timeout_budget

_ALL_HOST_COMBOS: tuple[tuple[str | None, AdapterFamily, DialectVariant], ...] = (
    *((host, fam, dial) for host, (fam, dial) in EXPLICIT_HOST_MAP.items()),
    (None, "canonical", "canonical"),
)
_ALL_FAMILIES_WITH_OPENCODE: tuple[tuple[AdapterFamily, DialectVariant], ...] = (
    ("canonical", "canonical"),
    ("canonical", "opencode"),
    ("claude_wb", "cc"),
    ("agy", "agy"),
    ("codex", "codex"),
    ("kimi", "kimi"),
)
_FORBIDDEN_WIRE_KEYS: frozenset[str] = frozenset(
    {"_meta", "request_nonce", "_mindie_bind_id", "context_file"}
)
_REPAIR_PROBE_KEYS: tuple[str, ...] = (
    "StartLine",
    "EndLine",
    "line_offset",
    "n_lines",
    "offset",
    "limit",
    "column_offset",
    "pages",
    "outline",
    "overwrite",
    "append",
    "mode",
    "Target",
    "Replacement",
    "oldString",
    "newString",
    "old_string",
    "new_string",
    "timeout",
    "timeoutMs",
    "yield_time_ms",
    "yield_ms",
    "WaitMsBeforeAsync",
    "background",
    "run_in_background",
    "cmd",
    "command",
    "CommandLine",
    "environment_id",
    "wait",
    "wait_ms",
    "host",
    "port",
    "user",
    "container",
    "file_path",
    "filePath",
    "Path",
    "path",
    "_mindie_bind_id",
    *sorted(FORBIDDEN_HOST_CONTROLS),
)
_ASSIGN_KEY_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=")
_MINDIE_ERROR_MODULES: tuple[str, ...] = (
    "mindie_agent.core.outcome",
    "mindie_agent.core.cli_kit",
    "mindie_agent.core.net",
    "mindie_agent.integrations.sim_adapter",
    "mindie_agent.integrations.context",
    "mindie_agent.check.hccl_shm",
    "mindie_agent.coord.container_provision",
    "mindie_agent.coord.gang_lease",
    "mindie_agent.coord.host_queue_client",
    "mindie_agent.coord.image_resolver",
    "mindie_agent.coord.lease_manager",
    "mindie_agent.coord.machines",
    "mindie_agent.install.channel",
    "mindie_agent.offload.executor",
    "mindie_agent.offload.router",
    "mindie_agent.workflows.api",
    "mindie_agent.workflows.calibrate_stack",
    "mindie_agent.workflows.model_advisor",
    "mindie_agent.workflows.model_ceiling",
)


@pytest.fixture
def kb_executor(tmp_path: Path) -> InProcessKernelExecutor:
    corpora = Path(__file__).resolve().parents[2] / "corpora"
    assert (corpora / "corpus-manifest.json").is_file(), f"Missing checked-in corpus at {corpora}"
    engine = create_read_engine(kb_root=tmp_path / "kb", feeds_root=corpora)
    engine.kb_query(KbQueryRequest(query="hccl"))
    return InProcessKernelExecutor(kb_engine=engine)


def _no_shrink(_sample: Any) -> tuple[Any, ...]:
    return ()


def _collect_forbidden_keys(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_WIRE_KEYS or ks.startswith("_mindie_"):
                hits.append(f"{path}.{ks}")
            hits.extend(_collect_forbidden_keys(v, f"{path}.{ks}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            hits.extend(_collect_forbidden_keys(item, f"{path}[{idx}]"))
    return hits


def _roundtrip_mcp(
    requests: list[dict[str, Any]],
    *,
    cli_host: str | None = "dsh",
    surface: SurfaceMode = "all",
    executor: KernelExecutor | None = None,
    data_home: Path | None = None,
    framing: str = "jsonl",
) -> list[dict[str, Any]]:
    chunks: list[bytes] = []
    for req in requests:
        body = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if framing == "content-length":
            chunks.append(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        else:
            chunks.append(body + b"\n")
    out = io.BytesIO()
    srv = create_server(
        cli_host=cli_host,
        surface=surface,
        in_stream=io.BytesIO(b"".join(chunks)),
        out_stream=out,
        executor=executor,
        data_home=data_home,
        expose_admin=False,
        enable_update_check=False,
    )
    assert srv.serve() == 0
    raw = out.getvalue()
    if framing == "content-length":
        msgs: list[dict[str, Any]] = []
        pos = 0
        while pos < len(raw):
            hdr_end = raw.index(b"\r\n\r\n", pos)
            hdr = raw[pos:hdr_end].decode("ascii")
            clen = int(hdr.split(":", 1)[1].strip())
            body_start = hdr_end + 4
            msgs.append(json.loads(raw[body_start : body_start + clen].decode("utf-8")))
            pos = body_start + clen
        return msgs
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def _sample_cold_tool_call(family: AdapterFamily, rng: random.Random) -> tuple[str, dict[str, Any]]:
    path = f"/tmp/pbt_{rng.randint(1, 999)}.py"
    if family == "claude_wb":
        return ("remote_Read", {"file_path": path})
    if family == "agy":
        return ("remote_read_file", {"Path": path})
    if family == "codex":
        return ("remote_read", {"path": path})
    if family == "kimi":
        return ("remote_Read", {"path": path})
    return ("remote_read", {"path": path})


def _discover_mindie_core_error_subclasses() -> list[type[MindieCoreError]]:
    for mod_name in _MINDIE_ERROR_MODULES:
        importlib.import_module(mod_name)
    found: list[type[MindieCoreError]] = []
    stack: list[type[MindieCoreError]] = [MindieCoreError]
    seen: set[type[MindieCoreError]] = set()
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        found.append(cls)
        stack.extend(cls.__subclasses__())
    found.sort(key=lambda c: f"{c.__module__}.{c.__qualname__}")
    return found


def _instantiate_mindie_core_error(
    cls: type[MindieCoreError],
    msg: str,
    rng: random.Random,
) -> MindieCoreError:
    name = cls.__name__
    cid = f"camp-{rng.randint(1, 999)}"
    path = Path(f"/tmp/pbt_err_{rng.randint(1, 999)}.json")
    if name == "MindieCoreError":
        return cls(msg, error_code="GENERIC_CORE_ERROR", effect_state=EffectState.NOT_APPLIED)
    if name == "DevZeroContextError":
        return cls()  # type: ignore[call-arg]
    if name == "HcclShmScanError":
        return cls("/dev/shm", OSError(msg))  # type: ignore[call-arg]
    if name == "EnterpriseNetworkError":
        return EnterpriseNetworkError(
            EnterpriseNetError(
                error_code="DNS_OR_FIREWALL_BLOCKED",
                exit_code=int(ExitCode.RUNTIME_ERROR),
                message=msg,
                doc_ref="docs/install/enterprise-network.md",
                next_action_for_agent="Inspect proxy/CA configuration.",
                native_escape_hint="curl -I https://example.invalid",
            )
        )
    if name == "DrvFSUnsupportedError":
        return cls(Path("/mnt/c/mindie/db.sqlite3"), "9p")  # type: ignore[call-arg]
    if name in ("LockContentionError", "CampaignLockedError"):
        return cls(path, msg, holder_pid=rng.randint(1000, 99999))  # type: ignore[call-arg]
    if name == "PreconditionError":
        return cls("PRECONDITION_FAILED", msg, "Verify preconditions.")  # type: ignore[call-arg]
    if name == "StackAdapterUnshippedError":
        return StackAdapterUnshippedError(
            CapabilityGap(
                gap_id="pbt-stack-adapter-unshipped",
                code="STACK_ADAPTER_UNSHIPPED",
                gap_scope="framework_shipping",
                stack_id="sglang-ascend",
                stack_revision="pbt",
                feature_or_knob="stack_adapter",
                reason=msg,
                remediation="Select a shipped stack adapter.",
            )
        )
    if name == "StateCorruptError":
        return cls(path, msg)  # type: ignore[call-arg]
    if name in ("TimeoutBudgetError", "ChannelValidationError"):
        return cls(msg)  # type: ignore[call-arg]
    if name == "ManagedLeaseReleaseError":
        return cls(f"lease-{rng.randint(1, 99)}", "ascend-a2-01", msg)  # type: ignore[call-arg]
    if name in (
        "ContainerProvisionError",
        "GangLeaseError",
        "HostQueueError",
        "ImageResolutionError",
        "MachinesRegistryError",
    ):
        return cls(f"{name.upper()}_CODE", msg, "Inspect coordinator config.")  # type: ignore[call-arg]
    if name == "LocalRamCircuitBreakerError":
        return cls(msg, available_gib=2.0, required_gib=8.0, recommended_target="ascend-a2-01")  # type: ignore[call-arg]
    if name == "TargetLeaseConflictError":
        return cls(  # type: ignore[call-arg]
            requested_target="ascend-a2-01",
            lease_host="ascend-a2-02",
            resolved_target="ascend-a2-01",
            resolved_lease_host="ascend-a2-02",
        )
    if name in ("SimContextError", "OffloadRoutingError"):
        return cls(msg, error_code=f"{name.upper()}_CODE")  # type: ignore[call-arg]
    if name in (
        "InputPayloadError",
        "ChannelError",
        "ChannelDownloadError",
        "ZeroRawPullError",
        "WheelSyncError",
        "CalibrationBundleIntegrityError",
        "AdvisorUsageError",
        "CeilingUsageError",
    ):
        return cls(msg)  # type: ignore[call-arg]
    if name == "CampaignError":
        return cls(msg, error_code="CAMPAIGN_ERROR", effect_state=EffectState.NOT_APPLIED)
    if name == "CampaignNotFoundError":
        return cls(cid, path)  # type: ignore[call-arg]
    if name == "CampaignReconcileRequiredError":
        return cls(cid, (f"u-{rng.randint(1, 9)}",))  # type: ignore[call-arg]
    if name == "CampaignSpecMismatchError":
        return cls(cid, msg)  # type: ignore[call-arg]
    if name == "CampaignCancelledError":
        return cls(cid, msg)  # type: ignore[call-arg]
    if name == "CalibrationSkuMismatchError":
        return cls("Ascend910B4", "Ascend910_9392")  # type: ignore[call-arg]
    # Generic fallback for any newly added MindieCoreError subclass.
    try:
        return cls(msg, error_code="PBT_GENERIC_ERROR")
    except TypeError:
        return cls(msg)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 1. P2.7 / P2.8 Zero-_meta & Wire Budget Invariants
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p27_p28_zero_meta_and_wire_budget_invariants(
    tmp_path: Path, kb_executor: InProcessKernelExecutor,
) -> None:
    """P2.7/P2.8: All 8 hosts / 5 families x surfaces obey wire budgets, 12-tool union, and zero _meta/binding keys."""
    # Exhaustive deterministic sweep over every (host, family, dialect) x surface.
    for cli_host, family, dialect in _ALL_HOST_COMBOS:
        all_tools = build_tool_schemas(family, dialect, surface="all", expose_admin=False)
        kb_tools = build_tool_schemas(family, dialect, surface="kb", expose_admin=False)
        wf_tools = build_tool_schemas(family, dialect, surface="workflow", expose_admin=False)
        combo_tools = build_tool_schemas(family, dialect, surface="all,workflow", expose_admin=False)

        assert len(all_tools) == 11, f"{cli_host}/{family}/{dialect} expected 11 default tools"
        assert len(kb_tools) == 2
        assert len(wf_tools) == 1 and wf_tools[0]["name"] == "mindie_workflow"
        assert len(combo_tools) == 12
        all_names = [t["name"] for t in all_tools]
        combo_names = [t["name"] for t in combo_tools]
        assert set(combo_names) == set(all_names) | {"mindie_workflow"}

        all_rpc = {"jsonrpc": "2.0", "id": 1, "result": {"tools": list(all_tools)}}
        all_rpc_bytes = len(json.dumps(all_rpc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert all_rpc_bytes <= MAX_TOOLS_LIST_BYTES, f"{cli_host} all tools/list {all_rpc_bytes} > 6500"
        if family == "codex":
            assert all_rpc_bytes <= 5_500, f"codex tools/list {all_rpc_bytes} > 5500"

        kb_sum_bytes = sum(
            len(json.dumps(t, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            for t in kb_tools
        )
        kb_arr_bytes = len(json.dumps(list(kb_tools), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert kb_sum_bytes <= 954 and kb_arr_bytes <= 954, f"{cli_host} kb bytes={kb_arr_bytes}"

        wf_obj_bytes = len(
            json.dumps({"tools": list(wf_tools)}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        assert wf_obj_bytes <= 450, f"{cli_host} workflow bytes={wf_obj_bytes} > 450"

        for tool in combo_tools:
            assert tool["inputSchema"].get("additionalProperties") is False
            assert _collect_forbidden_keys(tool) == []

    # Randomized live stdio wire checks across hosts, surfaces, framings, and cold zero-_meta calls.
    surfaces: tuple[SurfaceMode, ...] = ("all", "kb", "workflow", "all,workflow")

    def _gen(rng: random.Random) -> dict[str, Any]:
        cli_host, family, dialect = rng.choice(_ALL_HOST_COMBOS)
        surface = rng.choice(surfaces)
        framing = rng.choice(("jsonl", "content-length"))
        req_id = rng.choice((rng.randint(1, 9999), f"req-{rng.randint(1, 999)}"))
        call_name, call_args = _sample_cold_tool_call(family, rng)
        return {
            "cli_host": cli_host,
            "family": family,
            "dialect": dialect,
            "surface": surface,
            "framing": framing,
            "req_id": req_id,
            "call_name": call_name,
            "call_args": call_args,
        }

    def _prop(sample: dict[str, Any]) -> None:
        reqs: list[dict[str, Any]] = [
            {"jsonrpc": "2.0", "id": sample["req_id"], "method": "tools/list"},
        ]
        # Zero-_meta, zero-nonce, zero-prior-initialize cold tools/call!
        if sample["surface"] in ("all", "all,workflow"):
            reqs.append(
                {
                    "jsonrpc": "2.0",
                    "id": "call-remote",
                    "method": "tools/call",
                    "params": {"name": sample["call_name"], "arguments": sample["call_args"]},
                }
            )
            reqs.append(
                {
                    "jsonrpc": "2.0",
                    "id": "call-kb",
                    "method": "tools/call",
                    "params": {"name": "kb_query", "arguments": {"query": "aclgraph"}},
                }
            )
        elif sample["surface"] == "kb":
            reqs.append(
                {
                    "jsonrpc": "2.0",
                    "id": "call-kb",
                    "method": "tools/call",
                    "params": {"name": "kb_query", "arguments": {"query": "hccl"}},
                }
            )
        else:
            reqs.append(
                {
                    "jsonrpc": "2.0",
                    "id": "call-wf",
                    "method": "tools/call",
                    "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
                }
            )
        resps = _roundtrip_mcp(
            reqs,
            cli_host=sample["cli_host"],
            surface=sample["surface"],
            executor=kb_executor,
            data_home=tmp_path / "mcp_wire_data",
            framing=sample["framing"],
        )
        assert len(resps) == len(reqs)
        for resp in resps:
            assert _collect_forbidden_keys(resp) == []
        list_resp = next(r for r in resps if r["id"] == sample["req_id"])
        tools = list_resp["result"]["tools"]
        if sample["surface"] == "all":
            assert len(tools) == 11
            raw_b = len(json.dumps(list_resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            assert raw_b <= 6_500
            if sample["family"] == "codex":
                assert raw_b <= 5_500
        elif sample["surface"] == "all,workflow":
            assert len(tools) == 12
            assert "mindie_workflow" in {t["name"] for t in tools}
        assert {resp["id"] for resp in resps} == {request["id"] for request in reqs}
        for call_resp in resps:
            if call_resp["id"] == sample["req_id"]:
                continue
            result = call_resp["result"]
            text_body = json.loads(result["content"][0]["text"])
            assert _collect_forbidden_keys(text_body) == []
            if call_resp["id"] == "call-remote":
                assert result["isError"] is True
                assert text_body["error_code"] == "no_default_target"
                assert text_body["effect_state"] == EffectState.NOT_APPLIED
                assert text_body["input_repair"]["field"] == "target"
            else:
                assert result["isError"] is False
                if call_resp["id"] == "call-kb":
                    assert text_body["schema"] == QUERY_RESULT_SCHEMA

    for_all(_gen, _prop, examples=36, name="p27_p28_zero_meta_and_wire_budget", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 2. P1-4 Exhaustive input_repair Schema-Agreement Property
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p1_4_input_repair_schema_agreement() -> None:
    """P1-4: Across all 5 host families, every input_repair hinted field exists in that family's real JSON schema."""
    schemas_by_fd: dict[tuple[AdapterFamily, DialectVariant], dict[str, dict[str, Any]]] = {}
    metas_by_fd: dict[tuple[AdapterFamily, DialectVariant], Mapping[str, ToolMetadata]] = {}
    for fam, dial in _ALL_FAMILIES_WITH_OPENCODE:
        tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)
        schemas_by_fd[(fam, dial)] = {t["name"]: t["inputSchema"] for t in tools}
        metas_by_fd[(fam, dial)] = build_tool_metadata(fam, dial, surface="all", expose_admin=False)

    # Kimi regression anchor: background -> run_in_background=true (never background=true).
    _, kimi_bg_hint = lookup_repair_hint("bash", "background", family="kimi")
    assert "run_in_background=true" in kimi_bg_hint.suggestion
    assert " background=true" not in f" {kimi_bg_hint.suggestion}"

    # Property 1: lookup_repair_hint across randomized (family, dialect, tool, offending_key).
    def _gen_lookup(rng: random.Random) -> dict[str, Any]:
        fam, dial = rng.choice(_ALL_FAMILIES_WITH_OPENCODE)
        tool_name = rng.choice(tuple(schemas_by_fd[(fam, dial)].keys()))
        bad_key = (
            rng.choice(_REPAIR_PROBE_KEYS)
            if rng.random() < 0.85
            else f"bogus_field_{rng.randint(1, 999)}"
        )
        return {"family": fam, "dialect": dial, "tool_name": tool_name, "bad_key": bad_key}

    def _prop_lookup(sample: dict[str, Any]) -> None:
        fam: AdapterFamily = sample["family"]
        dial: DialectVariant = sample["dialect"]
        tool_name: str = sample["tool_name"]
        bad_key: str = sample["bad_key"]
        props = set(schemas_by_fd[(fam, dial)][tool_name]["properties"])
        canon_op = metas_by_fd[(fam, dial)][tool_name].canonical_op
        if bad_key in props or canon_op.startswith("kb_"):
            return
        _code, hint = lookup_repair_hint(canon_op, bad_key, family=fam)
        if hint.expected != "<omit>":
            assert hint.expected in props, (
                f"{fam}/{dial}/{tool_name} ({canon_op}) key={bad_key!r}: "
                f"expected={hint.expected!r} missing from {sorted(props)}"
            )
        for match in _ASSIGN_KEY_RE.finditer(hint.suggestion):
            suggested_key = match.group(1)
            assert suggested_key in props, (
                f"{fam}/{dial}/{tool_name} ({canon_op}) key={bad_key!r}: "
                f"suggested {suggested_key!r} missing from {sorted(props)}"
            )

    for_all(_gen_lookup, _prop_lookup, examples=50, name="p1_4_lookup_repair_hint_agreement", shrink=_no_shrink)

    # Property 2: Semantic & schema validation repair hints emitted by adapter.adapt_in().
    def _gen_semantic(rng: random.Random) -> dict[str, Any]:
        fam, dial = rng.choice(_ALL_FAMILIES_WITH_OPENCODE)
        case_kind = rng.choice(
            (
                "missing_required",
                "empty_required_str",
                "negative_budget",
                "over_budget",
                "missing_edit_spec",
                "mutually_exclusive_edit",
                "missing_job_id",
                "missing_stdin_chars",
                "bad_enum",
                "kb_bad_prefix",
                "kb_bad_budget",
                "kb_unpinned_ref",
            )
        )
        return {"family": fam, "dialect": dial, "case_kind": case_kind, "n": rng.randint(1, 500)}

    def _prop_semantic(sample: dict[str, Any]) -> None:
        fam: AdapterFamily = sample["family"]
        dial: DialectVariant = sample["dialect"]
        adapter = get_adapter(fam, dialect=dial)
        schemas = schemas_by_fd[(fam, dial)]
        metas = metas_by_fd[(fam, dial)]
        by_op = {m.canonical_op: tname for tname, m in metas.items()}
        kind = sample["case_kind"]

        if kind == "missing_required":
            tname = by_op["read"]
            args: dict[str, Any] = {}
        elif kind == "empty_required_str":
            tname = by_op["read"]
            req_key = schemas[tname]["required"][0]
            args = {req_key: "   "}
        elif kind == "negative_budget":
            tname = by_op["bash"]
            cmd_key = schemas[tname]["required"][0]
            tkey = {
                "canonical": "yield_ms",
                "claude_wb": "timeout",
                "agy": "WaitMsBeforeAsync",
                "codex": "yield_time_ms",
                "kimi": "timeout",
            }[fam]
            args = {cmd_key: "echo hi", tkey: -sample["n"]}
        elif kind == "over_budget":
            tname = by_op["bash"]
            cmd_key = schemas[tname]["required"][0]
            if fam == "codex":
                args = {cmd_key: "echo hi", "yield_time_ms": -1}
            elif fam == "kimi":
                args = {cmd_key: "echo hi", "timeout": 601 + sample["n"]}
            else:
                tkey = {"canonical": "yield_ms", "claude_wb": "timeout", "agy": "WaitMsBeforeAsync"}[fam]
                args = {cmd_key: "echo hi", tkey: 600_001 + sample["n"]}
        elif kind == "missing_edit_spec":
            tname = by_op["edit"]
            path_key = schemas[tname]["required"][0]
            args = {path_key: "/tmp/file.py"}
        elif kind == "mutually_exclusive_edit":
            tname = by_op["edit"]
            path_key = schemas[tname]["required"][0]
            old_k, new_k = ("Target", "Replacement") if fam == "agy" else ("old_string", "new_string")
            args = {path_key: "/tmp/file.py", old_k: "a", new_k: "b", "edits": [{"old_string": "a", "new_string": "b"}]}
        elif kind == "missing_job_id":
            tname = by_op["job"]
            args = {"Action": "status"} if fam == "agy" else {"action": "status"}
        elif kind == "missing_stdin_chars":
            tname = by_op["job"]
            if fam == "agy":
                args = {"Action": "send_input", "TaskId": "job-1"}
            elif fam == "codex":
                args = {"action": "stdin", "session_id": "job-1"}
            elif fam in ("claude_wb", "kimi"):
                args = {"action": "stdin", "task_id": "job-1"}
            else:
                args = {"action": "stdin", "job_id": "job-1"}
        elif kind == "bad_enum":
            tname = by_op["write"]
            req = schemas[tname]["required"]
            if fam == "agy":
                args = {req[0]: "/tmp/x", req[1]: "hi", "Overwrite": True, "Append": True}
            else:
                args = {req[0]: "/tmp/x", req[1]: "hi", "mode": f"bogus_{sample['n']}"}
        elif kind == "kb_bad_prefix":
            tname = "kb_query"
            args = {"query": "oom", "node_prefix": "http://bad/prefix"}
        elif kind == "kb_bad_budget":
            tname = "kb_query"
            args = {"query": "oom", "token_budget": 100}
        else:
            tname = "kb_explain"
            args = {"refs": ["unit-without-rev"], "intent": "reference"}

        props = set(schemas[tname]["properties"])
        with pytest.raises(AdapterInputError) as exc_info:
            adapter.adapt_in(tname, args)
        hint = exc_info.value.input_repair
        assert hint is not None
        root_field = hint.field.split("[", 1)[0].split(".", 1)[0]
        assert root_field in props, (
            f"{fam}/{dial}/{tname} ({kind}): repair field {hint.field!r} "
            f"(root={root_field!r}) not in schema properties {sorted(props)}"
        )

    for_all(_gen_semantic, _prop_semantic, examples=50, name="p1_4_adapt_in_repair_agreement", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 3. P1-5 compute_watchdog_budget_s Family-Invariant Property
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_p1_5_compute_watchdog_budget_family_invariant() -> None:
    """P1-5: claude_wb/opencode ALWAYS treat timeout as ms (/1000); kimi & other families ALWAYS treat it as seconds."""
    ms_identities: tuple[tuple[str | None, str | None], ...] = (
        ("claude_wb", "cc"),
        ("claude_wb", "wb"),
        ("cc", None),
        ("wb", None),
        ("oc", None),
        ("opencode", None),
        ("canonical", "opencode"),
    )
    sec_identities: tuple[tuple[str | None, str | None], ...] = (
        ("kimi", "kimi"),
        ("kimi", None),
        ("canonical", "canonical"),
        ("canonical", "dsh"),
        ("canonical", "omp"),
        ("codex", "codex"),
        ("agy", "agy"),
    )
    bash_meta = ToolMetadata(
        name="remote_Bash",
        canonical_op="bash",
        read_only=False,
        default_timeout_s=120.0,
        cleanup_grace_s=30.0,
        max_timeout_s=600.0,
    )

    def _gen(rng: random.Random) -> dict[str, Any]:
        budget = gen_timeout_budget(rng)
        # Span BOTH <= 600 (previously misclassified as seconds!) AND > 600 (previously misclassified as ms!).
        raw_t = rng.choice(
            (
                budget["raw_host_timeout"],
                rng.randint(1, 600),
                rng.randint(601, 1500),
                rng.randint(120_000, 900_000),
            )
        )
        is_ms = rng.random() < 0.5
        fam, dial = rng.choice(ms_identities if is_ms else sec_identities)
        return {"raw_t": raw_t, "is_ms": is_ms, "family": fam, "dialect": dial}

    def _prop(sample: dict[str, Any]) -> None:
        raw_t = sample["raw_t"]
        soft_s, hard_s = compute_watchdog_budget_s(
            bash_meta,
            {"command": "echo hi", "timeout": raw_t},
            family=sample["family"],
            dialect=sample["dialect"],
        )
        is_opencode_cap = sample["dialect"] == "opencode" or sample["family"] in ("oc", "opencode")
        if is_opencode_cap:
            expected_inner = min(bash_meta.default_timeout_s, max(1.0, float(raw_t) / 1000.0))
        else:
            expected_wait_s = float(raw_t) / 1000.0 if sample["is_ms"] else float(raw_t)
            expected_inner = min(max(bash_meta.default_timeout_s, expected_wait_s), bash_meta.max_timeout_s)
        expected_hard = min(expected_inner + bash_meta.cleanup_grace_s, MAX_WATCHDOG_HARD_S)
        expected_soft = min(expected_inner, max(1.0, expected_hard - bash_meta.cleanup_grace_s))

        assert (soft_s, hard_s) == (expected_soft, expected_hard)
        assert hard_s <= MAX_WATCHDOG_HARD_S
        assert soft_s <= hard_s
        # Direct anti-threshold checks:
        if sample["is_ms"] and not is_opencode_cap and raw_t <= 600:
            # e.g. 500ms = 0.5s must clamp to default 120s, NEVER treat 500 as 500 seconds!
            assert soft_s == bash_meta.default_timeout_s
        if (not sample["is_ms"]) and raw_t > 600:
            # e.g. 601s..900s must cap at 600s, NEVER divide by 1000 into <1s!
            assert soft_s == bash_meta.max_timeout_s

    for_all(_gen, _prop, examples=50, name="p1_5_compute_watchdog_budget_family_invariant", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 4. RT-LIVE-009 MindieCoreError Adapter Property
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_rt_live_009_mindie_core_error_adapter_invariant() -> None:
    """RT-LIVE-009: Every MindieCoreError subclass adapts cleanly with non-empty text and honest effect_state."""
    subclasses = _discover_mindie_core_error_subclasses()
    assert CampaignNotFoundError in subclasses
    assert len(subclasses) >= 25, f"Expected >=25 MindieCoreError subclasses, discovered {len(subclasses)}"

    def _assert_adapted(
        cls: type[MindieCoreError],
        msg: str,
        family: AdapterFamily,
        dialect: DialectVariant,
        rng: random.Random,
    ) -> None:
        err = _instantiate_mindie_core_error(cls, msg, rng)
        adapter = get_adapter(family, dialect=dialect)
        metas = adapter.tool_metadata(surface="all,workflow", expose_admin=False)
        mut_tool = next(name for name, m in metas.items() if m.canonical_op == "bash")
        ro_tool = next(name for name, m in metas.items() if m.canonical_op == "read")

        for tool_name, tool_args, expect_readonly in (
            (mut_tool, {"command": "echo hi"}, False),
            ("mindie_workflow", {"action": "abort", "campaign_id": "camp-1"}, False),
            (ro_tool, {"path": "/tmp/x"}, True),
            ("mindie_workflow", {"action": "status", "campaign_id": "camp-1"}, True),
            ("kb_query", {"query": "oom"}, True),
        ):
            resp = adapter.adapt_error(tool_name, err, op_id="op_pbt_err", args=tool_args)
            assert resp["isError"] is True
            text = resp["content"][0]["text"]
            assert isinstance(text, str) and text.strip()
            body = json.loads(text)
            assert isinstance(body.get("message"), str) and body["message"].strip()
            assert isinstance(body.get("error_code"), str) and body["error_code"].strip()
            assert isinstance(body.get("original_error"), str) and body["original_error"].strip()

            err_eff = getattr(err, "effect_state", None)
            if expect_readonly or err_eff is not EffectState.UNKNOWN:
                assert body["effect_state"] != "unknown", (
                    f"{cls.__name__} on {tool_name} misclassified as effect_state='unknown'"
                )
                assert body["outcome"] != "unknown", (
                    f"{cls.__name__} on {tool_name} misclassified as outcome='unknown'"
                )
                assert body["submission_state"] != "uncertain", (
                    f"{cls.__name__} on {tool_name} misclassified as submission_state='uncertain'"
                )

    # Deterministic 100% sweep of every discovered subclass.
    det_rng = random.Random(20261130)
    for cls in subclasses:
        _assert_adapted(cls, f"deterministic failure in {cls.__name__}", "canonical", "canonical", det_rng)

    # Seeded randomized sweep across subclasses, messages, and all 5 host families.
    def _gen(rng: random.Random) -> dict[str, Any]:
        cls = rng.choice(subclasses)
        fam, dial = rng.choice(_ALL_FAMILIES_WITH_OPENCODE)
        msg = f"fault-{rng.randint(1, 9999)}: {rng.choice(('missing', 'timeout', 'corrupt', 'denied', 'not found'))}"
        return {"cls": cls, "family": fam, "dialect": dial, "msg": msg, "seed": rng.randint(1, 100_000)}

    def _prop(sample: dict[str, Any]) -> None:
        _assert_adapted(
            sample["cls"],
            sample["msg"],
            sample["family"],
            sample["dialect"],
            random.Random(sample["seed"]),
        )

    for_all(_gen, _prop, examples=45, name="rt_live_009_mindie_core_error_adapter", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 5. Codex #18 Workflow MCP Strict Params Property
# ---------------------------------------------------------------------------


def _seed_unknown_workflow_campaign(state_dir: Path, cid: str) -> None:
    kernel = wf_kernel.CampaignKernel(state_dir=state_dir)
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id=cid,
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"k": 1}),),
    )

    def _unknown_exec(_ctx: UnitContext) -> UnitExecutionResult:
        return UnitExecutionResult(
            state=UnitState.UNKNOWN_EXTERNAL,
            error_code="REMOTE_DROP",
            message="simulated ssh drop",
        )

    summary = kernel.run(spec, _unknown_exec, install_signal_handlers=False)
    assert summary.state is CampaignState.NEEDS_RECONCILE


@pytest.mark.tier1
def test_pbt_codex_18_workflow_strict_params(
    tmp_path: Path,
) -> None:
    """Codex #18: Strict boolean parsing, unknown-key rejection with input_repair, and JSON-encoded structured args."""
    data_home = tmp_path / "wf_strict"
    state_dir = data_home / "campaigns"
    unk_cid = "camp-pbt-codex18"
    _seed_unknown_workflow_campaign(state_dir, unk_cid)

    def _gen(rng: random.Random) -> dict[str, Any]:
        base = gen_mcp_params(rng)
        batch_a, seq_a = rng.randint(1, 16), rng.choice((128, 512, 1024, 2048))
        batch_b, seq_b = batch_a + 1, rng.choice((256, 1024, 4096))
        base["shape_objs"] = [
            {"batch": batch_a, "seq": seq_a},
            {"batch": batch_b, "seq": seq_b},
        ]
        base["wf_action"] = rng.choice(("list", "status", "inspect", "abort", "resume", "reconcile"))
        return base

    def _prop(sample: dict[str, Any]) -> None:
        bool_str: str = sample["bool_str"]
        unknown_key: str = sample["unknown_key"]
        structured_val: dict[str, Any] = sample["structured_val"]
        shape_objs: list[dict[str, int]] = sample["shape_objs"]

        # 1. Direct structured JSON encoder: ALWAYS valid JSON, NEVER Python repr single quotes!
        encoded_struct = _encode_workflow_cli_value(structured_val)
        assert "'" not in encoded_struct
        assert json.loads(encoded_struct) == structured_val

        # 2. Live MCP workflow server checks in one fast round-trip batch:
        reqs: list[dict[str, Any]] = [
            # (a) String boolean ("false", "0", "no", "off", "False", "FALSE") NEVER coerces to True!
            {
                "jsonrpc": "2.0",
                "id": "bool-start",
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "campaign_id": "rejected-bool",
                        "params": {"profile": "quick", "dry_run": bool_str},
                    },
                },
            },
            # (b) String boolean on resume reconcile_confirmed NEVER bypasses reconcile guard!
            {
                "jsonrpc": "2.0",
                "id": "bool-resume",
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "resume",
                        "campaign_id": unk_cid,
                        "params": {"reconcile_confirmed": bool_str},
                    },
                },
            },
            # (c) Unknown key on start -> ALWAYS isError=True + structured input_repair!
            {
                "jsonrpc": "2.0",
                "id": "unk-start",
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": sample["action"],
                        "params": {unknown_key: "unexpected"},
                    },
                },
            },
            # (d) Unknown key on non-start action -> ALWAYS isError=True + structured input_repair!
            {
                "jsonrpc": "2.0",
                "id": "unk-action",
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": sample["wf_action"],
                        "campaign_id": unk_cid,
                        "params": {unknown_key: 123},
                    },
                },
            },
            # (e) Structured shapes list -> executes a real CLI dry run.
            {
                "jsonrpc": "2.0",
                "id": "shapes-json",
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "profile-capture",
                        "campaign_id": "shapes-preview",
                        "params": {
                            "mode": "msprof",
                            "command": "python infer.py",
                            "shapes": shape_objs,
                            "dry_run": True,
                        },
                    },
                },
            },
        ]
        resps = _roundtrip_mcp(reqs, cli_host="dsh", surface="workflow", data_home=data_home)
        by_id = {r["id"]: r["result"] for r in resps}
        # Check (a): RT-P2-001 ALL string booleans (including "false"/"False"/"FALSE") are strictly rejected with 0 spawns!
        res_bool = by_id["bool-start"]
        body_bool = json.loads(res_bool["content"][0]["text"])
        assert res_bool["isError"] is True
        assert body_bool["error_code"] == "invalid_argument"
        assert body_bool["input_repair"]["field"] == "params.dry_run"
        assert not (state_dir / "rejected-bool").exists()

        # Check (b): RT-P2-001 ALL string booleans on reconcile_confirmed are strictly rejected with invalid_argument!
        res_resume = by_id["bool-resume"]
        assert res_resume["isError"] is True
        body_resume = json.loads(res_resume["content"][0]["text"])
        assert body_resume["error_code"] == "invalid_argument"
        assert body_resume["input_repair"]["field"] == "params.reconcile_confirmed"

        # Check (c) & (d): Unknown keys ALWAYS rejected with structured input_repair.
        for req_key in ("unk-start", "unk-action"):
            res_unk = by_id[req_key]
            assert res_unk["isError"] is True
            body_unk = json.loads(res_unk["content"][0]["text"])
            assert body_unk["error_code"] == "invalid_argument"
            repair = body_unk.get("input_repair")
            assert isinstance(repair, dict) and repair["field"] == f"params.{unknown_key}"
            assert repair["problem"] == "unknown_parameter"

        # The real CLI expands both JSON shape objects into capture units.
        res_shapes = by_id["shapes-json"]
        assert res_shapes["isError"] is False
        preview = json.loads(res_shapes["content"][0]["text"])
        assert preview["ephemeral_dry_run"] is True
        counts = preview["payload"]["counts"]
        assert counts["would_execute"] == len(shape_objs) + 4
        assert counts["would_skip_cache"] == 0
        assert not (state_dir / "shapes-preview").exists()

    for_all(_gen, _prop, examples=12, name="codex_18_workflow_strict_params", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 6. RT-LIVE-018 MCP Pool Burst Capacity Property
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_pbt_rt_live_018_mcp_pool_burst_capacity(
    monkeypatch: pytest.MonkeyPatch,
    kb_executor: InProcessKernelExecutor,
) -> None:
    """RT-LIVE-018: Default MCP pool handles bursts of 5..8 reads or validation errors."""
    monkeypatch.delenv("MINDIE_MCP_READ_WORKERS", raising=False)
    monkeypatch.delenv("MINDIE_MCP_MUT_WORKERS", raising=False)

    def _gen(rng: random.Random) -> dict[str, Any]:
        cli_host, _, _ = rng.choice(_ALL_HOST_COMBOS)
        burst_size = rng.randint(5, 8)
        lane_mode = rng.choice(("read_burst", "validation_burst"))
        return {"cli_host": cli_host, "burst_size": burst_size, "lane_mode": lane_mode}

    def _prop(sample: dict[str, Any]) -> None:
        burst = sample["burst_size"]
        executor: KernelExecutor = kb_executor
        if sample["lane_mode"] == "read_burst":
            # A Barrier(burst) guarantees all `burst` calls are simultaneously in-flight inside the pool!
            barrier = threading.Barrier(burst)

            class ConcurrentReadExecutor:
                def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
                    barrier.wait(timeout=3.0)
                    return kb_executor.execute(op, ctx)

            executor = ConcurrentReadExecutor()
            reqs = [
                {
                    "jsonrpc": "2.0",
                    "id": idx + 1,
                    "method": "tools/call",
                    "params": {"name": "kb_query", "arguments": {"query": f"burst-{idx}"}},
                }
                for idx in range(burst)
            ]
        else:
            reqs = [
                {
                    "jsonrpc": "2.0",
                    "id": idx + 1,
                    "method": "tools/call",
                    "params": {"name": "kb_query", "arguments": {"query": "   ", "bogus": idx}},
                }
                for idx in range(burst)
            ]

        t0 = time.monotonic()
        resps = _roundtrip_mcp(reqs, cli_host=sample["cli_host"], surface="all", executor=executor)
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0
        assert len(resps) == burst
        assert {resp["id"] for resp in resps} == set(range(1, burst + 1))
        for resp in resps:
            result = resp["result"]
            body = json.loads(result["content"][0]["text"])
            assert body.get("error_code") != "mcp_pool_saturated", (
                f"Burst of {burst} ({sample['lane_mode']}) tripped mcp_pool_saturated!"
            )
            if sample["lane_mode"] == "read_burst":
                assert result["isError"] is False
                assert body["schema"] == QUERY_RESULT_SCHEMA
            else:
                assert result["isError"] is True
                assert body["error_code"] == "invalid_argument"

    for_all(_gen, _prop, examples=16, name="rt_live_018_mcp_pool_burst_capacity", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 7. P1-3 Campaign Abort State-Machine Contract Property
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_pbt_p1_3_abort_state_machine_contract(tmp_path: Path) -> None:
    """P1-3: Unified abort state-machine contract across active, idle, terminal, and pending-abort campaigns."""
    scenarios: tuple[str, ...] = (
        "active_locked",
        "active_draining",
        "idle_partial",
        "idle_needs_reconcile",
        "terminal_succeeded",
        "terminal_failed",
        "terminal_aborted",
        "pending_abort_idle",
        "pending_abort_locked",
        "pending_abort_terminal",
    )
    reasons: tuple[str | None, ...] = ("operator_stop", "ci-timeout", "  ", None)
    gen_idx = 0

    def _gen(rng: random.Random) -> dict[str, Any]:
        nonlocal gen_idx
        scenario = scenarios[gen_idx] if gen_idx < len(scenarios) else rng.choice(scenarios)
        idx = gen_idx
        gen_idx += 1
        cli_host, _fam, _dial = rng.choice(_ALL_HOST_COMBOS)
        reason = rng.choice(reasons)
        wait_s = 2.0 if scenario == "active_draining" else rng.choice((0.0, 0.02))
        repeat_count = rng.randint(2, 3)
        return {
            "idx": idx,
            "scenario": scenario,
            "cli_host": cli_host,
            "reason": reason,
            "wait_s": wait_s,
            "repeat_count": repeat_count,
        }

    def _seed_campaign(state_dir: Path, cid: str, scenario: str) -> Path:
        kernel = wf_kernel.CampaignKernel(state_dir=state_dir)
        spec = CampaignSpec(
            workflow_type=WorkflowType.PROFILE_CAPTURE,
            campaign_id=cid,
            env_fingerprint_id="env-pbt-abort",
            stages=(StageSpec(stage_id="S1", stage_order=0),),
            units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"s": scenario}, max_retries=0),),
        )
        if scenario in ("terminal_succeeded", "pending_abort_terminal"):
            kernel.run(spec, lambda _ctx: UnitExecutionResult(state=UnitState.SUCCEEDED), install_signal_handlers=False)
        elif scenario == "terminal_failed":
            kernel.run(
                spec,
                lambda _ctx: UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="PBT_TERM_ERR",
                    message="terminal failure",
                ),
                install_signal_handlers=False,
            )
        elif scenario == "idle_needs_reconcile":
            kernel.run(
                spec,
                lambda _ctx: UnitExecutionResult(
                    state=UnitState.UNKNOWN_EXTERNAL,
                    failure_class=FailureClass.UNKNOWN_EXTERNAL,
                    error_code="PBT_UNK",
                    message="unknown external",
                ),
                install_signal_handlers=False,
            )
        else:
            kernel.run(
                spec,
                lambda _ctx: UnitExecutionResult(
                    state=UnitState.FAILED_RETRYABLE,
                    failure_class=FailureClass.RETRYABLE_TRANSIENT,
                    error_code="PBT_PARTIAL",
                    message="retryable",
                ),
                install_signal_handlers=False,
            )
            if scenario == "terminal_aborted":
                wf_kernel.abort_campaign(state_dir / cid, reason="seed_aborted")
        cdir = state_dir / cid
        if scenario.startswith("pending_abort_"):
            wf_kernel.request_campaign_abort(cdir, reason="preexisting_pending")
        return cdir

    def _call_abort(
        data_home: Path,
        cid: str,
        *,
        cli_host: str | None,
        reason: str | None,
        wait_s: float,
        req_id: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        params: dict[str, Any] = {"wait_s": wait_s}
        if reason is not None:
            params["reason"] = reason
        resps = _roundtrip_mcp(
            [
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {
                        "name": "mindie_workflow",
                        "arguments": {"action": "abort", "campaign_id": cid, "params": params},
                    },
                }
            ],
            cli_host=cli_host,
            surface="workflow",
            data_home=data_home,
        )
        res = resps[0]["result"]
        body = json.loads(res["content"][0]["text"])
        return res, body

    def _prop(sample: dict[str, Any]) -> None:
        scenario = sample["scenario"]
        data_home = tmp_path / f"abort_pbt_{sample['idx']}"
        state_dir = data_home / "campaigns"
        cid = f"camp-pbt-{sample['idx']}"
        expected_reason = (
            sample["reason"].strip()
            if isinstance(sample["reason"], str) and sample["reason"].strip()
            else "aborted_by_mcp"
        )

        if scenario == "active_draining":
            live_spec = CampaignSpec(
                workflow_type=WorkflowType.PROFILE_CAPTURE,
                campaign_id=cid,
                env_fingerprint_id="env-pbt-live",
                stages=(StageSpec(stage_id="S1", stage_order=0),),
                units=(
                    WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0),
                    WorkUnitSpec(unit_id="u2", stage_id="S1", unit_order=1, upstream_unit_ids=("u1",)),
                ),
            )
            started = threading.Event()
            ran: list[str] = []
            holder: dict[str, Any] = {}

            def _exec(ctx: UnitContext) -> UnitExecutionResult:
                ran.append(ctx.unit_spec.unit_id)
                if ctx.unit_spec.unit_id == "u1":
                    started.set()
                    dl = time.monotonic() + 3.0
                    while time.monotonic() < dl:
                        if ctx.check_cancelled():
                            ctx.raise_if_cancelled()
                        time.sleep(0.005)
                return UnitExecutionResult(state=UnitState.SUCCEEDED)

            th = threading.Thread(
                target=lambda: holder.__setitem__(
                    "summary",
                    wf_kernel.CampaignKernel(state_dir).run(
                        live_spec,
                        _exec,
                        options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
                        install_signal_handlers=False,
                    ),
                ),
                daemon=True,
            )
            th.start()
            assert started.wait(timeout=5.0)
            res, body = _call_abort(
                data_home, cid, cli_host=sample["cli_host"], reason=sample["reason"], wait_s=sample["wait_s"], req_id=1
            )
            th.join(timeout=5.0)
            assert not th.is_alive()
            assert res["isError"] is False
            assert _collect_forbidden_keys(body) == []
            assert body["state"] == "ABORTED"
            assert body["exit_code"] == int(ExitCode.CANCELLED)
            assert holder["summary"].state is CampaignState.ABORTED
            assert ran == ["u1"]
            cdir = state_dir / cid
            assert not wf_kernel.cancel_request_path(cdir).exists()
            assert not (cdir / "abort.request.json").exists()
            # Idempotent follow-up after controller stopped.
            res2, body2 = _call_abort(
                data_home, cid, cli_host=sample["cli_host"], reason=sample["reason"], wait_s=0.0, req_id=2
            )
            assert res2["isError"] is False
            assert body2["state"] == "ABORTED"
            assert not wf_kernel.cancel_request_path(cdir).exists()
            return

        cdir = _seed_campaign(state_dir, cid, scenario)
        cancel_file = wf_kernel.cancel_request_path(cdir)
        legacy_file = cdir / "abort.request.json"
        before_sum = wf_kernel.status_campaign(cdir)
        assert before_sum is not None
        receipts_path = cdir / "receipts.jsonl"
        receipts_before = receipts_path.read_text(encoding="utf-8") if receipts_path.is_file() else ""

        if scenario in ("active_locked", "pending_abort_locked"):
            with wf_kernel._campaign_lock(cdir, lock_wait_s=0.0):
                for rep in range(sample["repeat_count"]):
                    t0 = time.monotonic()
                    res, body = _call_abort(
                        data_home,
                        cid,
                        cli_host=sample["cli_host"],
                        reason=sample["reason"],
                        wait_s=sample["wait_s"],
                        req_id=rep + 1,
                    )
                    assert (time.monotonic() - t0) < 2.0
                    assert res["isError"] is False
                    assert _collect_forbidden_keys(body) == []
                    assert body["ok"] is True
                    assert body["action"] == "abort"
                    assert body["campaign_id"] == cid
                    assert body["state"] == "ABORT_REQUESTED"
                    assert body["abort_requested"] is True
                    assert body["pending"] is True
                    assert body["cancel_signal_path"] == str(cancel_file)
                    assert cancel_file.name == wf_kernel.CANCEL_REQUEST_FILENAME == "cancel.request.json"
                    assert cancel_file.is_file()
                    assert not legacy_file.exists()
                    cancel_doc = json.loads(cancel_file.read_text(encoding="utf-8"))
                    assert cancel_doc["schema"] == "mindie-campaign-cancel-request/1"
                    assert cancel_doc["campaign_id"] == cid
                    assert cancel_doc["reason"] == expected_reason
                    # SQLite campaign state was NOT corrupted while lock remained held.
                    during = wf_kernel.status_campaign(cdir)
                    assert during is not None and during.state == before_sum.state
            # Once lock is released, abort finalizes cleanly and clears cancel.request.json.
            res_fin, body_fin = _call_abort(
                data_home, cid, cli_host=sample["cli_host"], reason=sample["reason"], wait_s=0.0, req_id=99
            )
            assert res_fin["isError"] is False
            assert body_fin["state"] == "ABORTED"
            assert not cancel_file.exists()
            assert not legacy_file.exists()
            return

        first_receipts_after: str | None = None
        for rep in range(sample["repeat_count"]):
            res, body = _call_abort(
                data_home,
                cid,
                cli_host=sample["cli_host"],
                reason=sample["reason"],
                wait_s=sample["wait_s"],
                req_id=rep + 1,
            )
            assert res["isError"] is False
            assert _collect_forbidden_keys(body) == []
            assert body["ok"] is True
            assert body["action"] == "abort"
            assert body["campaign_id"] == cid
            assert not cancel_file.exists()
            assert not legacy_file.exists()

            if scenario in ("terminal_succeeded", "terminal_failed", "terminal_aborted", "pending_abort_terminal"):
                # Terminal states MUST be preserved verbatim (zero silent state corruption).
                assert body["state"] == before_sum.state.value
                assert body["exit_code"] == int(before_sum.exit_code)
                assert body["error_code"] == before_sum.error_code
                assert body["message"] == before_sum.message
                assert (receipts_path.read_text(encoding="utf-8") if receipts_path.is_file() else "") == receipts_before
            else:
                assert body["state"] == "ABORTED"
                assert body["exit_code"] == int(ExitCode.CANCELLED)
                if scenario == "idle_needs_reconcile":
                    assert body["unknown_unit_ids"] == ["u1"]
                cur_receipts = receipts_path.read_text(encoding="utf-8") if receipts_path.is_file() else ""
                if first_receipts_after is None:
                    first_receipts_after = cur_receipts
                else:
                    # Idempotent repeat abort appends zero duplicate receipts.
                    assert cur_receipts == first_receipts_after

    for_all(_gen, _prop, examples=24, name="p1_3_abort_state_machine_contract", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_rt_p2_001_strict_bool_enforcement(tmp_path: Path) -> None:
    """RT-P2-001: Random non-bool values NEVER coerce to bool on any MCP tool/workflow param (0 disk writes)."""
    bad_vals: tuple[Any, ...] = (
        "false", "true", "False", "TRUE", "0", "1", "yes", "no", "", 0, 1, -1, 0.0, 1.0, [], [True], {}, {"b": True},
    )
    tool_bool_cases: list[tuple[AdapterFamily, DialectVariant, str, dict[str, Any], str]] = []
    for fam, dial in _ALL_FAMILIES_WITH_OPENCODE:
        for t in build_tool_schemas(fam, dial, surface="all", expose_admin=True):
            props = t["inputSchema"].get("properties", {})
            req_base: dict[str, Any] = {}
            for rk in t["inputSchema"].get("required", ()):
                rprop = props[rk]
                if "enum" in rprop:
                    req_base[rk] = rprop["enum"][0]
                elif rprop.get("type") == "string":
                    req_base[rk] = "/tmp/pbt"
                elif rprop.get("type") == "array":
                    req_base[rk] = ["u@1"]
                elif rprop.get("type") == "integer":
                    req_base[rk] = 1
                elif rprop.get("type") == "boolean":
                    req_base[rk] = False
            for pk, pschema in props.items():
                if pschema.get("type") == "boolean":
                    tool_bool_cases.append((fam, dial, t["name"], req_base, pk))
    wf_bool_cases: tuple[tuple[str, str | None, str], ...] = (
        ("start", "calibrate-stack", "dry_run"),
        ("start", "calibrate-stack", "sync"),
        ("start", "calibrate-stack", "with_1layer"),
        ("start", "profile-capture", "dry_run"),
        ("start", "model-ceiling", "analytical_preview"),
        ("start", "model-advisor", "analytical_only"),
        ("resume", None, "reconcile_confirmed"),
        ("resume", None, "retry_failed"),
        ("inspect", None, "failed_only"),
    )
    data_home = tmp_path / "pbt_strict_bool"

    def _gen(rng: random.Random) -> dict[str, Any]:
        return {
            "tool_case": rng.choice(tool_bool_cases),
            "wf_case": rng.choice(wf_bool_cases),
            "bad": rng.choice(bad_vals),
            "int_bool": rng.choice((True, False)),
        }

    def _prop(sample: dict[str, Any]) -> None:
        fam, dial, tname, base_args, bkey = sample["tool_case"]
        bad = sample["bad"]
        adapter = get_adapter(fam, dialect=dial)
        with pytest.raises(AdapterInputError) as exc_info:
            adapter.adapt_in(tname, {**base_args, bkey: bad})
        assert exc_info.value.error_code == "invalid_argument"

        wf_act, wf_name, wf_bkey = sample["wf_case"]
        wf_args: dict[str, Any] = {"action": wf_act, "params": {wf_bkey: bad}}
        if wf_name is not None:
            wf_args["workflow"] = wf_name
        else:
            wf_args["campaign_id"] = "camp-strict-pbt"
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": wf_args}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": {"action": "list", "params": {"limit": sample["int_bool"]}}}},
        ]
        resps = _roundtrip_mcp(reqs, cli_host="codex", surface="all,workflow", data_home=data_home)
        for resp in resps:
            assert resp["result"]["isError"] is True
            body = json.loads(resp["result"]["content"][0]["text"])
            assert body["error_code"] == "invalid_argument"
            assert body["effect_state"] == "not_applied"
        assert not data_home.exists() or list(data_home.rglob("*")) == []

    for_all(_gen, _prop, examples=36, name="rt_p2_001_strict_bool_enforcement", shrink=_no_shrink)


@pytest.mark.tier1
def test_pbt_rt_p2_015_dry_run_never_returns_fake_campaign_id(tmp_path: Path) -> None:
    """RT-P2-015: Dry-run workflow start NEVER returns a fake pollable campaign_id and writes 0 bytes."""
    data_home = tmp_path / "pbt_dry_run"

    def _gen(rng: random.Random) -> dict[str, Any]:
        wf = rng.choice(("calibrate-stack", "profile-capture"))
        explicit_cid = f"explicit-dry-{rng.randint(1, 999)}" if rng.random() < 0.5 else None
        if wf == "calibrate-stack":
            params: dict[str, Any] = {"profile": rng.choice(("quick", "standard", "full")), "dry_run": True}
        else:
            params = {"mode": "msprof", "command": "python infer.py", "shapes": f"{rng.randint(1, 8)}x{rng.choice((128, 512, 1024))}", "dry_run": True}
        return {"workflow": wf, "campaign_id": explicit_cid, "params": params, "host": rng.choice(("codex", "cc", "dsh"))}

    def _prop(sample: dict[str, Any]) -> None:
        wf_args: dict[str, Any] = {"action": "start", "workflow": sample["workflow"], "params": sample["params"]}
        if sample["campaign_id"] is not None:
            wf_args["campaign_id"] = sample["campaign_id"]
        resps = _roundtrip_mcp(
            [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": wf_args}}],
            cli_host=sample["host"],
            surface="workflow",
            data_home=data_home,
        )
        assert resps[0]["result"]["isError"] is False
        body = json.loads(resps[0]["result"]["content"][0]["text"])
        assert body["campaign_id"] is None
        assert body["persisted"] is False
        assert body["ephemeral_dry_run"] is True
        assert body["effect_state"] == "not_applied"
        assert isinstance(body.get("next_action"), str) and "dry_run" in body["next_action"]
        assert body["payload"]["campaign_id"] is None
        assert body["payload"]["persisted"] is False
        assert body["payload"]["ephemeral_dry_run"] is True
        assert body["payload"]["resume_command"] == ""
        assert not data_home.exists() or list(data_home.rglob("*")) == []

    for_all(_gen, _prop, examples=18, name="rt_p2_015_dry_run_ephemeral_contract", shrink=_no_shrink)
