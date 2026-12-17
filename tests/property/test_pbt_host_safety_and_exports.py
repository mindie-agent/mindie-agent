# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host admission, process ownership, and sealed report export properties."""

from __future__ import annotations

import json
import math
import os
import random
import signal
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Literal, TypeVar
from zipfile import ZipFile

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState, PreconditionError
from mindie_agent.core.process import (
    ProcessSpec,
    ProcessStartSignature,
    SpawnSpec,
    new_cancellation_token,
    pid_is_alive,
    process_start_signature,
    run_owned,
    spawn_owned,
)
from tests.property._pbt import for_all, get_examples

if TYPE_CHECKING:
    from mindie_agent.sim.runtime_advisor import PreflightAdmissionResult
    from mindie_agent.sim.schema.report import ExportBundle
    from mindie_agent.sim.sweep.mapreduce import HostMemoryTelemetry

_T = TypeVar("_T")
_STARTUP_S = 5.0
_POOL_STARTUP_S = 15.0
_CLEANUP_S = 2.0
_POOL_EXAMPLES = 12
_REPO = Path(__file__).resolve().parents[2]
# The Windows venv redirector starts a second process. The tree probes compare native PIDs.
_TREE_PYTHON = sys._base_executable if sys.platform == "win32" else sys.executable


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put work and the shared host isolation fixture's paths under this test's tmp_path."""
    for key in (
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME",
        "XDG_DATA_HOME", "XDG_CACHE_HOME", "MINDIE_CONFIG_HOME", "MINDIE_DATA_HOME",
        "MINDIE_DIAGNOSTICS_ROOT", "REMOTE_DEV_AUTH_DIR", "UV_CACHE_DIR", "TMPDIR",
        "TEMP", "TMP", "MINDIE_CACHE_HOME",
    ):
        directory = tmp_path / "host" / key.lower()
        if key in {"HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMPDIR", "TEMP", "TMP"}:
            directory.mkdir(parents=True)
        monkeypatch.setenv(key, str(directory))
    monkeypatch.setenv("MINDIE_SIM_DISABLE_ACCEL", "1")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    return tmp_path


@dataclass(frozen=True, slots=True)
class _Host:
    total_gib: float
    available_gib: float
    cores: int

    def telemetry(self) -> HostMemoryTelemetry:
        from mindie_agent.sim.sweep.mapreduce import HostMemoryTelemetry, _pressure_level

        pressure = _pressure_level(
            self.total_gib, self.available_gib, 0.0, 0.0, "swap",
        )
        return HostMemoryTelemetry(
            self.total_gib, self.available_gib, 0.0, 0.0, 0.0, "swap", pressure,
        )


@dataclass(frozen=True, slots=True)
class _AdmissionCase:
    command: str
    c11: bool
    candidates: int
    extra_candidates: int
    host: _Host
    reduced_ram_gib: float
    reduced_cores: int


def _admission_case(rng: random.Random) -> _AdmissionCase:
    # The command and backend select the production per-candidate cost.
    command = rng.choice(("solve", "sweep", "sla", "compare-skus", "matrix", "ceiling", "export"))
    total = rng.choice((8.0, 16.0, 32.0, 64.0, 128.0))
    available = rng.randint(8, int(total * 4)) / 4
    cores = rng.randint(2, 64)
    return _AdmissionCase(
        command, rng.choice((True, False)), rng.choice((rng.randint(2, 40), rng.randint(41, 650))),
        rng.randint(1, 320), _Host(total, available, cores),
        rng.randint(1, int(available * 4) - 1) / 4, rng.randint(1, cores - 1),
    )


def _assert_recovery_actions(actions: tuple[str, ...] | list[str]) -> None:
    assert isinstance(actions, (tuple, list))
    assert actions and all(isinstance(action, str) and action.strip() for action in actions)
    for remedy in ("--target auto", "native C11 accelerator", "Narrow the search space", "--allow-slow-local"):
        assert any(remedy.lower() in action.lower() for action in actions), f"Missing recovery action for {remedy}"


def _assert_admission_receipt(
    result: PreflightAdmissionResult, *, expected_ok: bool,
) -> None:
    assert result.ok is expected_ok
    if expected_ok:
        assert (result.status, result.error_code, result.decision) == ("admitted", None, "local_admitted")
        assert result.recommended_actions == ()
    else:
        assert result.status == result.error_code == "local_compute_insufficient"
        assert result.decision == "offload_recommended"
        _assert_recovery_actions(result.recommended_actions)


def _result(stdout: str, code: ExitCode) -> dict:
    assert stdout.endswith("\n") and len(stdout.splitlines()) == 1
    result = json.loads(stdout)
    assert result["schema"] == "mindie.result/1"
    assert result["exit_code"] == code, result
    assert result["is_error"] is (code != ExitCode.OK)
    assert result["outcome"] == ("succeeded" if code == ExitCode.OK else "failed")
    assert result["spill"] is None
    return result


def _wait_for(probe: Callable[[], _T | None], until: float) -> _T | None:
    while (value := probe()) is None and monotonic() < until:
        sleep(0.01)
    return value


# Every node announces its PID after arranging for its descendant to inherit the
# runner's process group/job. The leaf ignores SIGTERM to exercise forced reaping.
_OWNED_TREE = """
import os
import signal
import sys
import time
from pathlib import Path
source, directory, index, depth = sys.argv[1:]
index, depth = int(index), int(depth)
if index < depth:
    from mindie_agent.core.process import SpawnSpec, spawn_owned

    child = spawn_owned(SpawnSpec(
        (sys.executable, "-S", "-c", source, source, directory, str(index + 1), str(depth)),
        stdin_pipe=False, stdout_pipe=False, stderr_pipe=False,
        start_new_session=False, kill_tree=False, pdeathsig=None,
    ))
elif os.name == "posix":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
ready = Path(directory, str(index))
staging = ready.with_suffix(".tmp")
staging.write_text(str(os.getpid()), encoding="ascii")
staging.replace(ready)
time.sleep(12)
"""


_POOL_CHILD = """
import os
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
staging = path.with_suffix(".tmp")
staging.write_text(f"{os.getppid()} {os.getpid()}", encoding="ascii")
staging.replace(path)
time.sleep(60)
"""


def _ready_pids(paths: tuple[Path, ...]) -> tuple[ProcessStartSignature, ...] | None:
    if not all(path.is_file() for path in paths):
        return None
    pids = tuple(int(pid) for path in paths for pid in path.read_text(encoding="ascii").split())
    assert len(set(pids)) == len(pids)
    signatures = tuple(process_start_signature(pid) for pid in pids)
    assert all(sig is not None for sig in signatures), f"Tree died before cancellation: {pids}"
    return tuple(sig for sig in signatures if sig is not None)


def _survivors(signatures: tuple[ProcessStartSignature, ...]) -> tuple[ProcessStartSignature, ...]:
    def still_running(sig: ProcessStartSignature) -> bool:
        try:
            return pid_is_alive(sig.pid, expected_signature=sig)
        except PreconditionError as error:
            # Linux can return ESRCH if a procfs entry disappears during the read.
            if sys.platform.startswith("linux") and isinstance(error.__cause__, ProcessLookupError):
                return False
            raise

    return tuple(sig for sig in signatures if still_running(sig))


def _assert_tree_stopped(signatures: tuple[ProcessStartSignature, ...], started: float) -> None:
    survivors = _wait_for(
        lambda: True if not _survivors(signatures) else None, started + _CLEANUP_S,
    )
    assert survivors, f"Live processes after {_CLEANUP_S}s: {_survivors(signatures)}"
    assert monotonic() - started <= _CLEANUP_S, "Cancellation exceeded the cleanup bound"


def _kill_survivors(signatures: tuple[ProcessStartSignature, ...]) -> None:
    # Failure-only backstop. The assertion always observes the owned cleanup first.
    for sig in reversed(_survivors(signatures)):
        try:
            os.kill(sig.pid, signal.SIGKILL if os.name == "posix" else signal.SIGTERM)
        except ProcessLookupError:
            continue


def _pool_task(task: tuple[Path, int, int]) -> int:
    root, index, workers = task
    if index < workers:
        child = spawn_owned(SpawnSpec(
            (_TREE_PYTHON, "-S", "-c", _POOL_CHILD, str(root / str(index))),
            cwd=root, stdin_pipe=False, stdout_pipe=False, stderr_pipe=False,
        ))
        assert child.pid > 0
    if index == 0:
        assert _wait_for(
            lambda: True if all((root / str(i)).is_file() for i in range(workers)) else None,
            monotonic() + _POOL_STARTUP_S,
        ), "Workers did not all start their owned children"
        return os.getpid()
    sleep(60)
    return os.getpid()


@dataclass(frozen=True, slots=True)
class _Scenario:
    hardware: str
    phase: Literal["prefill", "decode"]
    context: int
    sequences: int


def _scenario(rng: random.Random) -> _Scenario:
    return _Scenario(
        rng.choice(("Ascend910_9392", "a5")), rng.choice(("prefill", "decode")),
        rng.choice((16, 128)), rng.choice((1, 4)),
    )


def _shrink_scenario(sample: _Scenario) -> Iterator[_Scenario]:
    if sample.sequences > 1:
        yield replace(sample, sequences=1)
    if sample.context > 16:
        yield replace(sample, context=16)


@pytest.fixture
def tiny_model(sandbox: Path) -> Path:
    model = sandbox / "tiny-llama.json"
    model.write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 4096,
        "max_position_embeddings": 4096, "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    return model


_EXPORT_SKUS: dict[str, str] = {
    "a2": "Ascend910B4",
    "a3": "Ascend910_9362",
    "a5": "Ascend950DT_9582",
    "Ascend910_9392": "Ascend910_9392",
}


def _cli_step_args(command: str, case: _Scenario) -> tuple[str, ...]:
    sku = _EXPORT_SKUS.get(case.hardware, case.hardware)
    len_flag = "--prompt-len" if case.phase == "prefill" else "--ctx"
    return (
        command,
        "--model", "qwen3-8b",
        "--hardware", sku,
        "--phase", case.phase,
        len_flag, str(case.context),
        "--bs", str(case.sequences),
        "--layers", "1",
        "--quant", "bf16",
        "--graph-capture", "eager",
        "--cann-version", "9.3",
        "--admission-tier", "structural_probe",
    )


@lru_cache(maxsize=24)
def _evaluate(scenario: _Scenario, *, include_submission: bool = False) -> ExportBundle:
    del include_submission
    from mindie_agent.sim.export.bundle import project_sealed_winner, seal_delivery
    from mindie_agent.sim.export.kernel_catalog import classify_macro_module, classify_submodule
    from mindie_agent.sim.frontend.driver import admit_and_compile_step
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.ir.pipeline_schedule import KernelMicroarchTelemetry
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.schema.datapath import SourceRef
    from mindie_agent.sim.schema.memory import WeightLedgerRow
    from mindie_agent.sim.schema.report import NS_PER_US, KernelBinding
    from mindie_agent.sim.schema.step import resolve_arch_family_tag
    from mindie_agent.sim.spec import (
        DecodeRequest,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        PrefillRequest,
        RuntimeEnv,
        SimulationSpec,
        WorkloadSpec,
    )

    sku = _EXPORT_SKUS.get(scenario.hardware, scenario.hardware)
    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku=sku, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1, pp=1),
        env=RuntimeEnv(cann_version="9.3"),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=WorkloadSpec(
            prompt_tokens=scenario.context,
            output_tokens=4,
            concurrency=scenario.sequences,
        ),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    resolved = resolve_scenario(spec, enforce_production_admission=False)
    wl_req = (
        PrefillRequest(bs=scenario.sequences, prompt_len=scenario.context)
        if scenario.phase == "prefill"
        else DecodeRequest(bs=scenario.sequences, ctx=scenario.context)
    )
    compiled = admit_and_compile_step(resolve_step(resolved, wl_req), evaluate=True)
    receipt = compiled.evaluated_origin.value
    built_graph = compiled.build_result
    bundle = project_sealed_winner(
        receipt,
        compiled.physical_plan,
        built_graph.request,
        deployment_mode="colocated",
        prompt_tokens=scenario.context,
        output_tokens=4,
        model_name=built_graph.deployment.contract.model.name,
    )
    phys_by_key = {
        k.occurrence_key: k
        for _, kernels in compiled.physical_plan.kernels_by_rank
        for k in kernels
    }
    logical_by_id = {
        (replica, node.op_id): node
        for replica, nodes in compiled.verified_program.graph.nodes_by_rank
        for node in nodes
    }
    arch_family = resolve_arch_family_tag(built_graph.deployment.as_case())
    bound_map = {
        "hbm": "memory_bound", "memory": "memory_bound", "memory_bound": "memory_bound",
        "cube": "cube_bound", "compute": "cube_bound", "cube_bound": "cube_bound",
        "vector": "vector_bound", "vector_bound": "vector_bound",
        "link": "link_bound", "comm": "link_bound", "link_bound": "link_bound",
        "host_h2d": "host_h2d_bound", "host_dma": "host_h2d_bound", "host_h2d_bound": "host_h2d_bound",
        "launch": "launch_bound", "launch_bound": "launch_bound",
    }
    enriched_ops = []
    for row, kernel in zip(bundle.operators, receipt.kernels, strict=True):
        phys = phys_by_key.get(kernel.occurrence_key)
        logical = logical_by_id.get((kernel.occurrence_key[0], kernel.occurrence_key[-1]))
        dur_ns = kernel.duration_ns if kernel.duration_ns > 0 else round(kernel.duration_us * NS_PER_US)
        start_ns = kernel.start_ns if kernel.start_ns > 0 or kernel.end_ns > 0 else round(kernel.start_us * NS_PER_US)
        end_ns = kernel.end_ns if kernel.end_ns > start_ns else start_ns + dur_ns
        exposed_ns = kernel.exposed_ns if kernel.exposed_ns > 0 else round(kernel.exposed_us * NS_PER_US)
        l_star_ns = min(dur_ns, max(0, round(kernel.l_star_us * NS_PER_US)))
        submod = classify_submodule(row.op_id, row.family)
        macro_mod = classify_macro_module(replace(row, submodule=submod))
        binding: Slot[KernelBinding] = EMPTY_SLOT
        shape, dtype, is_shipping = row.shape, row.dtype, False
        if phys is not None:
            abi = phys.abi_binding
            is_shipping = bool(
                abi.abi_available and abi.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
            )
            raw_backend = (abi.launch_path or abi.l1_backend or "cann").lower()
            kb_backend: Literal[
                "CANN", "AscendC", "Triton", "TileLang", "Catlass", "HCCL/MC2", "PyTorch-NPU", "Custom-Ops", "Host", "Logical"
            ] = (
                "HCCL/MC2" if any(t in raw_backend for t in ("hccl", "mc2"))
                else "Triton" if "triton" in raw_backend
                else "TileLang" if "tilelang" in raw_backend
                else "Catlass" if "catlass" in raw_backend
                else "AscendC" if "ascendc" in raw_backend
                else "PyTorch-NPU" if "torch" in raw_backend
                else "Host" if "host" in raw_backend
                else "CANN"
            )
            binding = Slot.of(KernelBinding(
                kernel_id=abi.aclnn_symbol or abi.abi_id or row.implementation,
                backend=kb_backend,
                arch_family=arch_family,
                submodule=submod,
                macro_module=macro_mod,
                readiness="shipping" if is_shipping else "proposed_pr",
                source_ref=Slot.of(SourceRef(
                    repository="cann",
                    revision="rc1",
                    relative_path=abi.abi_id or abi.aclnn_symbol or row.implementation,
                    source_sha256=canonical_sha256((abi.abi_id, abi.aclnn_symbol)),
                )),
                recipe_id=row.recipe,
            ))
            if phys.output_ports:
                shape = tuple(int(d) for d in phys.output_ports[0].logical_shape)
                dtype = phys.output_ports[0].dtype.value
        microarch = (
            kernel.microarch
            if kernel.microarch.present
            else Slot.of(KernelMicroarchTelemetry(roofline_ceiling_us=kernel.l_star_us))
        )
        enriched_ops.append(replace(
            row,
            submodule=submod,
            shape=shape,
            dtype=dtype,
            dominant_bound=bound_map.get((row.dominant_bound or "").strip().lower(), "launch_bound"),
            ascend_kernel=kernel.aclnn_symbol or row.implementation,
            is_shipping_abi=is_shipping,
            dur_ns=dur_ns,
            start_ns=start_ns,
            end_ns=end_ns,
            exposed_ns=exposed_ns,
            exposed_dur_us=exposed_ns / NS_PER_US,
            l_star_ns=l_star_ns,
            host_submit_ns=kernel.host_submit_ns,
            descriptor_issue_ns=kernel.descriptor_issue_ns,
            abi_invocation=kernel.abi_invocation,
            microarch=microarch,
            pipeline_schedule=kernel.pipeline_schedule,
            mfu_pct=Metric.present(kernel.mfu * 100.0),
            vec_mfu_pct=Metric.present(kernel.vec_mfu * 100.0),
            mbu_pct=Metric.present(kernel.mbu * 100.0),
            read_mbu_pct=Metric.present(kernel.read_mbu * 100.0),
            write_mbu_pct=Metric.present(kernel.write_mbu * 100.0),
            link_util_pct=Metric.present(kernel.link_util * 100.0),
            logical_op=Slot.of(logical) if logical is not None else EMPTY_SLOT,
            physical_kernel=Slot.of(phys) if phys is not None else EMPTY_SLOT,
            kernel_binding=binding,
        ))
    mem = bundle.memory_ledger
    if not mem.weight_rows and receipt.memory.weights_bytes > 0:
        w_bytes = float(receipt.memory.weights_bytes)
        hidden = built_graph.deployment.contract.model.hidden_size
        mem = replace(
            mem,
            weight_rows=(WeightLedgerRow(
                group="model", name="resident_weights", category="linear",
                global_rows=hidden, global_cols=hidden, shard_rule="tp", shard_axis="tp",
                local_rows=hidden, local_cols=hidden,
                stage_repeats=built_graph.deployment.contract.model.layers, max_stage_repeats=built_graph.deployment.contract.model.layers,
                quant_format=mem.weight_quant, payload_bytes=w_bytes, scale_bytes=0.0, aux_bytes=0.0,
                per_die_bytes=w_bytes, is_engram_or_ple=False,
                hbm_resident_bytes=w_bytes, host_offload_bytes=0.0,
            ),),
        )
    updated = replace(
        bundle,
        operators=tuple(enriched_ops),
        memory_ledger=mem,
        graph_capture_mode=built_graph.deployment.runtime.graph_capture_mode,
        case_digest=compiled.resolved_digest,
        total_target_layers=built_graph.deployment.contract.model.layers,
    )
    return seal_delivery(updated) if updated.delivery is None else updated


_OOXML_NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def _cell_coordinate(addr: str) -> tuple[int, int]:
    col = 0
    idx = 0
    while idx < len(addr) and addr[idx].isalpha():
        col = col * 26 + (ord(addr[idx].upper()) - ord("A") + 1)
        idx += 1
    return int(addr[idx:]), col


def _merge_rect(ref: str) -> tuple[int, int, int, int]:
    start, _, end = ref.partition(":")
    r1, c1 = _cell_coordinate(start)
    r2, c2 = _cell_coordinate(end or start)
    return min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)


def _rects_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _sheet_parts(book: ZipFile) -> dict[str, str]:
    from xml.etree import ElementTree as ET

    wb = ET.fromstring(book.read("xl/workbook.xml"))
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
    out: dict[str, str] = {}
    for sheet in wb.findall("s:sheets/s:sheet", _OOXML_NS):
        rid = sheet.attrib[f"{{{_OOXML_NS['r']}}}id"]
        target = rel_map[rid].lstrip("/")
        part = target if target.startswith("xl/") else f"xl/{target}"
        out[sheet.attrib["name"]] = part
    return out


def _verify_workbook(book: ZipFile, bundle: ExportBundle) -> dict[str, dict[str, str]]:
    """Validate the archive, checking coordinate and formula invariants."""
    from xml.etree import ElementTree as ET

    from mindie_agent.sim.export.public_view import require_step_kpis

    members = book.namelist()
    assert book.testzip() is None and len(members) == len(set(members))
    parts = {name: ET.fromstring(book.read(name)) for name in members if name.endswith((".xml", ".rels"))}
    assert "xl/styles.xml" in parts
    workbook_formulas: dict[str, dict[str, str]] = {}
    for sheet_name, part in _sheet_parts(book).items():
        sheet = parts[part]
        occupied: set[tuple[int, int]] = set()
        written: set[tuple[int, int]] = set()
        formulas: dict[str, str] = {}
        values: dict[str, str] = {}
        for row in sheet.findall("s:sheetData/s:row", _OOXML_NS):
            for cell in row.findall("s:c", _OOXML_NS):
                addr = cell.attrib["r"]
                coordinate = _cell_coordinate(addr)
                assert coordinate[0] == int(row.attrib["r"]), f"{sheet_name}!{addr} is in the wrong row"
                assert coordinate not in occupied, f"Duplicate cell in {sheet_name}!{addr}"
                occupied.add(coordinate)
                if any(cell.find(f"s:{tag}", _OOXML_NS) is not None for tag in ("v", "f", "is")):
                    written.add(coordinate)
                if formula := cell.findtext("s:f", namespaces=_OOXML_NS):
                    formulas[addr] = formula
                cell_type = cell.attrib.get("t", "")
                if cell_type in {"", "n"}:
                    raw_val = cell.findtext("s:v", namespaces=_OOXML_NS)
                    if raw_val is not None:
                        values[addr] = raw_val
        merges = [
            _merge_rect(merge.attrib["ref"])
            for merge in sheet.findall("s:mergeCells/s:mergeCell", _OOXML_NS)
        ]
        for first, second in combinations(merges, 2):
            assert not _rects_intersect(first, second), f"Overlapping merges in {sheet_name}: {first}, {second}"
        for top, left, bottom, right in merges:
            assert all((row, col) == (top, left) or not (top <= row <= bottom and left <= col <= right)
                       for row, col in written), f"Merge covers a populated cell in {sheet_name}"
        for addr, value in values.items():
            assert Decimal(value).is_finite(), f"Non-finite cached number in {sheet_name}!{addr}"
        if sheet_name in {"Kernel Breakdown & Regions", "内核明细与区域"}:
            idle_row = len(bundle.operators) + 3
            bubble_row = idle_row + 1
            total = f"L{idle_row + 2}"
            assert formulas[total] == f"SUM(L3:L{bubble_row})"
            operator_exposed = sum(int(values[f"L{row}"]) for row in range(3, idle_row))
            kpi = require_step_kpis(bundle)
            assert int(values[f"L{idle_row}"]) == kpi.idle_or_wait_ns
            bubble = int(values[f"L{bubble_row}"])
            assert bubble == max(0, kpi.step_span_ns - operator_exposed - kpi.idle_or_wait_ns)
            assert int(values[total]) == operator_exposed + kpi.idle_or_wait_ns + bubble == kpi.step_span_ns
            assert int(values[f"L{bubble_row + 2}"]) == 0
        workbook_formulas[part] = formulas
    return workbook_formulas


def _nonnegative_finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@pytest.mark.tier0
def test_preflight_admission_monotonicity() -> None:
    from mindie_agent.sim import runtime_advisor
    from mindie_agent.sim.sweep import mapreduce

    def check(sample: _AdmissionCase) -> None:
        def admit(host: _Host, candidates: int) -> PreflightAdmissionResult:
            telemetry = host.telemetry()
            workers = 1 if telemetry.pressure_level == "critical" else min(host.cores, candidates)
            result = runtime_advisor.evaluate_preflight_admission(
                sample.command, telemetry=telemetry, candidate_count=candidates,
                c11_active=sample.c11, safe_workers=workers,
            )
            assert result.candidate_count == candidates
            assert result.safe_workers == workers <= min(host.cores, candidates)
            assert result.available_ram_gib == host.available_gib
            assert math.isfinite(result.estimated_local_eta_s) and result.estimated_local_eta_s > 0
            _assert_admission_receipt(result, expected_ok=result.ok)
            return result

        host = sample.host
        _assert_admission_receipt(admit(host, 1), expected_ok=True)
        critical = replace(host, available_gib=min(host.available_gib, 2.0))
        critical_result = admit(critical, sample.candidates)
        assert critical_result.pressure_level == "critical" and critical_result.safe_workers == 1
        _assert_admission_receipt(critical_result, expected_ok=False)

        more = sample.candidates + sample.extra_candidates
        reduced_ram = replace(host, available_gib=sample.reduced_ram_gib)
        reduced_cpu = replace(host, cores=sample.reduced_cores)
        reduced_both = replace(reduced_ram, cores=sample.reduced_cores)
        for current, degraded in (
            (host, reduced_ram), (host, reduced_cpu), (reduced_ram, reduced_both),
            (reduced_cpu, reduced_both), (critical, replace(critical, cores=sample.reduced_cores)),
        ):
            base = admit(current, sample.candidates)
            more_work = admit(current, more)
            less_host = admit(degraded, sample.candidates)
            both = admit(degraded, more)
            assert less_host.safe_workers <= base.safe_workers
            assert both.safe_workers <= more_work.safe_workers
            for before, after in ((base, more_work), (base, less_host), (more_work, both), (less_host, both)):
                assert after.estimated_local_eta_s >= before.estimated_local_eta_s
                assert before.ok or not after.ok, (before, after)

        # Isolate the ETA gate from critical host pressure.
        serial = replace(host, available_gib=host.total_gib, cores=1)
        slow = admit(serial, 2048)
        if not sample.c11 or serial.total_gib <= mapreduce.SMALL_RAM_HOST_GIB:
            _assert_admission_receipt(slow, expected_ok=False)

    for_all(_admission_case, check, examples=40, name="preflight_admission_monotonicity")

    # Exercise the automatic worker resolver against native CPU and memory probes.
    usable_cores = mapreduce.usable_cpu_count()
    assert runtime_advisor.resolve_jobs("auto", task_count=1, c11_active=False) == 1
    workers = runtime_advisor.resolve_jobs("auto", task_count=40, c11_active=False)
    assert 1 <= workers <= min(usable_cores, 40)


@pytest.mark.tier1
@pytest.mark.case_timeout(75)
@pytest.mark.skipif(
    not (sys.platform.startswith("linux") or sys.platform == "win32"),
    reason="Pool descendants use Linux parent-death signals or Windows job objects",
)
def test_pool_interrupt_reaps_workers_and_owned_children(
    sandbox: Path,
) -> None:
    from tempfile import TemporaryDirectory

    # Windows starts a fresh worker interpreter for each example. Keep the per-tree cleanup bound below.
    timeout_s = 70.0
    if sys.platform == "win32":
        timeout_s = get_examples(_POOL_EXAMPLES) * (_POOL_STARTUP_S + _CLEANUP_S) + _STARTUP_S
    # A fresh interpreter lets Linux multiprocessing use a short TMPDIR for its UNIX socket.
    with TemporaryDirectory(prefix="mindie-pbt-", dir="/tmp" if sys.platform.startswith("linux") else sandbox) as ipc:
        proc = run_owned(ProcessSpec(
            (
                sys.executable, "-B", "-c",
                "import sys; from pathlib import Path; "
                "from tests.property.test_pbt_host_safety_and_exports import _check_pool_interrupt; "
                "_check_pool_interrupt(Path(sys.argv[1]))",
                str(sandbox),
            ),
            deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0.0),
            cwd=_REPO,
            env_overrides=(("PYTHONPATH", str(_REPO)), ("TMPDIR", ipc), ("TEMP", ipc), ("TMP", ipc)),
        ))
    assert proc.outcome is OutcomeState.SUCCEEDED and proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")


def _check_pool_interrupt(sandbox: Path) -> None:
    import multiprocessing

    from mindie_agent.sim.sweep.mapreduce import BoundedMapPool

    if sys.platform.startswith("linux"):
        multiprocessing.set_forkserver_preload([BoundedMapPool.__module__, __name__])

    def check(sample: tuple[int, int, int]) -> None:
        workers, queued, recycle_after = sample
        root = sandbox / f"pool-{len(list(sandbox.glob('pool-*')))}"
        root.mkdir()
        paths = tuple(root / str(index) for index in range(workers))
        tasks = tuple((root, index, workers) for index in range(workers + queued))
        signatures = ()
        interrupted_at = 0.0

        def interrupt(index: int, worker_pid: int) -> None:
            nonlocal signatures, interrupted_at
            assert index == 0
            ready = _ready_pids(paths)
            assert ready is not None and len(ready) == 2 * workers
            signatures = ready
            assert signatures[0].pid == worker_pid != os.getpid()
            interrupted_at = monotonic()
            raise KeyboardInterrupt("cancel pool with active subprocesses")

        try:
            with (
                pytest.raises(KeyboardInterrupt, match="cancel pool with active subprocesses"),
                BoundedMapPool(
                    granted_workers=workers, max_tasks=len(tasks), max_tasks_per_child=recycle_after,
                    deadline=Deadline.from_timeout(_POOL_STARTUP_S + _CLEANUP_S),
                ) as pool,
            ):
                assert pool.effective_workers == workers
                pool.map_ordered(_pool_task, tasks, on_item_complete=interrupt)
            _assert_tree_stopped(signatures, interrupted_at)
        finally:
            _kill_survivors(signatures)

    for_all(
        lambda rng: (rng.randint(2, 3), rng.randint(1, 5), rng.randint(2, 8)), check,
        examples=_POOL_EXAMPLES, name="pool_interrupt_reaps_workers_and_owned_children", shrink=lambda _: (),
    )


@pytest.mark.tier1
@pytest.mark.case_timeout(240)  # Repeated CPU-only service sweeps under xdist.
def test_stdout_only_keeps_real_progress_on_stderr_and_creates_no_files(
    sandbox: Path, tiny_model: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    del tiny_model
    from mindie_agent.sim.cli import main

    work, output = sandbox / "cwd", sandbox / "output"
    work.mkdir()
    output.mkdir()
    sentinel = output / "existing.xlsx"
    sentinel.write_bytes(b"existing workbook")
    before = sentinel.stat()
    monkeypatch.setenv("MINDIE_DFX_DIR", str(output / "diagnostics"))
    monkeypatch.setenv("PYTHONPATH", str(_REPO))

    def assert_output(stdout: str, scenario: _Scenario) -> None:
        payload = _result(stdout, ExitCode.OK)["payload"]
        assert payload["schema"] == "mindie-sim.sweep/2"
        assert payload["artifact_availability"] == "not_published_stdout_only"
        assert payload["candidate_count"] == len(payload["points"]) >= 1
        assert not list(work.rglob("*"))
        assert set(output.rglob("*")) == {sentinel}
        assert sentinel.read_bytes() == b"existing workbook"
        assert sentinel.stat().st_mtime_ns == before.st_mtime_ns
        assert not (sandbox / "host" / "mindie_cache_home").exists()

    monkeypatch.chdir(work)

    def check(sample: tuple[_Scenario, bool]) -> None:
        scenario, use_blocked_out = sample
        blocked_out = output / "blocked.json"
        argv = (
            *_cli_step_args("sweep", scenario),
            "--stdout-only",
            "--json",
            *(("--out", str(blocked_out)) if use_blocked_out else ()),
        )
        rc = main(argv)
        captured = capfd.readouterr()
        assert rc == ExitCode.OK, captured.err
        events = [json.loads(line) for line in captured.err.splitlines()]
        assert events and all(event["schema"] == "mindie-sim-heartbeat/1" for event in events)
        assert events[0]["completed"] == 0 and events[-1]["completed"] == events[-1]["total"]
        assert_output(captured.out, scenario)
        assert not blocked_out.exists()

    for_all(
        lambda rng: (replace(_scenario(rng), context=rng.randint(8, 32)), rng.choice((False, True))), check,
        examples=12, name="stdout_only_keeps_real_progress_on_stderr_and_creates_no_files",
        shrink=lambda sample: ((case, sample[1]) for case in _shrink_scenario(sample[0])),
    )


@pytest.mark.tier1
def test_html_cli_alias_writes_requested_workbench(
    sandbox: Path, tiny_model: Path, capfd: pytest.CaptureFixture[str],
) -> None:
    del tiny_model
    from mindie_agent.sim.cli import main
    from mindie_agent.sim.export.html_report import export_html_workbench

    scenario = _Scenario("a3", "decode", 32, 1)
    bundle = _evaluate(scenario)
    target = sandbox / "explicit.html"
    written = export_html_workbench(bundle, target, lang="en")
    assert written == target
    assert 'data-kpi="step_span_ns"' in target.read_text(encoding="utf-8")

    cli_out = sandbox / "predict_out.txt"
    rc = main((*_cli_step_args("predict", scenario), "--out", str(cli_out), "--json"))
    captured = capfd.readouterr()
    payload = _result(captured.out, ExitCode.OK)["payload"]
    assert rc == ExitCode.OK and payload["schema"] == "mindie-sim.predict-step/2"
    assert cli_out.is_file() and cli_out.read_text(encoding="utf-8").strip()


@pytest.mark.tier1
def test_run_owned_cancellation_reaps_process_tree(sandbox: Path) -> None:
    def check(depth: int) -> None:
        root = sandbox / f"tree-{len(list(sandbox.glob('tree-*')))}"
        root.mkdir()
        paths = tuple(root / str(index) for index in range(depth + 1))
        cancellation = new_cancellation_token()
        deadline = Deadline.from_timeout(_STARTUP_S + _CLEANUP_S, cleanup_grace_s=0.1)
        search_path = os.pathsep.join(filter(None, (str(_REPO), os.environ.get("PYTHONPATH"))))
        spec = ProcessSpec(
            (_TREE_PYTHON, "-S", "-c", _OWNED_TREE, _OWNED_TREE, str(root), "0", str(depth)),
            deadline=deadline, cwd=root, env_overrides=(("PYTHONPATH", search_path),),
            cancel_token=cancellation,
        )
        signatures = ()
        try:
            with ThreadPoolExecutor(max_workers=1) as runner:
                pending = runner.submit(run_owned, spec)
                try:
                    ready = _wait_for(lambda: _ready_pids(paths), monotonic() + _STARTUP_S)
                    assert ready is not None and len(ready) == depth + 1, "Incomplete subprocess tree"
                    signatures = ready
                    started = monotonic()
                finally:
                    cancellation.cancel("owner cancelled after readiness probe")
                outcome = pending.result(timeout=_CLEANUP_S)
            assert outcome.pid == signatures[0].pid
            assert outcome.cancelled and not outcome.timed_out and not outcome.reportable
            assert outcome.outcome is OutcomeState.FAILED and outcome.exit_code != 0
            _assert_tree_stopped(signatures, started)
        finally:
            _kill_survivors(signatures)

    for_all(
        lambda rng: rng.randint(1, 3), check, examples=12,
        name="run_owned_cancellation_reaps_process_tree", shrink=lambda depth: (1,) if depth > 1 else (),
    )


class _HtmlWorkbenchParser:
    """Minimal stdlib parser extracting data-kpi badges and JSON payload from workbench HTML."""

    def __init__(self, source: str) -> None:
        from html.parser import HTMLParser

        kpis: dict[str, str] = {}
        payload_chunks: list[str] = []

        class _Parser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self._active_kpi: str | None = None
                self._kpi_buf: list[str] = []
                self._in_payload = False

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr_map = dict(attrs)
                if "data-kpi" in attr_map and attr_map["data-kpi"]:
                    self._active_kpi = attr_map["data-kpi"]
                    self._kpi_buf = []
                if tag == "script" and ("id", "workbench-data") in attrs:
                    self._in_payload = True

            def handle_endtag(self, tag: str) -> None:
                if tag == "strong" and self._active_kpi is not None:
                    kpis[self._active_kpi] = "".join(self._kpi_buf).strip()
                    self._active_kpi = None
                if tag == "script" and self._in_payload:
                    self._in_payload = False

            def handle_data(self, data: str) -> None:
                if self._active_kpi is not None and self.get_starttag_text() == "<strong>":
                    self._kpi_buf.append(data)
                if self._in_payload:
                    payload_chunks.append(data)

        _Parser().feed(source)
        self.kpis = kpis
        self.payload = "".join(payload_chunks).strip()


@pytest.mark.tier1
def test_bilingual_xlsx_and_html_preserve_sealed_numeric_results(sandbox: Path) -> None:
    from mindie_agent.sim.export.html_report import export_html_workbench
    from mindie_agent.sim.export.public_view import require_step_kpis
    from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
    from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS
    from mindie_agent.sim.schema.step import NS_PER_MS

    def check(scenario: _Scenario) -> None:
        bundle = _evaluate(scenario)
        base = sandbox / "report.xlsx"
        receipt = export_bilingual_workbooks(bundle, base)
        english, chinese = sandbox / "report_en.xlsx", sandbox / "report_zh.xlsx"
        assert {Path(artifact.path) for artifact in receipt.artifacts} == {base, english, chinese}
        assert base.read_bytes() == english.read_bytes()

        formula_maps = []
        for path in (english, chinese):
            with ZipFile(path) as workbook:
                formula_maps.append(_verify_workbook(workbook, bundle))
        assert any(formulas for formulas in formula_maps[0].values())
        assert formula_maps[0] == formula_maps[1]

        html_views = []
        for locale in ("en", "zh"):
            target = sandbox / f"report_{locale}.html"
            source = export_html_workbench(bundle, target, lang=locale).read_text(encoding="utf-8")
            assert f'<html lang="{locale}">' in source
            for banned in BANNED_ZH_TECH_TRANSLATIONS:
                assert banned not in source, f"Banned translation {banned!r} in {locale} HTML"
            html_views.append(_HtmlWorkbenchParser(source))
        first, second = html_views
        assert first.kpis == second.kpis
        kpi = require_step_kpis(bundle)
        expected = {
            "step_span_ns": Decimal(kpi.step_span_ns) / Decimal(NS_PER_MS),
            "tpot_tail_ctx_ms": kpi.tpot_tail_ctx_ms,
            "goodput_tps_per_allocated_die": kpi.goodput_tps_per_allocated_die,
            "cube_mfu_pct": kpi.cube_mfu_pct,
            "vec_mfu_pct": kpi.vec_mfu_pct,
            "hbm_mbu_pct": kpi.hbm_mbu_pct,
        }
        assert first.kpis.keys() == expected.keys()
        for field, raw in expected.items():
            value = raw if isinstance(raw, Decimal) else raw.value if raw.status == "present" else None
            precision = 4 if field.endswith("_pct") else 6
            assert first.kpis[field] == "—" if value is None else (
                Decimal(first.kpis[field]) == Decimal(f"{value:.{precision}f}")
            ), field
        payload = json.loads(first.payload)
        assert payload == json.loads(second.payload)
        assert payload["step_conservation_err_ns"] == kpi.step_conservation_err_ns == 0
        assert payload["labels"]["en"]["workbench"] != payload["labels"]["zh"]["workbench"]

    for_all(
        lambda rng: replace(
            _scenario(rng), phase="decode", context=rng.choice((32, 96, 192)), sequences=rng.choice((2, 5)),
        ), check,
        examples=12, name="bilingual_xlsx_and_html_preserve_sealed_numeric_results",
        shrink=lambda sample: (case for case in _shrink_scenario(sample) if case.sequences >= 2),
    )


@pytest.mark.tier1
def test_cli_preflight_stops_before_solver_dispatch(
    sandbox: Path, capfd: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.sim import runtime_advisor
    from mindie_agent.sim.cli import main

    def check(devices: int) -> None:
        # 1. Preflight admission rejects large unaccelerated candidate sweeps before dispatch.
        preflight = runtime_advisor.evaluate_preflight_admission(
            "sweep",
            telemetry=_Host(16.0, 4.0, 2).telemetry(),
            candidate_count=devices * 8,
            c11_active=False,
            safe_workers=1,
        )
        _assert_admission_receipt(preflight, expected_ok=False)

        # 2. Clean-sheet CLI sweep honors tight --budget-s and stops with DOMAIN_GATE_3 without writing --out.
        path = sandbox / "rejected.json"
        rc = main((
            "sweep", "--model", "qwen3-8b", "--hardware", "Ascend910_9362",
            "--tp-grid", "1,2", "--batch-grid", "1,2,4,8", "--quant-grid", "bf16,w8a8",
            "--layers", "1", "--cann-version", "9.3", "--admission-tier", "structural_probe",
            "--budget-s", "0.000001", "--output", str(path), "--stdout-only", "--json",
        ))
        captured = capfd.readouterr()
        response = _result(captured.out, ExitCode.DOMAIN_GATE_3)
        assert rc == ExitCode.DOMAIN_GATE_3
        assert response["error_code"] == "SIM_BUDGET_EXHAUSTED"
        assert not path.exists()

    for_all(
        lambda rng: rng.choice((8, 16, 24, 32, 48, 64)), check,
        examples=6, name="cli_preflight_stops_before_solver_dispatch", shrink=lambda _: (),
    )


@pytest.mark.tier1
def test_perfetto_trace_preserves_kernel_clocks_and_physical_floor(sandbox: Path) -> None:
    from mindie_agent.sim.export.public_view import require_step_kpis
    from mindie_agent.sim.export.trace_exporter import export_msprof_trace
    from mindie_agent.sim.reporting import prepare_msprof_trace

    def check(sample: tuple[_Scenario, bool, bool, bool]) -> None:
        scenario, pipes, counters, overlap = sample
        bundle = _evaluate(scenario, include_submission=True)
        kpi = require_step_kpis(bundle)
        path = sandbox / "trace_view.json"
        projection = prepare_msprof_trace(
            bundle,
            include_pipe_lanes=pipes,
            include_counters=counters,
            include_overlap=overlap,
        )
        receipt = export_msprof_trace(projection, path)
        data = path.read_bytes()
        document = json.loads(data)
        # Trace Event Format accepts a bare event array as well as a traceEvents object.
        events = document["traceEvents"] if isinstance(document, dict) else document
        assert isinstance(events, list) and events
        assert receipt.total_events == len(events) and receipt.bytes_written == len(data)
        assert receipt.graph_id == bundle.graph_id

        phases = Counter()
        lane_times = defaultdict(list)
        thread_names = set()
        flows = defaultdict(dict)
        tasks = []
        for event in events:
            assert isinstance(event, dict) and isinstance(event["args"], dict)
            assert isinstance(event["name"], str) and event["name"].strip()
            phase = event["ph"]
            assert phase in {"M", "X", "i", "s", "f", "C"}
            phases[phase] += 1
            lane = (event["pid"], event["tid"])
            assert all(type(identifier) is int and identifier >= 0 for identifier in lane)
            if "ts" in event or phase != "M":
                assert _nonnegative_finite(event["ts"])
            if "dur" in event or phase == "X":
                assert _nonnegative_finite(event["dur"])
            if phase == "M":
                if event["name"] == "thread_name":
                    assert lane not in thread_names and event["args"]["name"].strip()
                    thread_names.add(lane)
                continue
            if phase == "i":
                assert event["s"] in {"t", "p", "g"}
            if phase in {"s", "f"}:
                flow = flows[event["id"]]
                assert phase not in flow
                flow[phase] = event
            lane_times[(*lane, event.get("cat", ""), phase)].append(event["ts"])
            if "Task Id" in event["args"]:
                tasks.append(event)

        assert {(pid, tid) for pid, tid, _, _ in lane_times} == thread_names
        for lane, timestamps in lane_times.items():
            assert timestamps == sorted(timestamps), f"Timestamp went backwards on {lane}"
        assert (phases["s"], phases["f"]) == (receipt.flow_pairs, receipt.flow_pairs)
        assert phases["M"] == receipt.metadata_events and phases["X"] == receipt.complete_events
        assert phases["C"] == receipt.counter_events
        assert (receipt.counter_events > 0) is counters
        for flow in flows.values():
            assert flow.keys() == {"s", "f"}
            assert flow["s"]["name"] == flow["f"]["name"] and flow["s"]["ts"] <= flow["f"]["ts"]
            assert flow["f"]["bp"] == "e"

        [metadata] = [event for event in events if event["name"] == "mindie_sim_run_metadata"]
        assert metadata["ph"] == "M" and metadata["args"]["clock_domain"] == "simulated_monotonic"
        assert metadata["args"]["step_span_ns"] == kpi.step_span_ns
        floor = metadata["args"]["step_l_star_ns"]
        assert type(floor) is int and 0 < floor == kpi.step_l_star_ns <= kpi.step_span_ns

        origin_kernels = {op.ascend_kernel for op in bundle.operators}
        abi_kernels = {op.ascend_kernel for op in bundle.operators if op.abi_invocation is not None}
        assert tasks and abi_kernels
        assert [event["args"]["Task Id"] for event in tasks] == list(range(1, len(tasks) + 1))
        emitted_kernels = set()
        for event in tasks:
            args = event["args"]
            kernel = args["Ascend Kernel"]
            assert event["ph"] == "X" and kernel and kernel in origin_kernels
            assert kernel.lower() not in {"unknown", "placeholder", "unresolved", "kernel", "n/a"}
            assert event["name"] == kernel or event["name"].startswith(f"{kernel} [")
            emitted_kernels.add(kernel)
            predicted = args["Sim Pred (us)"]
            assert _nonnegative_finite(predicted)
            assert abs(event["dur"] - predicted) <= 0.001000001
            assert _nonnegative_finite(args["L* Physical Lower Bound (us)"])
            assert math.isclose(
                args["Gap vs L* (us)"], predicted - args["L* Physical Lower Bound (us)"],
                abs_tol=0.001000001,
            )
        assert abi_kernels <= emitted_kernels
        assert any(event["args"]["L* Physical Lower Bound (us)"] > 0 for event in tasks)

    for_all(
        lambda rng: (_scenario(rng), rng.choice((False, True)), rng.choice((False, True)), rng.choice((False, True))),
        check, examples=12, name="perfetto_trace_preserves_kernel_clocks_and_physical_floor",
        shrink=lambda sample: ((scenario, *sample[1:]) for scenario in _shrink_scenario(sample[0])),
    )
