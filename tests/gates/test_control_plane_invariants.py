# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Control-plane architectural invariant gates for MindIE-Agent v0.2.0.

Enforces:
1. Zero `torch` / `torch_npu` top-level imports anywhere in `src/mindie_agent/**`.
2. CLI `--version` cold start median <25 ms (<50 ms on Windows) and peak RSS <18 MiB
   (<22 MiB on Windows) over 10 real subprocess runs.
3. `mindie_agent.core` acyclic internal import DAG and zero upward imports into any non-core subsystem.
4. Whole-package module & subsystem import DAG acyclicity.
5. Manual-only `skills/mindie-swarm/SKILL.md` presence, frontmatter validity, and concise line budget.
"""

from __future__ import annotations

import ast
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import yaml
from tests.gates.isolated_python import cold_commands

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "mindie_agent"
FORBIDDEN_DEVICE_MODULES: frozenset[str] = frozenset({"torch", "torch_npu"})


def _module_name_for_path(py_path: Path) -> str:
    rel = py_path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_top_level_imported_roots(py_path: Path) -> list[tuple[int, str]]:
    """Return `(lineno, top_module_name)` for top-level imports in a Python file."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name.split(".", 1)[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".", 1)[0]))
    return found


def _extract_mindie_imports(py_path: Path, current_module: str) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imports: set[str] = set()
    is_pkg = py_path.name == "__init__.py"
    pkg_parts = current_module.split(".") if is_pkg else current_module.split(".")[:-1]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mindie_agent" or alias.name.startswith("mindie_agent."):
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                target = ".".join((*base_parts, node.module)) if node.module else ".".join(base_parts)
                if target == "mindie_agent" or target.startswith("mindie_agent."):
                    imports.add(target)
            elif node.module and (
                node.module == "mindie_agent" or node.module.startswith("mindie_agent.")
            ):
                imports.add(node.module)
    return imports


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    color: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        color[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            state = color.get(nxt, 0)
            if state == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if state == 0:
                found = dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        color[node] = 2
        return None

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            found = dfs(node)
            if found is not None:
                return found
    return None


@pytest.mark.tier0
def test_zero_top_level_torch_or_torch_npu_imports_in_src() -> None:
    violations: list[str] = []
    for py_path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        for lineno, root_mod in _extract_top_level_imported_roots(py_path):
            if root_mod in FORBIDDEN_DEVICE_MODULES:
                violations.append(f"{rel}:{lineno}: forbidden top-level import of {root_mod!r}")
    assert not violations, "Control-plane torch/torch_npu violation:\n" + "\n".join(violations)


@pytest.mark.tier0
def test_core_acyclic_and_zero_upward_dependencies() -> None:
    py_files = sorted(p for p in PKG_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    known_modules = {_module_name_for_path(p): p for p in py_files}
    core_graph: dict[str, set[str]] = defaultdict(set)
    all_module_graph: dict[str, set[str]] = defaultdict(set)
    subsystem_graph: dict[str, set[str]] = defaultdict(set)
    upward_violations: list[str] = []

    for mod_name, py_path in known_modules.items():
        imports = _extract_mindie_imports(py_path, mod_name)
        parts = mod_name.split(".")
        src_sub = parts[1] if len(parts) >= 2 else ""

        for imp in imports:
            imp_parts = imp.split(".")
            dst_sub = imp_parts[1] if len(imp_parts) >= 2 else ""

            if src_sub == "core" and dst_sub not in ("", "core"):
                upward_violations.append(f"{mod_name} -> {imp}")

            if imp in known_modules and imp != mod_name:
                all_module_graph[mod_name].add(imp)
                if src_sub == "core" and dst_sub == "core":
                    core_graph[mod_name].add(imp)
            if src_sub and dst_sub and dst_sub != src_sub:
                subsystem_graph[src_sub].add(dst_sub)

    assert not upward_violations, "core upward imports detected:\n" + "\n".join(upward_violations)
    core_cycle = _find_cycle(core_graph)
    assert core_cycle is None, f"core internal import cycle: {' -> '.join(core_cycle)}"
    mod_cycle = _find_cycle(all_module_graph)
    assert mod_cycle is None, f"module import cycle: {' -> '.join(mod_cycle)}"
    sub_cycle = _find_cycle(subsystem_graph)
    assert sub_cycle is None, f"subsystem import cycle: {' -> '.join(sub_cycle)}"


@pytest.mark.tier1
def test_control_plane_cli_cold_start_and_rss_invariant() -> None:
    script = """
import sys
from time import perf_counter_ns
from mindie_agent.cli import main

rc = main(['--version'])
version_finished_ns = perf_counter_ns()
assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules

if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ('cb', wintypes.DWORD),
            ('PageFaultCount', wintypes.DWORD),
            ('PeakWorkingSetSize', ctypes.c_size_t),
            ('WorkingSetSize', ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
            ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
            ('PagefileUsage', ctypes.c_size_t),
            ('PeakPagefileUsage', ctypes.c_size_t),
        ]

    current_process = ctypes.WinDLL('kernel32').GetCurrentProcess
    current_process.argtypes = ()
    current_process.restype = wintypes.HANDLE
    memory_info = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCounters(cb=ctypes.sizeof(ProcessMemoryCounters))
    if not memory_info(current_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    peak_bytes = counters.PeakWorkingSetSize
elif sys.platform.startswith('linux'):
    with open('/proc/self/status', encoding='ascii') as status:
        peak_bytes = next(int(line.split()[1]) * 1024 for line in status if line.startswith('VmHWM:'))
else:
    import resource

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = max_rss if sys.platform == 'darwin' else max_rss * 1024

print(version_finished_ns, peak_bytes, file=sys.stderr)
raise SystemExit(rc)
"""
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    # Launch the same Python runtime directly, without the Windows venv redirector.
    python = sys._base_executable
    # Exclude machine-wide site hooks installed by training frameworks.
    commands = ((python, "-S", "-B", "-c", script),) * 10
    for sample in cold_commands(commands, timeout_s=2.0):
        assert sample.exit_code == 0, sample.stderr
        assert sample.stdout.strip() == "mindie-agent 0.2.0"
        # perf_counter uses the same clock in both processes. Measure through
        # version dispatch, before the child loads any RSS measurement code.
        version_finished_ns, peak_bytes = map(int, sample.stderr.split())
        assert version_finished_ns > sample.start_ns
        times_ms.append((version_finished_ns - sample.start_ns) / 1_000_000)
        assert peak_bytes > 0, "Peak RSS must be an OS measurement"
        rss_mibs.append(peak_bytes / (1024 * 1024))

    median_ms = statistics.median(times_ms)
    max_rss_mib = max(rss_mibs)
    latency_budget = 50.0 if sys.platform == "win32" else 25.0
    rss_budget = 22.0 if sys.platform == "win32" else 18.0
    assert median_ms < latency_budget, f"median {median_ms:.2f}ms >= {latency_budget}ms"
    assert max_rss_mib < rss_budget, f"peak RSS {max_rss_mib:.2f} MiB >= {rss_budget} MiB"


@pytest.mark.tier0
def test_mindie_swarm_manual_skill_contract() -> None:
    from mindie_agent.cli.guide import GUIDE_TOPICS, load_guide

    skill_path = REPO_ROOT / "skills" / "mindie-swarm" / "SKILL.md"
    assert skill_path.is_file(), "skills/mindie-swarm/SKILL.md must exist"
    assert not (REPO_ROOT / "skills" / "mindie-optimize").exists()
    assert not (REPO_ROOT / "skills" / "mindie-workflows").exists()
    text = skill_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 120, f"Manual swarm skill too long ({len(lines)} lines > 120)"
    assert text.startswith("---\n"), "SKILL.md must begin with YAML frontmatter"
    _, frontmatter_raw, body = text.split("---\n", 2)
    meta = yaml.safe_load(frontmatter_raw)
    assert meta["name"] == "mindie-swarm"
    assert isinstance(meta["description"], str) and len(meta["description"]) > 20
    assert "Manual-invocation only" in meta["description"]
    assert "HCCL" not in meta["description"] and "CANN" not in meta["description"]
    for anchor in (
        "Coordinator",
        "mindie-agent guide show",
        "work/BOARD.md",
        "asynchronous wait",
        "mindie-agent lease",
        "M_fit",
    ):
        assert anchor in body, f"SKILL.md missing required anchor {anchor!r}"
    assert "wait_agent" not in body and "spawn_teammate" not in body
    # Detailed tool commands stay progressively loaded via `mindie-agent guide`.
    for topic, _ in GUIDE_TOPICS:
        content = load_guide(topic)
        assert len(content.splitlines()) >= 10, f"Guide {topic!r} unexpectedly empty"
    assert "workflows" not in dict(GUIDE_TOPICS)
    with pytest.raises(ValueError, match="Unknown guide topic 'workflows'"):
        load_guide("workflows")
    assert "kb_query" in load_guide("model")
    assert "mindie-agent sim ceiling" in load_guide("model")
    assert "mindie-agent profiler inventory" in load_guide("profile")
    assert "work/BOTTLENECKS.md" in load_guide("bootstrap")
    assert "mindie-agent sim ceiling" in body
    assert "https://gitcode.com/cann/ops-transformer.git" in load_guide("stack")
    assert "https://gitcode.com/cann/hccl.git" in load_guide("stack")
    assert "https://gitcode.com/Ascend/AscendNPU-IR.git" in load_guide("stack")
    from mindie_agent.workflows.cli import WorkflowType

    assert tuple(w.value for w in WorkflowType) == ("calibrate-stack",)
