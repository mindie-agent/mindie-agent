# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical units, locale labels, and artifact receipts."""
from __future__ import annotations

import sys
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.ir.types import ArtifactRetentionClass as ArtifactRetentionClass
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, ScalarMetric, Slot, metric_v1_value
from mindie_agent.sim.schema.overrides import Override

BANNED_ZH_TECH_TRANSLATIONS = (
    "预填充", "解码", "融合算子边界", "算力利用率", "显存带宽利用率", "带宽利用率",
    "张量并行", "专家并行", "流水线并行", "上下文并行", "序列并行", "投机解码",
    "前缀缓存", "分块预填充", "静态图", "访存受限", "计算受限", "通信受限",
    "GPU Memory Utilization", "首字延迟", "每 token 延迟", "整图捕获", "分段图",
    "算力受限", "内存受限", "张量切分", "流水并行",
)

_TECH_LABELS = (
    "Prefill", "Decode", "TTFT", "TPOT", "ITL", "MFU", "MBU", "HBM", "L2", "L1", "UB",
    "L0A", "L0B", "L0C", "Fixpipe", "MTE2", "MTE1", "MTE3", "Cube", "Vector",
    "AICPU", "SDMA", "HCCS", "RDMA", "RoCE", "FRACTAL_NZ", "ND", "ACLGraph",
    "Piecewise", "FlashComm1", "DBO", "EPLB", "MC2", "Local-TP", "Sequence Parallel",
    "Prefix Caching", "Chunked Prefill", "MTP", "EAGLE3", "W4A4_FLATQUANT_DYNAMIC",
    "MXFP8", "MXFP4", "HiF8", "PD Disaggregation", "xPyD", "L*", "Bound", "Step Latency",
)
_TECH_LABELS_BY_KEY = {term.lower().replace(" ", "_"): term for term in _TECH_LABELS}
EXPORT_LABELS_EN = MappingProxyType({
    **_TECH_LABELS_BY_KEY,
    "new_fused_kernel": "New Fused Kernel",
    "tune_existing_kernel": "Tune Existing Kernel",
    "at_physical_floor": "At Physical Floor",
})
EXPORT_LABELS_ZH = MappingProxyType({
    **_TECH_LABELS_BY_KEY,
    "new_fused_kernel": "需新开发融合内核",
    "tune_existing_kernel": "调优现有内核",
    "at_physical_floor": "已达到物理下界",
})

EXPOSED_BUCKET_MAP = MappingProxyType({
    "cube": "cube",
    "vector": "vector",
    "simt": "vector",
    "hbm_read": "hbm",
    "hbm_write": "hbm",
    "hbm": "hbm",
    "link": "comm",
    "sio": "comm",
    "hccs": "comm",
    "hccs_sw": "comm",
    "ub_k8": "comm",
    "roce": "comm",
    "ub_superpod": "comm",
    "aicpu": "aicpu",
    "h2d": "host_bubble",
    "d2h": "host_bubble",
    "host": "host_bubble",
    "launch": "host_bubble",
    "stars": "host_bubble",
})
# Idle/wait time is separate from all six exposed buckets. Masked work is excluded.
OVERLAP_EXPOSED_EPS_MS = 1e-6

PHASE_WIDE_MODULES: tuple[str, ...] = (
    "mindie_agent.sim.schema.step",
    "mindie_agent.sim.schema.bench_matrix",
    "mindie_agent.sim.schema.report",
    "mindie_agent.sim.ir.sla_ramp",
    "mindie_agent.sim.export.bundle",
    "mindie_agent.sim.cli.delegated_schema",
    "mindie_agent.sim.cli.report_arguments",
    "mindie_agent.sim.cli.export",
    "mindie_agent.sim.public.structure",
    "mindie_agent.sim.public.reporting",
    "mindie_agent.sim.hub.evaluator",
    "mindie_agent.sim.export.xlsx_summary",
    "mindie_agent.sim.export.xlsx_ramp",
    "mindie_agent.sim.export.html_report",
    "mindie_agent.sim.export.agent_brief",
    "mindie_agent.sim.export.matrix_writer",
)

UnifiedExitCode = Literal[0, 1, 2, 3, 4, 10, 11, 130]
ArtifactRole = Literal[
    "xlsx_en", "xlsx_zh", "xlsx_compat", "html_workbench", "trace_view",
    "non_kernel_ledger_json", "agent_brief", "report_json", "serving_plan_json",
    "launch_prefill", "launch_decode", "launch_proxy", "launch_colocated",
    "prefill_role_json", "decode_role_json", "handoff_json",
    "artifact_manifest",
]
AtomicityScope = Literal["generation_atomic", "per_file_only", "stdout_only_unmaterialized"]
TraceFormat = Literal["msprof", "perfetto"]


def ns_to_ms_exact(ns: int) -> float:
    return ns / 1_000_000.0


def ns_to_us_exact(ns: int) -> float:
    return ns / 1_000.0


def label(key: str, lang: Literal["en", "zh"]) -> str:
    return (EXPORT_LABELS_EN if lang == "en" else EXPORT_LABELS_ZH)[key]


@dataclass(frozen=True, slots=True)
class ArtifactDescriptor:
    role: ArtifactRole
    lang: Literal["en", "zh", "neutral", "bilingual_toggle"]
    path: str
    rel_path: str
    artifact_id: str
    schema: str
    bytes_written: int
    sha256: str
    retention_class: ArtifactRetentionClass = "user_deliverable_immutable"
    alias_of: str = ""


@dataclass(frozen=True, slots=True)
class ArtifactSetReceipt:
    schema: Literal["mindie-sim.artifact-set/1"] = "mindie-sim.artifact-set/1"
    run_id: str = ""
    generation_dir: str = ""
    manifest_pointer_path: str | Path = ""
    atomicity_scope: AtomicityScope = "generation_atomic"
    status: Literal["pending", "published", "partial", "failed"] = "published"
    data_manifest_sha256: str = ""
    envelope_bytes: int = 0
    spill_threshold_bytes: int = 16384
    artifacts: tuple[ArtifactDescriptor, ...] = ()
    failed_roles: tuple[str, ...] = ()
    receipt_unconfirmed: bool = False
    warnings: tuple[str, ...] = ()
    destinations: tuple[tuple[ArtifactRole, Path], ...] = ()

    @property
    def out_dir(self) -> Slot[Path]:
        return Slot.of(Path(self.manifest_pointer_path).parent) if self.manifest_pointer_path else EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class HbmCapacityFailure:
    role: str
    rank: Slot[int]
    stage: int
    installed_hbm_bytes: int
    usable_hbm_bytes: int
    resident_hbm_bytes: int
    load_peak_hbm_bytes: int

    def to_dict(self) -> JsonObject:
        return {
            "role": self.role, "rank": self.rank.value if self.rank.present else JsonNull.NULL, "stage": self.stage,
            "installed_hbm_bytes": self.installed_hbm_bytes, "usable_hbm_bytes": self.usable_hbm_bytes,
            "resident_hbm_bytes": self.resident_hbm_bytes, "load_peak_hbm_bytes": self.load_peak_hbm_bytes,
        }


@dataclass(frozen=True, slots=True)
class ServingDeliveryReceipt:
    role: str
    service_window_ns: int
    service_window_scope: str
    allocated_dies: int
    used_dies: int
    input_tps: ScalarMetric
    serving_output_tps_per_die: ScalarMetric
    passing_output_tps_per_allocated_die: ScalarMetric
    hbm_feasible: bool
    sla_verdict: str
    capacity_failures: tuple[HbmCapacityFailure, ...] = ()

    def to_dict(self) -> JsonObject:
        return {
            "role": self.role, "service_window_ns": self.service_window_ns,
            "service_window_scope": self.service_window_scope,
            "allocated_dies": self.allocated_dies, "used_dies": self.used_dies,
            "input_tps": metric_v1_value(self.input_tps),
            "serving_output_tps_per_die": metric_v1_value(self.serving_output_tps_per_die),
            "passing_output_tps_per_allocated_die": metric_v1_value(self.passing_output_tps_per_allocated_die),
            "hbm_feasible": self.hbm_feasible, "sla_verdict": self.sla_verdict,
            "capacity_failures": [failure.to_dict() for failure in self.capacity_failures],
        }


def resolve_dual_output_paths(
    out: Path, lang: Literal["en", "zh", "both"] = "both",
) -> tuple[tuple[ArtifactRole, Path], ...]:
    if lang == "en":
        return (("xlsx_en", out),)
    if lang == "zh":
        return (("xlsx_zh", out),)
    return (
        ("xlsx_en", out.with_name(f"{out.stem}_en{out.suffix}")),
        ("xlsx_zh", out.with_name(f"{out.stem}_zh{out.suffix}")),
        ("xlsx_compat", out),
    )


def _case_insensitive(ancestor: Path, device: int) -> bool:
    for entry in (ancestor, *ancestor.parents):
        flipped = entry.name.swapcase()
        if flipped == entry.name:
            continue
        stat = entry.stat()
        if stat.st_dev != device:
            break
        try:
            probe = entry.with_name(flipped).stat()
        except FileNotFoundError:
            return False
        return (stat.st_dev, stat.st_ino) == (probe.st_dev, probe.st_ino)
    return sys.platform in {"darwin", "win32"}


def _path_identity(path: Path, case_modes: dict[int, bool]) -> tuple[Slot[tuple[int, int]], tuple[int, str]]:
    canonical = path.resolve()
    ancestor = canonical
    inode: Slot[tuple[int, int]] = EMPTY_SLOT
    while True:
        try:
            stat = ancestor.stat()
        except FileNotFoundError:
            ancestor = ancestor.parent
            continue
        if ancestor == canonical:
            inode = Slot.of((stat.st_dev, stat.st_ino))
        break
    device = stat.st_dev
    if device not in case_modes:
        case_modes[device] = _case_insensitive(ancestor, device)
    name = str(canonical)
    if case_modes[device]:
        name = unicodedata.normalize("NFC", name).casefold()
    return inode, (device, name)


def plan_artifact_set(
    destinations: Mapping[ArtifactRole, str | Path],
    *,
    out_dir: Override[str | Path] = Override(),
) -> ArtifactSetReceipt:
    """Check destination collisions and filesystem boundaries without writing files."""
    planned = tuple((role, Path(path).absolute()) for role, path in sorted(destinations.items()))
    directory = Path(out_dir.value).absolute() if out_dir.specified else None
    pointer = directory / "latest_manifest.json" if directory is not None else ""
    paths = tuple(path for _, path in planned)
    if isinstance(pointer, Path):
        paths += (pointer,)

    case_modes: dict[int, bool] = {}
    inodes: set[tuple[int, int]] = set()
    names: set[tuple[int, str]] = set()
    for path in paths:
        inode, name = _path_identity(path, case_modes)
        if name in names or (inode.present and inode.value in inodes):
            raise ValueError(f"ARTIFACT_PATH_COLLISION:{path.name}")
        names.add(name)
        if inode.present:
            inodes.add(inode.value)

    if directory is not None:
        _, generation = _path_identity(directory / ".runs", case_modes)
        if any(device != generation[0] for device, _ in names):
            raise ValueError("ARTIFACT_CROSS_FILESYSTEM")
        scope: AtomicityScope = "generation_atomic"
    elif planned:
        scope = "per_file_only"
    else:
        scope = "stdout_only_unmaterialized"
    return ArtifactSetReceipt(
        destinations=planned, atomicity_scope=scope, manifest_pointer_path=pointer, status="pending",
    )
