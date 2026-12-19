# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Small, independently constructed ELF, ABI, ledger and profiler wire fixtures.

The ET_EXEC fixtures contain data markers in lieu of executable instructions. Only
the live hardware test uses actual linked machine code from the target compiler.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BuildArtifact,
    BuildManifest,
    BuildMode,
    BuildPurpose,
    CapturedTask,
    DeviceLoad,
    DevicePlan,
    Dispatch,
    DispatchLog,
    ExpectedInvocation,
    FieldKind,
    InvocationKey,
    LoadLog,
    Parameter,
    ParameterABI,
    Role,
    TraceSource,
    Worker,
)

ABI = ParameterABI((
    Parameter("input", FieldKind.POINTER, 0, 8, 8),
    Parameter("output", FieldKind.POINTER, 8, 8, 8),
    Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
), 24, 8)
MIX = (".ascend.meta.probe_mix_aic", ".ascend.meta.probe_mix_aiv")
SOURCE = hashlib.sha256(b"probe source").hexdigest()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def physics(run_id: str = "candidate") -> dict:
    return {
        "schema": "mindie-kernel-physics/1", "source_sha256": SOURCE, "run": run_id,
        "regions": [{
            "region": "probe", "bucket": 96, "phase": "decode", "role": "main",
            "scorecard": {
                "l_star_us": 6, "cube_floor_us": 6, "hbm_floor_us": 4, "fixpipe_floor_us": 0,
                "vector_floor_us": 2, "total_flops": 6000, "compulsory_hbm_bytes": 400,
                "ridge_point_flops_per_byte": 10, "regime": "launch_bound", "measured_us": 8,
                "projected_us": 7,
            },
            "stage_timings_us": [{"name": "cube", "stage_us": 7}, {"name": "vector", "stage_us": 6}],
            "global_barrier_count": 1, "total_measured_us": 8,
            "microkernel": {"kind": "cube", "floor_us": 5, "measured_us": 6, "benchmark_id": "gemm-96"},
            "schedules": [
                {"schedule_id": "ub", "strategy_kind": "triplet_ub_resident", "predicted_l_star_us": 6,
                 "predicted_projected_us": 7, "predicted_overlap_ratio": 0.4, "status": "selected",
                 "reason": "retain tiles through epilogue"},
                {"schedule_id": "queue", "strategy_kind": "persistent_work_stealing", "predicted_l_star_us": 6,
                 "predicted_projected_us": 8, "predicted_overlap_ratio": 0.3, "status": "benchmarked_loser",
                 "reason": "queue overhead"},
            ],
        }],
    }


def elf(
    tag: int = 11, *, metadata: tuple[str, ...] = MIX, typ: int = 2, machine: int = 0x1029,
) -> bytes:
    """ELF64 with one code range, string table and zero or more argument notes."""
    desc = struct.pack("<HHIII", 0x10, 12, 3, 24, 0)
    for i in range(3):
        desc += struct.pack("<HHIIIIHHIIII", 0x11, 36, 0, i, i * 8, 8, 8, 2 if i < 2 else 1, 0, 0, 0, 0)
    programs = 0 if typ == 1 else (2 if typ == 3 else 1)
    start = 64 + 56 * programs
    content = bytearray(start)
    sections = [bytes(64)]
    names = bytearray(b"\0")
    for label, data, kind, flags in [
        (".text", struct.pack("<Q", tag), 1, 6),
        *((m, desc, 7, 0) for m in metadata),
        (".shstrtab", None, 3, 0),
    ]:
        index = len(names)
        names.extend(label.encode() + b"\0")
        data = names if data is None else data
        sections.append(struct.pack("<IIQQQQIIQQ", index, kind, flags, 0, len(content), len(data), 0, 0, 1, 0))
        content.extend(data)
    content.extend(bytes(-len(content) % 8))
    struct.pack_into("<16sHHIQQQIHHHHHH", content, 0, b"\x7fELF\2\1\1", typ, machine, 1, 0,
                     64 if programs else 0, len(content), 0, 64, 56, programs, 64, len(sections), len(sections) - 1)
    if programs:
        struct.pack_into("<IIQQQQQQ", content, 64, 1, 5, start, 0, 0, 8, 8, 8)
    if programs == 2:
        struct.pack_into("<IIQQQQQQ", content, 120, 2, 4, start, 0, 0, 8, 8, 8)
    return bytes(content) + b"".join(sections)


def artifact(tag: int = 11) -> BuildArtifact:
    return BuildArtifact(
        digest(f"build-{tag}".encode()),
        digest(elf(tag)),
        ("probe",),
        ABI,
        BuildMode.RELEASE,
        purpose=BuildPurpose.RELEASE,
    )


@dataclass(frozen=True, slots=True)
class Run:
    plan: DevicePlan
    manifest: BuildManifest
    loads: LoadLog
    log: DispatchLog
    csv: bytes

    def write(self, folder: Path, *, include_physics: bool = False) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        for name, item in (
            ("plan", self.plan), ("build", self.manifest), ("loads", self.loads), ("dispatch", self.log),
        ):
            (folder / f"{name}.json").write_bytes(KERNEL_CODEC.dumps(item))
        for tag in (11, 18):
            (folder / f"{tag}.elf").write_bytes(elf(tag))
        (folder / "op_summary.csv").write_bytes(self.csv)
        if include_physics:
            (folder / "physics.json").write_text(json.dumps(physics(self.plan.expected[0].key.worker.run)))
        return folder


def run(run_id: str = "candidate", source: str = SOURCE, *, replica: str = "replica-a", tick: int = 0) -> Run:
    worker = Worker(run_id, replica, "incarnation-1", 1, "ctx-2", 0)
    a, b = artifact(11), artifact(18)
    expected, loads, captures, windows = [], [], [], []
    lines = ["Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID"]
    for gen, build in enumerate((a, b, a), 1):
        start = tick + 10_000 * gen
        loads.append(DeviceLoad(worker, "probe", build.artifact_sha256, ABI.digest, gen, gen, 0, 0, start, start+9000))
        captures.append(CapturedTask(worker, gen, gen+20, 0, gen, gen, 3, 7))
        for i in range(2):
            # Each replay emits the same stream and task ID, including across captures.
            key = InvocationKey(worker, Role.MAIN, "decode", 96, 2*gen+i, 0, "probe", gen, 0)
            expected.append(ExpectedInvocation(key, build.build_key, "probe"))
            lo = start + 1000 + 3000 * i
            windows.append(Dispatch(key, gen, gen, 3, 7, lo, lo + 2000))
            lines.append(f"1,7,3,probe,MIX_AIC,{lo//1000}.023,1.125,{gen+20}")
    csv = ("\n".join(lines) + "\n").encode()
    return Run(DevicePlan(source, tuple(expected)), BuildManifest(source, (a, b)), LoadLog(tuple(loads)),
               DispatchLog(tuple(captures), tuple(windows), (TraceSource(worker, digest(csv)),)), csv)
