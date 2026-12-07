# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run the emitted fabric probe in private subprocess workspaces."""

from __future__ import annotations

import json
import sys
import threading as threading  # Existing lifecycle tests inspect the worker factory.
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench.fabric_probe import emit_fabric_probe_script
from temp_workspaces import make_temp_workspace, release_temp_workspace


@dataclass(frozen=True)
class ProbeRun:
    errors: dict[int, str]


def run_torchrun(script, *args, ranks, timeout):
    """Use torchrun's standalone TCP rendezvous and bounded process ownership."""
    scratch = script.parent / "runtime-tmp"
    scratch.mkdir()
    return run_owned(ProcessSpec(
        (sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nnodes=1", f"--nproc-per-node={ranks}", str(script), *args),
        Deadline.from_timeout(timeout),
        cwd=script.parent,
        env_overrides=(("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"), ("TMPDIR", str(scratch))),
    ))


def run_ranks(plan, *, live=False, timeout=30.0):
    """Return launch diagnostics, per-rank exit codes and receipts, and the workspace.

    The caller owns the returned workspace. By default each rank checks the
    emitted CLI with --dry-run. Live runs launch the full HCCL probe.
    """
    workspace = make_temp_workspace("fabric-probe-")
    complete = False
    try:
        root = Path(workspace)
        script = root / "probe.py"
        script.write_text(emit_fabric_probe_script(plan)["script"], encoding="utf-8")
        ranks = range(plan["world_size"])
        prefix = root / "samples"
        errors = {}
        results = {}
        if live:
            result = run_torchrun(
                script, "--output", str(prefix), "--abort-file", str(root / "abort.json"),
                ranks=len(ranks), timeout=timeout,
            )
            for rank in ranks:
                paths = list(root.glob(f"samples.rank{rank}.*.jsonl"))
                records = [json.loads(line) for path in paths
                           for line in path.read_text(encoding="utf-8").splitlines()]
                results[rank] = (result.exit_code, records)
                if result.exit_code != 0 or len(paths) != 1:
                    errors[rank] = f"{result.stdout.decode()}\n{result.stderr.decode()}"
        else:
            def preview(rank):
                path = root / f"preview-{rank}.json"
                result = run_owned(ProcessSpec(
                    (sys.executable, str(script), "--dry-run", "--output", str(path)),
                    Deadline.from_timeout(timeout),
                    cwd=root,
                    env_overrides=(("RANK", str(rank)), ("WORLD_SIZE", str(len(ranks)))),
                ))
                if result.exit_code != 0:
                    return rank, result.exit_code, [], result.stderr.decode()
                return rank, result.exit_code, [json.loads(path.read_text(encoding="utf-8"))], ""

            with ThreadPoolExecutor(max_workers=len(ranks)) as executor:
                for rank, code, records, error in executor.map(preview, ranks):
                    results[rank] = (code, records)
                    if error:
                        errors[rank] = error
        complete = True
        return ProbeRun(errors), results, str(root)
    finally:
        if not complete:
            release_temp_workspace(workspace)
