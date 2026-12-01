# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for debugger/{fp32_reference,capsule}.py."""

from __future__ import annotations

import os
import zlib
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.debugger import capsule as cap
from mindie_agent.debugger.fp32_reference import run_fp32_reference
from tests.debugger import import_cpu_torch


@pytest.mark.tier1
def test_w3_fp32_reference_reports_nan_in_second_output(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = import_cpu_torch(monkeypatch)
    inputs = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")
    report = run_fp32_reference(
        lambda values: (values + 1, values * 2),
        (inputs,),
        baseline_output=(torch.tensor([2.0, 3.0]), torch.tensor([float("nan"), 4.0])),
        torch_mod=torch,
    )
    assert (report.status, report.numeric_issue) == ("diverged", "target_nan")


@pytest.mark.tier1
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_w3_fp32_reference_isolates_inplace_baseline(
    monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    torch = import_cpu_torch(monkeypatch)
    inputs = torch.tensor([1.0, 2.0], dtype=getattr(torch, dtype), device="cpu")
    observed: list[tuple[str, list[float]]] = []

    def inplace_op(values: Any) -> Any:
        observed.append((str(values.dtype), values.tolist()))
        return values.add_(1.0).clone()

    report = run_fp32_reference(inplace_op, (inputs,), torch_mod=torch)
    assert (report.status, report.max_abs_err) == ("ok", 0.0)
    assert observed == [(f"torch.{dtype}", [1.0, 2.0]), ("torch.float32", [1.0, 2.0])]
    assert inputs.tolist() == [2.0, 3.0]


@pytest.mark.tier1
def test_w3_capsule_zlib_manifest_and_replay_regressions(tmp_path: Path) -> None:
    # 1. Truncated zlib stream missing Adler-32 trailer must be rejected.
    src_z = tmp_path / "trunc.zlib"
    src_z.write_bytes(zlib.compress(b"valid payload")[:-1])
    with pytest.raises(cap.CapsuleIntegrityError, match="truncated"):
        cap._decompress_file_to_safetensors(src_z, tmp_path / "out.bin", "zlib")

    # 2. Out-of-range active_runs span must be rejected by manifest parser.
    bad_manifest = {
        "schema": cap.CAPSULE_SCHEMA_VERSION,
        "compression": "none",
        "pre_blob": {"file": "pre.safetensors", "sha256": "0" * 64, "compressed_bytes": 1, "raw_safetensors_bytes": 1},
        "pre_tree_json": '{"t":"null"}',
        "pre_storage_index": [
            {
                "storage_key": "st_0000",
                "blob": "pre",
                "tensor_name": "s0",
                "nbytes": 1,
                "orig_storage_nbytes": 1,
                "active_runs": [[1, 2]],
                "sha256": "0" * 64,
                "device_type": "cpu",
            }
        ],
    }
    with pytest.raises(cap.CapsuleIntegrityError, match="Out-of-range active_run"):
        cap._parse_manifest_dict(bad_manifest)

    # 3. Replay must isolate mutable inputs across repeats.
    rep_dir = tmp_path / "cap_rep"
    cap.save_capsule(rep_dir, [], compression="none")
    seen: list[int] = []

    def mutate_arg(items: list[int]) -> int:
        items.append(1)
        seen.append(len(items))
        return len(items)

    res = cap.replay_capsule_call(rep_dir, mutate_arg, repeat=2, reconstruct_tensors=False)
    assert seen == [1, 1] and res["output"] == 1


@pytest.mark.tier1
def test_capsule_overwrite_preserves_existing_generation_in_unwritable_directory(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "capsules"
    capsule = parent / "capture"
    cap.save_capsule(capsule, {"v": 1}, compression="none")
    before = {path.name: path.read_bytes() for path in capsule.iterdir()}
    parent.chmod(0o555)
    try:
        if os.access(parent, os.W_OK):
            pytest.skip("requires a filesystem and user that enforce directory write permissions")
        with pytest.raises(PermissionError):
            cap.save_capsule(capsule, {"v": 2}, compression="none")
        assert tuple(parent.iterdir()) == (capsule,)
        assert {path.name: path.read_bytes() for path in capsule.iterdir()} == before
        assert cap.load_capsule(capsule, reconstruct_tensors=False).pre_tree == {"v": 1}
    finally:
        parent.chmod(0o755)
