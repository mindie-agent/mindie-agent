# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.analyze.segment import (
    ProfilerUsageError,
    discover_rank_sources,
    resolve_ranks,
)

pytestmark = pytest.mark.tier1


def _write_kernel_csv(rank_dir: Path) -> None:
    rank_dir.mkdir(parents=True, exist_ok=True)
    path = rank_dir / "kernel_details.csv"
    path.write_text(
        "Name,OP Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "aclnnMatmul,Matmul,AI_CORE,10,2\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("scope", "rank_leaf", "encoded_scope"),
    [
        ("dp_{}", "rank_{}", "dp_{}"),
        ("worker_{}", "rank_{}_ascend_pt", "worker_{}"),
        ("replica_{} output/worker_0", "rank_{}_ascend_pt", "replica_{}%20output%2Fworker_0"),
    ],
)
def test_dp_two_tp_four_rank_identity_and_filtering(tmp_path, scope, rank_leaf, encoded_scope):
    paths = {
        f"{encoded_scope.format(replica)}~rank_{local_rank}": (
            tmp_path / scope.format(replica) / rank_leaf.format(local_rank) / "kernel_details.csv"
        ).resolve()
        for replica in range(2)
        for local_rank in range(4)
    }
    for path in reversed(paths.values()):
        _write_kernel_csv(path.parent)
    indices = {rank_id: index for index, rank_id in enumerate(paths)}

    sources = discover_rank_sources(tmp_path)
    assert [(item.rank_id, item.rank_index) for item in sources] == list(indices.items())
    assert {item.rank_id: Path(item.csv_path) for item in sources} == paths
    assert resolve_ranks(sources, ["4"]) == [sources[4]]
    with pytest.raises(ProfilerUsageError, match=r"rank 'rank_0' not found"):
        resolve_ranks(sources, ["rank_0"])

    output = tmp_path / "report.json"
    report = analyze_profile(tmp_path, full_range=True, dp=2, tp=4, output=output)
    assert (report["scene"]["dp"], report["scene"]["tp"]) == (2, 4)
    assert report["step_accounting"]["rank_scope"] == sorted(paths)
    assert report["step_accounting"]["cross_rank"]["rank_count_with_data"] == 8
    assert {
        row["rank_id"]: row["rank_index"] for row in report["step_accounting"]["by_rank"]
    } == indices
    assert {
        row["rank_id"]: row["event_count"] for row in report["window_accounting"]
    } == dict.fromkeys(paths, 1)
    identity = json.loads(output.read_text(encoding="utf-8"))["source_identity"]
    assert {row["rank_id"]: Path(row["path"]) for row in identity["sources"]} == paths
    assert set(identity["source_fingerprints"]) == paths.keys()
    assert {
        row["rank_id"]: Path(row["selected_path"])
        for row in identity["source_inventory"]["rank_sources"]
    } == paths

    selected = sources[4].rank_id
    filtered = analyze_profile(tmp_path, full_range=True, ranks=[selected], dp=2, tp=4)
    assert filtered["step_accounting"]["rank_scope"] == [selected]
    assert [row["rank_index"] for row in filtered["window_accounting"]] == [4]
    assert [row["rank_id"] for row in filtered["source_identity"]["sources"]] == [selected]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("rank_0", "rank_0/ASCEND_PROFILER_OUTPUT"),
        ("rank_0", "rank_0_ascend_pt"),
        ("rank_0/capture_a_ascend_pt", "rank_0/capture_b_ascend_pt"),
    ],
)
def test_duplicate_local_rank_within_replica_is_rejected(tmp_path, first, second):
    replica = tmp_path / "dp_0"
    _write_kernel_csv(replica / first)
    _write_kernel_csv(replica / second)

    with pytest.raises(ProfilerUsageError, match=r"duplicate rank id 'rank_0'"):
        discover_rank_sources(tmp_path)


def test_mixed_capture_indexes_ranks_by_scope_and_local_index(tmp_path):
    for directory in ("dp_1/rank_2", "dp_0/rank_10", "dp_0/rank_2"):
        _write_kernel_csv(tmp_path / directory)

    sources = discover_rank_sources(tmp_path)
    assert [(item.rank_id, item.rank_index) for item in sources] == [
        ("dp_0~rank_2", 0),
        ("rank_10", 1),
        ("dp_1~rank_2", 2),
    ]


def test_single_replica_keeps_rank_ids_and_indices(tmp_path):
    for index in range(4):
        _write_kernel_csv(tmp_path / f"rank_{index}")

    sources = discover_rank_sources(tmp_path)
    assert [(item.rank_id, item.rank_index) for item in sources] == [
        (f"rank_{index}", index) for index in range(4)
    ]
    assert resolve_ranks(sources, ["rank_0", "rank0", "0"]) == [sources[0]]
