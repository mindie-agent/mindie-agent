# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parser projections for delegated commands whose entrypoints own their parser."""
from __future__ import annotations

import argparse
from pathlib import Path


def structure_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description='Export shared model and operator structure without executing a cost model.')
    parser.add_argument("case", type=Path)
    parser.add_argument("--phase", required=True, choices=("prefill", "decode"))
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--context", type=int, default=0)
    parser.add_argument("--sequences", type=int, default=1)
    parser.add_argument("--scope", choices=("body", "model"), default="model")
    parser.add_argument("--media-tokens-per-sequence", type=int, default=None)
    parser.add_argument("--replicas", type=int, nargs="+",
                        help="Serialize these DP replicas after full-cohort traffic binding")
    parser.add_argument("--draft-prepare", action="store_true",
                        help="Include declared draft cache preparation after model prefill")
    parser.add_argument("--no-body-defaults", dest="apply_body_defaults", action="store_false")
    parser.add_argument("--no-expand-calls", dest="expand_calls", action="store_false")
    parser.add_argument("--output", type=Path)
    return parser


def compare_cohorts_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description='Cohort accuracy verification and simulated-vs-observed cohort comparison.')
    parser.add_argument("case", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    return parser


def scoreboard_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=("Project a profiler native comparison (formal/diagnostic "
                     "tolerance plus source coverage) into the sim scoreboard."))
    parser.add_argument(
        "comparison", type=Path, help="mindie-profiler-native-comparison/1 JSON")
    parser.add_argument("--inventory", type=Path, help="7337-ledger inventory summary JSON")
    parser.add_argument("--captures", type=Path, help="capture recovery summary JSON")
    parser.add_argument("--captures-manifest", type=Path,
                        help="T03 capture manifest JSON (actual version)")
    parser.add_argument("--ledger", type=Path, help="scope_map_7337.csv identity ledger")
    parser.add_argument("--records", type=Path, help="a5_records.csv recovery fields")
    parser.add_argument("--record-dispositions", type=Path,
                        help="T03 record_dispositions_7337.csv")
    parser.add_argument("--record-sources", type=Path,
                        help="T03 record_sources.csv")
    parser.add_argument("--source-registry", type=Path,
                        help="T03 source_registry.csv")
    parser.add_argument("--captures-index", type=Path,
                        help="T03 captures/index_all.csv")
    parser.add_argument("--source-edges", type=Path,
                        help="declared item -> source_id/path edge JSON")
    parser.add_argument("--label", help="campaign label retained in the report")
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--markdown", type=Path)
    return parser


def bench_packets_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description='Compile profiler receipts (v1 and v2) into the four maintained ``mindie_sim`` packets.')
    parser.add_argument("--receipts", nargs="+", required=True, help="One or more raw profiler/bench JSONL receipt files")
    parser.add_argument("--predictions", default=None, help="Frozen accuracy prediction JSON (list or predictions list)")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def reconcile_campaign_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="Fail-closed reconciliation of a mindie-bench-campaign/1 manifest.")
    parser.add_argument("--campaign", type=Path, required=True, help="Path to campaign_manifest.json")
    parser.add_argument("--plan", type=Path, default=None, help="Optional mindie-bench-plan/2 JSON")
    parser.add_argument("--predictions", type=Path, default=None, help="Optional predictions JSON keyed by case_id")
    parser.add_argument("--training-manifest", type=Path, default=None, help="Optional frozen training manifest JSON")
    parser.add_argument("--integrity-only", action="store_true", default=False, help="Verify seals, shards, conservation, and clocks without scoring predictions")
    parser.add_argument("--non-strict", dest="strict", action="store_false", default=True)
    parser.add_argument("--out", "-o", type=Path, default=None)
    return parser


def diff_campaigns_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="Cross-version diff between two mindie-bench-campaign/1 manifests.")
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline campaign_manifest.json")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate campaign_manifest.json")
    parser.add_argument("--out", "-o", type=Path, default=None)
    return parser


INLINE_LEAF_PARSERS = {
    "structure": structure_parser,
    "compare-cohorts": compare_cohorts_parser,
    "scoreboard": scoreboard_parser,
    "bench-packets": bench_packets_parser,
    "reconcile-campaign": reconcile_campaign_parser,
    "diff-campaigns": diff_campaigns_parser,
}
