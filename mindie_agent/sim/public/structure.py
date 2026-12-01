# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compose a case into a canonical model structure report."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from mindie_agent.sim.prediction.structure_graph import (
    build_structure_graph,
)
from mindie_agent.sim.prediction.structure_inputs import prepare_structure_inputs
from mindie_agent.sim.structure.export import project_structure

MAX_CASE_BYTES = 50 * 1024 * 1024


def export_structure(case, *, phase, tokens, context=0, sequences=1,
                     scope="model", source=None, expand_calls=True, apply_body_defaults=True,
                     replicas=None, native_evidence=False, draft_prepare=False,
                     media_tokens_per_sequence=None):
    """Export the first independent DP cohort, without evaluating its timing.

    ``case`` is the same complete declared case accepted by ``target_graphs``.
    The optional source is caller provenance and does not change ``graph_id``.
    Nodes describe declared work; a profiler must separately bind observed events.
    ``replicas`` projects serialization only, after the complete cohort frontend
    has bound peer traffic. It never changes the case or the cost-model workload.
    """
    graphs, options = prepare_structure_inputs(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences,
        scope=scope, source=source, expand_calls=expand_calls,
        apply_body_defaults=apply_body_defaults, replicas=replicas,
        draft_prepare=draft_prepare,
        media_tokens_per_sequence=media_tokens_per_sequence)
    return project_structure(build_structure_graph(graphs, native_evidence=native_evidence, **options))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export the canonical model structure graph")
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
    args = parser.parse_args(argv)
    with args.case.open("rb") as handle:
        content = handle.read(MAX_CASE_BYTES + 1)
    if len(content) > MAX_CASE_BYTES:
        parser.error("case metadata exceeds 50 MiB")
    result = export_structure(
        json.loads(content), phase=args.phase, tokens=args.tokens,
        context=args.context, sequences=args.sequences, scope=args.scope,
        media_tokens_per_sequence=args.media_tokens_per_sequence,
        expand_calls=args.expand_calls, apply_body_defaults=args.apply_body_defaults,
        replicas=args.replicas, draft_prepare=args.draft_prepare,
        source={"kind": "case_file", "sha256": sha256(content).hexdigest()},
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def export_structure_index(case, **geometry):
    from mindie_agent.sim.prediction.structure_scan import scan_structure
    from mindie_agent.sim.structure.physical import project_structure_index

    graphs, options = prepare_structure_inputs(case, **geometry)
    return project_structure_index(lambda consume: scan_structure(graphs, options, consume))
