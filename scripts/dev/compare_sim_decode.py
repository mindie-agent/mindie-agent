# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run a controlled Decode comparison and export the inputs and numerical evidence.

Run from the checkout with PYTHONPATH=. The default case is a structural
probe. Results are simulated hypotheses, never observations on a live NPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.public.sdk import compare_modeling, compose_case
from mindie_agent.sim.public.values import DeclarationValue
from mindie_agent.sim.schema.step import StepRequest


def _project_fields(items: list[tuple[str, object]]) -> object:
    """Only Slot in ModelingComparison is a single 'entries' field."""
    match items:
        case [("entries", ())]:
            return None
        case [("entries", (value,))]:
            return value
        case [("entries", _)]:
            raise ValueError("invalid comparison slot cardinality")
        case _:
            return dict(items)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", default="Ascend950DT_9582")
    parser.add_argument("--model", default="qwen3.6-35b-a3b")
    parser.add_argument("--stack", default=StackReleasePin.ASCEND_NIGHTLY.value, choices=tuple(STAGE_E_OFFICIAL_TRACK_PINS))
    parser.add_argument("--quant", default="w8a8_mxfp8")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--ep", type=int, default=2)
    parser.add_argument("--batch-per-dp", type=int, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--target-reduction-pct", type=int, default=10)
    parser.add_argument("--layers", type=int, help="explicit diagnostic layer slice")
    parser.add_argument("--no-residency", action="store_true")
    parser.add_argument("--local-trials", action="store_true")
    parser.add_argument("--sp", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--baseline-only", action="store_true")
    variants.add_argument("--variant", action="append", choices=(
        "eager", "shared_stream", "fused_mc2_2", "fused_mc2_3", "shared_dp", "shared_dp_stream", "allgather",
    ))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.layers is not None and args.layers < 1:
        parser.error("layers must be positive")
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    options: dict[str, DeclarationValue] = {
        "admission_mode": mode.value, "tp": args.tp, "dp": args.dp, "ep": args.ep, "sp": args.sp,
        "concurrency": args.batch_per_dp * args.dp, "quant": args.quant, "runtime_stack": "vllm_ascend",
        "prompt_tokens": args.context, "output_tokens": 128, "installed_providers": ["cann_ops_transformer"],
        "enable_fused_mc2": 0, "multistream_overlap_shared_expert": False,
        "moe_comm_mode": "dynamic", "graph_capture_mode": "full", "stack_version": args.stack,
    }
    if args.layers is not None:
        options["layers"] = args.layers
    switches: dict[str, dict[str, DeclarationValue]] = {
        "eager": {"graph_capture_mode": "none"},
        "shared_stream": {"multistream_overlap_shared_expert": True},
        "fused_mc2_2": {"enable_fused_mc2": 2},
        "fused_mc2_3": {"enable_fused_mc2": 3},
        "shared_dp": {"enable_shared_expert_dp": True},
        "shared_dp_stream": {"enable_shared_expert_dp": True, "multistream_overlap_shared_expert": True},
        "allgather": {"moe_comm_mode": "allgather"},
    }
    names = [] if args.baseline_only else args.variant or ["eager", "shared_stream", "fused_mc2_2"]
    case = compose_case(args.model, args.hardware, options=options)
    alternatives = tuple(
        (name, compose_case(args.model, args.hardware, options={**options, **switches[name]})) for name in names
    )
    request = StepRequest(
        "decode", tokens=1, sequences=(args.batch_per_dp,) * args.dp,
        context=args.context, scope="model", admission_mode=mode,
    )
    result = compare_modeling(
        case, request, alternatives=alternatives, target_reduction_pct=args.target_reduction_pct,
        local_fusion=not args.no_residency, local_trials=args.local_trials,
    )
    document = {
        "schema": "mindie.sim.decode_comparison/1", "admission_mode": mode.value,
        "hardware": args.hardware, "model": args.model, "options": options,
        "cann_pin": STAGE_E_OFFICIAL_TRACK_PINS[StackReleasePin(args.stack)],
        "tokens": request.tokens, "context": request.context, "sequences": request.sequences,
        "scope": request.scope, "target_reduction_pct": args.target_reduction_pct,
        "local_trials": args.local_trials, "local_fusion": not args.no_residency,
        "interventions": {name: switches[name] for name in names},
        "comparison": asdict(result, dict_factory=_project_fields),
    }
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
