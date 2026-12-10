# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Argument registration for the report and quickstart CLI commands."""

from __future__ import annotations

import argparse
import re
from typing import Protocol

from mindie_agent.sim.schema.defaults import (
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    MODE_MODELING,
    MODE_SIMULATION,
)

from .options import STEP_PHASES, add_admission_mode, positive_budget


class _ReportSubparsers(Protocol):
    def add_parser(self, name: str, /, *, help: str) -> argparse.ArgumentParser: ...

REPORT_COMMANDS = frozenset({"report", "quickstart"})
REPORT_BOOLEAN_FLAGS = frozenset({"--json", "--no-trace", "--no-xlsx", "--stdout-only"})
RECORDED_SPEC_METHODS = ("eagle3", "dflash", "dflash2", "mtp")
REPORT_CACHE_DTYPES = ("auto", "bf16", "fp16", "fp8_e4m3", "int8")
TOKEN_SHORTHAND_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*$")
TOKEN_MULTIPLIERS = {"": 1, "k": 1024, "m": 1024 * 1024}
_DEPLOYMENT_MODE_CHOICES = ("colocated", "pd_disaggregated", "pd_prefill", "pd_decode")
_KV_POOLING_CHOICES = ("auto", "off", "pooled_dram_ssd", "layerwise_overlap_d2d", "direct_blocking_d2d")


def normalize_kv_cache_dtype(value: str) -> str:
    from mindie_agent.sim.schema.case import normalize_kv_cache_dtype as normalize

    return normalize(value)


def parse_token_shorthand(raw: str | int) -> int:
    """Parse integer or ``32k`` / ``128k`` / ``1m`` token counts."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw <= 0:
            raise argparse.ArgumentTypeError(f"token count must be > 0, got {raw}")
        return raw
    cleaned = str(raw).strip().replace("_", "").replace(",", "")
    match = TOKEN_SHORTHAND_RE.match(cleaned)
    if not match:
        raise argparse.ArgumentTypeError(f"invalid token count {raw!r}; use integer or shorthand like 32k / 128k")
    amount: str = match[1]
    suffix: str = match[2]
    value = int(round(float(amount) * TOKEN_MULTIPLIERS[suffix.lower()]))
    if value <= 0:
        raise argparse.ArgumentTypeError(f"token count must be > 0, got {raw!r}")
    return value


def add_report_commands(subparsers: _ReportSubparsers) -> None:
    """Register turnkey ``report`` and ``quickstart`` commands."""
    rep = subparsers.add_parser("report", help="turnkey one-shot evaluation -> .xlsx + trace_view.json + agent_brief.json")
    add_admission_mode(rep)
    rep.add_argument("--model", default=None, help="catalog model, alias, HuggingFace config.json, or local directory")
    rep.add_argument("--from-script", default=None, help="audit a static shell, JSON argv or YAML launch file (zero-exec)")
    rep.add_argument("--hardware", default="a3", help="hardware SKU or alias (950dt, a5, a3, 910c, a2, 910b)")
    rep.add_argument("--stack", default=None, help="registered runtime stack or path to a manifest")
    rep.add_argument("--topology-preset", default=None, help="optional topology preset override (a5_pod, a3_16p)")
    rep.add_argument("--num-devices", type=int, default=None, help="total NPU dies (auto-sized when omitted)")
    rep.add_argument("--phase", choices=STEP_PHASES, default=None)
    for flag in ("--dp", "--tp", "--dcp", "--ep", "--pp", "--pcp"):
        rep.add_argument(flag, type=int, default=None)
    rep.add_argument("--prompt-tokens", "--context", dest="prompt_tokens", type=parse_token_shorthand, default=None)
    rep.add_argument("--output-tokens", type=parse_token_shorthand, default=DEFAULT_SCENARIO_OUTPUT_TOKENS)
    rep.add_argument("--concurrency", type=int, default=None, help="sequences per DP replica (auto-solved when omitted)")
    rep.add_argument("--budget-s", type=positive_budget, help="wall-clock budget in seconds (MINDIE_SIM_BUDGET_S)")
    rep.add_argument("--tpot-ms", "--tpot-slo-ms", dest="tpot_ms", type=float, default=None,
                     help="TPOT SLA in milliseconds (required for pd_decode)")
    rep.add_argument("--ttft-ms", "--ttft-slo-ms", dest="ttft_ms", type=float, default=None,
                     help="TTFT SLA in milliseconds (required for pd_prefill)")
    rep.add_argument("--spec-method", default=None)
    rep.add_argument("--spec-tokens", "--mtp", "--mtp-tokens", dest="spec_tokens", type=int, default=None)
    rep.add_argument(
        "--accept-len", "--mtp-accept", dest="accept_len", type=float, default=None,
        help="mean committed tokens per verification step, including the base token (required for K>0, 1 through K+1)",
    )
    rep.add_argument("--mode", choices=(MODE_MODELING, MODE_SIMULATION), default=MODE_MODELING)
    rep.add_argument(
        "--compare-track",
        choices=("eager", "shipping", "proposed", "target"),
        default="shipping",
        help="Before track (default: shipping)",
    )
    rep.add_argument(
        "--target-track",
        choices=("eager", "shipping", "proposed", "target"),
        default="target",
        help="After track (default: target)",
    )
    rep.add_argument("--rewrite-plan", default=None, help="Pass-2 Agent semantic rewrite plan JSON")
    rep.add_argument("--weight-quant", "--quant", dest="weight_quant", default=None,
                     help="weight quant preset (default: recorded declaration or auto_va)")
    rep.add_argument(
        "--kv-cache-dtype", "--cache-dtype", dest="cache_dtype", type=normalize_kv_cache_dtype,
        choices=REPORT_CACHE_DTYPES, default=None,
    )
    rep.add_argument("--engram-offload", dest="engram_offload", action="store_true", default=None)
    rep.add_argument("--no-engram-offload", dest="engram_offload", action="store_false")
    rep.add_argument(
        "--deployment-mode",
        choices=_DEPLOYMENT_MODE_CHOICES,
        default=None,
        help="explicit deployment mode: colocated | pd_disaggregated | pd_prefill | pd_decode",
    )
    rep.add_argument(
        "--kv-pooling",
        choices=_KV_POOLING_CHOICES,
        default=None,
        help="optional PD KV transfer/pooling policy for pd_disaggregated",
    )
    rep.add_argument("--observations", "--kernel-csv", dest="observations", default=None)
    rep.add_argument("--out-dir", default="./mindie_sim_report")
    rep.add_argument("--lang", choices=("both", "en", "zh"), default="both")
    rep.add_argument("--stdout-only", action="store_true", help="emit an inline JSON result without writing artifacts")
    rep.add_argument("--prefix", default=None)
    rep.add_argument("--no-xlsx", action="store_true")
    rep.add_argument("--no-trace", action="store_true")
    rep.add_argument("--trace-side", choices=("before", "after", "both"), default="after")
    rep.add_argument("--no-pipe-lanes", dest="include_pipe_lanes", action="store_false")
    rep.add_argument("--no-counters", dest="include_counters", action="store_false")
    rep.add_argument("--no-overlap", dest="include_overlap", action="store_false")
    rep.add_argument("--json", dest="emit_json", action="store_true")
    rep.add_argument("--receipt", dest="output", default=None)

    qs = subparsers.add_parser("quickstart", help="print golden commands, quant aliases, and 2-pass Agent loop")
    qs.add_argument("--json", dest="emit_json", action="store_true")
    qs.add_argument("--output", "-o", default=None)
