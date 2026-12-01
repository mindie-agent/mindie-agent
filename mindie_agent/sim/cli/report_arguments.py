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

import argparse
import re

from mindie_agent.sim.schema.defaults import (
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    MODE_MODELING,
    MODE_SIMULATION,
)

REPORT_COMMANDS = frozenset({"report", "quickstart"})
REPORT_BOOLEAN_FLAGS = frozenset({"--json", "--no-trace", "--no-xlsx"})
TOKEN_SHORTHAND_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*$")
TOKEN_MULTIPLIERS = {"": 1, "k": 1024, "m": 1024 * 1024}
_DEPLOYMENT_MODE_CHOICES = ("colocated", "pd_disaggregated", "pd_prefill", "pd_decode")
_KV_POOLING_CHOICES = ("auto", "off", "pooled_dram_ssd", "layerwise_overlap_d2d", "direct_blocking_d2d")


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
    value = int(round(float(match.group(1)) * TOKEN_MULTIPLIERS[match.group(2).lower()]))
    if value <= 0:
        raise argparse.ArgumentTypeError(f"token count must be > 0, got {raw!r}")
    return value


def add_report_commands(subparsers) -> None:
    """Register turnkey ``report`` and ``quickstart`` commands."""
    rep = subparsers.add_parser("report", help="turnkey one-shot evaluation -> .xlsx + trace_view.json + agent_brief.json")
    rep.add_argument("--model", default=None, help="catalog model, alias, HuggingFace config.json, or local directory")
    rep.add_argument("--from-script", default=None, help="audit & optimize an existing serve.sh launch script (zero-exec)")
    rep.add_argument("--hardware", default="a3", help="hardware SKU or alias (950dt, a5, a3, 910c, a2, 910b)")
    rep.add_argument("--stack", default=None, help="runtime stack (vllm-ascend, ideal-target, raw-eager, diffusion-native, or /path/to/manifest.json)")
    rep.add_argument("--topology-preset", default=None, help="optional topology preset override (a5_pod, a3_16p)")
    rep.add_argument("--num-devices", type=int, default=None, help="total NPU dies (auto-sized when omitted)")
    rep.add_argument("--phase", choices=("prefill", "decode"), default=None)
    for flag in ("--dp", "--tp", "--dcp", "--ep", "--pp", "--pcp"):
        rep.add_argument(flag, type=int, default=None)
    rep.add_argument("--prompt-tokens", "--context", dest="prompt_tokens", type=parse_token_shorthand, default=None)
    rep.add_argument("--output-tokens", type=parse_token_shorthand, default=DEFAULT_SCENARIO_OUTPUT_TOKENS)
    rep.add_argument("--prefix-hit-ratio", dest="prefix_hit_ratio", type=float, default=0.0, help="shared prefix KV cache hit ratio in [0.0, 1.0) for prefill")
    rep.add_argument("--concurrency", type=int, default=None, help="sequences per DP replica (auto-solved when omitted)")
    rep.add_argument("--tpot-ms", "--tpot-slo-ms", dest="tpot_ms", type=float, default=None)
    rep.add_argument("--ttft-ms", "--ttft-slo-ms", dest="ttft_ms", type=float, default=None)
    rep.add_argument("--spec-tokens", "--mtp", "--mtp-tokens", dest="spec_tokens", type=int, default=None)
    rep.add_argument("--accept-len", "--mtp-accept", dest="accept_len", type=float, default=None)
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
    rep.add_argument("--weight-quant", default="auto_va", help="weight quant preset (default: auto_va)")
    rep.add_argument("--cache-dtype", default=None, help="KV cache dtype override (bf16/c8/int8/fp8_e4m3)")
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
    rep.add_argument("--prefix", default=None)
    rep.add_argument("--no-xlsx", action="store_true")
    rep.add_argument("--no-trace", action="store_true")
    rep.add_argument("--no-pipe-lanes", dest="include_pipe_lanes", action="store_false")
    rep.add_argument("--no-counters", dest="include_counters", action="store_false")
    rep.add_argument("--no-overlap", dest="include_overlap", action="store_false")
    rep.add_argument("--include-submission", action="store_true")
    rep.add_argument("--json", dest="emit_json", action="store_true")
    rep.add_argument("--receipt", dest="output", default=None)

    qs = subparsers.add_parser("quickstart", help="print golden commands, quant aliases, and 2-pass Agent loop")
    qs.add_argument("--json", dest="emit_json", action="store_true")
    qs.add_argument("--output", "-o", default=None)
