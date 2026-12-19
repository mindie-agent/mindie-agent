# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI subparser & execution wrapper for `mindie kernel comm-fusion` (Slice 07)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mindie_agent.cli.kernel_requests import ResolvedCommFusionRequest


def add_comm_fusion_subparser(commands: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Attach the `mindie kernel comm-fusion` subcommand to the `mindie kernel` subparser group."""
    cf = commands.add_parser(
        "comm-fusion",
        help="Probe UBMEM/URMA/HCOMM fabric capabilities, validate U(s,r) & slot/credit FSM, or run 2-die overlap bench",
    )
    cf.add_argument(
        "--probe-capabilities",
        action="store_true",
        help="Probe independent UBMEM/URMA/HCOMM capabilities by exact canonical SKU and local runtime",
    )
    cf.add_argument(
        "--offline",
        action="store_true",
        help="With --probe-capabilities, emit static canonical-SKU hardware capabilities without probing NPU runtime",
    )
    cf.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="Path to mindie.comm-fusion-plan/1 JSON file for route conservation, handshake, and FSM dry-run",
    )
    cf.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate --plan offline (U(s,r), transpose handshake, slot/credit drain) without touching NPU",
    )
    cf.add_argument(
        "--verify-overlap",
        type=Path,
        default=None,
        help="Verify exact same-device-clock causal intersection |union(comm) & union(compute)| from a trace JSON",
    )
    cf.add_argument(
        "--bench-2die",
        action="store_true",
        help="Run live 2-Die unidirectional BF16 sync -> overlap -> independent low-bit vertical slice benchmark",
    )
    cf.add_argument(
        "--sku",
        default=None,
        help="Exact canonical SKU (Ascend950DT_9582, Ascend910_9362, Ascend910_9382; aliases forbidden)",
    )
    cf.add_argument(
        "--backend",
        choices=("UBMEM", "URMA", "HCOMM"),
        default="HCOMM",
        help="Explicit fabric backend for --bench-2die (never silently substituted)",
    )
    cf.add_argument(
        "--low-bit-dtype",
        choices=("int8", "fp8", "none"),
        default="int8",
        help="Optional independent Step 3 low-bit wire cutover dtype for --bench-2die (default: int8)",
    )
    cf.add_argument(
        "--num-chunks",
        type=int,
        default=8,
        help="Number of unidirectional chunks U(0,1) for --bench-2die (default: 8)",
    )
    cf.add_argument(
        "--chunk-rows",
        type=int,
        default=128,
        help="Rows per chunk for --bench-2die (default: 128)",
    )
    cf.add_argument(
        "--hidden-dim",
        type=int,
        default=2048,
        help="Hidden dimension for --bench-2die (default: 2048)",
    )
    cf.add_argument(
        "--ffn-dim",
        type=int,
        default=1024,
        help="Consumer GEMM projection width for --bench-2die (default: 1024)",
    )
    cf.add_argument(
        "--credit-depth",
        type=int,
        default=2,
        help="Ring slot & credit depth for --bench-2die (default: 2)",
    )
    cf.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Warmup iterations for --bench-2die (default: 2)",
    )
    cf.add_argument(
        "--iters",
        type=int,
        default=7,
        help="Full-group-drained measured trials for P50/P95 in --bench-2die (default: 7)",
    )
    cf.add_argument(
        "--timeout",
        type=int,
        default=75,
        help="Bounded parent wall-clock timeout in seconds for --bench-2die (default: 75)",
    )
    cf.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to atomically write the JSON report",
    )
    return cf


def execute_comm_fusion_command(req: ResolvedCommFusionRequest) -> tuple[bool, Mapping[str, object]]:
    """Execute validated `mindie kernel comm-fusion` request via the lazy integrations bridge."""
    from mindie_agent.integrations.kernel_bridge import run_comm_fusion_cli
    from mindie_agent.kernel.comm_fusion import overlap_payload_passes_milestone

    passed, payload = run_comm_fusion_cli(
        mode=req.mode,
        sku=req.sku,
        offline=req.offline,
        plan_path=req.plan,
        overlap_trace_path=req.verify_overlap,
        backend=req.backend,
        low_bit_dtype=req.low_bit_dtype,
        num_chunks=req.num_chunks,
        chunk_rows=req.chunk_rows,
        hidden_dim=req.hidden_dim,
        ffn_dim=req.ffn_dim,
        credit_depth=req.credit_depth,
        warmup=req.warmup,
        iters=req.iters,
        timeout_s=req.timeout_s,
        out_path=req.out,
    )
    if req.mode == "verify_overlap":
        passed = overlap_payload_passes_milestone(payload)
    return passed, payload


__all__ = (
    "add_comm_fusion_subparser",
    "execute_comm_fusion_command",
)
