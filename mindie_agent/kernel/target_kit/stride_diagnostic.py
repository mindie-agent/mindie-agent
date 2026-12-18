# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""3-Way Sim stride diagnostic harness separating framework layout penalties from kernel headroom."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any

from mindie_agent.contracts.kernel import StrideDiagnosticReport
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    DEFAULT_A5_HBM_PEAK_GBPS,
    DEFAULT_A5_L2_BYTES,
    _evict_l2_cache,
    _make_l2_eviction_pair,
    _require_npu_runtime,
    _try_acl_l2_flush,
    resolve_hardware_ceilings,
)

_DTYPE_ELEMENT_BYTES: dict[str, tuple[str, int]] = {
    "bf16": ("bfloat16", 2),
    "bfloat16": ("bfloat16", 2),
    "fp16": ("float16", 2),
    "float16": ("float16", 2),
    "fp32": ("float32", 4),
    "float32": ("float32", 4),
    "fp8": ("uint8", 1),
    "fp8_e4m3": ("uint8", 1),
    "fp8_e5m2": ("uint8", 1),
    "float8_e4m3fn": ("uint8", 1),
    "int8": ("int8", 1),
    "uint8": ("uint8", 1),
}


@dataclass(frozen=True, slots=True)
class StrideBenchmarkInputs:
    region: str
    real_stride_us: float
    contiguous_us: float
    l_star_us: float
    layout_penalty_threshold: float = 1.25
    kernel_headroom_threshold: float = 1.35


def run_three_way_stride_diagnostic(inputs: StrideBenchmarkInputs) -> StrideDiagnosticReport:
    """Classify Real-Framework-Stride vs Contiguous vs Sim-L* and emit CoDesignOrder when layout-bound."""
    from mindie_agent.kernel.evaluate import evaluate_stride_diagnostic

    return evaluate_stride_diagnostic(
        inputs.real_stride_us,
        inputs.contiguous_us,
        inputs.l_star_us,
        region=inputs.region,
        layout_penalty_threshold=inputs.layout_penalty_threshold,
        kernel_headroom_threshold=inputs.kernel_headroom_threshold,
    )


@dataclass(frozen=True, slots=True)
class NpuStrideProbeConfig:
    """Configuration for live Ascend NPU 3-way KV stride bandwidth probing."""

    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    selected_blocks: int
    dtype: str
    swizzle_pad_elems: int = 0
    iters: int = 30
    warmup: int = 5
    flush_l2: bool = True
    use_npu_graph: bool = False
    measure_fused_gather: bool = False

    def __post_init__(self) -> None:
        for name, val in (
            ("num_blocks", self.num_blocks),
            ("block_size", self.block_size),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("selected_blocks", self.selected_blocks),
            ("iters", self.iters),
        ):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if self.selected_blocks > self.num_blocks:
            raise ValueError(
                f"selected_blocks ({self.selected_blocks}) cannot exceed num_blocks ({self.num_blocks})"
            )
        if type(self.swizzle_pad_elems) is not int or self.swizzle_pad_elems < 0:
            raise ValueError(f"swizzle_pad_elems must be a non-negative integer, got {self.swizzle_pad_elems!r}")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError(f"warmup must be a non-negative integer, got {self.warmup!r}")
        if type(self.flush_l2) is not bool:
            raise ValueError(f"flush_l2 must be a boolean, got {self.flush_l2!r}")
        if type(self.use_npu_graph) is not bool:
            raise ValueError(f"use_npu_graph must be a boolean, got {self.use_npu_graph!r}")
        if type(self.measure_fused_gather) is not bool:
            raise ValueError(f"measure_fused_gather must be a boolean, got {self.measure_fused_gather!r}")
        if not isinstance(self.dtype, str) or self.dtype.strip().lower() not in _DTYPE_ELEMENT_BYTES:
            raise ValueError(
                f"unsupported dtype {self.dtype!r}; supported: {sorted(_DTYPE_ELEMENT_BYTES)}"
            )


@dataclass(frozen=True, slots=True)
class NpuStrideProbeResult:
    """Live Ascend NPU 3-way layout bandwidth probe result and CoDesignOrder classification."""

    real_stride_us: float
    swizzled_stride_us: float
    contiguous_us: float
    real_bandwidth_gbps: float
    swizzled_bandwidth_gbps: float
    contiguous_bandwidth_gbps: float
    bytes_moved: int
    real_layout_stride: int
    contiguous_layout_stride: int
    diagnostic: StrideDiagnosticReport
    swizzled_layout_stride: int = 0
    gather_count: int = 2
    execution_mode: str = "eager"
    flush_l2: bool = True
    fused_swizzled_us: float | None = None
    fused_swizzled_bandwidth_gbps: float | None = None
    fused_bytes_moved: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> tuple[Any, int]:
    key = dtype_name.strip().lower()
    mapping: dict[str, tuple[Any, int]] = {
        "bf16": (torch_mod.bfloat16, 2),
        "bfloat16": (torch_mod.bfloat16, 2),
        "fp16": (torch_mod.float16, 2),
        "float16": (torch_mod.float16, 2),
        "fp32": (torch_mod.float32, 4),
        "float32": (torch_mod.float32, 4),
        "fp8": (torch_mod.uint8, 1),
        "fp8_e4m3": (torch_mod.uint8, 1),
        "fp8_e5m2": (torch_mod.uint8, 1),
        "float8_e4m3fn": (torch_mod.uint8, 1),
        "int8": (torch_mod.int8, 1),
        "uint8": (torch_mod.uint8, 1),
    }
    if key not in mapping:
        raise ValueError(f"unsupported dtype {dtype_name!r}")
    return mapping[key]


def _capture_gather_graph(torch_mod: Any, fn: Any, warmup: int) -> Any:
    stream = torch_mod.npu.Stream()
    with torch_mod.npu.stream(stream):
        for _ in range(max(2, warmup)):
            fn()
    stream.synchronize()
    graph = torch_mod.npu.NPUGraph()
    with torch_mod.npu.graph(graph, stream=stream):
        fn()
    torch_mod.npu.synchronize()
    return graph


def _time_single_call_us(
    torch_mod: Any,
    fn: Any,
    *,
    flush_l2: bool,
    eviction_pair: tuple[Any, Any] | None,
    use_acl_flush: bool,
) -> float:
    """Measure one eager or graph call with optional out-of-timing L2 eviction and zero hidden prefix copy."""
    if flush_l2:
        _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
    start = torch_mod.npu.Event(enable_timing=True)
    end = torch_mod.npu.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch_mod.npu.synchronize()
    return float(start.elapsed_time(end)) * 1000.0


def _time_warm_graph_batch_us(torch_mod: Any, graph: Any, replays: int) -> float:
    """Measure per-replay warm NPUGraph latency without issuing any prefix eviction copy."""
    start = torch_mod.npu.Event(enable_timing=True)
    end = torch_mod.npu.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch_mod.npu.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(replays)


def probe_npu_stride_bandwidth(
    config: NpuStrideProbeConfig,
    *,
    sim_l_star_us: float | None = None,
    hbm_peak_gbps: float | None = None,
    region: str = "qsa_kv",
    l2_bytes: int | None = None,
    sku: str | None = None,
) -> NpuStrideProbeResult:
    """Measure real Ascend NPU gather bandwidth holding gather count, payload, and mode fixed across layouts."""
    if sku is not None:
        profile = resolve_hardware_ceilings(sku)
        eff_hbm_gbps = profile.hbm_peak_gbps if hbm_peak_gbps is None else hbm_peak_gbps
        eff_l2_bytes = profile.l2_bytes if l2_bytes is None else l2_bytes
    else:
        eff_hbm_gbps = DEFAULT_A5_HBM_PEAK_GBPS if hbm_peak_gbps is None else hbm_peak_gbps
        eff_l2_bytes = DEFAULT_A5_L2_BYTES if l2_bytes is None else l2_bytes

    if not math.isfinite(eff_hbm_gbps) or eff_hbm_gbps <= 0:
        raise ValueError("hbm_peak_gbps must be positive and finite")
    if type(eff_l2_bytes) is not int or eff_l2_bytes < 1:
        raise ValueError("l2_bytes must be a positive integer")
    if sim_l_star_us is not None and (not math.isfinite(sim_l_star_us) or sim_l_star_us <= 0):
        raise ValueError("sim_l_star_us must be positive and finite when provided")
    if not isinstance(region, str) or not region.strip():
        raise ValueError("region must be a non-empty string")

    torch_mod, _torch_npu = _require_npu_runtime()
    tdtype, elem_bytes = _resolve_torch_dtype(torch_mod, config.dtype)

    width = config.num_kv_heads * config.head_dim
    plane_elems = config.block_size * width
    plane_bytes = plane_elems * elem_bytes
    # Default non-power-of-2 bank-breaking outer-stride pad (512 B aligned) when swizzle_pad_elems == 0.
    pad_elems = config.swizzle_pad_elems if config.swizzle_pad_elems > 0 else max(64, 512 // elem_bytes)
    swiz_outer_elems = 2 * plane_elems + pad_elems
    swizzled_layout_stride = int(swiz_outer_elems * elem_bytes)

    # Strided pseudo-random permutation of block indices spanning the entire KV pool.
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(20260401)
    idx = torch_mod.randperm(config.num_blocks, generator=gen, dtype=torch_mod.int64)[: config.selected_blocks].to("npu")

    # 1. Real interleaved framework layout: [num_blocks, 2, block_size, width] -> outer stride = 2 * plane_bytes.
    pool_real = torch_mod.empty((config.num_blocks, 2, config.block_size, width), device="npu", dtype=tdtype)
    pool_real.fill_(1)
    real_layout_stride = int(pool_real.stride(0) * elem_bytes)
    k_real_view = pool_real[:, 0]
    v_real_view = pool_real[:, 1]

    # 2. Bank-swizzled layout: [num_blocks, 2 * plane_elems + pad_elems], viewed as two exact [num_blocks, block_size, width]
    # planes with outer stride = (2 * plane_elems + pad_elems) * elem_bytes so gather count & payload match 1:1.
    pool_swizzled = torch_mod.empty((config.num_blocks, swiz_outer_elems), device="npu", dtype=tdtype)
    pool_swizzled.fill_(1)
    k_swiz_view = torch_mod.as_strided(
        pool_swizzled,
        size=(config.num_blocks, config.block_size, width),
        stride=(swiz_outer_elems, width, 1),
        storage_offset=0,
    )
    v_swiz_view = torch_mod.as_strided(
        pool_swizzled,
        size=(config.num_blocks, config.block_size, width),
        stride=(swiz_outer_elems, width, 1),
        storage_offset=plane_elems,
    )

    # 3. Contiguous / split-plane K/V layout: [2, num_blocks, block_size, width] -> outer stride = plane_bytes.
    pool_contig = torch_mod.empty((2, config.num_blocks, config.block_size, width), device="npu", dtype=tdtype)
    pool_contig.fill_(1)
    contiguous_layout_stride = int(pool_contig.stride(1) * elem_bytes)
    k_contig = pool_contig[0]
    v_contig = pool_contig[1]

    out_k = torch_mod.empty((config.selected_blocks, config.block_size, width), device="npu", dtype=tdtype)
    out_v = torch_mod.empty((config.selected_blocks, config.block_size, width), device="npu", dtype=tdtype)
    out_swiz: Any = (
        torch_mod.empty((config.selected_blocks, swiz_outer_elems), device="npu", dtype=tdtype)
        if config.measure_fused_gather
        else None
    )
    torch_mod.npu.synchronize()

    # All 3 primary layouts execute exactly 2 matched gathers transferring identical bytes.
    def _run_real() -> None:
        torch_mod.index_select(k_real_view, 0, idx, out=out_k)
        torch_mod.index_select(v_real_view, 0, idx, out=out_v)

    def _run_swizzled() -> None:
        torch_mod.index_select(k_swiz_view, 0, idx, out=out_k)
        torch_mod.index_select(v_swiz_view, 0, idx, out=out_v)

    def _run_contiguous() -> None:
        torch_mod.index_select(k_contig, 0, idx, out=out_k)
        torch_mod.index_select(v_contig, 0, idx, out=out_v)

    runners: dict[str, Any] = {
        "real": _run_real,
        "swizzled": _run_swizzled,
        "contiguous": _run_contiguous,
    }
    if config.measure_fused_gather and out_swiz is not None:
        def _run_fused_swizzled() -> None:
            torch_mod.index_select(pool_swizzled, 0, idx, out=out_swiz)

        runners["fused_swizzled"] = _run_fused_swizzled

    eviction_pair: tuple[Any, Any] | None = None
    graphs: dict[str, Any] = {}
    execution_mode = "graph" if config.use_npu_graph else "eager"
    try:
        samples: dict[str, list[float]] = {k: [] for k in runners}
        keys = tuple(runners.keys())
        orders = tuple(
            keys[rot:] + keys[:rot] if rot % 2 == 0 else tuple(reversed(keys[rot:] + keys[:rot]))
            for rot in range(len(keys) * 2)
        )

        acl_ok = False
        if config.flush_l2:
            acl_ok, _rc, _err = _try_acl_l2_flush()
            eviction_pair = _make_l2_eviction_pair(torch_mod, eff_l2_bytes)

        if config.use_npu_graph:
            graphs = {
                key: _capture_gather_graph(torch_mod, fn, config.warmup)
                for key, fn in runners.items()
            }
            if config.flush_l2:
                for step in range(config.iters):
                    for key in orders[step % len(orders)]:
                        g = graphs[key]
                        samples[key].append(
                            _time_single_call_us(
                                torch_mod,
                                g.replay,
                                flush_l2=True,
                                eviction_pair=eviction_pair,
                                use_acl_flush=acl_ok,
                            )
                        )
            else:
                blocks = max(4, min(config.iters, 8))
                replays_per_block = max(5, config.iters // blocks)
                for step in range(blocks):
                    for key in orders[step % len(orders)]:
                        samples[key].append(
                            _time_warm_graph_batch_us(torch_mod, graphs[key], replays_per_block)
                        )
        else:
            for _ in range(max(2, config.warmup)):
                for fn in runners.values():
                    fn()
            torch_mod.npu.synchronize()
            for step in range(config.iters):
                for key in orders[step % len(orders)]:
                    samples[key].append(
                        _time_single_call_us(
                            torch_mod,
                            runners[key],
                            flush_l2=config.flush_l2,
                            eviction_pair=eviction_pair,
                            use_acl_flush=acl_ok,
                        )
                    )

        real_us = float(statistics.median(samples["real"]))
        swiz_us = float(statistics.median(samples["swizzled"]))
        contig_us = float(statistics.median(samples["contiguous"]))

        # Total HBM traffic across all 3 matched 2-gather layouts: read (K + V) + write (out_k + out_v).
        bytes_moved = 4 * config.selected_blocks * plane_bytes
        real_gbps = bytes_moved / (real_us * 1e3)
        swiz_gbps = bytes_moved / (swiz_us * 1e3)
        contig_gbps = bytes_moved / (contig_us * 1e3)
        l_star_us = sim_l_star_us if sim_l_star_us is not None else bytes_moved / (eff_hbm_gbps * 1e3)

        fused_us: float | None = None
        fused_gbps: float | None = None
        fused_bytes_moved: int | None = None
        if "fused_swizzled" in samples:
            fused_us = float(statistics.median(samples["fused_swizzled"]))
            # Exact padding-inclusive traffic: read full padded row + write full padded row.
            fused_bytes_moved = 2 * config.selected_blocks * swizzled_layout_stride
            fused_gbps = fused_bytes_moved / (fused_us * 1e3)

        diagnostic = run_three_way_stride_diagnostic(
            StrideBenchmarkInputs(
                region=region,
                real_stride_us=real_us,
                contiguous_us=contig_us,
                l_star_us=l_star_us,
            )
        )
        return NpuStrideProbeResult(
            real_stride_us=real_us,
            swizzled_stride_us=swiz_us,
            contiguous_us=contig_us,
            real_bandwidth_gbps=real_gbps,
            swizzled_bandwidth_gbps=swiz_gbps,
            contiguous_bandwidth_gbps=contig_gbps,
            bytes_moved=bytes_moved,
            real_layout_stride=real_layout_stride,
            contiguous_layout_stride=contiguous_layout_stride,
            diagnostic=diagnostic,
            swizzled_layout_stride=swizzled_layout_stride,
            gather_count=2,
            execution_mode=execution_mode,
            flush_l2=config.flush_l2,
            fused_swizzled_us=fused_us,
            fused_swizzled_bandwidth_gbps=fused_gbps,
            fused_bytes_moved=fused_bytes_moved,
        )
    finally:
        graphs.clear()
        eviction_pair = None
        torch_mod.npu.empty_cache()


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m mindie_agent.kernel.target_kit.stride_diagnostic",
        description="Run live Ascend NPU 3-way KV stride bandwidth diagnostic (interleaved vs swizzled vs contiguous).",
    )
    parser.add_argument("--num-blocks", type=int, default=4096, help="Total KV pool blocks")
    parser.add_argument("--block-size", type=int, default=128, help="Tokens per KV block")
    parser.add_argument("--num-kv-heads", type=int, default=1, help="KV heads per block")
    parser.add_argument("--head-dim", type=int, default=256, help="Head dimension")
    parser.add_argument("--selected", "--selected-blocks", dest="selected_blocks", type=int, default=512,
                        help="Selected blocks gathered per step")
    parser.add_argument("--dtype", type=str, default="bf16", help="Element dtype (bf16, fp16, fp8_e4m3, fp32)")
    parser.add_argument("--swizzle-pad-elems", type=int, default=0,
                        help="Bank-swizzle pad elements per block (0 = auto 512 B pad)")
    parser.add_argument("--iters", type=int, default=30, help="Interleaved timed iterations per layout")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations prior to timing/capture")
    parser.add_argument("--no-flush-l2", action="store_true", help="Disable cold-L2 eviction between replays")
    parser.add_argument("--use-npu-graph", action="store_true", help="Measure all layouts inside NPUGraph replay")
    parser.add_argument("--measure-fused-gather", action="store_true",
                        help="Also report a separate 1-gather fused padded swizzled experiment")
    parser.add_argument("--sku", type=str, default=None, help="Optional SKU/alias (A5, A3, Ascend910_9362, ...)")
    parser.add_argument("--sim-l-star-us", type=float, default=None, help="Optional Sim L* floor in microseconds")
    parser.add_argument("--hbm-peak-gbps", type=float, default=None,
                        help="Peak HBM bandwidth (GB/s) for automatic L* computation (default from SKU/A5=4000)")
    parser.add_argument("--region", type=str, default="qsa_kv", help="Region name for CoDesignOrder reporting")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    cfg = NpuStrideProbeConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        selected_blocks=args.selected_blocks,
        dtype=args.dtype,
        swizzle_pad_elems=args.swizzle_pad_elems,
        iters=args.iters,
        warmup=args.warmup,
        flush_l2=not args.no_flush_l2,
        use_npu_graph=args.use_npu_graph,
        measure_fused_gather=args.measure_fused_gather,
    )
    result = probe_npu_stride_bandwidth(
        cfg,
        sim_l_star_us=args.sim_l_star_us,
        hbm_peak_gbps=args.hbm_peak_gbps,
        region=args.region,
        sku=args.sku,
    )
    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(
            f"region={result.diagnostic.region} mode={result.execution_mode} flush_l2={result.flush_l2} "
            f"gathers={result.gather_count} classification={result.diagnostic.classification} "
            f"real={result.real_stride_us:.2f}us ({result.real_bandwidth_gbps:.1f} GB/s, stride={result.real_layout_stride}B) "
            f"swizzled={result.swizzled_stride_us:.2f}us ({result.swizzled_bandwidth_gbps:.1f} GB/s, stride={result.swizzled_layout_stride}B) "
            f"contiguous={result.contiguous_us:.2f}us ({result.contiguous_bandwidth_gbps:.1f} GB/s, stride={result.contiguous_layout_stride}B) "
            f"penalty={result.diagnostic.layout_penalty_x:.2f}x l_star={result.diagnostic.l_star_us:.2f}us"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
