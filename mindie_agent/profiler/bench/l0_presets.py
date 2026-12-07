# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-data L0 SKU microbench preset emitter targeting ``mindie-bench-plan/2``.

[Role]
  Compile minimal hardware L0 calibration presets (completion minima, GEMM,
  grouped-MoE routing histograms, and host DMA IO) into a sealed
  ``mindie-bench-plan/2`` plan whose execution delegates 100% to
  ``campaign_runner.run_campaign``.  Replaces the retired 647-line monolith.

[Invariants]
  * Pure CPU data emitter (``DEV-ZERO-CTX``): zero ``torch``, ``torch_npu``,
    or ``mindie_sim`` imports, and zero execution/timing logic.
  * Arch-gated dtypes: A2/A3 refuse native FP8; A5 enables FP8/MXFP8/MXFP4/HiF8.
  * ``group_list`` is always an integer list conserving total tokens ``M``.

[Timeouts & Locks]
  Pure in-memory plan construction; no locks, timers, or I/O.

[Side-Effect Policy]
  None; returns fresh plan dicts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from mindie_agent.profiler.sources.events import ProfilerUsageError

from .campaign_store import (
    PLAN_V2_SCHEMA,
    canonical_case_id,
    canonical_key_digest,
    normalize_canonical_key,
    seal_payload,
)
from .env_fingerprint import infer_soc_arch
from .operators_common import A5_ONLY_FP8_DTYPES, matmul_flops, validate_dtype_for_arch
from .profiles import profile_section

_CFG = profile_section("sku_microbench")
_SIG_VER = int(profile_section("campaign")["sig_version"])
DAV_2201 = "DAV_2201"
A2_SKUS = ("Ascend910B1", "Ascend910B2", "Ascend910B2C", "Ascend910B3", "Ascend910B4", "Ascend910B4-1")
A3_SKUS = ("Ascend910_9391", "Ascend910_9392", "Ascend910_9381", "Ascend910_9382", "Ascend910_9372", "Ascend910_9362")
A5_SKUS = ("Ascend950DT_9581", "Ascend950DT_9582", "Ascend950PR_9579", "Ascend950PR_958b")
SUPPORTED_SKUS = (DAV_2201, *A2_SKUS, *A3_SKUS, *A5_SKUS)
BASE_DTYPES = ("bf16", "fp16", "int8", "w4a8")
A5_EXTRA_DTYPES = ("fp8_e4m3", "fp8_e5m2", "mxfp8", "mxfp4", "hif8")
DOMAIN_IDS = tuple(int(k) for k, name in _CFG["domain_names"].items() if name != "attention_state")
_DMA = {**dict.fromkeys(A2_SKUS, "pcie_dma"), **dict.fromkeys(A3_SKUS, "hccs_dma"), **dict.fromkeys(A5_SKUS, "ub_dma")}


def supported_dtypes_for_sku(sku: str) -> tuple[str, ...]:
    """Return arch-gated dtypes supported by ``sku``."""
    return (*BASE_DTYPES, *A5_EXTRA_DTYPES) if infer_soc_arch(sku) == "A5" else BASE_DTYPES


def uniform_counts(experts: int, tokens: int) -> list[int]:
    """Integer uniform routing histogram conserving ``tokens``."""
    if experts < 1 or tokens < 0:
        raise ProfilerUsageError("bench_routing_shape_invalid")
    q, rem = divmod(int(tokens), int(experts))
    return [q + (1 if idx < rem else 0) for idx in range(int(experts))]


def zipf_counts(experts: int, tokens: int, exponent: float | None = None) -> list[int]:
    """Deterministic integer Zipf routing histogram conserving ``tokens``."""
    exp = float(_CFG["zipf_exponent"] if exponent is None else exponent)
    if experts < 1 or tokens < 0 or exp <= 0:
        raise ProfilerUsageError("bench_routing_shape_invalid")
    weights = [1.0 / float(idx + 1) ** exp for idx in range(int(experts))]
    total = sum(weights)
    raw = [int(tokens) * w / total for w in weights]
    counts = [int(math.floor(v)) for v in raw]
    for i in sorted(range(int(experts)), key=lambda idx: (-(raw[idx] - counts[idx]), idx))[: max(0, int(tokens) - sum(counts))]:
        counts[i] += 1
    return counts


def _l0_case(idx: int, sku: str, arch: str, mode: str, spec: tuple[int, str, str, str, dict[str, Any], str, str, dict[str, Any]]) -> dict[str, Any]:
    dom, bld, abi_sym, dt, shp, lay, sp, ext = spec
    dtypes = {"input": dt, "output": dt}
    if bld == "matmul" and dt == "int8":
        dtypes["weight_scale"] = "fp32"
    key = normalize_canonical_key({
        "sig_version": _SIG_VER, "kind": "operator", "sku": sku, "soc_arch": arch,
        "abi_backend": "cann_aclnn", "upstream_abi": abi_sym, "bench_builder": bld,
        "canonical_shapes": dict(shp), "dtypes": dtypes,
        "layouts": {"input": lay, "output": lay}, "per_expert_token_counts": ext.get("group_list"),
        "capture_mode": mode, "residency": "cold_hbm",
        "op_attrs": {k: v for k, v in ext.items() if k not in {"group_list", "work_bytes", "work_flops"}},
    })
    digest, cid = canonical_key_digest(key), canonical_case_id(key)
    node = {"node_id": "n0", "kind": "operator", "builder": bld, "op": bld, "upstream_abi": abi_sym,
            "abi_backend": "cann_aclnn", "dtype": dt, "layout": lay, "shape": dict(shp), **ext}
    return {
        "acquisition_uid": f"l0-{idx:04d}", "case_id": cid, "canonical_key_digest": digest,
        "canonical_key": key, "dtype": dt, "kind": "operator", "level": "L1", "boundary": "device_kernel",
        "split": sp, "phase": "decode" if mode == "aclgraph" else "prefill", "stage": "s0_local",
        "capture_mode": mode, "residency": "cold_hbm", "clock_operator": "elapsed_span",
        "work_flops": int(ext.get("work_flops") or 0), "work_bytes": int(ext.get("work_bytes") or 0),
        "nodes": [node], "edges": [], "timed_boundary": {"include": ["n0"]},
        "identities": {"domain": dom},
    }


def build_l0_plan(
    *, sku: str = DAV_2201, domains: Sequence[int] | None = None,
    dtypes: Sequence[str] | None = None, capture_modes: Sequence[str] = ("eager",),
) -> dict[str, Any]:
    """Emit a pure-data ``mindie-bench-plan/2`` for minimal L0 hardware presets."""
    if sku not in SUPPORTED_SKUS:
        raise ProfilerUsageError(f"bench_sku_unsupported: {sku!r}")
    arch, allowed = infer_soc_arch(sku), supported_dtypes_for_sku(sku)
    req_dt = list(dtypes) if dtypes else list(BASE_DTYPES)
    for dt in req_dt:
        if dt in A5_ONLY_FP8_DTYPES:
            validate_dtype_for_arch(dt, arch)
        if dt not in allowed:
            raise ProfilerUsageError(f"bench_dtype_unsupported: {dt!r}")
    sel = sorted(set(int(d) for d in (DOMAIN_IDS if domains is None else domains)))
    if any(d not in DOMAIN_IDS for d in sel):
        raise ProfilerUsageError(f"bench_domain_unknown: {sel}")
    d1, d2, d3, d5 = DOMAIN_IDS
    held_m, proto = set(int(v) for v in _CFG["heldout_m"]), _DMA.get(sku, "host_dma")
    specs: list[tuple[int, str, str, str, dict[str, Any], str, str, dict[str, Any]]] = []
    if d1 in sel:
        specs.extend([
            (d1, "empty_event_pair", "empty_event_pair", "bf16", {}, "ND", "train", {}),
            (d1, "vector_add", "aclnnAdd", "bf16", {"tokens": 1, "width": 1}, "ND", "train", {}),
            (d1, "rms_norm", "aclnnRmsNorm", "bf16", {"tokens": 1, "width": int(_CFG["d1_norm_width"])}, "ND", "train", {}),
        ])
    if d2 in sel:
        for dt in req_dt:
            for m, n, k in _CFG["gemm_shapes"]:
                specs.append((d2, "matmul", "aclnnMatmul", dt, {"m": int(m), "n": int(n), "k": int(k)}, "KN", "heldout" if int(m) in held_m else "train", {"work_flops": matmul_flops(int(m), int(k), int(n))}))
    if d3 in sel:
        experts, k, n = _CFG["routing_expert_shapes"][0]
        toks = int(_CFG["routing_tokens"][1])
        for dt in req_dt:
            for dist, gl in (("uniform", uniform_counts(int(experts), toks)), ("zipf_s1.2", zipf_counts(int(experts), toks))):
                specs.append((d3, "grouped_matmul", "aclnnGroupedMatmulV5", dt, {"e": int(experts), "k": int(k), "n": int(n), "m": toks}, "ND", "train", {"group_list": gl, "group_list_type": 1, "distribution": dist}))
    if d5 in sel:
        for size in _CFG["pinned_copy_sizes"]:
            specs.append((d5, "pinned_copy", "aclrtMemcpyAsync", "bf16", {"bytes": int(size), "direction": "h2d", "transfer_protocol": proto}, "ND", "train", {"work_bytes": int(size), "direction": "h2d", "transfer_protocol": proto}))
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mode in capture_modes:
        for spec in specs:
            c = _l0_case(len(cases) + 1, sku, arch, str(mode), spec)
            if c["case_id"] not in seen:
                seen.add(c["case_id"])
                cases.append(c)
    return seal_payload({
        "schema": PLAN_V2_SCHEMA, "plan_id": f"l0-{sku.lower()}", "plan_kind": "sku_onboarding",
        "sku": sku, "soc_arch": arch, "stage": "s0_local", "world_size": 1,
        "cache_partition": "shared", "training_manifest_sha256": None,
        "cases": cases, "reverse_index": {c["case_id"]: [] for c in cases},
    }, "plan_sha256")


__all__ = [
    "A2_SKUS", "A3_SKUS", "A5_EXTRA_DTYPES", "A5_SKUS", "BASE_DTYPES",
    "DAV_2201", "DOMAIN_IDS", "SUPPORTED_SKUS", "build_l0_plan",
    "supported_dtypes_for_sku", "uniform_counts", "zipf_counts",
    "BENCH_SUITES", "HARDWARE_CAPABILITY_GUARDS", "HardwareCapabilityGuard",
    "build_bench_suite_plan", "evaluate_hardware_guards", "parse_bench_suites",
]


BENCH_SUITES = ("kv_cache", "dsa_mla", "w4a8_aiv", "p15_launch_floor")


def parse_bench_suites(raw: str) -> tuple[str, ...]:
    """Parse a single suite name or comma-separated suite list without duplicates."""
    tokens = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    if not tokens:
        raise ProfilerUsageError(
            f"invalid benchmark suite: expected one or more of {', '.join(BENCH_SUITES)}"
        )
    ordered: list[str] = []
    for token in tokens:
        if token not in BENCH_SUITES:
            raise ProfilerUsageError(
                f"invalid benchmark suite {token!r}: expected {', '.join(BENCH_SUITES)}"
            )
        if token not in ordered:
            ordered.append(token)
    return tuple(ordered)


@dataclass(frozen=True, slots=True)
class HardwareCapabilityGuard:
    guard_id: str
    arch: str
    op_name: str
    action: Literal["skip", "require_attr", "cap_bytes"]
    reason: str
    required_attr: str | None = None
    required_value: int | str | None = None
    max_bytes: int | None = None
    driver_version: str | None = None


HARDWARE_CAPABILITY_GUARDS: tuple[HardwareCapabilityGuard, ...] = (
    HardwareCapabilityGuard(
        "arch22_ez1001_transpose_bmm", "A3", "npu_transpose_batchmatmul", "skip",
        "A3 Arch2201 raises EZ1001 on aclnnTransposeBatchMatMul",
    ),
    HardwareCapabilityGuard(
        "arch35_add_rms_norm_bias_absent", "A5", "aclnnAddRmsNormBias", "skip",
        "A5 Arch35 runtime does not expose aclnnAddRmsNormBias",
    ),
    HardwareCapabilityGuard(
        "arch35_w4a8_group_size_256", "A5", "w4a8_quant_matmul", "require_attr",
        "A5 W4A8 requires groupSize=256", required_attr="group_size", required_value=256,
    ),
    HardwareCapabilityGuard(
        "arch35_mega_moe_dispatch_quant_mode", "A5", "mega_moe", "require_attr",
        "A5 mega_moe requires explicit dispatch_quant_mode", required_attr="dispatch_quant_mode",
    ),
    HardwareCapabilityGuard(
        "arch35_25_6_rc1_hccl_rs_cap", "A5", "reduce_scatter", "cap_bytes",
        "A5 driver 25.6.rc1 hangs on reduce_scatter >= 4 MiB",
        max_bytes=2 * 1024 * 1024, driver_version="25.6.rc1",
    ),
    HardwareCapabilityGuard(
        "arch35_25_6_rc1_hccl_ag_cap", "A5", "all_gather", "cap_bytes",
        "A5 driver 25.6.rc1 hangs on all_gather >= 8 MiB",
        max_bytes=4 * 1024 * 1024, driver_version="25.6.rc1",
    ),
)


def evaluate_hardware_guards(
    arch: str, op_name: str, *, driver_version: str | None = None,
) -> tuple[HardwareCapabilityGuard, ...]:
    normalized = arch.strip().upper()
    if normalized in {"DAV_2201", "ARCH2201"}:
        normalized = "A3"
    if op_name == "transpose_batchmatmul":
        op_name = "npu_transpose_batchmatmul"
    return tuple(
        guard for guard in HARDWARE_CAPABILITY_GUARDS
        if guard.arch == normalized and guard.op_name == op_name
        and (guard.driver_version is None
             or (driver_version is not None and guard.driver_version in driver_version))
    )


@dataclass(frozen=True, slots=True)
class _SuiteCase:
    op: str
    abi: str
    dtype: str
    output_dtype: str
    shape: dict[str, int]
    layout: str = "ND"
    attrs: tuple[tuple[str, int | str], ...] = ()


def _suite_specs(suite: str, arch: str) -> list[_SuiteCase]:
    if suite == "kv_cache":
        return [
            _SuiteCase(op, abi, dtype, dtype,
                       {"kv_heads": heads, "head_dim": dim, "width": heads * dim,
                        "block_size": block, "tokens": tokens, "kv_len": tokens},
                       layout, (("cache_mode", layout),))
            for dtype in ("bf16", "fp16", "int8")
            for heads, dim, block, tokens in ((1, 128, 128, 1), (2, 256, 128, 64), (8, 128, 64, 256))
            for op, abi, layout in (
                ("scatter_pa_kv_cache", "aclnnScatterPaKvCache", "PA_NZ"),
                ("scatter_pa_kv_cache", "aclnnScatterPaKvCache", "Norm"),
                ("scatter_pa_cache", "aclnnScatterPaCache", "Norm"),
            )
        ]
    if suite == "dsa_mla":
        cases: list[_SuiteCase] = []
        for tokens in (1, 16, 64):
            cases.extend((
                _SuiteCase("sparse_flash_attention", "aclnnSparseFlashAttention", "bf16", "bf16",
                           {"tokens": tokens, "sequences": tokens, "q_len": 1, "kv_len": 2048,
                            "heads": 16, "kv_heads": 1, "head_dim": 512, "topk": 128, "block_size": 128},
                           "PA_BSND"),
                _SuiteCase("lightning_indexer", "aclnnLightningIndexer", "bf16", "int32",
                           {"tokens": tokens, "sequences": tokens, "q_len": 1, "kv_len": 2048,
                            "heads": 64, "head_dim": 128, "width": 8192, "topk": 128, "block_size": 128},
                           "PA_BSND"),
                _SuiteCase("kv_rmsnorm_rope_cache", "aclnnKvRmsNormRopeCache", "bf16", "bf16",
                           {"tokens": tokens, "kv_lora_rank": 512, "rope_dim": 64, "block_size": 128}),
                _SuiteCase("transpose_batchmatmul", "aclnnTransposeBatchMatMul", "bf16", "bf16",
                           {"batch": tokens, "heads": 16, "k": 128, "n": 512}),
            ))
            if arch == "A5":
                cases.append(_SuiteCase("dynamic_mx_quant", "aclnnDynamicMxQuant", "bf16", "mxfp8",
                                        {"tokens": tokens, "width": 4096}))
        return cases
    if suite == "w4a8_aiv":
        return [
            item for tokens in (1, 16, 128) for item in (
                _SuiteCase("dynamic_quant", "aclnnDynamicQuantV2", "bf16", "int8",
                           {"tokens": tokens, "width": 4096}),
                _SuiteCase("swiglu", "aclnnSwiGlu", "bf16", "bf16",
                           {"tokens": tokens, "width": 4096}),
                _SuiteCase("add_rms_norm_quant", "aclnnAddRmsNormDynamicQuantV2", "bf16", "int8",
                           {"tokens": tokens, "width": 4096}),
                _SuiteCase("dequant_swiglu_quant", "aclnnDequantSwigluQuant", "int32", "int8",
                           {"tokens": tokens, "width": 4096}),
                _SuiteCase("quant_matmul",
                           "aclnnGroupedMatmul" if arch == "A5" else "aclnnQuantMatmulWeightNz",
                           "w4a8" if arch == "A5" else "int8", "bf16",
                           {"m": tokens, "k": 4096, "n": 4096},
                           "ND" if arch == "A5" else "FRACTAL_NZ",
                           (("weight_scale_dtype", "int64" if arch == "A5" else "fp32"), ("act_scale_dtype", "fp32"))),
            )
        ]
    return [
        *(_SuiteCase("matmul", "aclnnMatmul", "bf16", "bf16", {"m": m, "k": k, "n": n})
          for m, k, n in ((1, 16, 16), (16, 16, 16), (64, 128, 64), (128, 128, 128), (1, 4096, 4096))),
        *(_SuiteCase("rms_norm", "aclnnRmsNorm", "bf16", "bf16", {"tokens": 1, "width": width})
          for width in (128, 1024, 4096)),
        *(_SuiteCase("vector_add", "aclnnAdd", "bf16", "bf16", {"tokens": 1, "width": width})
          for width in (128, 1024)),
        *(_SuiteCase(op, abi, "bf16", "bf16", {"tokens": 1, "width": 1024},
                     attrs=(("burst_len", length),))
          for length in (16, 32, 64)
          for op, abi in (("rms_norm", "aclnnRmsNorm"), ("rmsnorm_matmul", "RmsNorm+Matmul"))),
    ]


def build_bench_suite_plan(
    suite: str, *, sku: str = DAV_2201, mode: str = "eager",
    aic_metrics: str = "PipeUtilization", driver_version: str | None = None,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Build and seal a CPU-only profiled suite plan."""
    if suite not in BENCH_SUITES or mode not in ("eager", "aclgraph") or not aic_metrics.strip():
        raise ProfilerUsageError(f"invalid benchmark suite, mode or metrics: {suite}, {mode}, {aic_metrics}")
    if max_cases is not None and (type(max_cases) is not int or max_cases < 1):
        raise ProfilerUsageError("max_cases must be a positive integer")
    arch = "A3" if sku.upper() == DAV_2201 else sku.upper()
    if arch not in ("A2", "A3", "A5"):
        arch = infer_soc_arch(sku)
    if arch == "unknown":
        raise ProfilerUsageError(f"bench_sku_unsupported: {sku!r}")
    cases: list[dict[str, Any]] = []
    skipped = []
    applied: dict[str, HardwareCapabilityGuard] = {}
    for spec in _suite_specs(suite, arch):
        attrs = dict(spec.attrs)
        op_name = "w4a8_quant_matmul" if spec.dtype == "w4a8" else spec.op
        guards = evaluate_hardware_guards(arch, op_name, driver_version=driver_version)
        applied.update((guard.guard_id, guard) for guard in guards)
        blockers = [guard.reason for guard in guards if guard.action == "skip"]
        if spec.op == "transpose_batchmatmul" and arch != "A5":
            skipped.append({"op": spec.op, "shape": spec.shape,
                            "error": "; ".join(blockers) or "transpose_batchmatmul requires A5"})
            continue
        if max_cases is not None and len(cases) >= max_cases:
            continue
        for guard in guards:
            if guard.action == "require_attr" and guard.required_attr is not None and guard.required_value is not None:
                attrs[guard.required_attr] = guard.required_value
        dtypes = {"input": spec.dtype, "output": spec.output_dtype}
        if spec.op == "quant_matmul":
            dtypes.update(weight_scale=str(attrs["weight_scale_dtype"]), act_scale="fp32")
        key = normalize_canonical_key({
            "sig_version": _SIG_VER, "kind": "operator", "sku": sku, "soc_arch": arch,
            "abi_backend": "cann_aclnn", "upstream_abi": spec.abi, "bench_builder": spec.op,
            "canonical_shapes": spec.shape, "dtypes": dtypes,
            "layouts": {"input": spec.layout}, "capture_mode": mode, "residency": "warm_l2",
            "op_attrs": attrs,
        })
        case_id = canonical_case_id(key)
        node = {"node_id": "n0", "kind": "operator", "builder": spec.op, "op": spec.op,
                "upstream_abi": spec.abi, "abi_backend": "cann_aclnn", "dtype": spec.dtype,
                "output_dtype": spec.output_dtype, "layout": spec.layout, "shape": spec.shape,
                "dtypes": dtypes, **attrs}
        cases.append({
            **node, "acquisition_uid": f"{suite}-{len(cases) + 1:04d}", "case_id": case_id,
            "canonical_key": key, "canonical_key_digest": canonical_key_digest(key),
            "level": "L1", "boundary": "device_kernel", "split": "train", "stage": "s0_local",
            "phase": "decode", "capture_mode": mode, "residency": "warm_l2",
            "clock_operator": "elapsed_span", "nodes": [node], "edges": [],
            "timed_boundary": {"include": ["n0"]},
        })
    return seal_payload({
        "schema": PLAN_V2_SCHEMA, "plan_id": f"{suite}-{sku.lower()}-{mode}", "plan_kind": "profiled_suite",
        "suite": suite, "sku": sku, "soc_arch": arch, "capture_mode": mode, "aic_metrics": aic_metrics,
        "driver_version": driver_version, "hardware_guards_applied": [asdict(guard) for guard in applied.values()],
        "skipped_cases": skipped, "stage": "s0_local", "world_size": 1, "cache_partition": "shared",
        "training_manifest_sha256": None, "cases": cases, "reverse_index": {case["case_id"]: [] for case in cases},
    }, "plan_sha256")
