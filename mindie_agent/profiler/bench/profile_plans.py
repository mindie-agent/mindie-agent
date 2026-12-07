# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declarative stack-calibration profile plans and pure-data L0 plan builders.

[Role]
  Define immutable ``quick`` / ``standard`` / ``full`` calibration profiles
  (``ProfilePlan`` and ``CALIBRATION_PROFILE_PLANS``), arch-aware fabric tier
  and dtype resolution, and pure-CPU ``mindie-bench-plan/2`` emitters for every
  L0 operator family consumed by ``calibrate-stack`` Stages 2 and 3.

[Invariants]
  * Pure CPU stdlib + ``mindie_profiler`` internals only: zero ``mindie_agent``,
    ``mindie_sim``, ``torch``, or ``torch_npu`` imports (``ISO-02`` / ``DEV-ZERO-CTX``).
  * Every numeric budget and sweep dimension is sourced declaratively from
    ``bench_profiles.json`` and ``fabric_probe_presets.json`` (zero magic numbers).
  * Arch-gated dtypes fail closed: A2/A3 refuse native FP8/MXFP8/MXFP4/HiF8;
    A5 enables them explicitly.
  * Every emitted ``mindie-bench-plan/2`` carries a valid ``plan_sha256`` seal,
    canonical ``OPERATOR_BUILDERS`` names, and zero ``predicted_*`` keys.

[Timeouts & Locks]
  Pure in-memory plan construction; zero locks, subprocesses, or device calls.

[Side-Effect Policy]
  Read-only access to packaged declarative JSON manifests; returns fresh dicts
  and immutable frozen dataclasses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ..sources.assets import (
    FABRIC_PROBE_SUPPORTED_OPS as SUPPORTED_OPS,
)
from ..sources.assets import (
    fabric_probe_default_sizes,
    load_fabric_probe_presets,
)
from ..sources.events import ProfilerUsageError
from .campaign_store import (
    PLAN_V2_SCHEMA,
    canonical_case_id,
    canonical_key_digest,
    normalize_canonical_key,
    seal_payload,
)
from .env_fingerprint import DEFAULT_TIMING_PROTOCOL_ID, infer_soc_arch
from .l0_presets import (
    A5_EXTRA_DTYPES,
    BASE_DTYPES,
    DAV_2201,
    SUPPORTED_SKUS,
    supported_dtypes_for_sku,
    uniform_counts,
    zipf_counts,
)
from .operators_common import A5_ONLY_FP8_DTYPES, matmul_flops, validate_dtype_for_arch
from .profiles import profile_section

_FABRIC_DEFAULTS = load_fabric_probe_presets()["defaults"]
DEFAULT_SIZES = fabric_probe_default_sizes()

CALIBRATION_PROFILES: tuple[str, ...] = ("quick", "standard", "full")
VALID_CAPTURE_MODES: tuple[str, ...] = ("eager", "aclgraph")
FABRIC_SIZE_BUCKET_NAMES: tuple[str, ...] = ("small", "medium", "large")

DEFAULT_OP_FAMILIES: tuple[str, ...] = (
    "matmul",
    "gmm",
    "mla",
    "fia",
    "moe",
    "norm",
    "quant",
    "recurrent",
    "dma",
)
QUICK_OP_FAMILIES: tuple[str, ...] = ("matmul", "gmm", "mla", "fia", "norm", "dma")
QUICK_FABRIC_COLLECTIVES: tuple[str, ...] = ("all_reduce", "all_gather", "all_to_all")

OP_FAMILY_BUILDERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "matmul": ("matmul", "quant_matmul"),
        "gmm": ("grouped_matmul", "grouped_matmul_swiglu_quant"),
        "mla": (
            "absorbed_mla",
            "mla_prolog_v2",
            "mla_prolog_v3",
            "sparse_flash_attention",
            "mixed_quant_sparse_mla",
            "lightning_indexer",
            "mla_kv_compressor",
        ),
        "fia": (
            "fused_infer_attention",
            "fusion_attention",
            "incre_flash_attention",
            "scatter_pa_kv_cache",
        ),
        "moe": (
            "moe_gating_topk",
            "moe_init_routing",
            "moe_token_permute",
            "moe_token_unpermute",
            "mc2_dispatch",
            "mc2_combine",
        ),
        "norm": (
            "rms_norm",
            "add_rms_norm",
            "layer_norm",
            "rotary_embedding",
            "swiglu",
            "geglu",
        ),
        "quant": (
            "rms_norm_quant",
            "add_rms_norm_quant",
            "dynamic_quant",
            "dtype_cast",
            "dequant_situ_quant",
        ),
        "recurrent": (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "chunk_kda_fwd",
            "hc_pre",
            "hc_post",
        ),
        "dma": ("empty_event_pair", "empty_launch", "mte2_transfer", "pinned_copy"),
    }
)

_UNITS_CFG = profile_section("units")
_TIMING_CFG = profile_section("timing")
_CAMPAIGN_CFG = profile_section("campaign")
_SKU_CFG = profile_section("sku_microbench")
_OP_CFG = profile_section("operators")

_KIB = int(_UNITS_CFG["kib"])
_MIB = int(_UNITS_CFG["mib"])
_SIG_VER = int(_CAMPAIGN_CFG["sig_version"])
_DEFAULT_WARMUPS = int(_TIMING_CFG["warmups"])
_DEFAULT_TRIALS = int(_TIMING_CFG["trials"])
_DEFAULT_REPEATS = int(_TIMING_CFG["repeats"])
_QUICK_WARMUPS = max(1, _DEFAULT_WARMUPS // 2)
_QUICK_TRIALS = 1
_QUICK_REPEATS = max(2, _DEFAULT_REPEATS // 2)

_QUICK_MAX_CASES = int(_SKU_CFG["cross_batches"][0])
_STANDARD_MAX_CASES = int(_SKU_CFG["cross_batches"][1])
_FULL_MAX_CASES = int(_SKU_CFG["cross_batches"][2])

_QUICK_TIMEOUT_S = float(_FABRIC_DEFAULTS["default_duration_s"]) * 2
_STANDARD_TIMEOUT_S = float(_CAMPAIGN_CFG["rendezvous_timeout_s"])
_FULL_TIMEOUT_S = float(_FABRIC_DEFAULTS["max_duration_s"])

_SMALL_BUCKET_MAX_BYTES = _KIB * int(_SKU_CFG["narrow_n"][0])
_MEDIUM_BUCKET_MAX_BYTES = int(_SKU_CFG["heldout_fabric_bytes"][2])
_QUICK_LARGE_MAX_BYTES = _MIB * int(_SKU_CFG["narrow_n"][0])

_RANK_2 = int(_SKU_CFG["multi_rank_world_sizes"][0])
_RANK_4 = int(_SKU_CFG["multi_rank_world_sizes"][1])
_RANK_8 = int(_FABRIC_DEFAULTS["default_ranks_per_node"])
_RANK_16 = int(_FABRIC_DEFAULTS["default_world_size"])

_QUICK_RANKS: tuple[int, ...] = (_RANK_2, _RANK_4, _RANK_8)
_EXTENDED_RANKS: tuple[int, ...] = (_RANK_2, _RANK_4, _RANK_8, _RANK_16)

_A2_TIERS_QUICK: tuple[str, ...] = ("a2_hccs_mesh_2p", "a2_hccs_mesh_4p", "a2_hccs_mesh_8p")
_A3_TIERS_QUICK: tuple[str, ...] = ("intra_package_sio", "intra_node_hccs", "intra_node_hccs_sw4")
_A5_TIERS_QUICK: tuple[str, ...] = ("intra_package_sio", "a5_ub_mesh_8p")
_A5_TIERS_FULL: tuple[str, ...] = ("intra_package_sio", "a5_ub_mesh_8p", "a5_ub_mesh_16p")
_GENERIC_TIERS: tuple[str, ...] = ("intra_package_sio", "intra_node_hccs")


def _partition_fabric_sizes(*, cap_bytes: int | None = None) -> Mapping[str, tuple[int, ...]]:
    admitted = tuple(
        int(sz) for sz in DEFAULT_SIZES if cap_bytes is None or int(sz) <= cap_bytes
    )
    small = tuple(sz for sz in admitted if sz <= _SMALL_BUCKET_MAX_BYTES)
    medium = tuple(sz for sz in admitted if _SMALL_BUCKET_MAX_BYTES < sz <= _MEDIUM_BUCKET_MAX_BYTES)
    large = tuple(sz for sz in admitted if sz > _MEDIUM_BUCKET_MAX_BYTES)
    return MappingProxyType({"small": small, "medium": medium, "large": large})


_QUICK_SIZE_BUCKETS = _partition_fabric_sizes(cap_bytes=_QUICK_LARGE_MAX_BYTES)
_FULL_SIZE_BUCKETS = _partition_fabric_sizes(cap_bytes=None)


@dataclass(frozen=True, slots=True)
class ProfilePlan:
    """Immutable calibration sweep plan for one profile tier and target SKU/architecture."""

    profile: str
    sku: str | None
    soc_arch: str
    op_families: tuple[str, ...]
    dtypes: tuple[str, ...]
    capture_modes: tuple[str, ...]
    fabric_tiers: tuple[str, ...]
    fabric_collectives: tuple[str, ...]
    fabric_size_buckets: Mapping[str, tuple[int, ...]]
    fabric_rank_groups: tuple[int, ...]
    fabric_regimes: tuple[str, ...]
    warmups: int
    trials: int
    repeats: int
    max_cases_per_family: int
    unit_timeout_s: float
    include_heldout: bool
    include_one_layer_subgraph: bool
    timing_protocol_id: str = DEFAULT_TIMING_PROTOCOL_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "op_families": list(self.op_families),
            "dtypes": list(self.dtypes),
            "capture_modes": list(self.capture_modes),
            "fabric_tiers": list(self.fabric_tiers),
            "fabric_collectives": list(self.fabric_collectives),
            "fabric_size_buckets": {k: list(v) for k, v in self.fabric_size_buckets.items()},
            "fabric_rank_groups": list(self.fabric_rank_groups),
            "fabric_regimes": list(self.fabric_regimes),
            "warmups": self.warmups,
            "trials": self.trials,
            "repeats": self.repeats,
            "max_cases_per_family": self.max_cases_per_family,
            "unit_timeout_s": self.unit_timeout_s,
            "include_heldout": self.include_heldout,
            "include_one_layer_subgraph": self.include_one_layer_subgraph,
            "timing_protocol_id": self.timing_protocol_id,
        }


def _resolve_fabric_tiers(soc_arch: str, profile: str, *, multi_node: bool) -> tuple[str, ...]:
    if soc_arch == "A2":
        tiers = list(_A2_TIERS_QUICK)
        if multi_node:
            tiers.append("inter_node_roce")
        return tuple(tiers)
    if soc_arch == "A3":
        tiers = list(_A3_TIERS_QUICK)
        if multi_node:
            tiers.append("inter_node_superpod")
        return tuple(tiers)
    if soc_arch == "A5":
        tiers = list(_A5_TIERS_QUICK if profile == "quick" else _A5_TIERS_FULL)
        if multi_node:
            tiers.append("inter_node_superpod")
        return tuple(tiers)
    tiers = list(_GENERIC_TIERS)
    if multi_node:
        tiers.append("inter_node_roce")
    return tuple(tiers)


def _resolve_default_dtypes(soc_arch: str, profile: str) -> tuple[str, ...]:
    if profile == "quick":
        return ("bf16", "fp16", "int8")
    if soc_arch == "A5":
        return (*BASE_DTYPES, *A5_EXTRA_DTYPES[:2], "mxfp8", "mxfp4")
    return BASE_DTYPES


def _validate_dtypes(dtypes: Sequence[str], soc_arch: str) -> tuple[str, ...]:
    cleaned: list[str] = []
    allowed = (*BASE_DTYPES, *A5_EXTRA_DTYPES) if soc_arch == "A5" else BASE_DTYPES
    for raw in dtypes:
        token = str(raw or "").strip().lower()
        if not token:
            continue
        if token in A5_ONLY_FP8_DTYPES:
            validate_dtype_for_arch(token, soc_arch if soc_arch != "unknown" else "A2")
        if soc_arch != "unknown" and token not in allowed:
            raise ProfilerUsageError(f"bench_dtype_unsupported: {token!r} for arch={soc_arch!r}")
        if token not in (*BASE_DTYPES, *A5_EXTRA_DTYPES):
            raise ProfilerUsageError(f"bench_dtype_unsupported: {token!r}")
        if token not in cleaned:
            cleaned.append(token)
    if not cleaned:
        raise ProfilerUsageError("bench_dtypes_empty: at least one dtype is required")
    return tuple(cleaned)


def _validate_ops(ops: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for raw in ops:
        token = str(raw or "").strip().lower()
        if not token:
            continue
        if token not in OP_FAMILY_BUILDERS:
            raise ProfilerUsageError(
                f"bench_op_family_unknown: {token!r} (valid: {', '.join(DEFAULT_OP_FAMILIES)})"
            )
        if token not in cleaned:
            cleaned.append(token)
    if not cleaned:
        raise ProfilerUsageError("bench_ops_empty: at least one operator family is required")
    return tuple(cleaned)


def _validate_capture_modes(modes: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for raw in modes:
        token = str(raw or "").strip().lower()
        if not token:
            continue
        if token not in VALID_CAPTURE_MODES:
            raise ProfilerUsageError(
                f"bench_capture_mode_unknown: {token!r} (valid: {', '.join(VALID_CAPTURE_MODES)})"
            )
        if token not in cleaned:
            cleaned.append(token)
    if not cleaned:
        raise ProfilerUsageError("bench_capture_modes_empty: at least one capture mode is required")
    return tuple(cleaned)


def _validate_ranks(ranks: Sequence[int]) -> tuple[int, ...]:
    cleaned: list[int] = []
    for raw in ranks:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 2:
            raise ProfilerUsageError(f"bench_rank_group_invalid: {raw!r} (must be int >= 2)")
        if raw not in cleaned:
            cleaned.append(raw)
    if not cleaned:
        raise ProfilerUsageError("bench_ranks_empty: at least one rank group is required")
    return tuple(sorted(cleaned))


def get_calibration_profile_plan(
    profile: str,
    *,
    sku: str | None = None,
    ops: Sequence[str] | None = None,
    dtypes: Sequence[str] | None = None,
    capture_modes: Sequence[str] | None = None,
    ranks: Sequence[int] | None = None,
    multi_node: bool = False,
) -> ProfilePlan:
    """Resolve an immutable ``ProfilePlan`` for ``quick`` / ``standard`` / ``full``."""
    prof = str(profile or "").strip().lower()
    if prof not in CALIBRATION_PROFILES:
        raise ProfilerUsageError(
            f"bench_calibration_profile_unknown: {profile!r} (choose from {', '.join(CALIBRATION_PROFILES)})"
        )
    sku_clean = str(sku).strip() if sku is not None and str(sku).strip() else None
    resolved_sku = None if sku_clean in (None, "auto") else sku_clean
    soc_arch = infer_soc_arch(resolved_sku) if resolved_sku is not None else "unknown"

    if prof == "quick":
        default_ops = QUICK_OP_FAMILIES
        default_modes: tuple[str, ...] = ("eager",)
        collectives = QUICK_FABRIC_COLLECTIVES
        buckets = _QUICK_SIZE_BUCKETS
        default_ranks = _QUICK_RANKS
        regimes: tuple[str, ...] = ("isolated",)
        warmups, trials, repeats = _QUICK_WARMUPS, _QUICK_TRIALS, _QUICK_REPEATS
        max_cases = _QUICK_MAX_CASES
        timeout_s = _QUICK_TIMEOUT_S
        include_heldout = False
        include_1layer = False
    elif prof == "standard":
        default_ops = DEFAULT_OP_FAMILIES
        default_modes = VALID_CAPTURE_MODES
        collectives = tuple(SUPPORTED_OPS)
        buckets = _FULL_SIZE_BUCKETS
        default_ranks = _EXTENDED_RANKS
        regimes = ("isolated",)
        warmups, trials, repeats = _DEFAULT_WARMUPS, _DEFAULT_TRIALS, _DEFAULT_REPEATS
        max_cases = _STANDARD_MAX_CASES
        timeout_s = _STANDARD_TIMEOUT_S
        include_heldout = False
        include_1layer = False
    else:
        default_ops = DEFAULT_OP_FAMILIES
        default_modes = VALID_CAPTURE_MODES
        collectives = tuple(SUPPORTED_OPS)
        buckets = _FULL_SIZE_BUCKETS
        default_ranks = _EXTENDED_RANKS
        regimes = ("isolated", "loaded")
        warmups, trials, repeats = _DEFAULT_WARMUPS, _DEFAULT_TRIALS, _DEFAULT_REPEATS
        max_cases = _FULL_MAX_CASES
        timeout_s = _FULL_TIMEOUT_S
        include_heldout = True
        include_1layer = True

    selected_ops = _validate_ops(ops) if ops is not None else default_ops
    selected_dtypes = (
        _validate_dtypes(dtypes, soc_arch)
        if dtypes is not None
        else _resolve_default_dtypes(soc_arch, prof)
    )
    selected_modes = (
        _validate_capture_modes(capture_modes) if capture_modes is not None else default_modes
    )
    selected_ranks = _validate_ranks(ranks) if ranks is not None else default_ranks
    fabric_tiers = _resolve_fabric_tiers(soc_arch, prof, multi_node=multi_node)

    return ProfilePlan(
        profile=prof,
        sku=resolved_sku,
        soc_arch=soc_arch,
        op_families=selected_ops,
        dtypes=selected_dtypes,
        capture_modes=selected_modes,
        fabric_tiers=fabric_tiers,
        fabric_collectives=collectives,
        fabric_size_buckets=buckets,
        fabric_rank_groups=selected_ranks,
        fabric_regimes=regimes,
        warmups=warmups,
        trials=trials,
        repeats=repeats,
        max_cases_per_family=max_cases,
        unit_timeout_s=timeout_s,
        include_heldout=include_heldout,
        include_one_layer_subgraph=include_1layer,
        timing_protocol_id=DEFAULT_TIMING_PROTOCOL_ID,
    )


CALIBRATION_PROFILE_PLANS: Mapping[str, ProfilePlan] = MappingProxyType(
    {name: get_calibration_profile_plan(name) for name in CALIBRATION_PROFILES}
)


def _make_v2_case(
    idx: int,
    *,
    op_family: str,
    sku: str,
    arch: str,
    mode: str,
    builder: str,
    upstream_abi: str,
    dtype: str,
    shape: Mapping[str, Any],
    layout: str = "ND",
    split: str = "train",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ext = dict(extra or {})
    dtypes = {"input": dtype, "output": dtype}
    if builder == "quant_matmul" and dtype not in {"w4a8", "w4a16", "mxfp4", "mxfp8"}:
        dtypes["weight_scale"] = "fp32"
    key = normalize_canonical_key(
        {
            "sig_version": _SIG_VER,
            "kind": "operator",
            "sku": sku,
            "soc_arch": arch,
            "abi_backend": "cann_aclnn",
            "upstream_abi": upstream_abi,
            "bench_builder": builder,
            "canonical_shapes": dict(shape),
            "dtypes": dtypes,
            "layouts": {"input": layout, "output": layout},
            "per_expert_token_counts": ext.get("group_list"),
            "capture_mode": mode,
            "residency": "cold_hbm",
            "op_attrs": {
                k: v for k, v in ext.items() if k not in {"group_list", "work_bytes", "work_flops"}
            },
        }
    )
    digest = canonical_key_digest(key)
    cid = canonical_case_id(key)
    node = {
        "node_id": "n0",
        "kind": "operator",
        "builder": builder,
        "op": builder,
        "upstream_abi": upstream_abi,
        "abi_backend": "cann_aclnn",
        "dtype": dtype,
        "layout": layout,
        "shape": dict(shape),
        **ext,
    }
    return {
        "acquisition_uid": f"cal-{op_family}-{idx:04d}",
        "case_id": cid,
        "canonical_key_digest": digest,
        "canonical_key": key,
        "kind": "operator",
        "level": "L1",
        "boundary": "device_kernel",
        "split": split,
        "phase": "decode" if mode == "aclgraph" else "prefill",
        "stage": "s0_local",
        "capture_mode": mode,
        "residency": "cold_hbm",
        "clock_operator": "elapsed_span",
        "work_flops": int(ext.get("work_flops") or 0),
        "work_bytes": int(ext.get("work_bytes") or 0),
        "nodes": [node],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
        "identities": {"op_family": op_family},
    }


def _family_specs(
    op_family: str,
    *,
    plan: ProfilePlan,
    dtypes: Sequence[str],
) -> list[tuple[str, str, str, dict[str, Any], str, str, dict[str, Any]]]:
    specs: list[tuple[str, str, str, dict[str, Any], str, str, dict[str, Any]]] = []
    held_m = {int(v) for v in _SKU_CFG["heldout_m"]}

    if op_family == "matmul":
        gemm_shapes = _SKU_CFG["gemm_shapes"]
        m_knee_exps = _SKU_CFG["m_knee_exponents"]
        if plan.profile == "quick":
            chosen_shapes = list(gemm_shapes[:2])
        else:
            chosen_shapes = list(gemm_shapes)
            mk_n, mk_k = int(_SKU_CFG["mknee_n"]), int(_SKU_CFG["mknee_k"])
            for exp in m_knee_exps:
                chosen_shapes.append([2 ** int(exp), mk_n, mk_k])
            if plan.include_heldout:
                for hm in _SKU_CFG["heldout_m"]:
                    chosen_shapes.append([int(hm), mk_n, mk_k])
        for dt in dtypes:
            builder = "quant_matmul" if dt not in {"bf16", "fp16"} else "matmul"
            abi_sym = "aclnnQuantMatmulV4" if builder == "quant_matmul" else "aclnnMatmul"
            for m, n, k in chosen_shapes:
                m_i, n_i, k_i = int(m), int(n), int(k)
                split = "heldout" if m_i in held_m else "train"
                specs.append(
                    (
                        builder,
                        abi_sym,
                        dt,
                        {"m": m_i, "n": n_i, "k": k_i},
                        "KN",
                        split,
                        {"work_flops": matmul_flops(m_i, k_i, n_i)},
                    )
                )
        return specs

    if op_family == "gmm":
        expert_shapes = _SKU_CFG["routing_expert_shapes"]
        tok_grid = _SKU_CFG["routing_tokens"]
        chosen_shapes = expert_shapes[:1] if plan.profile == "quick" else expert_shapes
        chosen_toks = tok_grid[:2] if plan.profile == "quick" else tok_grid
        for dt in dtypes:
            for exp_n, k_dim, n_dim in chosen_shapes:
                e_i, k_i, n_i = int(exp_n), int(k_dim), int(n_dim)
                for tok in chosen_toks:
                    t_i = int(tok)
                    specs.append(
                        (
                            "grouped_matmul",
                            "aclnnGroupedMatmulV5",
                            dt,
                            {"e": e_i, "k": k_i, "n": n_i, "m": t_i},
                            "ND",
                            "train",
                            {"group_list": uniform_counts(e_i, t_i), "group_list_type": 1, "distribution": "uniform"},
                        )
                    )
                    if plan.profile != "quick":
                        specs.append(
                            (
                                "grouped_matmul",
                                "aclnnGroupedMatmulV5",
                                dt,
                                {"e": e_i, "k": k_i, "n": n_i, "m": t_i},
                                "ND",
                                "heldout" if plan.include_heldout else "train",
                                {"group_list": zipf_counts(e_i, t_i), "group_list_type": 1, "distribution": "zipf_s1.2"},
                            )
                        )
        return specs

    if op_family == "mla":
        ctx_grid = _SKU_CFG["context_seq_grid"]
        chosen_ctx = ctx_grid[:2] if plan.profile == "quick" else ctx_grid
        latent_dim = int(_SKU_CFG["mla_latent_dim"])
        rope_dim = int(_SKU_CFG["mla_rope_dim"])
        heads = int(_SKU_CFG["attention_heads"])
        for dt in dtypes:
            for seq_len in chosen_ctx:
                s_i = int(seq_len)
                specs.append(
                    (
                        "absorbed_mla",
                        "aclnnFusedInferAttentionScoreV2",
                        dt,
                        {"batch": 1, "seq_len": s_i, "heads": heads, "latent_dim": latent_dim, "rope_dim": rope_dim},
                        "ND",
                        "train",
                        {},
                    )
                )
        return specs

    if op_family == "fia":
        ctx_grid = _SKU_CFG["context_seq_grid"]
        chosen_ctx = ctx_grid[:2] if plan.profile == "quick" else ctx_grid
        heads = int(_SKU_CFG["attention_heads"])
        kv_heads = int(_SKU_CFG["attention_kv_heads"])
        head_dim = int(_SKU_CFG["attention_head_dim"])
        block_size = int(_SKU_CFG["paged_block_size"])
        for dt in dtypes:
            for seq_len in chosen_ctx:
                s_i = int(seq_len)
                specs.append(
                    (
                        "fused_infer_attention",
                        "aclnnFusedInferAttentionScoreV2",
                        dt,
                        {"batch": 1, "seq_len": s_i, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim, "block_size": block_size},
                        "ND",
                        "train",
                        {},
                    )
                )
        return specs

    if op_family == "moe":
        topk = int(_OP_CFG["topk_gating_default"])
        tok_grid = _SKU_CFG["routing_tokens"]
        chosen_toks = tok_grid[:2] if plan.profile == "quick" else tok_grid
        experts = int(_SKU_CFG["routing_expert_shapes"][0][0])
        for dt in dtypes:
            for tok in chosen_toks:
                t_i = int(tok)
                specs.append(
                    ("moe_gating_topk", "aclnnMoeGatingTopKSoftmax", dt, {"tokens": t_i, "experts": experts, "topk": topk}, "ND", "train", {})
                )
                specs.append(
                    ("moe_init_routing", "aclnnMoeInitRoutingV2", dt, {"tokens": t_i, "experts": experts, "topk": topk}, "ND", "train", {})
                )
        return specs

    if op_family == "norm":
        widths = _OP_CFG["hc_pre_width_candidates"]
        chosen_widths = (int(_SKU_CFG["d1_norm_width"]), int(widths[0])) if plan.profile == "quick" else tuple(int(w) for w in widths[:2]) + (int(widths[-1]),)
        toks = (1, int(_SKU_CFG["routing_tokens"][0]))
        for dt in dtypes:
            for width in chosen_widths:
                for tok in toks:
                    specs.append(("rms_norm", "aclnnRmsNorm", dt, {"tokens": tok, "width": width}, "ND", "train", {}))
                    specs.append(("add_rms_norm", "aclnnAddRmsNorm", dt, {"tokens": tok, "width": width}, "ND", "train", {}))
        return specs

    if op_family == "quant":
        width = int(_SKU_CFG["d1_w8a8_dim"])
        toks = (1, int(_SKU_CFG["routing_tokens"][0]), int(_SKU_CFG["routing_tokens"][1]))
        for dt in dtypes:
            for tok in toks[:2] if plan.profile == "quick" else toks:
                specs.append(("rms_norm_quant", "aclnnRmsNormQuant", dt, {"tokens": tok, "width": width}, "ND", "train", {}))
                specs.append(("dynamic_quant", "aclnnDynamicQuant", dt, {"tokens": tok, "width": width}, "ND", "train", {}))
        return specs

    if op_family == "recurrent":
        batches = _SKU_CFG["recurrent_batches"]
        q_lens = _SKU_CFG["recurrent_q_lens"]
        state_lens = _SKU_CFG["recurrent_state_lens"]
        for dt in dtypes:
            for batch in batches[:2] if plan.profile == "quick" else batches:
                for state in state_lens[:1] if plan.profile == "quick" else state_lens:
                    specs.append(
                        (
                            "chunk_gated_delta_rule",
                            "aclnnChunkGatedDeltaRule",
                            dt,
                            {"batch": int(batch), "q_len": int(q_lens[0]), "state_len": int(state)},
                            "ND",
                            "train",
                            {},
                        )
                    )
        return specs

    # dma family
    specs.append(("empty_event_pair", "empty_event_pair", "bf16", {}, "ND", "train", {}))
    specs.append(("empty_launch", "empty_launch", "bf16", {}, "ND", "train", {}))
    mte2_bytes = int(_SKU_CFG["mte2_transfer_bytes"])
    specs.append(
        ("mte2_transfer", "mte2_transfer", "bf16", {"bytes": mte2_bytes}, "ND", "train", {"work_bytes": mte2_bytes})
    )
    for size in _SKU_CFG["pinned_copy_sizes"]:
        s_i = int(size)
        specs.append(
            ("pinned_copy", "aclrtMemcpyAsync", "bf16", {"bytes": s_i, "direction": "h2d"}, "ND", "train", {"work_bytes": s_i, "direction": "h2d"})
        )
    return specs


def build_calibration_plan(
    profile: str,
    op_family: str,
    *,
    sku: str = DAV_2201,
    dtypes: Sequence[str] | None = None,
    capture_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Emit a sealed pure-data ``mindie-bench-plan/2`` for one ``(profile, op_family)`` slice."""
    family = str(op_family or "").strip().lower()
    if family not in OP_FAMILY_BUILDERS:
        raise ProfilerUsageError(
            f"bench_op_family_unknown: {op_family!r} (valid: {', '.join(DEFAULT_OP_FAMILIES)})"
        )
    target_sku = str(sku or DAV_2201).strip() or DAV_2201
    if target_sku == "auto":
        target_sku = DAV_2201
    plan = get_calibration_profile_plan(
        profile,
        sku=target_sku,
        ops=(family,),
        dtypes=dtypes,
        capture_modes=capture_modes,
    )
    if target_sku in SUPPORTED_SKUS:
        allowed_sku_dtypes = supported_dtypes_for_sku(target_sku)
        for dt in plan.dtypes:
            if dt not in allowed_sku_dtypes:
                raise ProfilerUsageError(f"bench_dtype_unsupported: {dt!r} for sku={target_sku!r}")

    arch = plan.soc_arch if plan.soc_arch != "unknown" else infer_soc_arch(target_sku)
    raw_specs = _family_specs(family, plan=plan, dtypes=plan.dtypes)
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mode in plan.capture_modes:
        for builder, abi_sym, dt, shape, layout, split, ext in raw_specs:
            if len(cases) >= plan.max_cases_per_family:
                break
            case = _make_v2_case(
                len(cases) + 1,
                op_family=family,
                sku=target_sku,
                arch=arch,
                mode=mode,
                builder=builder,
                upstream_abi=abi_sym,
                dtype=dt,
                shape=shape,
                layout=layout,
                split=split,
                extra=ext,
            )
            if case["case_id"] not in seen:
                seen.add(case["case_id"])
                cases.append(case)
        if len(cases) >= plan.max_cases_per_family:
            break

    return seal_payload(
        {
            "schema": PLAN_V2_SCHEMA,
            "plan_id": f"cal-{plan.profile}-{family}-{target_sku.lower()}",
            "plan_kind": "stack_calibration",
            "profile": plan.profile,
            "op_family": family,
            "sku": target_sku,
            "soc_arch": arch,
            "stage": "s0_local",
            "world_size": 1,
            "cache_partition": "shared",
            "training_manifest_sha256": None,
            "cases": cases,
            "reverse_index": {c["case_id"]: [] for c in cases},
        },
        "plan_sha256",
    )


__all__ = [
    "CALIBRATION_PROFILES",
    "CALIBRATION_PROFILE_PLANS",
    "DEFAULT_OP_FAMILIES",
    "FABRIC_SIZE_BUCKET_NAMES",
    "OP_FAMILY_BUILDERS",
    "QUICK_FABRIC_COLLECTIVES",
    "QUICK_OP_FAMILIES",
    "VALID_CAPTURE_MODES",
    "ProfilePlan",
    "build_calibration_plan",
    "get_calibration_profile_plan",
]
