# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen L0 wire contracts for operator matrix, bench plans, env fingerprints & campaigns.

[Role] Define 100% strictly typed, immutable L0 schema contracts shared across
  ``mindie-sim`` and ``mindie-profiler`` via four canonical JSON/JSONL wire
  schemas (``mindie-bench-plan/2``, ``mindie-bench-env/1``,
  ``mindie-bench-observation/2``, ``mindie-bench-campaign/1``) plus the
  outward-facing ``OperatorMatrixManifest`` / ``HardwareNominalSpec`` /
  ``StepSummary`` / ``HbmAdmissibilityReceipt`` deliverable records.
[Invariants]
  * Pure L0 module: zero runtime imports of ``mindie_profiler`` or L1–L5
    packages; deterministic canonical JSON serialization (``sort_keys=True``,
    ``separators=(",", ":")``, ``ensure_ascii=True``, ``allow_nan=False``).
  * ``CanonicalKernelKey`` fixes all 31 physical execution axes (incl. strides,
    storage_offsets, KV allocator/kernel block sizes, CP interleave, page
    geometry, per-expert/per-rank token counts, ACLGraph padded bucket,
    workspace policy, stream dependencies, residency, and multi-node topology
    axes) and strictly forbids model/layer/split/run/prediction leakage keys.
  * ``HardwareNominalSpec`` stores un-derated public datasheet peaks from
    ``ascend.json`` (``utilization == 1.0``, ``launch_us == 0.0``), NEVER
    ``PrimitiveTable`` sustained rates or link framing deratings.
  * ``OperatorMatrixRow`` separates ``hbm_read_bytes`` and ``hbm_write_bytes``
    and reports both ``mbu_rw_pct`` and ``mbu_read_pct``; ``StepSummary``
    reports both algorithmic ``model_mbu_pct`` and physical ``hbm_bus_util_pct``.
  * ``HbmAdmissibilityReceipt`` enforces dual-peak admission (``runtime_peak``
    AND ``load_peak`` per die plus optional HiSparse host DDR capacity).
[Timeouts & Locks] Pure in-memory validation and SHA-256 hashing; no I/O or locks.
[Side-Effect Policy] Strictly frozen dataclasses and read-only views; zero mutation.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, Never, TypeAlias, TypeVar

from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.contracts.ir.types import Phase as PhaseKind
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan

from ..ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    Metric,
    Slot,
    metric_v1_value,
)
from .abi import (
    HARDWARE_USABLE_ABI_BACKENDS,
    SocArch,
    validate_soc_arch,
)
from .common import ModelingError
from .json_wire import encode_json

BenchJson: TypeAlias = (
    JsonNull | bool | int | float | str | Sequence["BenchJson"] | Mapping[str, "BenchJson"]
)
T = TypeVar("T")
_EMPTY_MAPPING: Mapping[str, Never] = MappingProxyType({})
_NONNEGATIVE_MINIMUM = Slot.of(0)
_DEFAULT_LINEAR_SHARDING = LinearShardingPlan()
_UNOBSERVED_INT: Metric[int] = Metric.unobserved()
_UNOBSERVED_FLOAT: Metric[float] = Metric.unobserved()
_UNOBSERVED_BOOL: Metric[bool] = Metric.unobserved()
_UNOBSERVED_BANDWIDTH: Metric[float] = Metric.unobserved()


BENCH_PLAN_V2_SCHEMA: Literal["mindie-bench-plan/2"] = "mindie-bench-plan/2"
BENCH_ENV_V1_SCHEMA: Literal["mindie-bench-env/1"] = "mindie-bench-env/1"
BENCH_OBSERVATION_V2_SCHEMA: Literal["mindie-bench-observation/2"] = "mindie-bench-observation/2"
BENCH_CAMPAIGN_V1_SCHEMA: Literal["mindie-bench-campaign/1"] = "mindie-bench-campaign/1"
OPERATOR_MATRIX_SCHEMA: Literal["mindie-sim.operator-matrix/1"] = "mindie-sim.operator-matrix/1"

CANONICAL_KEY_SIG_VERSION = 2
CANONICAL_DIGEST_HEX_LEN = 16
ENV_DIGEST_HEX_LEN = 16
SHA256_HEX_LEN = 64
CASE_ID_PREFIX = "k2-"
DEFAULT_SEQ_MIN = 512
DEFAULT_SEQ_MAX = 409600
DEFAULT_ANCHOR_LADDER: tuple[int, ...] = (512, 2048, 8192, 32768, 131072, 262144, 409600)
DEFAULT_CLIFF_BUDGET_PER_ARM = 8
BYTES_PER_GB = 1_000_000_000.0
US_PER_SECOND = 1_000_000.0
PCT_SCALE = 100.0
NOMINAL_UTILIZATION = 1.0
NOMINAL_LAUNCH_US = 0.0
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_16_RE = re.compile(r"^[0-9a-f]{16}$")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_CANN_SLUG_RE = re.compile(r"[^a-z0-9._-]+")

KernelKeyKind: TypeAlias = Literal["operator", "subgraph", "collective"]
CaptureMode: TypeAlias = Literal["eager", "aclgraph"]
ResidencyMode: TypeAlias = Literal["cold_hbm", "warm_l2"]
CachePartition: TypeAlias = Literal["shared", "train", "heldout"]
ClockOperator: TypeAlias = Literal["busy_union", "elapsed_span"]
PlanSplit: TypeAlias = Literal["train", "heldout", "abi_rejection", "matrix"]
CliffKind: TypeAlias = Literal[
    "anchor", "wave_cliff", "ub_cliff", "l2_cliff", "kv_block_cliff", "index_pool_cliff",
]
ModelScopeKind: TypeAlias = Literal["target", "draft"]
AcceleratorCore: TypeAlias = Literal[
    "AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV", "HCCL", "DSA",
]
BoundType: TypeAlias = Literal[
    "Compute Bound (Cube)",
    "Compute Bound (Vector)",
    "Memory Bound (HBM)",
    "Communication Bound",
    "Latency Bound",
]
CampaignCaseStatus: TypeAlias = Literal[
    "ok", "abi_rejected", "abi_unsupported", "over_budget", "failed", "unsupported", "blocked",
]

VALID_ACCELERATOR_CORES: frozenset[str] = frozenset({
    "AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV", "HCCL", "DSA",
})
VALID_BOUND_TYPES: frozenset[str] = frozenset({
    "Compute Bound (Cube)",
    "Compute Bound (Vector)",
    "Memory Bound (HBM)",
    "Communication Bound",
    "Latency Bound",
})

OUTWARD_FORBIDDEN_INTERNAL_TOKENS: tuple[str, ...] = (
    "mindie_sim",
    "mindie-sim",
    "mindie_profiler",
    "Stage 0",
    "Stage 1",
    "Stage 2",
    "Stage 3",
    "L*",
    "l_star",
    "dual_cert",
    "Farkas",
    "OpOccurrence",
    "LayerRunProgram",
    "PlannedRecipe",
    "PrimitiveTable",
    "P01_",
    "P06_",
    "P18_",
    "arch22",
    "arch35",
    "cohort",
    "rep_dedup",
    "unbound_formula",
    "cell_id",
    "k2-",
    "sig-",
)

VALID_KEY_KINDS: frozenset[str] = frozenset({"operator", "subgraph", "collective"})
VALID_CAPTURE_MODES: frozenset[str] = frozenset({"eager", "aclgraph"})
VALID_RESIDENCY_MODES: frozenset[str] = frozenset({"cold_hbm", "warm_l2"})
VALID_CACHE_PARTITIONS: frozenset[str] = frozenset({"shared", "train", "heldout"})
VALID_CLOCK_OPERATORS: frozenset[str] = frozenset({"busy_union", "elapsed_span"})
VALID_PLAN_SPLITS: frozenset[str] = frozenset({"train", "heldout", "abi_rejection", "matrix"})
VALID_CLIFF_KINDS: frozenset[str] = frozenset({
    "anchor", "wave_cliff", "ub_cliff", "l2_cliff", "kv_block_cliff", "index_pool_cliff",
})
VALID_MODEL_SCOPES: frozenset[str] = frozenset({"target", "draft"})
VALID_PHASES: frozenset[str] = frozenset({"prefill", "decode"})
VALID_CASE_STATUSES: frozenset[str] = frozenset({
    "ok", "abi_rejected", "abi_unsupported", "over_budget", "failed", "unsupported", "blocked",
})

FORBIDDEN_PREDICTION_KEYS: frozenset[str] = frozenset({
    "predicted_ns",
    "predicted_ms",
    "predicted_us",
    "predicted_s",
    "predicted_duration",
    "sim_reference",
})
FORBIDDEN_CANONICAL_KEY_FIELDS: frozenset[str] = frozenset({
    "model_id",
    "layer_idx",
    "split",
    "run_id",
    "seq_len_label",
    "concurrency_label",
    "plan_id",
    "case_id",
}) | FORBIDDEN_PREDICTION_KEYS

CANONICAL_KERNEL_KEY_FIELDS: tuple[str, ...] = (
    "sig_version",
    "kind",
    "sku",
    "soc_arch",
    "abi_backend",
    "upstream_abi",
    "bench_builder",
    "canonical_shapes",
    "strides",
    "storage_offsets",
    "dtypes",
    "layouts",
    "kv_allocator_block_size",
    "kv_kernel_block_size",
    "cp_kv_cache_interleave_size",
    "page_geometry",
    "per_expert_token_counts",
    "per_rank_token_counts",
    "capture_mode",
    "aclgraph_padded_bucket",
    "workspace_policy",
    "stream_dependencies",
    "residency",
    "quant_meta",
    "op_attrs",
    "ordered_rank_placement",
    "link_tiers",
    "collective_algorithm",
    "split_sizes",
    "timed_nodes",
    "edges",
)

STATIC_ENV_BUCKET_FIELDS: tuple[str, ...] = (
    "sku",
    "soc_arch",
    "hw_geometry",
    "driver_version",
    "cann_version",
    "cann_innerversion",
    "cann_packages",
    "torch_version",
    "torch_npu_version",
    "va_commit",
    "triton_version",
    "custom_op_libs",
    "profiler_version",
    "timing_protocol_id",
    "cache_partition",
)

#: Packaged fabric collective op -> (builder_id, certified_upstream_abi) map.
FABRIC_COLLECTIVE_ABI_MAP: Mapping[str, tuple[str, str]] = MappingProxyType({
    "all_reduce": ("all_reduce", "hcclAllReduce"),
    "allreduce": ("all_reduce", "hcclAllReduce"),
    "hcclallreduce": ("all_reduce", "hcclAllReduce"),
    "quantized_all_reduce": ("quantized_all_reduce", "hcclAllReduceInt8"),
    "hcclallreduceint8": ("quantized_all_reduce", "hcclAllReduceInt8"),
    "all_gather": ("all_gather", "hcclAllGather"),
    "allgather": ("all_gather", "hcclAllGather"),
    "hcclallgather": ("all_gather", "hcclAllGather"),
    "reduce_scatter": ("reduce_scatter", "hcclReduceScatter"),
    "reducescatter": ("reduce_scatter", "hcclReduceScatter"),
    "hcclreducescatter": ("reduce_scatter", "hcclReduceScatter"),
    "all_to_all": ("all_to_all", "hcclAlltoAll"),
    "alltoall": ("all_to_all", "hcclAlltoAll"),
    "hcclalltoall": ("all_to_all", "hcclAlltoAll"),
    "all_to_all_v": ("all_to_all_v", "hcclAlltoAllV"),
    "alltoallv": ("all_to_all_v", "hcclAlltoAllV"),
    "hcclalltoallv": ("all_to_all_v", "hcclAlltoAllV"),
    "p2p_send_recv": ("p2p_send_recv", "hcclSendRecv"),
    "send_recv": ("p2p_send_recv", "hcclSendRecv"),
    "pp_p2p": ("p2p_send_recv", "hcclSendRecv"),
    "hcclsendrecv": ("p2p_send_recv", "hcclSendRecv"),
})

_CANONICAL_COLLECTIVE_FAMILY_MAP: Mapping[str, str] = MappingProxyType({
    "all_reduce": "allreduce",
    "allreduce": "allreduce",
    "hcclallreduce": "allreduce",
    "quantized_all_reduce": "allreduce",
    "hcclallreduceint8": "allreduce",
    "all_gather": "allgather",
    "allgather": "allgather",
    "hcclallgather": "allgather",
    "reduce_scatter": "reducescatter",
    "reducescatter": "reducescatter",
    "hcclreducescatter": "reducescatter",
    "all_to_all": "alltoall",
    "alltoall": "alltoall",
    "hcclalltoall": "alltoall",
    "all_to_all_v": "alltoallv",
    "alltoallv": "alltoallv",
    "hcclalltoallv": "alltoallv",
    "p2p_send_recv": "send_recv",
    "send_recv": "send_recv",
    "pp_p2p": "send_recv",
    "hcclsendrecv": "send_recv",
})
_CANONICAL_COLLECTIVE_FAMILIES: frozenset[str] = frozenset(_CANONICAL_COLLECTIVE_FAMILY_MAP.values())

_DTYPE_PEAK_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "bf16": ("bf16", "fp16"),
    "bfloat16": ("bf16", "fp16"),
    "fp16": ("fp16", "bf16"),
    "float16": ("fp16", "bf16"),
    "fp32": ("fp32",),
    "float32": ("fp32",),
    "hf32": ("hf32", "fp32"),
    "int8": ("int8",),
    "w8a8": ("int8",),
    "int4": ("int4",),
    "w4a8": ("int8", "int4"),
    "fp8": ("fp8_e4m3", "fp8_e5m2"),
    "fp8_e4m3": ("fp8_e4m3", "fp8_e5m2"),
    "fp8_e4m3fn": ("fp8_e4m3", "fp8_e5m2"),
    "fp8_e5m2": ("fp8_e5m2", "fp8_e4m3"),
    "hif8": ("hifloat8", "fp8_e4m3"),
    "hifloat8": ("hifloat8", "fp8_e4m3"),
    "mxfp8": ("mxfp8", "fp8_e4m3"),
    "fp4": ("fp4_e2m1", "mxfp4"),
    "fp4_e2m1": ("fp4_e2m1", "mxfp4"),
    "mxfp4": ("mxfp4", "fp4_e2m1"),
})

_LINK_TIER_CHANNEL_MAP: Mapping[str, str] = MappingProxyType({
    "d2d_intra_package": "d2d_intra_package",
    "intra_package": "d2d_intra_package",
    "sio": "d2d_intra_package",
    "d2d_intra_node": "d2d_intra_node",
    "intra_node": "d2d_intra_node",
    "intra_node_hccs": "d2d_intra_node",
    "intra_4p": "d2d_intra_node",
    "intra_8p": "d2d_intra_node",
    "hccs": "d2d_intra_node",
    "d2d_inter_node": "d2d_inter_node",
    "inter_node": "d2d_inter_node",
    "inter_node_roce": "d2d_inter_node",
    "inter_pod": "d2d_inter_node",
    "roce": "d2d_inter_node",
    "h2d": "h2d",
    "d2h": "d2h",
    "rh2d": "rh2d",
    "rd2h": "rd2h",
})

_BENCH_PLAN_KNOWN_FIELDS: frozenset[str] = frozenset({
    "schema",
    "plan_id",
    "plan_kind",
    "sku",
    "soc_arch",
    "stage",
    "cache_partition",
    "world_size",
    "training_manifest_sha256",
    "cases",
    "reverse_index",
    "plan_sha256",
})

_CAMPAIGN_CASE_KNOWN_FIELDS: frozenset[str] = frozenset({
    "acquisition_uid",
    "case_id",
    "canonical_key_digest",
    "boundary",
    "split",
    "status",
    "qualified",
    "timing_mode",
    "capture_mode",
    "clock_operator",
    "residency",
    "rank",
    "participating_ranks",
    "timed_nodes",
    "p50_us",
    "p90_us",
    "p99_us",
    "min_us",
    "iqr_us",
    "cv_pct",
    "samples_count",
    "observed_clock_mhz",
    "hbm_peak_bytes",
    "actual_executed_shape",
    "cache_status",
    "measured_in_run_id",
    "run_shard",
    "cold_coverage_verified",
    "traced_interval_verified",
    "family",
    "geometry_key",
    "upstream_abi",
    "abi_backend",
    "bench_builder",
    "capture_uri",
    "raw_sha256",
})

_CAMPAIGN_KNOWN_FIELDS: frozenset[str] = frozenset({
    "schema",
    "campaign_id",
    "env_fingerprint_id",
    "cache_partition",
    "plan_id",
    "plan_sha256",
    "version_fingerprint",
    "clock_operator",
    "observations_jsonl",
    "observations_sha256",
    "run_shards",
    "training_manifest_sha256",
    "cases",
    "blocked_cases",
    "worker_diagnostics",
    "campaign_sha256",
})

_CHILD_KERNEL_KEY_MARKERS: frozenset[str] = frozenset({"kind", "sku", "soc_arch", "bench_builder"})


def resolve_fabric_collective_abi(collective_op: str) -> tuple[str, str]:
    """Resolve ``(builder_id, upstream_abi)`` for a fabric collective without tools/."""
    key = str(collective_op or "").strip().lower()
    entry = FABRIC_COLLECTIVE_ABI_MAP.get(key)
    if entry is None:
        raise ModelingError(f"fabric_collective_unknown:{collective_op}")
    return entry


def normalize_collective_family(collective_op: str) -> str:
    """Normalize collective builder/ABI aliases without collapsing ``alltoallv``."""
    key = str(collective_op or "").strip().lower()
    return _CANONICAL_COLLECTIVE_FAMILY_MAP.get(key, key)


def _string_key(pair: tuple[str, T]) -> str:
    return str(pair[0])


def _wire_mapping(value: BenchJson, code: str) -> Mapping[str, BenchJson]:
    if isinstance(value, Mapping):
        return value
    raise ModelingError(code)


def _wire_array(value: BenchJson, code: str) -> Sequence[BenchJson]:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    raise ModelingError(code)


def _wire_string(value: BenchJson, code: str) -> str:
    if isinstance(value, str):
        return value
    raise ModelingError(code)


def _wire_bool(value: BenchJson, code: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ModelingError(code)


def _concurrency(value: BenchJson) -> int | Literal["auto_max"]:
    return "auto_max" if value == "auto_max" else _req_int(value, "concurrency_invalid")


def _disposition(value: BenchJson) -> Literal["admitted", "topology_rejected", "capacity_rejected", "coalesced"]:
    if value == "admitted":
        return "admitted"
    if value == "topology_rejected":
        return "topology_rejected"
    if value == "capacity_rejected":
        return "capacity_rejected"
    if value == "coalesced":
        return "coalesced"
    raise ModelingError("disposition_invalid")


def _wire_rows(value: BenchJson, code: str) -> tuple[Mapping[str, BenchJson], ...]:
    return tuple(_wire_mapping(row, code) for row in _wire_array(value, code))


def _plain_mapping(value: Mapping[str, BenchJson]) -> JsonObject:
    return {str(k): _plain_json(v) for k, v in sorted(value.items(), key=_string_key)}


def _plain_json(value: BenchJson) -> JsonValue:
    if value is None or value is JsonNull.NULL:
        return JsonNull.NULL
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelingError(f"non_finite_json_float:{value!r}")
        return value
    if isinstance(value, Mapping):
        return _plain_mapping(value)
    if isinstance(value, Sequence):
        return [_plain_json(item) for item in value]
    raise ModelingError(f"unsupported_canonical_json_type:{type(value).__name__}")


def _freeze_json(value: BenchJson) -> BenchJson:
    if value is None or value is JsonNull.NULL:
        return JsonNull.NULL
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelingError(f"non_finite_json_float:{value!r}")
        return value
    if isinstance(value, Mapping):
        frozen = {str(k): _freeze_json(v) for k, v in sorted(value.items(), key=_string_key)}
        return MappingProxyType(frozen)
    if isinstance(value, Sequence):
        return tuple(_freeze_json(item) for item in value)
    raise ModelingError(f"unsupported_canonical_json_type:{type(value).__name__}")


def canonical_json(value: BenchJson) -> str:
    """Serialize to deterministic ASCII canonical JSON without trailing newline."""
    return encode_json(_plain_json(value), ensure_ascii=True)


def canonical_sha256(value: BenchJson) -> str:
    """Return full 64-hex SHA-256 of canonical JSON encoding."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def assert_no_forbidden_prediction_keys(value: BenchJson, path: str = "$") -> None:
    """Recursively reject caller-supplied ``predicted_*`` or ``sim_reference`` keys."""
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            low = key.lower()
            if low in FORBIDDEN_PREDICTION_KEYS or low.startswith("predicted_"):
                raise ModelingError(f"forbidden_prediction_key:{path}.{key}")
            assert_no_forbidden_prediction_keys(item, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for idx, item in enumerate(value):
            assert_no_forbidden_prediction_keys(item, f"{path}[{idx}]")


def assert_no_outward_internal_tokens(text: str, *, context: str = "outward_bundle") -> None:
    """Fail closed if any internal simulator/profiler jargon leaks into outward deliverables."""
    for token in OUTWARD_FORBIDDEN_INTERNAL_TOKENS:
        if token in text:
            raise ModelingError(f"outward_internal_token_leak:{context}:{token}")


def _req_nonempty_str(value: BenchJson, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(code)
    return value.strip()


def _req_int(value: BenchJson, code: str, *, minimum: Slot[int] = EMPTY_SLOT) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"{code}:{value!r}")
    if minimum.present and value < minimum.value:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _req_float(
    value: BenchJson, code: str, *, minimum: Slot[float] = EMPTY_SLOT, strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelingError(f"{code}:{value!r}")
    num = float(value)
    if not math.isfinite(num) or (strictly_positive and num <= 0.0):
        raise ModelingError(f"{code}:{value!r}")
    if minimum.present and num < minimum.value:
        raise ModelingError(f"{code}:{value!r}")
    return num


def _validate_slot(value: Slot[T], validate: Callable[[T], T]) -> Slot[T]:
    return Slot.of(validate(value.value)) if value.present else EMPTY_SLOT


def _validate_metric(value: Metric[T], validate: Callable[[T], T]) -> Metric[T]:
    return Metric.present(validate(value.value)) if value.status == "present" else value


def _decode_slot(value: BenchJson, decode: Callable[[BenchJson], T]) -> Slot[T]:
    return EMPTY_SLOT if value is None or value is JsonNull.NULL else Slot.of(decode(value))


def _decode_metric(value: BenchJson, decode: Callable[[BenchJson], T]) -> Metric[T]:
    return Metric.unobserved() if value is None or value is JsonNull.NULL else Metric.present(decode(value))


def _slot_json(value: Slot[BenchJson]) -> JsonValue:
    return _plain_json(value.value) if value.present else JsonNull.NULL


def _validate_sha256_hex(value: BenchJson, code: str) -> str:
    text = _req_nonempty_str(value, code)
    if not _SHA256_HEX_RE.fullmatch(text):
        raise ModelingError(f"{code}:{text!r}")
    return text


def _validate_digest16(value: BenchJson, code: str) -> str:
    text = _req_nonempty_str(value, code)
    if not _DIGEST_16_RE.fullmatch(text):
        raise ModelingError(f"{code}:{text!r}")
    return text


def _req_soc_arch(value: BenchJson, code: str) -> SocArch:
    return validate_soc_arch(_req_nonempty_str(value, code), code).upper()


def _req_key_kind(value: BenchJson) -> KernelKeyKind:
    text = _req_nonempty_str(value, "canonical_key_kind_required").lower()
    if text == "operator":
        return "operator"
    if text == "subgraph":
        return "subgraph"
    if text == "collective":
        return "collective"
    raise ModelingError(f"canonical_key_kind_invalid:{value!r}")


def _req_capture_mode(value: BenchJson) -> CaptureMode:
    text = _req_nonempty_str(value, "capture_mode_required").lower()
    if text == "eager":
        return "eager"
    if text == "aclgraph":
        return "aclgraph"
    raise ModelingError(f"capture_mode_invalid:{value!r}")


def _req_residency(value: BenchJson) -> ResidencyMode:
    text = _req_nonempty_str(value, "residency_required").lower()
    if text == "cold_hbm":
        return "cold_hbm"
    if text == "warm_l2":
        return "warm_l2"
    raise ModelingError(f"residency_invalid:{value!r}")


def _req_cache_partition(value: BenchJson) -> CachePartition:
    text = _req_nonempty_str(value, "cache_partition_required").lower()
    if text == "shared":
        return "shared"
    if text == "train":
        return "train"
    if text == "heldout":
        return "heldout"
    raise ModelingError(f"cache_partition_invalid:{value!r}")


def _req_clock_operator(value: BenchJson) -> ClockOperator:
    text = _req_nonempty_str(value, "clock_operator_required").lower()
    if text == "busy_union":
        return "busy_union"
    if text == "elapsed_span":
        return "elapsed_span"
    raise ModelingError(f"clock_operator_invalid:{value!r}")


def _req_plan_split(value: BenchJson) -> PlanSplit:
    text = _req_nonempty_str(value, "plan_split_required").lower()
    if text == "train":
        return "train"
    if text == "heldout":
        return "heldout"
    if text == "abi_rejection":
        return "abi_rejection"
    if text == "matrix":
        return "matrix"
    raise ModelingError(f"plan_split_invalid:{value!r}")


def _req_cliff_kind(value: BenchJson) -> CliffKind:
    text = _req_nonempty_str(value, "cliff_kind_required").lower()
    if text == "anchor":
        return "anchor"
    if text == "wave_cliff":
        return "wave_cliff"
    if text == "ub_cliff":
        return "ub_cliff"
    if text == "l2_cliff":
        return "l2_cliff"
    if text == "kv_block_cliff":
        return "kv_block_cliff"
    if text == "index_pool_cliff":
        return "index_pool_cliff"
    raise ModelingError(f"cliff_kind_invalid:{value!r}")


def _req_model_scope(value: BenchJson) -> ModelScopeKind:
    text = _req_nonempty_str(value, "model_scope_required").lower()
    if text == "target":
        return "target"
    if text == "draft":
        return "draft"
    raise ModelingError(f"model_scope_invalid:{value!r}")


def _req_phase(value: BenchJson) -> PhaseKind:
    phase = _req_nonempty_str(value, "phase_required").lower()
    if phase == "prefill":
        return "prefill"
    if phase == "decode":
        return "decode"
    if phase == "denoise_step":
        return "denoise_step"
    if phase == "text_encode":
        return "text_encode"
    if phase == "vae_decode":
        return "vae_decode"
    if phase == "vision_encode":
        return "vision_encode"
    raise ModelingError(f"phase_invalid:{value!r}")


def _req_accelerator_core(value: BenchJson) -> AcceleratorCore:
    text = _req_nonempty_str(value, "accelerator_core_required").upper()
    if text == "AI_CORE":
        return "AI_CORE"
    if text == "AI_VECTOR_CORE":
        return "AI_VECTOR_CORE"
    if text == "MIX_AIC":
        return "MIX_AIC"
    if text == "MIX_AIV":
        return "MIX_AIV"
    if text == "HCCL":
        return "HCCL"
    if text == "DSA":
        return "DSA"
    raise ModelingError(f"accelerator_core_invalid:{value!r}")


def _req_bound_type(value: BenchJson) -> BoundType:
    text = _req_nonempty_str(value, "bound_type_required")
    if text == "Compute Bound (Cube)":
        return "Compute Bound (Cube)"
    if text == "Compute Bound (Vector)":
        return "Compute Bound (Vector)"
    if text == "Memory Bound (HBM)":
        return "Memory Bound (HBM)"
    if text == "Communication Bound":
        return "Communication Bound"
    if text == "Latency Bound":
        return "Latency Bound"
    raise ModelingError(f"bound_type_invalid:{value!r}")


def _req_case_status(value: BenchJson) -> CampaignCaseStatus:
    text = _req_nonempty_str(value, "case_status_required").lower()
    if text == "ok":
        return "ok"
    if text == "abi_rejected":
        return "abi_rejected"
    if text == "abi_unsupported":
        return "abi_unsupported"
    if text == "over_budget":
        return "over_budget"
    if text == "failed":
        return "failed"
    if text == "unsupported":
        return "unsupported"
    if text == "blocked":
        return "blocked"
    raise ModelingError(f"case_status_invalid:{value!r}")


def _freeze_str_map(value: BenchJson, code: str) -> Mapping[str, str]:
    if value is None or value is JsonNull.NULL:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ModelingError(code)
    out: dict[str, str] = {}
    for k, v in sorted(value.items(), key=_string_key):
        out[_req_nonempty_str(str(k), code)] = _req_nonempty_str(str(v), f"{code}:{k}")
    return MappingProxyType(out)


def _freeze_strides_map(
    value: BenchJson, code: str,
) -> Mapping[str, tuple[int, ...]]:
    if value is None or value is JsonNull.NULL:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ModelingError(code)
    out: dict[str, tuple[int, ...]] = {}
    for k, seq in sorted(value.items(), key=_string_key):
        if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
            raise ModelingError(f"{code}:{k}")
        out[_req_nonempty_str(str(k), code)] = tuple(_req_int(v, f"{code}:{k}", minimum=Slot.of(0)) for v in seq)
    return MappingProxyType(out)


def _freeze_int_map(
    value: BenchJson, code: str, *, minimum: Slot[int] = _NONNEGATIVE_MINIMUM,
) -> Mapping[str, int]:
    if value is None or value is JsonNull.NULL:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ModelingError(code)
    out: dict[str, int] = {}
    for k, v in sorted(value.items(), key=_string_key):
        out[_req_nonempty_str(str(k), code)] = _req_int(v, f"{code}:{k}", minimum=minimum)
    return MappingProxyType(out)


def _freeze_int_tuple(
    value: BenchJson, code: str, *, minimum: Slot[int] = _NONNEGATIVE_MINIMUM,
) -> tuple[int, ...]:
    if value is None or value is JsonNull.NULL:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ModelingError(code)
    return tuple(_req_int(v, code, minimum=minimum) for v in value)


def _freeze_str_tuple(value: BenchJson, code: str) -> tuple[str, ...]:
    if value is None or value is JsonNull.NULL:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ModelingError(code)
    return tuple(_req_nonempty_str(v, code) for v in value)


def _freeze_json_mapping(value: BenchJson, code: str) -> Mapping[str, BenchJson]:
    if value is None or value is JsonNull.NULL:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ModelingError(code)
    frozen = _freeze_json(value)
    assert isinstance(frozen, Mapping)
    return frozen


def _freeze_row_tuples(value: BenchJson, code: str) -> tuple[tuple[BenchJson, ...], ...]:
    if value is None or value is JsonNull.NULL:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ModelingError(code)
    rows: list[tuple[BenchJson, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ModelingError(code)
        rows.append(tuple(_freeze_json(item) for item in row))
    return tuple(rows)


def _assert_no_forbidden_key_fields_recursive(value: BenchJson, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            low = key.lower()
            if low in FORBIDDEN_CANONICAL_KEY_FIELDS or low.startswith("predicted_"):
                raise ModelingError(f"canonical_key_forbidden_field:{path}.{key}")
            _assert_no_forbidden_key_fields_recursive(item, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for idx, item in enumerate(value):
            _assert_no_forbidden_key_fields_recursive(item, f"{path}[{idx}]")


def _freeze_node_dicts(
    value: BenchJson, code: str,
) -> tuple[Mapping[str, BenchJson], ...]:
    if value is None or value is JsonNull.NULL:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ModelingError(code)
    out: list[Mapping[str, BenchJson]] = []
    for idx, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ModelingError(code)
        item_keys = {str(k) for k in item}
        if item_keys >= _CHILD_KERNEL_KEY_MARKERS:
            canonical_child = CanonicalKernelKey.from_mapping(item).to_canonical_dict()
            out.append(_freeze_json_mapping(canonical_child, code))
        elif "canonical_key" in item and isinstance(item["canonical_key"], Mapping):
            _assert_no_forbidden_key_fields_recursive(item, f"$.timed_nodes[{idx}]")
            normalized = dict(item)
            normalized["canonical_key"] = CanonicalKernelKey.from_mapping(item["canonical_key"]).to_canonical_dict()
            out.append(_freeze_json_mapping(normalized, code))
        else:
            _assert_no_forbidden_key_fields_recursive(item, f"$.timed_nodes[{idx}]")
            out.append(_freeze_json_mapping(item, code))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class CanonicalKernelKey:
    """Fixed 31-field model-agnostic physical execution signature (v2)."""

    kind: KernelKeyKind
    sku: str
    soc_arch: SocArch
    abi_backend: str
    upstream_abi: str
    bench_builder: str
    canonical_shapes: Mapping[str, BenchJson]
    dtypes: Mapping[str, str]
    layouts: Mapping[str, str]
    capture_mode: CaptureMode
    residency: ResidencyMode = "cold_hbm"
    sig_version: int = CANONICAL_KEY_SIG_VERSION
    strides: Mapping[str, tuple[int, ...]] = field(default_factory=lambda: MappingProxyType({}))
    storage_offsets: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    kv_allocator_block_size: Slot[int] = EMPTY_SLOT
    kv_kernel_block_size: Slot[int] = EMPTY_SLOT
    cp_kv_cache_interleave_size: Slot[int] = EMPTY_SLOT
    page_geometry: Slot[Mapping[str, BenchJson]] = EMPTY_SLOT
    per_expert_token_counts: Slot[tuple[int, ...]] = EMPTY_SLOT
    per_rank_token_counts: Slot[tuple[int, ...]] = EMPTY_SLOT
    aclgraph_padded_bucket: Slot[int] = EMPTY_SLOT
    workspace_policy: str = "default"
    stream_dependencies: tuple[tuple[BenchJson, ...], ...] = ()
    quant_meta: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    op_attrs: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    ordered_rank_placement: Slot[tuple[int, ...]] = EMPTY_SLOT
    link_tiers: Slot[tuple[str, ...]] = EMPTY_SLOT
    collective_algorithm: Slot[str] = EMPTY_SLOT
    split_sizes: Slot[tuple[int, ...]] = EMPTY_SLOT
    timed_nodes: Slot[tuple[Mapping[str, BenchJson], ...]] = EMPTY_SLOT
    edges: Slot[tuple[tuple[BenchJson, ...], ...]] = EMPTY_SLOT

    @classmethod
    def create(
        cls,
        kind: KernelKeyKind,
        sku: str,
        soc_arch: SocArch,
        abi_backend: str,
        upstream_abi: str,
        bench_builder: str,
        canonical_shapes: Mapping[str, BenchJson],
        dtypes: Mapping[str, str],
        layouts: Mapping[str, str],
        capture_mode: CaptureMode,
        residency: ResidencyMode = 'cold_hbm',
        sig_version: int = CANONICAL_KEY_SIG_VERSION,
        strides: Mapping[str, tuple[int, ...]] = _EMPTY_MAPPING,
        storage_offsets: Mapping[str, int] = _EMPTY_MAPPING,
        kv_allocator_block_size: Slot[int] = EMPTY_SLOT,
        kv_kernel_block_size: Slot[int] = EMPTY_SLOT,
        cp_kv_cache_interleave_size: Slot[int] = EMPTY_SLOT,
        page_geometry: Slot[Mapping[str, BenchJson]] = EMPTY_SLOT,
        per_expert_token_counts: Slot[tuple[int, ...]] = EMPTY_SLOT,
        per_rank_token_counts: Slot[tuple[int, ...]] = EMPTY_SLOT,
        aclgraph_padded_bucket: Slot[int] = EMPTY_SLOT,
        workspace_policy: str = 'default',
        stream_dependencies: tuple[tuple[BenchJson, ...], ...] = (),
        quant_meta: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        op_attrs: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        ordered_rank_placement: Slot[tuple[int, ...]] = EMPTY_SLOT,
        link_tiers: Slot[tuple[str, ...]] = EMPTY_SLOT,
        collective_algorithm: Slot[str] = EMPTY_SLOT,
        split_sizes: Slot[tuple[int, ...]] = EMPTY_SLOT,
        timed_nodes: Slot[tuple[Mapping[str, BenchJson], ...]] = EMPTY_SLOT,
        edges: Slot[tuple[tuple[BenchJson, ...], ...]] = EMPTY_SLOT,
    ) -> CanonicalKernelKey:
        sig_ver = _req_int(sig_version, "canonical_key_sig_version_invalid")
        if sig_ver != CANONICAL_KEY_SIG_VERSION:
            raise ModelingError(f"canonical_key_sig_version_must_be_2:{sig_ver}")
        sig_version = sig_ver
        kind = _req_key_kind(kind)
        sku = _req_nonempty_str(sku, "canonical_key_sku_required")
        soc_arch = _req_soc_arch(soc_arch, "canonical_key_soc_arch_invalid")
        abi_backend = _req_nonempty_str(abi_backend, "canonical_key_abi_backend_required").lower()
        if abi_backend not in HARDWARE_USABLE_ABI_BACKENDS:
            raise ModelingError(f"canonical_key_abi_backend_invalid:{abi_backend}")
        upstream_abi = _req_nonempty_str(upstream_abi, "canonical_key_upstream_abi_required")
        bench_builder = _req_nonempty_str(bench_builder, "canonical_key_builder_required")
        canonical_shapes = _freeze_json_mapping(canonical_shapes, "canonical_key_shapes_invalid")
        strides = _freeze_strides_map(strides, "canonical_key_strides_invalid")
        storage_offsets = _freeze_int_map(storage_offsets, "canonical_key_offsets_invalid", minimum=Slot.of(0))
        dtypes = _freeze_str_map(dtypes, "canonical_key_dtypes_invalid")
        layouts = _freeze_str_map(layouts, "canonical_key_layouts_invalid")
        kv_allocator_block_size = _validate_slot(kv_allocator_block_size, lambda value: _req_int(value, "canonical_key_kv_alloc_blk_invalid", minimum=Slot.of(1)))
        kv_kernel_block_size = _validate_slot(kv_kernel_block_size, lambda value: _req_int(value, "canonical_key_kv_kern_blk_invalid", minimum=Slot.of(1)))
        cp_kv_cache_interleave_size = _validate_slot(cp_kv_cache_interleave_size, lambda value: _req_int(value, "canonical_key_cp_interleave_invalid", minimum=Slot.of(1)))
        page_geometry = _validate_slot(page_geometry, lambda value: _freeze_json_mapping(value, "canonical_key_page_geometry_invalid"))
        per_expert_token_counts = _validate_slot(per_expert_token_counts, lambda value: _freeze_int_tuple(value, "canonical_key_expert_counts_invalid", minimum=Slot.of(0)))
        per_rank_token_counts = _validate_slot(per_rank_token_counts, lambda value: _freeze_int_tuple(value, "canonical_key_rank_counts_invalid", minimum=Slot.of(0)))
        capture_mode = _req_capture_mode(capture_mode)
        aclgraph_padded_bucket = _validate_slot(aclgraph_padded_bucket, lambda value: _req_int(value, "canonical_key_aclgraph_bucket_invalid", minimum=Slot.of(1)))
        workspace_policy = _req_nonempty_str(workspace_policy, "canonical_key_workspace_policy_required")
        stream_dependencies = _freeze_row_tuples(stream_dependencies, "canonical_key_stream_deps_invalid")
        residency = _req_residency(residency)
        quant_meta = _freeze_json_mapping(quant_meta, "canonical_key_quant_meta_invalid")
        op_attrs = _freeze_json_mapping(op_attrs, "canonical_key_op_attrs_invalid")
        ordered_rank_placement = _validate_slot(ordered_rank_placement, lambda value: _freeze_int_tuple(value, "canonical_key_rank_placement_invalid", minimum=Slot.of(0)))
        link_tiers = _validate_slot(link_tiers, lambda value: _freeze_str_tuple(value, "canonical_key_link_tiers_invalid"))
        if collective_algorithm.present:
            collective_algorithm = _validate_slot(collective_algorithm, lambda value: _req_nonempty_str(value, "canonical_key_collective_algo_invalid"))
        split_sizes = _validate_slot(split_sizes, lambda value: _freeze_int_tuple(value, "canonical_key_split_sizes_invalid", minimum=Slot.of(0)))
        timed_nodes = _validate_slot(timed_nodes, lambda value: _freeze_node_dicts(value, "canonical_key_timed_nodes_invalid"))
        edges = _validate_slot(edges, lambda value: _freeze_row_tuples(value, "canonical_key_edges_invalid"))
        _assert_no_forbidden_key_fields_recursive(canonical_shapes, "$.canonical_shapes")
        if page_geometry.present:
            _assert_no_forbidden_key_fields_recursive(page_geometry.value, "$.page_geometry")
        _assert_no_forbidden_key_fields_recursive(quant_meta, "$.quant_meta")
        _assert_no_forbidden_key_fields_recursive(op_attrs, "$.op_attrs")
        _assert_no_forbidden_key_fields_recursive(stream_dependencies, "$.stream_dependencies")
        if edges.present:
            _assert_no_forbidden_key_fields_recursive(edges.value, "$.edges")
        return cls(
            kind=kind,
            sku=sku,
            soc_arch=soc_arch,
            abi_backend=abi_backend,
            upstream_abi=upstream_abi,
            bench_builder=bench_builder,
            canonical_shapes=canonical_shapes,
            dtypes=dtypes,
            layouts=layouts,
            capture_mode=capture_mode,
            residency=residency,
            sig_version=sig_version,
            strides=strides,
            storage_offsets=storage_offsets,
            kv_allocator_block_size=kv_allocator_block_size,
            kv_kernel_block_size=kv_kernel_block_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            page_geometry=page_geometry,
            per_expert_token_counts=per_expert_token_counts,
            per_rank_token_counts=per_rank_token_counts,
            aclgraph_padded_bucket=aclgraph_padded_bucket,
            workspace_policy=workspace_policy,
            stream_dependencies=stream_dependencies,
            quant_meta=quant_meta,
            op_attrs=op_attrs,
            ordered_rank_placement=ordered_rank_placement,
            link_tiers=link_tiers,
            collective_algorithm=collective_algorithm,
            split_sizes=split_sizes,
            timed_nodes=timed_nodes,
            edges=edges,
        )

    def to_canonical_dict(self) -> JsonObject:
        """Return the exact fixed 31-field canonical JSON payload."""
        return {
            "sig_version": self.sig_version,
            "kind": self.kind,
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "abi_backend": self.abi_backend,
            "upstream_abi": self.upstream_abi,
            "bench_builder": self.bench_builder,
            "canonical_shapes": _plain_json(self.canonical_shapes),
            "strides": {k: list(v) for k, v in sorted(self.strides.items())},
            "storage_offsets": {k: int(v) for k, v in sorted(self.storage_offsets.items())},
            "dtypes": dict(sorted(self.dtypes.items())),
            "layouts": dict(sorted(self.layouts.items())),
            "kv_allocator_block_size": _slot_json(self.kv_allocator_block_size),
            "kv_kernel_block_size": _slot_json(self.kv_kernel_block_size),
            "cp_kv_cache_interleave_size": _slot_json(self.cp_kv_cache_interleave_size),
            "page_geometry": _slot_json(self.page_geometry),
            "per_expert_token_counts": _slot_json(self.per_expert_token_counts),
            "per_rank_token_counts": _slot_json(self.per_rank_token_counts),
            "capture_mode": self.capture_mode,
            "aclgraph_padded_bucket": _slot_json(self.aclgraph_padded_bucket),
            "workspace_policy": self.workspace_policy,
            "stream_dependencies": [_plain_json(row) for row in self.stream_dependencies],
            "residency": self.residency,
            "quant_meta": _plain_json(self.quant_meta),
            "op_attrs": _plain_json(self.op_attrs),
            "ordered_rank_placement": _slot_json(self.ordered_rank_placement),
            "link_tiers": _slot_json(self.link_tiers),
            "collective_algorithm": _slot_json(self.collective_algorithm),
            "split_sizes": _slot_json(self.split_sizes),
            "timed_nodes": _slot_json(self.timed_nodes),
            "edges": _slot_json(self.edges),
        }

    def digest(self) -> str:
        """Return 16-hex SHA-256 prefix over the exact 31-field canonical JSON."""
        return canonical_sha256(self.to_canonical_dict())[:CANONICAL_DIGEST_HEX_LEN]

    def case_id(self) -> str:
        """Return canonical ``k2-<16hex>`` case identifier."""
        return f"{CASE_ID_PREFIX}{self.digest()}"

    def canonical_collective_family(self) -> Slot[str]:
        """Resolve canonical collective family without collapsing ``alltoallv``."""
        if self.kind != "collective":
            return EMPTY_SLOT
        for candidate in (self.upstream_abi, self.bench_builder):
            normalized = normalize_collective_family(candidate)
            if normalized in _CANONICAL_COLLECTIVE_FAMILIES:
                return Slot.of(normalized)
        return Slot.of(normalize_collective_family(self.bench_builder))

    def __reduce__(self) -> tuple[Callable[[Mapping[str, BenchJson]], CanonicalKernelKey], tuple[JsonObject]]:
        return (type(self).from_mapping, (self.to_canonical_dict(),))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> CanonicalKernelKey:
        """Parse and validate a 31-field canonical key, rejecting forbidden keys."""
        if not isinstance(raw, Mapping):
            raise ModelingError("canonical_key_requires_mapping")
        allowed = frozenset(CANONICAL_KERNEL_KEY_FIELDS)
        for key_name in raw:
            key_str = str(key_name)
            low = key_str.lower()
            if low in FORBIDDEN_CANONICAL_KEY_FIELDS or low.startswith("predicted_"):
                raise ModelingError(f"canonical_key_forbidden_field:{key_str}")
            if key_str not in allowed:
                raise ModelingError(f"canonical_key_unknown_field:{key_str}")
        return cls.create(
            sig_version=_req_int(raw.get('sig_version', CANONICAL_KEY_SIG_VERSION), "sig_version_invalid"),
            kind=_req_key_kind(raw['kind']),
            sku=_wire_string(raw['sku'], "sku_invalid"),
            soc_arch=_req_soc_arch(raw['soc_arch'], "soc_arch_invalid"),
            abi_backend=_wire_string(raw['abi_backend'], "abi_backend_invalid"),
            upstream_abi=_wire_string(raw['upstream_abi'], "upstream_abi_invalid"),
            bench_builder=_wire_string(raw['bench_builder'], "bench_builder_invalid"),
            canonical_shapes=_wire_mapping(raw.get('canonical_shapes', {}), "canonical_shapes_invalid"),
            strides=_freeze_strides_map(raw.get('strides', {}), "strides_invalid"),
            storage_offsets=_freeze_int_map(raw.get('storage_offsets', {}), "storage_offsets_invalid"),
            dtypes=_freeze_str_map(raw.get('dtypes', {}), "dtypes_invalid"),
            layouts=_freeze_str_map(raw.get('layouts', {}), "layouts_invalid"),
            kv_allocator_block_size=_decode_slot(raw.get('kv_allocator_block_size', JsonNull.NULL), lambda item: _req_int(item, "kv_allocator_block_size_invalid")),
            kv_kernel_block_size=_decode_slot(raw.get('kv_kernel_block_size', JsonNull.NULL), lambda item: _req_int(item, "kv_kernel_block_size_invalid")),
            cp_kv_cache_interleave_size=_decode_slot(raw.get('cp_kv_cache_interleave_size', JsonNull.NULL), lambda item: _req_int(item, "cp_kv_cache_interleave_size_invalid")),
            page_geometry=_decode_slot(raw.get('page_geometry', JsonNull.NULL), lambda item: _wire_mapping(item, "page_geometry_invalid")),
            per_expert_token_counts=_decode_slot(raw.get('per_expert_token_counts', JsonNull.NULL), lambda item: _freeze_int_tuple(item, "per_expert_token_counts_invalid")),
            per_rank_token_counts=_decode_slot(raw.get('per_rank_token_counts', JsonNull.NULL), lambda item: _freeze_int_tuple(item, "per_rank_token_counts_invalid")),
            capture_mode=_req_capture_mode(raw['capture_mode']),
            aclgraph_padded_bucket=_decode_slot(raw.get('aclgraph_padded_bucket', JsonNull.NULL), lambda item: _req_int(item, "aclgraph_padded_bucket_invalid")),
            workspace_policy=_wire_string(raw.get('workspace_policy', 'default'), "workspace_policy_invalid"),
            stream_dependencies=_freeze_row_tuples(raw.get('stream_dependencies', ()), "stream_dependencies_invalid"),
            residency=_req_residency(raw.get('residency', 'cold_hbm')),
            quant_meta=_wire_mapping(raw.get('quant_meta', {}), "quant_meta_invalid"),
            op_attrs=_wire_mapping(raw.get('op_attrs', {}), "op_attrs_invalid"),
            ordered_rank_placement=_decode_slot(raw.get('ordered_rank_placement', JsonNull.NULL), lambda item: _freeze_int_tuple(item, "ordered_rank_placement_invalid")),
            link_tiers=_decode_slot(raw.get('link_tiers', JsonNull.NULL), lambda item: _freeze_str_tuple(item, "link_tiers_invalid")),
            collective_algorithm=_decode_slot(raw.get('collective_algorithm', JsonNull.NULL), lambda item: _wire_string(item, "collective_algorithm_invalid")),
            split_sizes=_decode_slot(raw.get('split_sizes', JsonNull.NULL), lambda item: _freeze_int_tuple(item, "split_sizes_invalid")),
            timed_nodes=_decode_slot(raw.get('timed_nodes', JsonNull.NULL), lambda item: _wire_rows(item, "timed_nodes_invalid")),
            edges=_decode_slot(raw.get('edges', JsonNull.NULL), lambda item: _freeze_row_tuples(item, "edges_invalid")),
        )


def canonical_key_digest(key: CanonicalKernelKey | Mapping[str, BenchJson]) -> str:
    """Compute exact 16-hex canonical execution digest for a ``CanonicalKernelKey``."""
    parsed = key if isinstance(key, CanonicalKernelKey) else CanonicalKernelKey.from_mapping(key)
    return parsed.digest()


def canonical_case_id(key: CanonicalKernelKey | Mapping[str, BenchJson]) -> str:
    """Compute exact ``k2-<16hex>`` case identifier for a ``CanonicalKernelKey``."""
    return f"{CASE_ID_PREFIX}{canonical_key_digest(key)}"


@dataclass(frozen=True, slots=True)
class ReverseIndexEntry:
    """Lossless occurrence-level reverse index binding a case back to matrix cells."""

    cell_id: str
    stage: str
    scope: ModelScopeKind
    native_layer: int
    replica: int
    rank: Slot[int]
    op_id: str
    model_id: str = ""
    sku: str = ""
    phase: PhaseKind = "decode"
    seq_len: int = 0
    concurrency: int = 1
    parallel_arm: str = ""
    layer_archetype_id: str = ""
    occurrence_count: int = 1
    model_step_share_pct: float = 0.0

    @classmethod
    def create(
        cls,
        cell_id: str,
        stage: str,
        scope: ModelScopeKind,
        native_layer: int,
        replica: int,
        rank: Slot[int],
        op_id: str,
        model_id: str = '',
        sku: str = '',
        phase: PhaseKind = 'decode',
        seq_len: int = 0,
        concurrency: int = 1,
        parallel_arm: str = '',
        layer_archetype_id: str = '',
        occurrence_count: int = 1,
        model_step_share_pct: float = 0.0,
    ) -> ReverseIndexEntry:
        cell_id = _req_nonempty_str(cell_id, "reverse_index_cell_id_required")
        stage = _req_nonempty_str(stage, "reverse_index_stage_required")
        scope = _req_model_scope(scope)
        native_layer = _req_int(native_layer, "reverse_index_native_layer_invalid", minimum=Slot.of(0))
        replica = _req_int(replica, "reverse_index_replica_invalid", minimum=Slot.of(0))
        rank = _validate_slot(rank, lambda value: _req_int(value, "reverse_index_rank_invalid", minimum=Slot.of(0)))
        op_id = _req_nonempty_str(op_id, "reverse_index_op_id_required")
        phase = _req_phase(phase)
        seq_len = _req_int(seq_len, "reverse_index_seq_len_invalid", minimum=Slot.of(0))
        concurrency = _req_int(concurrency, "reverse_index_concurrency_invalid", minimum=Slot.of(1))
        occurrence_count = _req_int(occurrence_count, "reverse_index_occ_count_invalid", minimum=Slot.of(1))
        model_step_share_pct = _req_float(model_step_share_pct, "reverse_index_share_invalid", minimum=Slot.of(0.0))
        return cls(
            cell_id=cell_id,
            stage=stage,
            scope=scope,
            native_layer=native_layer,
            replica=replica,
            rank=rank,
            op_id=op_id,
            model_id=model_id,
            sku=sku,
            phase=phase,
            seq_len=seq_len,
            concurrency=concurrency,
            parallel_arm=parallel_arm,
            layer_archetype_id=layer_archetype_id,
            occurrence_count=occurrence_count,
            model_step_share_pct=model_step_share_pct,
        )

    def occurrence_key(self) -> tuple[str, str, str, int, int, Slot[int], str]:
        """Exact ``(cell_id, stage, scope, native_layer, replica, rank, op_id)`` key."""
        return (
            self.cell_id,
            self.stage,
            self.scope,
            self.native_layer,
            self.replica,
            self.rank,
            self.op_id,
        )

    def to_dict(self) -> JsonObject:
        return {
            "cell_id": self.cell_id,
            "stage": self.stage,
            "scope": self.scope,
            "native_layer": self.native_layer,
            "replica": self.replica,
            "rank": _slot_json(self.rank),
            "op_id": self.op_id,
            "model_id": self.model_id,
            "sku": self.sku,
            "phase": self.phase,
            "seq_len": self.seq_len,
            "concurrency": self.concurrency,
            "parallel_arm": self.parallel_arm,
            "layer_archetype_id": self.layer_archetype_id,
            "occurrence_count": self.occurrence_count,
            "model_step_share_pct": self.model_step_share_pct,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> ReverseIndexEntry:
        if not isinstance(raw, Mapping):
            raise ModelingError("reverse_index_entry_requires_mapping")
        return cls.create(
            cell_id=_wire_string(raw['cell_id'], "cell_id_invalid"),
            stage=_wire_string(raw['stage'], "stage_invalid"),
            scope=_req_model_scope(raw.get('scope', 'target')),
            native_layer=_req_int(raw['native_layer'], "native_layer_invalid"),
            replica=_req_int(raw.get('replica', 0), "replica_invalid"),
            rank=_decode_slot(raw.get('rank', JsonNull.NULL), lambda item: _req_int(item, "rank_invalid")),
            op_id=_wire_string(raw['op_id'], "op_id_invalid"),
            model_id=str(raw.get('model_id') or ''),
            sku=str(raw.get('sku') or ''),
            phase=_req_phase(raw.get('phase', 'decode')),
            seq_len=_req_int(raw.get('seq_len', 0), "seq_len_invalid"),
            concurrency=_req_int(raw.get('concurrency', 1), "concurrency_invalid"),
            parallel_arm=str(raw.get('parallel_arm') or ''),
            layer_archetype_id=str(raw.get('layer_archetype_id') or ''),
            occurrence_count=_req_int(raw.get('occurrence_count', 1), "occurrence_count_invalid"),
            model_step_share_pct=_req_float(raw.get('model_step_share_pct', 0.0), "model_step_share_pct_invalid"),
        )


@dataclass(frozen=True, slots=True)
class BenchPlanCaseV2:
    """Single capture-mode benchmark case in ``mindie-bench-plan/2``."""

    acquisition_uid: str
    case_id: str
    canonical_key_digest: str
    canonical_key: CanonicalKernelKey
    kind: KernelKeyKind
    level: str
    boundary: str
    split: PlanSplit
    phase: str
    stage: str
    capture_mode: CaptureMode
    residency: ResidencyMode = "cold_hbm"
    clock_operator: ClockOperator = "elapsed_span"
    work_flops: int = 0
    work_bytes: int = 0
    nodes: tuple[Mapping[str, BenchJson], ...] = ()
    edges: tuple[tuple[BenchJson, ...], ...] = ()
    timed_boundary: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    identities: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def create(
        cls,
        acquisition_uid: str,
        case_id: str,
        canonical_key_digest: str,
        canonical_key: CanonicalKernelKey,
        kind: KernelKeyKind,
        level: str,
        boundary: str,
        split: PlanSplit,
        phase: str,
        stage: str,
        capture_mode: CaptureMode,
        residency: ResidencyMode = 'cold_hbm',
        clock_operator: ClockOperator = 'elapsed_span',
        work_flops: int = 0,
        work_bytes: int = 0,
        nodes: tuple[Mapping[str, BenchJson], ...] = (),
        edges: tuple[tuple[BenchJson, ...], ...] = (),
        timed_boundary: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        identities: Mapping[str, BenchJson] = _EMPTY_MAPPING,
    ) -> BenchPlanCaseV2:
        acquisition_uid = _req_nonempty_str(acquisition_uid, "plan_case_acq_uid_required")
        if not isinstance(canonical_key, CanonicalKernelKey):
            raise ModelingError("plan_case_canonical_key_invalid")
        expected_digest = canonical_key.digest()
        digest = _validate_digest16(canonical_key_digest, "plan_case_digest_invalid")
        if digest != expected_digest:
            raise ModelingError(f"plan_case_digest_mismatch:{digest}!={expected_digest}")
        expected_cid = f"{CASE_ID_PREFIX}{expected_digest}"
        cid = _req_nonempty_str(case_id, "plan_case_id_required")
        if cid != expected_cid:
            raise ModelingError(f"plan_case_id_mismatch:{cid}!={expected_cid}")
        case_id = cid
        canonical_key_digest = digest
        kind = _req_key_kind(kind)
        if kind != canonical_key.kind:
            raise ModelingError(f"plan_case_kind_mismatch:{kind}!={canonical_key.kind}")
        level = _req_nonempty_str(level, "plan_case_level_required")
        boundary = _req_nonempty_str(boundary, "plan_case_boundary_required")
        split = _req_plan_split(split)
        phase = _req_nonempty_str(phase, "plan_case_phase_required")
        stage = _req_nonempty_str(stage, "plan_case_stage_required")
        cm = _req_capture_mode(capture_mode)
        if cm != canonical_key.capture_mode:
            raise ModelingError(f"plan_case_capture_mode_mismatch:{cm}!={canonical_key.capture_mode}")
        capture_mode = cm
        res = _req_residency(residency)
        if res != canonical_key.residency:
            raise ModelingError(f"plan_case_residency_mismatch:{res}!={canonical_key.residency}")
        residency = res
        clock_operator = _req_clock_operator(clock_operator)
        work_flops = _req_int(work_flops, "plan_case_work_flops_invalid", minimum=Slot.of(0))
        work_bytes = _req_int(work_bytes, "plan_case_work_bytes_invalid", minimum=Slot.of(0))
        nodes = tuple(_freeze_json_mapping(n, "plan_case_nodes_invalid") for n in nodes)
        edges = _freeze_row_tuples(edges, "plan_case_edges_invalid")
        timed_boundary = _freeze_json_mapping(timed_boundary, "plan_case_timed_boundary_invalid")
        identities = _freeze_json_mapping(identities, "plan_case_identities_invalid")
        return cls(
            acquisition_uid=acquisition_uid,
            case_id=case_id,
            canonical_key_digest=canonical_key_digest,
            canonical_key=canonical_key,
            kind=kind,
            level=level,
            boundary=boundary,
            split=split,
            phase=phase,
            stage=stage,
            capture_mode=capture_mode,
            residency=residency,
            clock_operator=clock_operator,
            work_flops=work_flops,
            work_bytes=work_bytes,
            nodes=nodes,
            edges=edges,
            timed_boundary=timed_boundary,
            identities=identities,
        )

    def to_dict(self) -> JsonObject:
        return {
            "acquisition_uid": self.acquisition_uid,
            "case_id": self.case_id,
            "canonical_key_digest": self.canonical_key_digest,
            "canonical_key": self.canonical_key.to_canonical_dict(),
            "kind": self.kind,
            "level": self.level,
            "boundary": self.boundary,
            "split": self.split,
            "phase": self.phase,
            "stage": self.stage,
            "capture_mode": self.capture_mode,
            "residency": self.residency,
            "clock_operator": self.clock_operator,
            "work_flops": self.work_flops,
            "work_bytes": self.work_bytes,
            "nodes": [_plain_json(n) for n in self.nodes],
            "edges": [_plain_json(e) for e in self.edges],
            "timed_boundary": _plain_json(self.timed_boundary),
            "identities": _plain_json(self.identities),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> BenchPlanCaseV2:
        if not isinstance(raw, Mapping):
            raise ModelingError("plan_case_requires_mapping")
        for key in raw:
            low = str(key).lower()
            if low.startswith("predicted_"):
                raise ModelingError(f"plan_case_forbidden_prediction_key:{key}")
        ck = CanonicalKernelKey.from_mapping(_wire_mapping(raw["canonical_key"], "canonical_key_invalid"))
        return cls.create(
            acquisition_uid=_wire_string(raw['acquisition_uid'], "acquisition_uid_invalid"),
            case_id=_wire_string(raw['case_id'], "case_id_invalid"),
            canonical_key_digest=_wire_string(raw['canonical_key_digest'], "canonical_key_digest_invalid"),
            canonical_key=ck,
            kind=_req_key_kind(raw['kind']),
            level=_wire_string(raw.get('level', 'L1'), "level_invalid"),
            boundary=_wire_string(raw.get('boundary', 'device_kernel'), "boundary_invalid"),
            split=_req_plan_split(raw['split']),
            phase=_wire_string(raw['phase'], "phase_invalid"),
            stage=_wire_string(raw.get('stage', 's0_local'), "stage_invalid"),
            capture_mode=_req_capture_mode(raw.get('capture_mode', ck.capture_mode)),
            residency=_req_residency(raw.get('residency', ck.residency)),
            clock_operator=_req_clock_operator(raw.get('clock_operator', 'elapsed_span')),
            work_flops=_req_int(raw.get('work_flops', 0), "work_flops_invalid"),
            work_bytes=_req_int(raw.get('work_bytes', 0), "work_bytes_invalid"),
            nodes=_wire_rows(raw.get('nodes', ()), "nodes_invalid"),
            edges=_freeze_row_tuples(raw.get('edges', ()), "edges_invalid"),
            timed_boundary=_wire_mapping(raw.get('timed_boundary', {}), "timed_boundary_invalid"),
            identities=_wire_mapping(raw.get('identities', {}), "identities_invalid"),
        )


def compute_plan_sha256(plan_payload: Mapping[str, BenchJson]) -> str:
    """Compute canonical SHA-256 seal over ``mindie-bench-plan/2`` excluding ``plan_sha256``."""
    body = {str(k): v for k, v in plan_payload.items() if str(k) != "plan_sha256"}
    return canonical_sha256(body)


@dataclass(frozen=True, slots=True)
class BenchPlanV2:
    """Frozen ``mindie-bench-plan/2`` cross-repo benchmark plan."""

    plan_id: str
    sku: str
    soc_arch: SocArch
    cases: tuple[BenchPlanCaseV2, ...]
    reverse_index: Mapping[str, tuple[ReverseIndexEntry, ...]]
    plan_sha256: str = ""
    schema: Literal["mindie-bench-plan/2"] = BENCH_PLAN_V2_SCHEMA
    plan_kind: str = "model_matrix"
    stage: str = "s0_local"
    cache_partition: CachePartition = "shared"
    world_size: int = 1
    training_manifest_sha256: Slot[str] = EMPTY_SLOT
    extra_fields: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def create(
        cls,
        plan_id: str,
        sku: str,
        soc_arch: SocArch,
        cases: tuple[BenchPlanCaseV2, ...],
        reverse_index: Mapping[str, tuple[ReverseIndexEntry, ...]],
        plan_sha256: str = '',
        schema: Literal['mindie-bench-plan/2'] = BENCH_PLAN_V2_SCHEMA,
        plan_kind: str = 'model_matrix',
        stage: str = 's0_local',
        cache_partition: CachePartition = 'shared',
        world_size: int = 1,
        training_manifest_sha256: Slot[str] = EMPTY_SLOT,
        extra_fields: Mapping[str, BenchJson] = _EMPTY_MAPPING,
    ) -> BenchPlanV2:
        if schema != BENCH_PLAN_V2_SCHEMA:
            raise ModelingError(f"bench_plan_schema_invalid:{schema!r}")
        plan_id = _req_nonempty_str(plan_id, "bench_plan_id_required")
        sku = _req_nonempty_str(sku, "bench_plan_sku_required")
        soc_arch = _req_soc_arch(soc_arch, "bench_plan_soc_arch_invalid")
        plan_kind = _req_nonempty_str(plan_kind, "bench_plan_kind_required")
        stage = _req_nonempty_str(stage, "bench_plan_stage_required")
        cache_partition = _req_cache_partition(cache_partition)
        world_size = _req_int(world_size, "bench_plan_world_size_invalid", minimum=Slot.of(1))
        cases_t = tuple(cases)
        seen_cids: set[str] = set()
        for plan_case in cases_t:
            if not isinstance(plan_case, BenchPlanCaseV2):
                raise ModelingError("bench_plan_case_type_invalid")
            if plan_case.case_id in seen_cids:
                raise ModelingError(f"bench_plan_duplicate_case_id:{plan_case.case_id}")
            seen_cids.add(plan_case.case_id)
        cases = cases_t
        rev: dict[str, tuple[ReverseIndexEntry, ...]] = {}
        for cid, entries in sorted(reverse_index.items(), key=_string_key):
            parsed_entries: list[ReverseIndexEntry] = []
            for entry in entries:
                if not isinstance(entry, ReverseIndexEntry):
                    raise ModelingError("bench_plan_reverse_index_entry_invalid")
                parsed_entries.append(entry)
            rev[str(cid)] = tuple(parsed_entries)
        reverse_index = MappingProxyType(rev)
        if training_manifest_sha256.present:
            training_manifest_sha256 = _validate_slot(training_manifest_sha256, lambda value: _validate_sha256_hex(value, "bench_plan_training_manifest_sha256_invalid"))
        if plan_sha256:
            _validate_sha256_hex(plan_sha256, "bench_plan_sha256_invalid")
        extra = _freeze_json_mapping(extra_fields, "bench_plan_extra_fields_invalid")
        assert_no_forbidden_prediction_keys(extra, "$.extra_fields")
        for key_name in extra:
            if key_name in _BENCH_PLAN_KNOWN_FIELDS:
                raise ModelingError(f"bench_plan_extra_field_collision:{key_name}")
        extra_fields = extra
        return cls(
            plan_id=plan_id,
            sku=sku,
            soc_arch=soc_arch,
            cases=cases,
            reverse_index=reverse_index,
            plan_sha256=plan_sha256,
            schema=schema,
            plan_kind=plan_kind,
            stage=stage,
            cache_partition=cache_partition,
            world_size=world_size,
            training_manifest_sha256=training_manifest_sha256,
            extra_fields=extra_fields,
        )

    def to_dict(self, *, include_seal: bool = True) -> JsonObject:
        payload: JsonObject = {
            **_plain_mapping(self.extra_fields),
            "schema": self.schema,
            "plan_id": self.plan_id,
            "plan_kind": self.plan_kind,
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "stage": self.stage,
            "cache_partition": self.cache_partition,
            "world_size": self.world_size,
            "training_manifest_sha256": _slot_json(self.training_manifest_sha256),
            "cases": [c.to_dict() for c in self.cases],
            "reverse_index": {
                cid: [entry.to_dict() for entry in entries]
                for cid, entries in sorted(self.reverse_index.items())
            },
        }
        if include_seal:
            payload["plan_sha256"] = self.plan_sha256 or compute_plan_sha256(payload)
        return payload

    def with_computed_seal(self) -> BenchPlanV2:
        seal = compute_plan_sha256(self.to_dict(include_seal=False))
        return replace(self, plan_sha256=seal)

    def verify_seal(self) -> None:
        expected = compute_plan_sha256(self.to_dict(include_seal=False))
        if not self.plan_sha256 or self.plan_sha256 != expected:
            raise ModelingError(f"bench_plan_sha256_mismatch:{self.plan_sha256}!={expected}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson], *, verify_seal: bool = True) -> BenchPlanV2:
        if not isinstance(raw, Mapping):
            raise ModelingError("bench_plan_requires_mapping")
        assert_no_forbidden_prediction_keys(raw, "$")
        if raw.get("schema") != BENCH_PLAN_V2_SCHEMA:
            raise ModelingError(f"bench_plan_schema_invalid:{raw.get('schema')!r}")
        if verify_seal:
            recorded = _validate_sha256_hex(raw.get("plan_sha256", ""), "bench_plan_sha256_missing")
            expected_raw = compute_plan_sha256(raw)
            if recorded != expected_raw:
                raise ModelingError(f"bench_plan_sha256_mismatch:{recorded}!={expected_raw}")
        cases = tuple(BenchPlanCaseV2.from_mapping(_wire_mapping(c, "plan_case_invalid")) for c in _wire_array(raw.get("cases", ()), "cases_invalid"))
        raw_rev = raw.get("reverse_index", {})
        if not isinstance(raw_rev, Mapping):
            raise ModelingError("bench_plan_reverse_index_invalid")
        rev = {
            str(cid): tuple(ReverseIndexEntry.from_mapping(row) for row in _wire_rows(entries, "reverse_index_entries_invalid"))
            for cid, entries in raw_rev.items()
        }
        extra = {
            str(k): v for k, v in raw.items()
            if str(k) not in _BENCH_PLAN_KNOWN_FIELDS
        }
        plan = cls.create(
            plan_id=_wire_string(raw["plan_id"], "plan_id_invalid"),
            sku=_wire_string(raw["sku"], "sku_invalid"),
            soc_arch=_req_soc_arch(raw["soc_arch"], "soc_arch_invalid"),
            cases=cases,
            reverse_index=rev,
            plan_sha256=str(raw.get("plan_sha256", "") or ""),
            plan_kind=_wire_string(raw.get("plan_kind", "model_matrix"), "plan_kind_invalid"),
            stage=_wire_string(raw.get("stage", "s0_local"), "stage_invalid"),
            cache_partition=_req_cache_partition(raw.get("cache_partition", "shared")),
            world_size=_req_int(raw.get("world_size", 1), "world_size_invalid"),
            training_manifest_sha256=_decode_slot(
                raw.get("training_manifest_sha256", JsonNull.NULL),
                lambda item: _wire_string(item, "training_manifest_sha256_invalid"),
            ),
            extra_fields=extra,
        )
        if verify_seal:
            plan.verify_seal()
        return plan


def compute_env_fingerprint_id(static_bucket_key: Mapping[str, BenchJson]) -> str:
    """Compute canonical ``env-<sku_slug>-cann<cann_short>-<sha256[:16]>`` ID."""
    sku = str(static_bucket_key.get("sku") or "")
    cann_ver = str(static_bucket_key.get("cann_version") or "")
    sku_slug = _SLUG_RE.sub("_", sku.lower()).strip("_") or "unknown"
    cann_short = _CANN_SLUG_RE.sub("_", cann_ver.lower()).strip("_") or "unknown"
    ordered = {k: static_bucket_key.get(k, JsonNull.NULL) for k in STATIC_ENV_BUCKET_FIELDS}
    fw_name = str(static_bucket_key.get("framework_name") or "").strip()
    fw_ver = str(static_bucket_key.get("framework_version") or "").strip()
    fw_commit = str(static_bucket_key.get("framework_commit") or "").strip()
    if (
        (fw_name and fw_name != "absent")
        or (fw_ver and fw_ver != "absent")
        or (fw_commit and fw_commit != "absent")
    ):
        ordered["framework_name"] = fw_name or "absent"
        ordered["framework_version"] = fw_ver or "absent"
        ordered["framework_commit"] = fw_commit or "absent"
    digest = canonical_sha256(ordered)[:ENV_DIGEST_HEX_LEN]
    return f"env-{sku_slug}-cann{cann_short}-{digest}"


@dataclass(frozen=True, slots=True)
class BenchEnvFingerprint:
    """Frozen ``mindie-bench-env/1`` hardware + software-stack fingerprint."""

    sku: str
    soc_arch: SocArch
    hw_geometry: Mapping[str, BenchJson]
    driver_version: str
    cann_version: str
    cann_innerversion: str
    cann_packages: Mapping[str, str]
    torch_version: str
    torch_npu_version: str
    va_commit: str
    triton_version: str
    custom_op_libs: Mapping[str, str]
    profiler_version: str
    timing_protocol_id: str
    cache_partition: CachePartition = "shared"
    observed_clock_mhz: Metric[float] = Metric.unobserved()
    clock_source: str = "unavailable"
    env_fingerprint_id: str = ""
    schema: Literal["mindie-bench-env/1"] = BENCH_ENV_V1_SCHEMA
    framework_name: str = "absent"
    framework_version: str = "absent"
    framework_commit: str = "absent"

    @classmethod
    def create(
        cls,
        sku: str,
        soc_arch: SocArch,
        hw_geometry: Mapping[str, BenchJson],
        driver_version: str,
        cann_version: str,
        cann_innerversion: str,
        cann_packages: Mapping[str, str],
        torch_version: str,
        torch_npu_version: str,
        va_commit: str,
        triton_version: str,
        custom_op_libs: Mapping[str, str],
        profiler_version: str,
        timing_protocol_id: str,
        cache_partition: CachePartition = 'shared',
        observed_clock_mhz: Metric[float] = _UNOBSERVED_FLOAT,
        clock_source: str = 'unavailable',
        env_fingerprint_id: str = '',
        schema: Literal['mindie-bench-env/1'] = BENCH_ENV_V1_SCHEMA,
        framework_name: str = 'absent',
        framework_version: str = 'absent',
        framework_commit: str = 'absent',
    ) -> BenchEnvFingerprint:
        if schema != BENCH_ENV_V1_SCHEMA:
            raise ModelingError(f"bench_env_schema_invalid:{schema!r}")
        sku = _req_nonempty_str(sku, "bench_env_sku_required")
        soc_arch = _req_soc_arch(soc_arch, "bench_env_soc_arch_invalid")
        hw_geometry = _freeze_json_mapping(hw_geometry, "bench_env_hw_geometry_invalid")
        driver_version = _req_nonempty_str(driver_version, "bench_env_driver_version_required")
        cann_version = _req_nonempty_str(cann_version, "bench_env_cann_version_required")
        cann_innerversion = _req_nonempty_str(cann_innerversion, "bench_env_cann_innerversion_required")
        torch_version = _req_nonempty_str(torch_version, "bench_env_torch_version_required")
        torch_npu_version = _req_nonempty_str(torch_npu_version, "bench_env_torch_npu_version_required")
        va_commit = _req_nonempty_str(va_commit, "bench_env_va_commit_required")
        triton_version = _req_nonempty_str(triton_version, "bench_env_triton_version_required")
        profiler_version = _req_nonempty_str(profiler_version, "bench_env_profiler_version_required")
        timing_protocol_id = _req_nonempty_str(timing_protocol_id, "bench_env_timing_protocol_id_required")
        clock_source = _req_nonempty_str(clock_source, "bench_env_clock_source_required")
        framework_name = str(framework_name or "").strip() or "absent"
        framework_version = str(framework_version or "").strip() or "absent"
        framework_commit = str(framework_commit or "").strip() or "absent"
        cann_packages = _freeze_str_map(cann_packages, "bench_env_cann_packages_invalid")
        custom_op_libs = _freeze_str_map(custom_op_libs, "bench_env_custom_op_libs_invalid")
        cache_partition = _req_cache_partition(cache_partition)
        observed_clock_mhz = _validate_metric(observed_clock_mhz, lambda value: _req_float(value, "bench_env_clock_invalid", strictly_positive=True))
        result = cls(
            sku=sku,
            soc_arch=soc_arch,
            hw_geometry=hw_geometry,
            driver_version=driver_version,
            cann_version=cann_version,
            cann_innerversion=cann_innerversion,
            cann_packages=cann_packages,
            torch_version=torch_version,
            torch_npu_version=torch_npu_version,
            va_commit=va_commit,
            triton_version=triton_version,
            custom_op_libs=custom_op_libs,
            profiler_version=profiler_version,
            timing_protocol_id=timing_protocol_id,
            cache_partition=cache_partition,
            observed_clock_mhz=observed_clock_mhz,
            clock_source=clock_source,
            env_fingerprint_id=env_fingerprint_id,
            schema=schema,
            framework_name=framework_name,
            framework_version=framework_version,
            framework_commit=framework_commit,
        )
        expected_id = compute_env_fingerprint_id(result.static_bucket_key())
        if not env_fingerprint_id:
            return replace(result, env_fingerprint_id=expected_id)
        if env_fingerprint_id != expected_id:
            raise ModelingError(f"bench_env_id_mismatch:{env_fingerprint_id}!={expected_id}")
        return result

    def static_bucket_key(self) -> JsonObject:
        bucket: JsonObject = {
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "hw_geometry": _plain_json(self.hw_geometry),
            "driver_version": self.driver_version,
            "cann_version": self.cann_version,
            "cann_innerversion": self.cann_innerversion,
            "cann_packages": dict(sorted(self.cann_packages.items())),
            "torch_version": self.torch_version,
            "torch_npu_version": self.torch_npu_version,
            "va_commit": self.va_commit,
            "triton_version": self.triton_version,
            "custom_op_libs": dict(sorted(self.custom_op_libs.items())),
            "profiler_version": self.profiler_version,
            "timing_protocol_id": self.timing_protocol_id,
            "cache_partition": self.cache_partition,
        }
        if (
            self.framework_name != "absent"
            or self.framework_version != "absent"
            or self.framework_commit != "absent"
        ):
            bucket["framework_name"] = self.framework_name
            bucket["framework_version"] = self.framework_version
            bucket["framework_commit"] = self.framework_commit
        return bucket

    def to_dict(self) -> JsonObject:
        return {
            "schema": self.schema,
            "env_fingerprint_id": self.env_fingerprint_id,
            **self.static_bucket_key(),
            "observed_clock_mhz": metric_v1_value(self.observed_clock_mhz),
            "clock_source": self.clock_source,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> BenchEnvFingerprint:
        if not isinstance(raw, Mapping):
            raise ModelingError("bench_env_requires_mapping")
        assert_no_forbidden_prediction_keys(raw, "$.version_fingerprint")
        return cls.create(
            sku=_wire_string(raw['sku'], "sku_invalid"),
            soc_arch=_req_soc_arch(raw['soc_arch'], "soc_arch_invalid"),
            hw_geometry=_wire_mapping(raw.get('hw_geometry', {}), "hw_geometry_invalid"),
            driver_version=_wire_string(raw['driver_version'], "driver_version_invalid"),
            cann_version=_wire_string(raw['cann_version'], "cann_version_invalid"),
            cann_innerversion=_wire_string(raw['cann_innerversion'], "cann_innerversion_invalid"),
            cann_packages=_freeze_str_map(raw.get('cann_packages', {}), "cann_packages_invalid"),
            torch_version=_wire_string(raw['torch_version'], "torch_version_invalid"),
            torch_npu_version=_wire_string(raw['torch_npu_version'], "torch_npu_version_invalid"),
            va_commit=_wire_string(raw['va_commit'], "va_commit_invalid"),
            triton_version=_wire_string(raw['triton_version'], "triton_version_invalid"),
            custom_op_libs=_freeze_str_map(raw.get('custom_op_libs', {}), "custom_op_libs_invalid"),
            profiler_version=_wire_string(raw['profiler_version'], "profiler_version_invalid"),
            timing_protocol_id=_wire_string(raw['timing_protocol_id'], "timing_protocol_id_invalid"),
            cache_partition=_req_cache_partition(raw.get('cache_partition', 'shared')),
            observed_clock_mhz=_decode_metric(raw.get('observed_clock_mhz', JsonNull.NULL), lambda item: _req_float(item, "observed_clock_mhz_invalid")),
            clock_source=_wire_string(raw.get('clock_source', 'unavailable'), "clock_source_invalid"),
            env_fingerprint_id=str(raw.get('env_fingerprint_id') or ''),
            schema=BENCH_ENV_V1_SCHEMA,
            framework_name=str(raw.get('framework_name') or 'absent'),
            framework_version=str(raw.get('framework_version') or 'absent'),
            framework_commit=str(raw.get('framework_commit') or 'absent'),
        )


@dataclass(frozen=True, slots=True)
class BenchObservationV2:
    """Frozen ``mindie-bench-observation/2`` JSONL record (superset of v1)."""

    sample_id: str
    acquisition_uid: str
    case_id: str
    canonical_key_digest: str
    env_fingerprint_id: str
    run_id: str
    split: PlanSplit
    boundary: str
    status: CampaignCaseStatus
    qualified: bool
    timing_mode: str
    capture_mode: CaptureMode
    clock_operator: ClockOperator
    residency: ResidencyMode
    rank: int
    source: str
    duration_ms: Metric[float] = Metric.unobserved()
    observed_clock_mhz: Metric[float] = Metric.unobserved()
    hbm_peak_bytes: Metric[int] = Metric.unobserved()
    cache_status: str = "measured"
    actual_executed_shape: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    identity: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    key: Slot[Mapping[str, BenchJson]] = EMPTY_SLOT
    work: Metric[float] = Metric.unobserved()
    work_bytes: Metric[int] = Metric.unobserved()
    abi_rejected: bool = False
    abi_error: Slot[str] = EMPTY_SLOT
    unmodeled_hint: Slot[Mapping[str, BenchJson]] = EMPTY_SLOT
    cold_coverage_verified: bool = False
    record_type: str = "observation"
    schema: Literal["mindie-bench-observation/2"] = BENCH_OBSERVATION_V2_SCHEMA

    @classmethod
    def create(
        cls,
        sample_id: str,
        acquisition_uid: str,
        case_id: str,
        canonical_key_digest: str,
        env_fingerprint_id: str,
        run_id: str,
        split: PlanSplit,
        boundary: str,
        status: CampaignCaseStatus,
        qualified: bool,
        timing_mode: str,
        capture_mode: CaptureMode,
        clock_operator: ClockOperator,
        residency: ResidencyMode,
        rank: int,
        source: str,
        duration_ms: Metric[float] = _UNOBSERVED_FLOAT,
        observed_clock_mhz: Metric[float] = _UNOBSERVED_FLOAT,
        hbm_peak_bytes: Metric[int] = _UNOBSERVED_INT,
        cache_status: str = 'measured',
        actual_executed_shape: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        identity: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        key: Slot[Mapping[str, BenchJson]] = EMPTY_SLOT,
        work: Metric[float] = _UNOBSERVED_FLOAT,
        work_bytes: Metric[int] = _UNOBSERVED_INT,
        abi_rejected: bool = False,
        abi_error: Slot[str] = EMPTY_SLOT,
        unmodeled_hint: Slot[Mapping[str, BenchJson]] = EMPTY_SLOT,
        cold_coverage_verified: bool = False,
        record_type: str = 'observation',
        schema: Literal['mindie-bench-observation/2'] = BENCH_OBSERVATION_V2_SCHEMA,
    ) -> BenchObservationV2:
        if schema != BENCH_OBSERVATION_V2_SCHEMA:
            raise ModelingError(f"bench_obs_schema_invalid:{schema!r}")
        sample_id = _req_nonempty_str(sample_id, "bench_obs_sample_id_required")
        acquisition_uid = _req_nonempty_str(acquisition_uid, "bench_obs_acq_uid_required")
        digest = _validate_digest16(canonical_key_digest, "bench_obs_digest_invalid")
        cid = _req_nonempty_str(case_id, "bench_obs_case_id_required")
        if cid != f"{CASE_ID_PREFIX}{digest}":
            raise ModelingError(f"bench_obs_case_id_mismatch:{cid}")
        case_id = cid
        canonical_key_digest = digest
        env_fingerprint_id = _req_nonempty_str(env_fingerprint_id, "bench_obs_env_id_required")
        run_id = _req_nonempty_str(run_id, "bench_obs_run_id_required")
        split = _req_plan_split(split)
        boundary = _req_nonempty_str(boundary, "bench_obs_boundary_required")
        status = _req_case_status(status)
        if not isinstance(qualified, bool):
            raise ModelingError("bench_obs_qualified_bool_required")
        timing_mode = _req_nonempty_str(timing_mode, "bench_obs_timing_mode_required")
        capture_mode = _req_capture_mode(capture_mode)
        clock_operator = _req_clock_operator(clock_operator)
        residency = _req_residency(residency)
        rank = _req_int(rank, "bench_obs_rank_int_required", minimum=Slot.of(0))
        source = _req_nonempty_str(source, "bench_obs_source_required")
        duration_ms = _validate_metric(duration_ms, lambda value: _req_float(value, "bench_obs_duration_invalid", strictly_positive=True))
        observed_clock_mhz = _validate_metric(observed_clock_mhz, lambda value: _req_float(value, "bench_obs_clock_invalid", strictly_positive=True))
        hbm_peak_bytes = _validate_metric(hbm_peak_bytes, lambda value: _req_int(value, "bench_obs_hbm_peak_invalid", minimum=Slot.of(0)))
        actual_executed_shape = _freeze_json_mapping(actual_executed_shape, "bench_obs_shape_invalid")
        identity = _freeze_json_mapping(identity, "bench_obs_identity_invalid")
        key = _validate_slot(key, lambda value: _freeze_json_mapping(value, "bench_obs_key_invalid"))
        work = _validate_metric(work, lambda value: _req_float(value, "bench_obs_work_invalid", minimum=Slot.of(0.0)))
        work_bytes = _validate_metric(work_bytes, lambda value: _req_int(value, "bench_obs_work_bytes_invalid", minimum=Slot.of(0)))
        unmodeled_hint = _validate_slot(unmodeled_hint, lambda value: _freeze_json_mapping(value, "bench_obs_hint_invalid"))
        return cls(
            sample_id=sample_id,
            acquisition_uid=acquisition_uid,
            case_id=case_id,
            canonical_key_digest=canonical_key_digest,
            env_fingerprint_id=env_fingerprint_id,
            run_id=run_id,
            split=split,
            boundary=boundary,
            status=status,
            qualified=qualified,
            timing_mode=timing_mode,
            capture_mode=capture_mode,
            clock_operator=clock_operator,
            residency=residency,
            rank=rank,
            source=source,
            duration_ms=duration_ms,
            observed_clock_mhz=observed_clock_mhz,
            hbm_peak_bytes=hbm_peak_bytes,
            cache_status=cache_status,
            actual_executed_shape=actual_executed_shape,
            identity=identity,
            key=key,
            work=work,
            work_bytes=work_bytes,
            abi_rejected=abi_rejected,
            abi_error=abi_error,
            unmodeled_hint=unmodeled_hint,
            cold_coverage_verified=cold_coverage_verified,
            record_type=record_type,
            schema=schema,
        )

    def to_dict(self) -> JsonObject:
        return {
            "schema": self.schema,
            "record_type": self.record_type,
            "sample_id": self.sample_id,
            "acquisition_uid": self.acquisition_uid,
            "case_id": self.case_id,
            "canonical_key_digest": self.canonical_key_digest,
            "env_fingerprint_id": self.env_fingerprint_id,
            "run_id": self.run_id,
            "split": self.split,
            "boundary": self.boundary,
            "status": self.status,
            "qualified": self.qualified,
            "timing_mode": self.timing_mode,
            "capture_mode": self.capture_mode,
            "clock_operator": self.clock_operator,
            "residency": self.residency,
            "rank": self.rank,
            "source": self.source,
            "duration_ms": metric_v1_value(self.duration_ms),
            "observed_clock_mhz": metric_v1_value(self.observed_clock_mhz),
            "hbm_peak_bytes": metric_v1_value(self.hbm_peak_bytes),
            "cache_status": self.cache_status,
            "actual_executed_shape": _plain_json(self.actual_executed_shape),
            "identity": _plain_json(self.identity),
            "key": _slot_json(self.key),
            "work": metric_v1_value(self.work),
            "work_bytes": metric_v1_value(self.work_bytes),
            "abi_rejected": self.abi_rejected,
            "abi_error": _slot_json(self.abi_error),
            "unmodeled_hint": _slot_json(self.unmodeled_hint),
            "cold_coverage_verified": self.cold_coverage_verified,
        }


@dataclass(frozen=True, slots=True)
class RunShardDescriptor:
    """Immutable per-run observation shard entry in ``mindie-bench-campaign/1``."""

    run_id: str
    path: str
    observations_sha256: str
    record_count: int

    @classmethod
    def create(
        cls,
        run_id: str,
        path: str,
        observations_sha256: str,
        record_count: int,
    ) -> RunShardDescriptor:
        run_id = _req_nonempty_str(run_id, "run_shard_run_id_required")
        path = _req_nonempty_str(path, "run_shard_path_required")
        observations_sha256 = _validate_sha256_hex(observations_sha256, "run_shard_sha256_invalid")
        record_count = _req_int(record_count, "run_shard_record_count_invalid", minimum=Slot.of(0))
        return cls(
            run_id=run_id,
            path=path,
            observations_sha256=observations_sha256,
            record_count=record_count,
        )

    def to_dict(self) -> JsonObject:
        return {
            "run_id": self.run_id,
            "path": self.path,
            "observations_sha256": self.observations_sha256,
            "record_count": self.record_count,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> RunShardDescriptor:
        if not isinstance(raw, Mapping):
            raise ModelingError("run_shard_requires_mapping")
        return cls.create(
            run_id=_wire_string(raw['run_id'], "run_id_invalid"),
            path=_wire_string(raw['path'], "path_invalid"),
            observations_sha256=_wire_string(raw['observations_sha256'], "observations_sha256_invalid"),
            record_count=_req_int(raw['record_count'], "record_count_invalid"),
        )


CASE_RAW_SHA256_EXCLUDED_FIELDS: frozenset[str] = frozenset({
    "raw_sha256",
    "cache_status",
    "split",
})


def compute_case_raw_sha256(case_payload: Mapping[str, BenchJson]) -> str:
    """Compute canonical SHA-256 over immutable silicon measurement fields.

    Excludes ``raw_sha256``, ``cache_status`` (flips ``measured -> hit`` on reuse),
    and plan-assigned ``split`` (sealed separately by ``campaign_sha256`` and
    validated by ``training_manifest_sha256``) so cache hits preserve original
    ``raw_sha256`` bit-for-bit across plans.
    """
    body = {str(k): v for k, v in case_payload.items() if str(k) not in CASE_RAW_SHA256_EXCLUDED_FIELDS}
    return canonical_sha256(body)


def compute_campaign_sha256(campaign_payload: Mapping[str, BenchJson]) -> str:
    """Compute canonical SHA-256 over ``mindie-bench-campaign/1`` excluding ``campaign_sha256``."""
    body = {str(k): v for k, v in campaign_payload.items() if str(k) != "campaign_sha256"}
    return canonical_sha256(body)


@dataclass(frozen=True, slots=True)
class CampaignCaseRecord:
    """Single reconciled silicon case record inside ``mindie-bench-campaign/1``."""

    acquisition_uid: str
    case_id: str
    canonical_key_digest: str
    boundary: str
    split: PlanSplit
    status: CampaignCaseStatus
    qualified: bool
    timing_mode: str
    capture_mode: CaptureMode
    clock_operator: ClockOperator
    residency: ResidencyMode
    rank: int
    participating_ranks: tuple[int, ...]
    timed_nodes: tuple[str, ...]
    p50_us: float
    p99_us: float
    samples_count: int
    observed_clock_mhz: float
    capture_uri: str
    raw_sha256: str
    p90_us: Metric[float] = Metric.unobserved()
    min_us: Metric[float] = Metric.unobserved()
    iqr_us: Metric[float] = Metric.unobserved()
    cv_pct: Metric[float] = Metric.unobserved()
    hbm_peak_bytes: Metric[int] = Metric.unobserved()
    actual_executed_shape: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    cache_status: str = "measured"
    measured_in_run_id: str = ""
    run_shard: str = ""
    cold_coverage_verified: bool = False
    traced_interval_verified: bool = False
    family: str = ""
    geometry_key: str = ""
    upstream_abi: str = ""
    abi_backend: str = ""
    bench_builder: str = ""
    extra_fields: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def create(
        cls,
        acquisition_uid: str,
        case_id: str,
        canonical_key_digest: str,
        boundary: str,
        split: PlanSplit,
        status: CampaignCaseStatus,
        qualified: bool,
        timing_mode: str,
        capture_mode: CaptureMode,
        clock_operator: ClockOperator,
        residency: ResidencyMode,
        rank: int,
        participating_ranks: tuple[int, ...],
        timed_nodes: tuple[str, ...],
        p50_us: float,
        p99_us: float,
        samples_count: int,
        observed_clock_mhz: float,
        capture_uri: str,
        raw_sha256: str,
        p90_us: Metric[float] = _UNOBSERVED_FLOAT,
        min_us: Metric[float] = _UNOBSERVED_FLOAT,
        iqr_us: Metric[float] = _UNOBSERVED_FLOAT,
        cv_pct: Metric[float] = _UNOBSERVED_FLOAT,
        hbm_peak_bytes: Metric[int] = _UNOBSERVED_INT,
        actual_executed_shape: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        cache_status: str = 'measured',
        measured_in_run_id: str = '',
        run_shard: str = '',
        cold_coverage_verified: bool = False,
        traced_interval_verified: bool = False,
        family: str = '',
        geometry_key: str = '',
        upstream_abi: str = '',
        abi_backend: str = '',
        bench_builder: str = '',
        extra_fields: Mapping[str, BenchJson] = _EMPTY_MAPPING,
    ) -> CampaignCaseRecord:
        acquisition_uid = _req_nonempty_str(acquisition_uid, "campaign_case_acq_uid_required")
        digest = _validate_digest16(canonical_key_digest, "campaign_case_digest_invalid")
        cid = _req_nonempty_str(case_id, "campaign_case_id_required")
        if cid != f"{CASE_ID_PREFIX}{digest}":
            raise ModelingError(f"campaign_case_id_mismatch:{cid}")
        case_id = cid
        canonical_key_digest = digest
        boundary = _req_nonempty_str(boundary, "campaign_case_boundary_required")
        split = _req_plan_split(split)
        status = _req_case_status(status)
        if not isinstance(qualified, bool):
            raise ModelingError("campaign_case_qualified_bool_required")
        timing_mode = _req_nonempty_str(timing_mode, "campaign_case_timing_mode_required")
        capture_mode = _req_capture_mode(capture_mode)
        clock_operator = _req_clock_operator(clock_operator)
        residency = _req_residency(residency)
        rank = _req_int(rank, "campaign_case_rank_required", minimum=Slot.of(0))
        ranks = tuple(_req_int(r, "campaign_case_ranks_invalid", minimum=Slot.of(0)) for r in participating_ranks)
        if not ranks:
            raise ModelingError("campaign_case_participating_ranks_required")
        participating_ranks = ranks
        nodes = tuple(_req_nonempty_str(n, "campaign_case_timed_nodes_invalid") for n in timed_nodes)
        if not nodes:
            raise ModelingError("campaign_case_timed_nodes_required")
        timed_nodes = nodes
        p50 = _req_float(p50_us, "campaign_case_p50_invalid", strictly_positive=True)
        p99 = _req_float(p99_us, "campaign_case_p99_invalid", strictly_positive=True)
        p50_us = p50
        p99_us = p99
        p90_us = _validate_metric(p90_us, lambda value: _req_float(value, "campaign_case_p90_invalid", strictly_positive=True))
        min_us = _validate_metric(min_us, lambda value: _req_float(value, "campaign_case_min_invalid", strictly_positive=True))
        iqr_us = _validate_metric(iqr_us, lambda value: _req_float(value, "campaign_case_iqr_invalid", minimum=Slot.of(0.0)))
        cv_pct = _validate_metric(cv_pct, lambda value: _req_float(value, "campaign_case_cv_invalid", minimum=Slot.of(0.0)))
        samples_count = _req_int(samples_count, "campaign_case_samples_invalid", minimum=Slot.of(1))
        observed_clock_mhz = _req_float(observed_clock_mhz, "campaign_case_clock_invalid", strictly_positive=True)
        hbm_peak_bytes = _validate_metric(hbm_peak_bytes, lambda value: _req_int(value, "campaign_case_hbm_peak_invalid", minimum=Slot.of(0)))
        capture_uri = _req_nonempty_str(capture_uri, "campaign_case_uri_required")
        raw_sha256 = _validate_sha256_hex(raw_sha256, "campaign_case_raw_sha256_invalid")
        actual_executed_shape = _freeze_json_mapping(actual_executed_shape, "campaign_case_shape_invalid")
        extra = _freeze_json_mapping(extra_fields, "campaign_case_extra_fields_invalid")
        assert_no_forbidden_prediction_keys(extra, "$.cases[].extra_fields")
        for key_name in extra:
            if key_name in _CAMPAIGN_CASE_KNOWN_FIELDS:
                raise ModelingError(f"campaign_case_extra_field_collision:{key_name}")
        extra_fields = extra
        return cls(
            acquisition_uid=acquisition_uid,
            case_id=case_id,
            canonical_key_digest=canonical_key_digest,
            boundary=boundary,
            split=split,
            status=status,
            qualified=qualified,
            timing_mode=timing_mode,
            capture_mode=capture_mode,
            clock_operator=clock_operator,
            residency=residency,
            rank=rank,
            participating_ranks=participating_ranks,
            timed_nodes=timed_nodes,
            p50_us=p50_us,
            p99_us=p99_us,
            samples_count=samples_count,
            observed_clock_mhz=observed_clock_mhz,
            capture_uri=capture_uri,
            raw_sha256=raw_sha256,
            p90_us=p90_us,
            min_us=min_us,
            iqr_us=iqr_us,
            cv_pct=cv_pct,
            hbm_peak_bytes=hbm_peak_bytes,
            actual_executed_shape=actual_executed_shape,
            cache_status=cache_status,
            measured_in_run_id=measured_in_run_id,
            run_shard=run_shard,
            cold_coverage_verified=cold_coverage_verified,
            traced_interval_verified=traced_interval_verified,
            family=family,
            geometry_key=geometry_key,
            upstream_abi=upstream_abi,
            abi_backend=abi_backend,
            bench_builder=bench_builder,
            extra_fields=extra_fields,
        )

    def to_dict(self) -> JsonObject:
        return {
            **_plain_mapping(self.extra_fields),
            "acquisition_uid": self.acquisition_uid,
            "case_id": self.case_id,
            "canonical_key_digest": self.canonical_key_digest,
            "boundary": self.boundary,
            "split": self.split,
            "status": self.status,
            "qualified": self.qualified,
            "timing_mode": self.timing_mode,
            "capture_mode": self.capture_mode,
            "clock_operator": self.clock_operator,
            "residency": self.residency,
            "rank": self.rank,
            "participating_ranks": list(self.participating_ranks),
            "timed_nodes": list(self.timed_nodes),
            "p50_us": self.p50_us,
            "p90_us": metric_v1_value(self.p90_us),
            "p99_us": self.p99_us,
            "min_us": metric_v1_value(self.min_us),
            "iqr_us": metric_v1_value(self.iqr_us),
            "cv_pct": metric_v1_value(self.cv_pct),
            "samples_count": self.samples_count,
            "observed_clock_mhz": self.observed_clock_mhz,
            "hbm_peak_bytes": metric_v1_value(self.hbm_peak_bytes),
            "actual_executed_shape": _plain_json(self.actual_executed_shape),
            "cache_status": self.cache_status,
            "measured_in_run_id": self.measured_in_run_id,
            "run_shard": self.run_shard,
            "cold_coverage_verified": self.cold_coverage_verified,
            "traced_interval_verified": self.traced_interval_verified,
            "family": self.family,
            "geometry_key": self.geometry_key,
            "upstream_abi": self.upstream_abi,
            "abi_backend": self.abi_backend,
            "bench_builder": self.bench_builder,
            "capture_uri": self.capture_uri,
            "raw_sha256": self.raw_sha256,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> CampaignCaseRecord:
        if not isinstance(raw, Mapping):
            raise ModelingError("campaign_case_requires_mapping")
        assert_no_forbidden_prediction_keys(raw, "$.cases[]")
        rank = _req_int(raw.get("rank", 0), "campaign_case_rank_required", minimum=Slot.of(0))
        raw_ranks = raw.get("participating_ranks", ())
        ranks = _freeze_int_tuple(raw_ranks, "campaign_case_ranks_invalid") or (rank,)
        raw_nodes = raw.get("timed_nodes", ())
        nodes = _freeze_str_tuple(raw_nodes, "campaign_case_timed_nodes_invalid") or ("n0",)
        extra = {
            str(k): v for k, v in raw.items()
            if str(k) not in _CAMPAIGN_CASE_KNOWN_FIELDS
        }
        return cls.create(
            acquisition_uid=_wire_string(raw['acquisition_uid'], "acquisition_uid_invalid"),
            case_id=_wire_string(raw['case_id'], "case_id_invalid"),
            canonical_key_digest=_wire_string(raw['canonical_key_digest'], "canonical_key_digest_invalid"),
            boundary=_wire_string(raw.get('boundary', 'device_kernel'), "boundary_invalid"),
            split=_req_plan_split(raw['split']),
            status=_req_case_status(raw['status']),
            qualified=_wire_bool(raw.get('qualified', False), "qualified_invalid"),
            timing_mode=_wire_string(raw['timing_mode'], "timing_mode_invalid"),
            capture_mode=_req_capture_mode(raw.get('capture_mode', 'aclgraph' if raw['timing_mode'] == 'aclgraph' else 'eager')),
            clock_operator=_req_clock_operator(raw['clock_operator']),
            residency=_req_residency(raw.get('residency', 'cold_hbm')),
            rank=rank,
            participating_ranks=ranks,
            timed_nodes=nodes,
            p50_us=_req_float(raw['p50_us'], "p50_us_invalid"),
            p90_us=_decode_metric(raw.get('p90_us', JsonNull.NULL), lambda item: _req_float(item, "p90_us_invalid")),
            p99_us=_req_float(raw['p99_us'], "p99_us_invalid"),
            min_us=_decode_metric(raw.get('min_us', JsonNull.NULL), lambda item: _req_float(item, "min_us_invalid")),
            iqr_us=_decode_metric(raw.get('iqr_us', JsonNull.NULL), lambda item: _req_float(item, "iqr_us_invalid")),
            cv_pct=_decode_metric(raw.get('cv_pct', JsonNull.NULL), lambda item: _req_float(item, "cv_pct_invalid")),
            samples_count=_req_int(raw['samples_count'], "samples_count_invalid"),
            observed_clock_mhz=_req_float(raw['observed_clock_mhz'], "observed_clock_mhz_invalid"),
            hbm_peak_bytes=_decode_metric(raw.get('hbm_peak_bytes', JsonNull.NULL), lambda item: _req_int(item, "hbm_peak_bytes_invalid")),
            actual_executed_shape=_wire_mapping(raw.get('actual_executed_shape', {}), "actual_executed_shape_invalid"),
            cache_status=str(raw.get('cache_status') or 'measured'),
            measured_in_run_id=str(raw.get('measured_in_run_id') or ''),
            run_shard=str(raw.get('run_shard') or ''),
            cold_coverage_verified=bool(raw.get('cold_coverage_verified', False)),
            traced_interval_verified=bool(raw.get('traced_interval_verified', False)),
            family=str(raw.get('family') or ''),
            geometry_key=str(raw.get('geometry_key') or ''),
            upstream_abi=str(raw.get('upstream_abi') or ''),
            abi_backend=str(raw.get('abi_backend') or ''),
            bench_builder=str(raw.get('bench_builder') or ''),
            capture_uri=_wire_string(raw['capture_uri'], "capture_uri_invalid"),
            raw_sha256=_wire_string(raw['raw_sha256'], "raw_sha256_invalid"),
            extra_fields=extra,
        )

    def __reduce__(self) -> tuple[Callable[[Mapping[str, BenchJson]], CampaignCaseRecord], tuple[JsonObject]]:
        return (type(self).from_mapping, (self.to_dict(),))


@dataclass(frozen=True, slots=True)
class CampaignManifest:
    """Frozen ``mindie-bench-campaign/1`` sealed silicon measurement manifest."""

    campaign_id: str
    env_fingerprint_id: str
    plan_id: str
    plan_sha256: str
    version_fingerprint: BenchEnvFingerprint
    clock_operator: ClockOperator
    observations_jsonl: str
    observations_sha256: str
    cases: tuple[CampaignCaseRecord, ...]
    blocked_cases: tuple[Mapping[str, BenchJson], ...] = ()
    worker_diagnostics: tuple[Mapping[str, BenchJson], ...] = ()
    run_shards: tuple[RunShardDescriptor, ...] = ()
    cache_partition: CachePartition = "shared"
    training_manifest_sha256: Slot[str] = EMPTY_SLOT
    campaign_sha256: str = ""
    schema: Literal["mindie-bench-campaign/1"] = BENCH_CAMPAIGN_V1_SCHEMA
    extra_fields: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def create(
        cls,
        campaign_id: str,
        env_fingerprint_id: str,
        plan_id: str,
        plan_sha256: str,
        version_fingerprint: BenchEnvFingerprint,
        clock_operator: ClockOperator,
        observations_jsonl: str,
        observations_sha256: str,
        cases: tuple[CampaignCaseRecord, ...],
        blocked_cases: tuple[Mapping[str, BenchJson], ...] = (),
        worker_diagnostics: tuple[Mapping[str, BenchJson], ...] = (),
        run_shards: tuple[RunShardDescriptor, ...] = (),
        cache_partition: CachePartition = 'shared',
        training_manifest_sha256: Slot[str] = EMPTY_SLOT,
        campaign_sha256: str = '',
        schema: Literal['mindie-bench-campaign/1'] = BENCH_CAMPAIGN_V1_SCHEMA,
        extra_fields: Mapping[str, BenchJson] = _EMPTY_MAPPING,
    ) -> CampaignManifest:
        if schema != BENCH_CAMPAIGN_V1_SCHEMA:
            raise ModelingError(f"campaign_schema_invalid:{schema!r}")
        campaign_id = _req_nonempty_str(campaign_id, "campaign_id_required")
        if not isinstance(version_fingerprint, BenchEnvFingerprint):
            raise ModelingError("campaign_version_fingerprint_invalid")
        env_id = _req_nonempty_str(env_fingerprint_id, "campaign_env_id_required")
        if env_id != version_fingerprint.env_fingerprint_id:
            raise ModelingError(f"campaign_env_id_mismatch:{env_id}!={version_fingerprint.env_fingerprint_id}")
        env_fingerprint_id = env_id
        plan_id = _req_nonempty_str(plan_id, "campaign_plan_id_required")
        plan_sha256 = _validate_sha256_hex(plan_sha256, "campaign_plan_sha256_invalid")
        clock_operator = _req_clock_operator(clock_operator)
        observations_jsonl = _req_nonempty_str(observations_jsonl, "campaign_obs_jsonl_required")
        observations_sha256 = _validate_sha256_hex(observations_sha256, "campaign_obs_sha256_invalid")
        cache_partition = _req_cache_partition(cache_partition)
        cases = tuple(cases)
        blocked_cases = tuple(_freeze_json_mapping(b, "campaign_blocked_invalid") for b in blocked_cases)
        worker_diagnostics = tuple(_freeze_json_mapping(d, "campaign_diag_invalid") for d in worker_diagnostics)
        run_shards = tuple(run_shards)
        if training_manifest_sha256.present:
            training_manifest_sha256 = _validate_slot(training_manifest_sha256, lambda value: _validate_sha256_hex(value, "campaign_training_manifest_sha256_invalid"))
        if campaign_sha256:
            _validate_sha256_hex(campaign_sha256, "campaign_sha256_invalid")
        extra = _freeze_json_mapping(extra_fields, "campaign_extra_fields_invalid")
        assert_no_forbidden_prediction_keys(extra, "$.extra_fields")
        for key_name in extra:
            if key_name in _CAMPAIGN_KNOWN_FIELDS:
                raise ModelingError(f"campaign_extra_field_collision:{key_name}")
        extra_fields = extra
        return cls(
            campaign_id=campaign_id,
            env_fingerprint_id=env_fingerprint_id,
            plan_id=plan_id,
            plan_sha256=plan_sha256,
            version_fingerprint=version_fingerprint,
            clock_operator=clock_operator,
            observations_jsonl=observations_jsonl,
            observations_sha256=observations_sha256,
            cases=cases,
            blocked_cases=blocked_cases,
            worker_diagnostics=worker_diagnostics,
            run_shards=run_shards,
            cache_partition=cache_partition,
            training_manifest_sha256=training_manifest_sha256,
            campaign_sha256=campaign_sha256,
            schema=schema,
            extra_fields=extra_fields,
        )

    def to_dict(self, *, include_seal: bool = True) -> JsonObject:
        payload: JsonObject = {
            **_plain_mapping(self.extra_fields),
            "schema": self.schema,
            "campaign_id": self.campaign_id,
            "env_fingerprint_id": self.env_fingerprint_id,
            "cache_partition": self.cache_partition,
            "plan_id": self.plan_id,
            "plan_sha256": self.plan_sha256,
            "version_fingerprint": self.version_fingerprint.to_dict(),
            "clock_operator": self.clock_operator,
            "observations_jsonl": self.observations_jsonl,
            "observations_sha256": self.observations_sha256,
            "run_shards": [s.to_dict() for s in self.run_shards],
            "training_manifest_sha256": _slot_json(self.training_manifest_sha256),
            "cases": [c.to_dict() for c in self.cases],
            "blocked_cases": [_plain_json(b) for b in self.blocked_cases],
            "worker_diagnostics": [_plain_json(d) for d in self.worker_diagnostics],
        }
        if include_seal:
            payload["campaign_sha256"] = self.campaign_sha256 or compute_campaign_sha256(payload)
        return payload

    def with_computed_seal(self) -> CampaignManifest:
        seal = compute_campaign_sha256(self.to_dict(include_seal=False))
        return replace(self, campaign_sha256=seal)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson], *, verify_seal: bool = True) -> CampaignManifest:
        if not isinstance(raw, Mapping):
            raise ModelingError("campaign_manifest_requires_mapping")
        assert_no_forbidden_prediction_keys(raw, "$")
        if raw.get("schema") != BENCH_CAMPAIGN_V1_SCHEMA:
            raise ModelingError(f"campaign_schema_invalid:{raw.get('schema')!r}")
        if verify_seal:
            recorded = _validate_sha256_hex(raw.get("campaign_sha256", ""), "campaign_sha256_missing")
            expected = compute_campaign_sha256(raw)
            if recorded != expected:
                raise ModelingError(f"campaign_sha256_mismatch:{recorded}!={expected}")
        env_fp = BenchEnvFingerprint.from_mapping(_wire_mapping(raw["version_fingerprint"], "version_fingerprint_invalid"))
        cases = tuple(CampaignCaseRecord.from_mapping(_wire_mapping(c, "campaign_case_invalid")) for c in _wire_array(raw.get("cases", ()), "cases_invalid"))
        shards = tuple(RunShardDescriptor.from_mapping(_wire_mapping(row, "run_shard_invalid"))
            for row in _wire_array(raw.get("run_shards", ()), "run_shards_invalid"))
        extra = {
            str(k): v for k, v in raw.items()
            if str(k) not in _CAMPAIGN_KNOWN_FIELDS
        }
        return cls.create(
            campaign_id=_wire_string(raw['campaign_id'], "campaign_id_invalid"),
            env_fingerprint_id=_wire_string(raw['env_fingerprint_id'], "env_fingerprint_id_invalid"),
            plan_id=_wire_string(raw['plan_id'], "plan_id_invalid"),
            plan_sha256=_wire_string(raw['plan_sha256'], "plan_sha256_invalid"),
            version_fingerprint=env_fp,
            clock_operator=_req_clock_operator(raw['clock_operator']),
            observations_jsonl=_wire_string(raw['observations_jsonl'], "observations_jsonl_invalid"),
            observations_sha256=_wire_string(raw['observations_sha256'], "observations_sha256_invalid"),
            cases=cases,
            blocked_cases=_wire_rows(raw.get('blocked_cases', ()), "blocked_cases_invalid"),
            worker_diagnostics=_wire_rows(raw.get('worker_diagnostics', ()), "worker_diagnostics_invalid"),
            run_shards=shards,
            cache_partition=_req_cache_partition(raw.get('cache_partition', env_fp.cache_partition)),
            training_manifest_sha256=_decode_slot(raw.get('training_manifest_sha256', JsonNull.NULL), lambda item: _wire_string(item, "training_manifest_sha256_invalid")),
            campaign_sha256=str(raw.get('campaign_sha256', '') or ''),
            schema=BENCH_CAMPAIGN_V1_SCHEMA,
            extra_fields=extra,
        )


@dataclass(frozen=True, slots=True)
class HardwareNominalSpec:
    """Un-derated public datasheet hardware nominal specs from ``profiles/ascend.json``.

    Strictly ``utilization == 1.0`` and ``launch_us == 0.0``. Never populated
    from ``PrimitiveTable`` sustained rates or link framing deratings.
    """

    sku: str
    soc_arch: SocArch
    aic_count: int
    aiv_count: int
    hbm_capacity_bytes: int
    l2_capacity_bytes: int
    ub_capacity_bytes: int
    nominal_clock_mhz: float
    cube_peaks_flops_per_s: Mapping[str, float]
    vector_peak_ops_per_s: float
    hbm_peak_bytes_per_s: float
    raw_link_peaks_bytes_per_s: Mapping[str, float]
    utilization: float = NOMINAL_UTILIZATION
    launch_us: float = NOMINAL_LAUNCH_US

    @classmethod
    def create(
        cls,
        sku: str,
        soc_arch: SocArch,
        aic_count: int,
        aiv_count: int,
        hbm_capacity_bytes: int,
        l2_capacity_bytes: int,
        ub_capacity_bytes: int,
        nominal_clock_mhz: float,
        cube_peaks_flops_per_s: Mapping[str, float],
        vector_peak_ops_per_s: float,
        hbm_peak_bytes_per_s: float,
        raw_link_peaks_bytes_per_s: Mapping[str, float],
        utilization: float = NOMINAL_UTILIZATION,
        launch_us: float = NOMINAL_LAUNCH_US,
    ) -> HardwareNominalSpec:
        sku = _req_nonempty_str(sku, "nominal_spec_sku_required")
        soc_arch = _req_soc_arch(soc_arch, "nominal_spec_soc_arch_invalid")
        aic_count = _req_int(aic_count, "nominal_spec_aic_invalid", minimum=Slot.of(1))
        aiv_count = _req_int(aiv_count, "nominal_spec_aiv_invalid", minimum=Slot.of(1))
        hbm_capacity_bytes = _req_int(hbm_capacity_bytes, "nominal_spec_hbm_cap_invalid", minimum=Slot.of(1))
        l2_capacity_bytes = _req_int(l2_capacity_bytes, "nominal_spec_l2_cap_invalid", minimum=Slot.of(1))
        ub_capacity_bytes = _req_int(ub_capacity_bytes, "nominal_spec_ub_cap_invalid", minimum=Slot.of(1))
        nominal_clock_mhz = _req_float(nominal_clock_mhz, "nominal_spec_clock_invalid", strictly_positive=True)
        peaks = {
            _req_nonempty_str(str(k), "nominal_spec_peak_dtype_invalid").lower(): _req_float(v, f"nominal_spec_peak_{k}", strictly_positive=True)
            for k, v in sorted(cube_peaks_flops_per_s.items(), key=_string_key)
        }
        if not peaks:
            raise ModelingError("nominal_spec_cube_peaks_required")
        cube_peaks_flops_per_s = MappingProxyType(peaks)
        vector_peak_ops_per_s = _req_float(vector_peak_ops_per_s, "nominal_spec_vec_peak_invalid", strictly_positive=True)
        hbm_peak_bytes_per_s = _req_float(hbm_peak_bytes_per_s, "nominal_spec_hbm_peak_invalid", strictly_positive=True)
        links = {
            _req_nonempty_str(str(k), "nominal_spec_link_tier_invalid"): _req_float(v, f"nominal_spec_link_{k}", strictly_positive=True)
            for k, v in sorted(raw_link_peaks_bytes_per_s.items(), key=_string_key)
        }
        raw_link_peaks_bytes_per_s = MappingProxyType(links)
        util = _req_float(utilization, "nominal_spec_utilization_invalid", strictly_positive=True)
        launch = _req_float(launch_us, "nominal_spec_launch_invalid", minimum=Slot.of(0.0))
        if util != NOMINAL_UTILIZATION:
            raise ModelingError(f"nominal_spec_must_be_underated:utilization={util}")
        if launch != NOMINAL_LAUNCH_US:
            raise ModelingError(f"nominal_spec_must_have_zero_launch:launch_us={launch}")
        utilization = util
        launch_us = launch
        return cls(
            sku=sku,
            soc_arch=soc_arch,
            aic_count=aic_count,
            aiv_count=aiv_count,
            hbm_capacity_bytes=hbm_capacity_bytes,
            l2_capacity_bytes=l2_capacity_bytes,
            ub_capacity_bytes=ub_capacity_bytes,
            nominal_clock_mhz=nominal_clock_mhz,
            cube_peaks_flops_per_s=cube_peaks_flops_per_s,
            vector_peak_ops_per_s=vector_peak_ops_per_s,
            hbm_peak_bytes_per_s=hbm_peak_bytes_per_s,
            raw_link_peaks_bytes_per_s=raw_link_peaks_bytes_per_s,
            utilization=utilization,
            launch_us=launch_us,
        )

    def cube_peak_for_dtype(self, dtype: str) -> float:
        low = str(dtype or "").strip().lower()
        if not low:
            raise ModelingError(f"nominal_spec_cube_dtype_required:{self.sku}")
        for cand in _DTYPE_PEAK_ALIASES.get(low, (low,)):
            if cand in self.cube_peaks_flops_per_s:
                return self.cube_peaks_flops_per_s[cand]
        raise ModelingError(f"nominal_spec_unsupported_cube_dtype:{self.sku}:{dtype}")

    def link_peak_for_tier(self, tier: str = "d2d_intra_node") -> float:
        if tier in self.raw_link_peaks_bytes_per_s:
            return self.raw_link_peaks_bytes_per_s[tier]
        mapped = _LINK_TIER_CHANNEL_MAP.get(str(tier or "").strip().lower())
        if mapped is not None and mapped in self.raw_link_peaks_bytes_per_s:
            return self.raw_link_peaks_bytes_per_s[mapped]
        raise ModelingError(f"nominal_spec_missing_link_tier:{self.sku}:{tier}")

    def nominal_theo_us(
        self,
        *,
        cube_flops: float = 0.0,
        cube_dtype: str = "bf16",
        vector_ops: float = 0.0,
        hbm_read_bytes: float = 0.0,
        hbm_write_bytes: float = 0.0,
        link_bytes: float = 0.0,
        link_tier: str = "d2d_intra_node",
    ) -> float:
        """Compute un-derated physical roofline lower bound (us)."""
        t_cube = (cube_flops / self.cube_peak_for_dtype(cube_dtype)) if cube_flops > 0.0 else 0.0
        t_vec = (vector_ops / self.vector_peak_ops_per_s) if vector_ops > 0.0 else 0.0
        hbm_total = hbm_read_bytes + hbm_write_bytes
        t_hbm = (hbm_total / self.hbm_peak_bytes_per_s) if hbm_total > 0.0 else 0.0
        t_link = (link_bytes / self.link_peak_for_tier(link_tier)) if link_bytes > 0.0 else 0.0
        return max(t_cube, t_vec, t_hbm, t_link) * US_PER_SECOND

    def utilization_pcts(
        self,
        duration_us: float,
        *,
        cube_flops: float = 0.0,
        cube_dtype: str = "bf16",
        hbm_read_bytes: float = 0.0,
        hbm_write_bytes: float = 0.0,
        link_bytes: float = 0.0,
        link_tier: str = "d2d_intra_node",
    ) -> tuple[float, float, float, float]:
        """Return ``(mfu_pct, mbu_rw_pct, mbu_read_pct, link_bu_pct)`` vs nominal peaks."""
        dur_s = _req_float(duration_us, "utilization_duration_us_invalid", strictly_positive=True) / US_PER_SECOND
        mfu = (
            (cube_flops / (dur_s * self.cube_peak_for_dtype(cube_dtype))) * PCT_SCALE
            if cube_flops > 0.0 else 0.0
        )
        hbm_denom = dur_s * self.hbm_peak_bytes_per_s
        mbu_rw = ((hbm_read_bytes + hbm_write_bytes) / hbm_denom) * PCT_SCALE if (hbm_read_bytes + hbm_write_bytes) > 0.0 else 0.0
        mbu_read = (hbm_read_bytes / hbm_denom) * PCT_SCALE if hbm_read_bytes > 0.0 else 0.0
        link_bu = (
            (link_bytes / (dur_s * self.link_peak_for_tier(link_tier))) * PCT_SCALE
            if link_bytes > 0.0 else 0.0
        )
        return mfu, mbu_rw, mbu_read, link_bu

    @classmethod
    def from_ascend_profile(cls, sku: str, profile: Mapping[str, BenchJson]) -> HardwareNominalSpec:
        """Build strictly un-derated nominal spec from one ``profiles/ascend.json`` entry."""
        device = profile.get("device")
        if not isinstance(device, Mapping):
            raise ModelingError(f"nominal_spec_profile_missing_device:{sku}")
        rates = device.get("rates")
        peaks = device.get("compute_peaks")
        buffers = device.get("buffers")
        res_units = device.get("resource_units")
        if not (isinstance(rates, Mapping) and isinstance(peaks, Mapping) and isinstance(buffers, Mapping)):
            raise ModelingError(f"nominal_spec_profile_incomplete:{sku}")
        source = profile.get("source")
        decl = source.get("declaration") if isinstance(source, Mapping) else None
        clock_mhz = decl.get("configured_clock_mhz", JsonNull.NULL) if isinstance(decl, Mapping) else JsonNull.NULL
        if clock_mhz is None or clock_mhz is JsonNull.NULL:
            raise ModelingError(f"nominal_spec_missing_configured_clock:{sku}")
        raw_links: dict[str, float] = {}
        channels = profile.get("transfer_channels")
        if isinstance(channels, Mapping):
            for ch_name, ch_cfg in channels.items():
                if not isinstance(ch_cfg, Mapping):
                    continue
                # STRICTLY raw un-derated wire peak (NEVER effective_* or calibrated_*).
                uni_peak = ch_cfg.get("uni_peak_bw_gbps")
                if isinstance(uni_peak, (int, float)) and not isinstance(uni_peak, bool) and uni_peak > 0.0:
                    raw_links[str(ch_name)] = float(uni_peak) * BYTES_PER_GB
        aic_units = _req_int(device["compute_units"], "nominal_spec_aic_invalid")
        aiv_units = res_units.get("vector", JsonNull.NULL) if isinstance(res_units, Mapping) else JsonNull.NULL
        return cls.create(
            sku=sku,
            soc_arch=_req_soc_arch(profile["architecture"], "nominal_spec_soc_arch_invalid"),
            aic_count=aic_units,
            aiv_count=aic_units * 2 if aiv_units is JsonNull.NULL or aiv_units is None else _req_int(aiv_units, "nominal_spec_aiv_invalid"),
            hbm_capacity_bytes=_req_int(device["memory_bytes"], "nominal_spec_hbm_cap_invalid"),
            l2_capacity_bytes=_req_int(buffers["l2"], "nominal_spec_l2_cap_invalid"),
            ub_capacity_bytes=_req_int(buffers["ub"], "nominal_spec_ub_cap_invalid"),
            nominal_clock_mhz=_req_float(clock_mhz, "nominal_spec_clock_invalid"),
            cube_peaks_flops_per_s={str(k): _req_float(v, "nominal_spec_cube_peak_invalid") for k, v in peaks.items()},
            vector_peak_ops_per_s=_req_float(rates["vector"], "nominal_spec_vec_peak_invalid"),
            hbm_peak_bytes_per_s=_req_float(rates["hbm"], "nominal_spec_hbm_peak_invalid"),
            raw_link_peaks_bytes_per_s=raw_links,
        )

    def to_dict(self) -> JsonObject:
        return {
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "aic_count": self.aic_count,
            "aiv_count": self.aiv_count,
            "hbm_capacity_bytes": self.hbm_capacity_bytes,
            "l2_capacity_bytes": self.l2_capacity_bytes,
            "ub_capacity_bytes": self.ub_capacity_bytes,
            "nominal_clock_mhz": self.nominal_clock_mhz,
            "cube_peaks_flops_per_s": dict(sorted(self.cube_peaks_flops_per_s.items())),
            "vector_peak_ops_per_s": self.vector_peak_ops_per_s,
            "hbm_peak_bytes_per_s": self.hbm_peak_bytes_per_s,
            "raw_link_peaks_bytes_per_s": dict(sorted(self.raw_link_peaks_bytes_per_s.items())),
            "utilization": self.utilization,
            "launch_us": self.launch_us,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> HardwareNominalSpec:
        if not isinstance(raw, Mapping):
            raise ModelingError("nominal_spec_requires_mapping")
        return cls.create(
            sku=_wire_string(raw['sku'], "sku_invalid"),
            soc_arch=_req_soc_arch(raw['soc_arch'], "soc_arch_invalid"),
            aic_count=_req_int(raw['aic_count'], "aic_count_invalid"),
            aiv_count=_req_int(raw['aiv_count'], "aiv_count_invalid"),
            hbm_capacity_bytes=_req_int(raw['hbm_capacity_bytes'], "hbm_capacity_bytes_invalid"),
            l2_capacity_bytes=_req_int(raw['l2_capacity_bytes'], "l2_capacity_bytes_invalid"),
            ub_capacity_bytes=_req_int(raw['ub_capacity_bytes'], "ub_capacity_bytes_invalid"),
            nominal_clock_mhz=_req_float(raw['nominal_clock_mhz'], "nominal_clock_mhz_invalid"),
            cube_peaks_flops_per_s={key: _req_float(item, "cube_peaks_flops_per_s_invalid") for key, item in _wire_mapping(raw['cube_peaks_flops_per_s'], "cube_peaks_flops_per_s_invalid").items()},
            vector_peak_ops_per_s=_req_float(raw['vector_peak_ops_per_s'], "vector_peak_ops_per_s_invalid"),
            hbm_peak_bytes_per_s=_req_float(raw['hbm_peak_bytes_per_s'], "hbm_peak_bytes_per_s_invalid"),
            raw_link_peaks_bytes_per_s={key: _req_float(item, "raw_link_peaks_bytes_per_s_invalid") for key, item in _wire_mapping(raw.get('raw_link_peaks_bytes_per_s', {}), "raw_link_peaks_bytes_per_s_invalid").items()},
            utilization=_req_float(raw.get('utilization', NOMINAL_UTILIZATION), "utilization_invalid"),
            launch_us=_req_float(raw.get('launch_us', NOMINAL_LAUNCH_US), "launch_us_invalid"),
        )

    def __reduce__(self) -> tuple[Callable[[Mapping[str, BenchJson]], HardwareNominalSpec], tuple[JsonObject]]:
        return (type(self).from_mapping, (self.to_dict(),))


@dataclass(frozen=True, slots=True)
class HbmAdmissibilityReceipt:
    """Dual-peak per-die HBM + optional HiSparse host DDR admissibility receipt."""

    admissible: bool
    reason: str
    usable_hbm_bytes_per_die: int
    runtime_peak_hbm_bytes_by_die: tuple[int, ...]
    load_peak_hbm_bytes_by_die: tuple[int, ...]
    host_ddr_bytes: int = 0
    usable_host_ddr_bytes: Slot[int] = EMPTY_SLOT
    max_admissible_concurrency: int = 0
    evaluated_concurrency: int = 1
    cell_id: str = ""

    @classmethod
    def create(
        cls,
        admissible: bool,
        reason: str,
        usable_hbm_bytes_per_die: int,
        runtime_peak_hbm_bytes_by_die: tuple[int, ...],
        load_peak_hbm_bytes_by_die: tuple[int, ...],
        host_ddr_bytes: int = 0,
        usable_host_ddr_bytes: Slot[int] = EMPTY_SLOT,
        max_admissible_concurrency: int = 0,
        evaluated_concurrency: int = 1,
        cell_id: str = '',
    ) -> HbmAdmissibilityReceipt:
        if not isinstance(admissible, bool):
            raise ModelingError("hbm_receipt_admissible_bool_required")
        reason = _req_nonempty_str(reason, "hbm_receipt_reason_required")
        usable = _req_int(usable_hbm_bytes_per_die, "hbm_receipt_usable_invalid", minimum=Slot.of(1))
        rt_peaks = tuple(_req_int(v, "hbm_receipt_runtime_peak_invalid", minimum=Slot.of(0)) for v in runtime_peak_hbm_bytes_by_die)
        ld_peaks = tuple(_req_int(v, "hbm_receipt_load_peak_invalid", minimum=Slot.of(0)) for v in load_peak_hbm_bytes_by_die)
        if not rt_peaks or len(rt_peaks) != len(ld_peaks):
            raise ModelingError("hbm_receipt_die_peaks_mismatch")
        host_b = _req_int(host_ddr_bytes, "hbm_receipt_host_ddr_invalid", minimum=Slot.of(0))
        usable_host = _validate_slot(usable_host_ddr_bytes, lambda value: _req_int(
            value, "hbm_receipt_usable_host_ddr_invalid", minimum=Slot.of(0),
        ))
        usable_hbm_bytes_per_die = usable
        runtime_peak_hbm_bytes_by_die = rt_peaks
        load_peak_hbm_bytes_by_die = ld_peaks
        host_ddr_bytes = host_b
        usable_host_ddr_bytes = usable_host
        max_admissible_concurrency = _req_int(max_admissible_concurrency, "hbm_receipt_max_conc_invalid", minimum=Slot.of(0))
        evaluated_concurrency = _req_int(evaluated_concurrency, "hbm_receipt_eval_conc_invalid", minimum=Slot.of(1))
        if admissible:
            if any(p > usable for p in rt_peaks) or any(p > usable for p in ld_peaks):
                raise ModelingError("hbm_admissibility_dual_peak_violation")
            if usable_host.present and host_b > usable_host.value:
                raise ModelingError("hbm_admissibility_host_ddr_violation")
        return cls(
            admissible=admissible,
            reason=reason,
            usable_hbm_bytes_per_die=usable_hbm_bytes_per_die,
            runtime_peak_hbm_bytes_by_die=runtime_peak_hbm_bytes_by_die,
            load_peak_hbm_bytes_by_die=load_peak_hbm_bytes_by_die,
            host_ddr_bytes=host_ddr_bytes,
            usable_host_ddr_bytes=usable_host_ddr_bytes,
            max_admissible_concurrency=max_admissible_concurrency,
            evaluated_concurrency=evaluated_concurrency,
            cell_id=cell_id,
        )

    @property
    def max_runtime_peak_hbm_bytes(self) -> int:
        return max(self.runtime_peak_hbm_bytes_by_die)

    @property
    def max_load_peak_hbm_bytes(self) -> int:
        return max(self.load_peak_hbm_bytes_by_die)

    def to_dict(self) -> JsonObject:
        return {
            "cell_id": self.cell_id,
            "admissible": self.admissible,
            "reason": self.reason,
            "usable_hbm_bytes_per_die": self.usable_hbm_bytes_per_die,
            "runtime_peak_hbm_bytes_by_die": list(self.runtime_peak_hbm_bytes_by_die),
            "load_peak_hbm_bytes_by_die": list(self.load_peak_hbm_bytes_by_die),
            "max_runtime_peak_hbm_bytes": self.max_runtime_peak_hbm_bytes,
            "max_load_peak_hbm_bytes": self.max_load_peak_hbm_bytes,
            "host_ddr_bytes": self.host_ddr_bytes,
            "usable_host_ddr_bytes": _slot_json(self.usable_host_ddr_bytes),
            "max_admissible_concurrency": self.max_admissible_concurrency,
            "evaluated_concurrency": self.evaluated_concurrency,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> HbmAdmissibilityReceipt:
        return cls.create(
            admissible=_wire_bool(raw["admissible"], "admissible_invalid"),
            reason=_wire_string(raw["reason"], "reason_invalid"),
            usable_hbm_bytes_per_die=_req_int(raw["usable_hbm_bytes_per_die"], "usable_hbm_bytes_per_die_invalid"),
            runtime_peak_hbm_bytes_by_die=_freeze_int_tuple(raw["runtime_peak_hbm_bytes_by_die"], "runtime_peak_hbm_bytes_by_die_invalid"),
            load_peak_hbm_bytes_by_die=_freeze_int_tuple(raw["load_peak_hbm_bytes_by_die"], "load_peak_hbm_bytes_by_die_invalid"),
            host_ddr_bytes=_req_int(raw.get("host_ddr_bytes", 0), "host_ddr_bytes_invalid"),
            usable_host_ddr_bytes=_decode_slot(raw.get("usable_host_ddr_bytes", JsonNull.NULL), lambda item: _req_int(item, "usable_host_ddr_bytes_invalid")),
            max_admissible_concurrency=_req_int(raw.get("max_admissible_concurrency", 0), "max_admissible_concurrency_invalid"),
            evaluated_concurrency=_req_int(raw.get("evaluated_concurrency", 1), "evaluated_concurrency_invalid"),
            cell_id=_wire_string(raw["cell_id"], "cell_id_invalid"),
        )


@dataclass(frozen=True, slots=True)
class SeqCliffPoint:
    """Physics-derived sequence-length probe point (AG014-clean)."""

    seq_len: int
    cliff_kind: CliffKind
    split: PlanSplit
    priority: int
    formula_expr: str
    hw_inputs: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    rationale: str = ""

    @classmethod
    def create(
        cls,
        seq_len: int,
        cliff_kind: CliffKind,
        split: PlanSplit,
        priority: int,
        formula_expr: str,
        hw_inputs: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        rationale: str = '',
    ) -> SeqCliffPoint:
        seq_len = _req_int(seq_len, "seq_cliff_seq_len_invalid", minimum=Slot.of(1))
        cliff_kind = _req_cliff_kind(cliff_kind)
        split = _req_plan_split(split)
        priority = _req_int(priority, "seq_cliff_priority_invalid", minimum=Slot.of(0))
        formula_expr = _req_nonempty_str(formula_expr, "seq_cliff_formula_required")
        hw_inputs = _freeze_json_mapping(hw_inputs, "seq_cliff_hw_inputs_invalid")
        return cls(
            seq_len=seq_len,
            cliff_kind=cliff_kind,
            split=split,
            priority=priority,
            formula_expr=formula_expr,
            hw_inputs=hw_inputs,
            rationale=rationale,
        )

    def to_dict(self) -> JsonObject:
        return {
            "seq_len": self.seq_len,
            "cliff_kind": self.cliff_kind,
            "split": self.split,
            "priority": self.priority,
            "formula_expr": self.formula_expr,
            "hw_inputs": _plain_json(self.hw_inputs),
            "rationale": self.rationale,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> SeqCliffPoint:
        return cls.create(
            seq_len=_req_int(raw["seq_len"], "seq_len_invalid"),
            cliff_kind=_req_cliff_kind(raw["cliff_kind"]),
            split=_req_plan_split(raw["split"]),
            priority=_req_int(raw["priority"], "priority_invalid"),
            formula_expr=_wire_string(raw["formula_expr"], "formula_expr_invalid"),
            hw_inputs=_wire_mapping(raw.get("hw_inputs", {}), "hw_inputs_invalid"),
            rationale=_wire_string(raw["rationale"], "rationale_invalid"),
        )


@dataclass(frozen=True, slots=True)
class ParallelArmSpec:
    """Declarative parallel-arm candidate (pure routed-expert EP default)."""

    arm_id: str
    dp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1
    dcp: int = 1
    pcp: int = 1
    sp: bool = False
    num_devices: Slot[int] = EMPTY_SLOT
    linear_sharding: LinearShardingPlan = _DEFAULT_LINEAR_SHARDING
    routed_expert_tp: int = 1
    sparse_kv_offload: bool = False
    deployment_mode: str = "colocated"
    auto_sla: bool = False

    @classmethod
    def create(
        cls,
        arm_id: str,
        dp: int = 1,
        tp: int = 1,
        ep: int = 1,
        pp: int = 1,
        dcp: int = 1,
        pcp: int = 1,
        sp: bool = False,
        num_devices: Slot[int] = EMPTY_SLOT,
        linear_sharding: LinearShardingPlan = _DEFAULT_LINEAR_SHARDING,
        routed_expert_tp: int = 1,
        sparse_kv_offload: bool = False,
        deployment_mode: str = 'colocated',
        auto_sla: bool = False,
    ) -> ParallelArmSpec:
        arm_id = _req_nonempty_str(arm_id, "parallel_arm_id_required")
        dp = _req_int(dp, "parallel_arm_dp_invalid", minimum=Slot.of(1))
        tp = _req_int(tp, "parallel_arm_tp_invalid", minimum=Slot.of(1))
        ep = _req_int(ep, "parallel_arm_ep_invalid", minimum=Slot.of(1))
        pp = _req_int(pp, "parallel_arm_pp_invalid", minimum=Slot.of(1))
        dcp = _req_int(dcp, "parallel_arm_dcp_invalid", minimum=Slot.of(1))
        pcp = _req_int(pcp, "parallel_arm_pcp_invalid", minimum=Slot.of(1))
        routed_expert_tp = _req_int(routed_expert_tp, "parallel_arm_routed_expert_tp_invalid", minimum=Slot.of(1))
        num_devices = _validate_slot(num_devices, lambda value: _req_int(value, "parallel_arm_num_devices_invalid", minimum=Slot.of(1)))
        if not isinstance(linear_sharding, LinearShardingPlan):
            raise ModelingError("parallel_arm_linear_sharding_invalid")
        return cls(
            arm_id=arm_id,
            dp=dp,
            tp=tp,
            ep=ep,
            pp=pp,
            dcp=dcp,
            pcp=pcp,
            sp=sp,
            num_devices=num_devices,
            linear_sharding=linear_sharding,
            routed_expert_tp=routed_expert_tp,
            sparse_kv_offload=sparse_kv_offload,
            deployment_mode=deployment_mode,
            auto_sla=auto_sla,
        )

    def to_dict(self) -> JsonObject:
        return {
            "arm_id": self.arm_id,
            "dp": self.dp,
            "tp": self.tp,
            "ep": self.ep,
            "pp": self.pp,
            "dcp": self.dcp,
            "pcp": self.pcp,
            "sp": self.sp,
            "num_devices": _slot_json(self.num_devices),
            **({"linear_sharding": _plain_mapping(self.linear_sharding.to_dict())} if self.linear_sharding.placements else {}),
            "routed_expert_tp": self.routed_expert_tp,
            "sparse_kv_offload": self.sparse_kv_offload,
            "deployment_mode": self.deployment_mode,
            "auto_sla": self.auto_sla,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> ParallelArmSpec:
        return cls.create(
            arm_id=_wire_string(raw["arm_id"], "arm_id_invalid"),
            dp=_req_int(raw.get("dp", 1), "dp_invalid"),
            tp=_req_int(raw.get("tp", 1), "tp_invalid"),
            ep=_req_int(raw.get("ep", 1), "ep_invalid"),
            pp=_req_int(raw.get("pp", 1), "pp_invalid"),
            dcp=_req_int(raw.get("dcp", 1), "dcp_invalid"),
            pcp=_req_int(raw.get("pcp", 1), "pcp_invalid"),
            sp=_wire_bool(raw.get("sp", False), "sp_invalid"),
            num_devices=_decode_slot(raw.get("num_devices", JsonNull.NULL), lambda item: _req_int(item, "num_devices_invalid")),
            linear_sharding=LinearShardingPlan(tuple(
                (LinearShardingRole(role), _req_int(width, "linear_sharding_width_invalid"))
                for role, width in _wire_mapping(raw.get("linear_sharding", {}), "linear_sharding_invalid").items()
            )),
            routed_expert_tp=_req_int(raw.get("routed_expert_tp", 1), "routed_expert_tp_invalid"),
            sparse_kv_offload=_wire_bool(raw.get("sparse_kv_offload", False), "sparse_kv_offload_invalid"),
            deployment_mode=_wire_string(raw.get("deployment_mode", 'colocated'), "deployment_mode_invalid"),
            auto_sla=_wire_bool(raw.get("auto_sla", False), "auto_sla_invalid"),
        )


@dataclass(frozen=True, slots=True)
class MatrixSpec:
    """Declarative input specification for ``mindie-sim matrix`` sweeps."""

    models: tuple[str, ...]
    skus: tuple[str, ...]
    phases: tuple[PhaseKind, ...] = ("prefill", "decode")
    seq_min: int = DEFAULT_SEQ_MIN
    seq_max: int = DEFAULT_SEQ_MAX
    anchor_ladder: tuple[int, ...] = DEFAULT_ANCHOR_LADDER
    auto_physical_cliffs: bool = True
    cliff_budget_per_arm: int = DEFAULT_CLIFF_BUDGET_PER_ARM
    concurrencies: tuple[int | Literal["auto_max"], ...] = (1,)
    parallel_arms: tuple[ParallelArmSpec, ...] = ()
    stages: tuple[str, ...] = ("before",)
    quant_policy: str = "auto_va"
    mtp_proposal_tokens: int = 0
    mtp_acceptance_length: Slot[float] = EMPTY_SLOT
    deployment_mode: str = "colocated"
    ttft_slo_ms: Slot[float] = EMPTY_SLOT
    tpot_slo_ms: Slot[float] = EMPTY_SLOT
    cache_partition: CachePartition = "shared"

    @classmethod
    def create(
        cls,
        models: tuple[str, ...],
        skus: tuple[str, ...],
        phases: tuple[PhaseKind, ...] = ('prefill', 'decode'),
        seq_min: int = DEFAULT_SEQ_MIN,
        seq_max: int = DEFAULT_SEQ_MAX,
        anchor_ladder: tuple[int, ...] = DEFAULT_ANCHOR_LADDER,
        auto_physical_cliffs: bool = True,
        cliff_budget_per_arm: int = DEFAULT_CLIFF_BUDGET_PER_ARM,
        concurrencies: tuple[int | Literal['auto_max'], ...] = (1,),
        parallel_arms: tuple[ParallelArmSpec, ...] = (),
        stages: tuple[str, ...] = ('before',),
        quant_policy: str = 'auto_va',
        mtp_proposal_tokens: int = 0,
        mtp_acceptance_length: Slot[float] = EMPTY_SLOT,
        deployment_mode: str = 'colocated',
        ttft_slo_ms: Slot[float] = EMPTY_SLOT,
        tpot_slo_ms: Slot[float] = EMPTY_SLOT,
        cache_partition: CachePartition = 'shared',
    ) -> MatrixSpec:
        models = tuple(_req_nonempty_str(m, "matrix_spec_model_required") for m in models)
        skus = tuple(_req_nonempty_str(s, "matrix_spec_sku_required") for s in skus)
        if not models or not skus:
            raise ModelingError("matrix_spec_models_and_skus_required")
        phases = tuple(_req_phase(p) for p in phases)
        if not phases:
            raise ModelingError("matrix_spec_phases_required")
        seq_min = _req_int(seq_min, "matrix_spec_seq_min_invalid", minimum=Slot.of(1))
        seq_max = _req_int(seq_max, "matrix_spec_seq_max_invalid", minimum=Slot.of(seq_min))
        anchor_ladder = tuple(_req_int(v, "matrix_spec_anchor_invalid", minimum=Slot.of(1)) for v in anchor_ladder)
        cliff_budget_per_arm = _req_int(cliff_budget_per_arm, "matrix_spec_cliff_budget_invalid", minimum=Slot.of(0))
        if not concurrencies or not stages:
            raise ModelingError("matrix_spec_concurrencies_and_stages_required")
        concurrencies = tuple(
            v if v == "auto_max" else _req_int(v, "matrix_spec_concurrency_invalid", minimum=Slot.of(1))
            for v in concurrencies
        )
        parallel_arms = tuple(parallel_arms)
        stages = tuple(_req_nonempty_str(s, "matrix_spec_stage_invalid") for s in stages)
        mtp_proposal_tokens = _req_int(mtp_proposal_tokens, "matrix_spec_mtp_invalid", minimum=Slot.of(0))
        mtp_acceptance_length = _validate_slot(mtp_acceptance_length, lambda value: _req_float(value, "matrix_spec_mtp_accept_invalid", strictly_positive=True))
        ttft_slo_ms = _validate_slot(ttft_slo_ms, lambda value: _req_float(value, "matrix_spec_ttft_invalid", strictly_positive=True))
        tpot_slo_ms = _validate_slot(tpot_slo_ms, lambda value: _req_float(value, "matrix_spec_tpot_invalid", strictly_positive=True))
        cache_partition = _req_cache_partition(cache_partition)
        return cls(
            models=models,
            skus=skus,
            phases=phases,
            seq_min=seq_min,
            seq_max=seq_max,
            anchor_ladder=anchor_ladder,
            auto_physical_cliffs=auto_physical_cliffs,
            cliff_budget_per_arm=cliff_budget_per_arm,
            concurrencies=concurrencies,
            parallel_arms=parallel_arms,
            stages=stages,
            quant_policy=quant_policy,
            mtp_proposal_tokens=mtp_proposal_tokens,
            mtp_acceptance_length=mtp_acceptance_length,
            deployment_mode=deployment_mode,
            ttft_slo_ms=ttft_slo_ms,
            tpot_slo_ms=tpot_slo_ms,
            cache_partition=cache_partition,
        )

    def to_dict(self) -> JsonObject:
        return {
            "models": list(self.models),
            "skus": list(self.skus),
            "phases": list(self.phases),
            "seq_min": self.seq_min,
            "seq_max": self.seq_max,
            "anchor_ladder": list(self.anchor_ladder),
            "auto_physical_cliffs": self.auto_physical_cliffs,
            "cliff_budget_per_arm": self.cliff_budget_per_arm,
            "concurrencies": list(self.concurrencies),
            "parallel_arms": [a.to_dict() for a in self.parallel_arms],
            "stages": list(self.stages),
            "quant_policy": self.quant_policy,
            "mtp_proposal_tokens": self.mtp_proposal_tokens,
            "mtp_acceptance_length": _slot_json(self.mtp_acceptance_length),
            "deployment_mode": self.deployment_mode,
            "ttft_slo_ms": _slot_json(self.ttft_slo_ms),
            "tpot_slo_ms": _slot_json(self.tpot_slo_ms),
            "cache_partition": self.cache_partition,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> MatrixSpec:
        return cls.create(
            models=_freeze_str_tuple(raw["models"], "models_invalid"),
            skus=_freeze_str_tuple(raw["skus"], "skus_invalid"),
            phases=tuple(_req_phase(value) for value in _wire_array(raw.get("phases", ('prefill', 'decode')), "phases_invalid")),
            seq_min=_req_int(raw.get("seq_min", DEFAULT_SEQ_MIN), "seq_min_invalid"),
            seq_max=_req_int(raw.get("seq_max", DEFAULT_SEQ_MAX), "seq_max_invalid"),
            anchor_ladder=_freeze_int_tuple(raw.get("anchor_ladder", DEFAULT_ANCHOR_LADDER), "anchor_ladder_invalid"),
            auto_physical_cliffs=_wire_bool(raw.get("auto_physical_cliffs", True), "auto_physical_cliffs_invalid"),
            cliff_budget_per_arm=_req_int(raw.get("cliff_budget_per_arm", DEFAULT_CLIFF_BUDGET_PER_ARM), "cliff_budget_per_arm_invalid"),
            concurrencies=tuple(_concurrency(value) for value in _wire_array(raw.get("concurrencies", (1,)), "concurrencies_invalid")),
            parallel_arms=tuple(ParallelArmSpec.from_mapping(record) for record in _wire_rows(raw.get("parallel_arms", ()), "parallel_arms_invalid")),
            stages=_freeze_str_tuple(raw.get("stages", ('before',)), "stages_invalid"),
            quant_policy=_wire_string(raw.get("quant_policy", 'auto_va'), "quant_policy_invalid"),
            mtp_proposal_tokens=_req_int(raw.get("mtp_proposal_tokens", 0), "mtp_proposal_tokens_invalid"),
            mtp_acceptance_length=_decode_slot(raw.get("mtp_acceptance_length", JsonNull.NULL), lambda item: _req_float(item, "mtp_acceptance_length_invalid")),
            deployment_mode=_wire_string(raw.get("deployment_mode", 'colocated'), "deployment_mode_invalid"),
            ttft_slo_ms=_decode_slot(raw.get("ttft_slo_ms", JsonNull.NULL), lambda item: _req_float(item, "ttft_slo_ms_invalid")),
            tpot_slo_ms=_decode_slot(raw.get("tpot_slo_ms", JsonNull.NULL), lambda item: _req_float(item, "tpot_slo_ms_invalid")),
            cache_partition=_req_cache_partition(raw.get("cache_partition", 'shared')),
        )


@dataclass(frozen=True, slots=True)
class OperatorMatrixRow:
    """Single operator breakdown row in ``OperatorMatrixManifest``."""

    cell_id: str
    model_id: str
    sku: str
    soc_arch: SocArch
    phase: PhaseKind
    seq_len: int
    seq_point_kind: CliffKind
    concurrency: int
    parallel_arm: str
    layer_archetype_id: str
    native_layer: int
    model_scope: ModelScopeKind
    replica: int
    rank: Slot[int]
    op_id: str
    occurrence_count: int
    family: str
    recipe: str
    abi_backend: str
    upstream_abi: str
    bench_builder: str
    bench_case_id: str
    capture_mode: CaptureMode
    formula_symbolic: str
    formula_terms: Mapping[str, BenchJson]
    nominal_theo_us: float
    per_call_stage0_us: float
    model_exposed_stage0_us: float
    step_share_pct: float
    l_star_us: float
    hbm_read_bytes: int
    hbm_write_bytes: int
    sim_mfu_pct: float
    sim_mbu_rw_pct: float
    sim_mbu_read_pct: float
    sim_link_bu_pct: float = 0.0
    op_name: str = ""
    op_type: str = ""
    kernel_name: str = ""
    accelerator_core: AcceleratorCore = "AI_CORE"
    block_dim: int = 1
    mix_block_dim: int = 0
    stream_id: int = 0
    input_shapes: str = ""
    input_data_types: str = ""
    input_formats: str = ""
    output_shapes: str = ""
    output_data_types: str = ""
    output_formats: str = ""
    arithmetic_intensity: float = 0.0
    bound_type: BoundType = "Memory Bound (HBM)"
    stage1_us: Metric[float] = Metric.unobserved()
    stage2_us: Metric[float] = Metric.unobserved()
    stage3_us: Metric[float] = Metric.unobserved()
    cube_flops: int = 0
    cube_dtype: str = "bf16"
    vector_ops: int = 0
    l2_bytes: int = 0
    ub_bytes: int = 0
    link_bytes: int = 0
    link_tier: str = "d2d_intra_node"
    bottleneck_resource: str = "hbm"
    tensor_shapes: Mapping[str, BenchJson] = field(default_factory=lambda: MappingProxyType({}))
    strides: Mapping[str, tuple[int, ...]] = field(default_factory=lambda: MappingProxyType({}))
    dtypes: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    layouts: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    measured_us: Metric[float] = Metric.unobserved()
    measured_p99_us: Metric[float] = Metric.unobserved()
    measured_mfu_pct: Metric[float] = Metric.unobserved()
    measured_mbu_rw_pct: Metric[float] = Metric.unobserved()
    measured_mbu_read_pct: Metric[float] = Metric.unobserved()
    measured_link_bu_pct: Metric[float] = Metric.unobserved()
    ape_pct: Metric[float] = Metric.unobserved()
    within_tolerance: Metric[bool] = Metric.unobserved()
    l_star_inverted: Metric[bool] = Metric.unobserved()
    env_fingerprint_id: Slot[str] = EMPTY_SLOT
    capture_uri: Slot[str] = EMPTY_SLOT
    stage: str = "before"
    clock_operator: ClockOperator = "elapsed_span"
    normalized_clock_mhz: Metric[float] = Metric.unobserved()
    participating_ranks: tuple[int, ...] = ()
    timed_nodes: tuple[str, ...] = ()
    sim_vec_mfu_pct: Metric[float] = Metric.unobserved()
    achieved_bw_gbps: Metric[float] = _UNOBSERVED_BANDWIDTH

    @classmethod
    def create(
        cls,
        cell_id: str,
        model_id: str,
        sku: str,
        soc_arch: SocArch,
        phase: PhaseKind,
        seq_len: int,
        seq_point_kind: CliffKind,
        concurrency: int,
        parallel_arm: str,
        layer_archetype_id: str,
        native_layer: int,
        model_scope: ModelScopeKind,
        replica: int,
        rank: Slot[int],
        op_id: str,
        occurrence_count: int,
        family: str,
        recipe: str,
        abi_backend: str,
        upstream_abi: str,
        bench_builder: str,
        bench_case_id: str,
        capture_mode: CaptureMode,
        formula_symbolic: str,
        formula_terms: Mapping[str, BenchJson],
        nominal_theo_us: float,
        per_call_stage0_us: float,
        model_exposed_stage0_us: float,
        step_share_pct: float,
        l_star_us: float,
        hbm_read_bytes: int,
        hbm_write_bytes: int,
        sim_mfu_pct: float,
        sim_mbu_rw_pct: float,
        sim_mbu_read_pct: float,
        sim_link_bu_pct: float = 0.0,
        op_name: str = '',
        op_type: str = '',
        kernel_name: str = '',
        accelerator_core: AcceleratorCore = 'AI_CORE',
        block_dim: int = 1,
        mix_block_dim: int = 0,
        stream_id: int = 0,
        input_shapes: str = '',
        input_data_types: str = '',
        input_formats: str = '',
        output_shapes: str = '',
        output_data_types: str = '',
        output_formats: str = '',
        arithmetic_intensity: float = 0.0,
        bound_type: BoundType = 'Memory Bound (HBM)',
        stage1_us: Metric[float] = _UNOBSERVED_FLOAT,
        stage2_us: Metric[float] = _UNOBSERVED_FLOAT,
        stage3_us: Metric[float] = _UNOBSERVED_FLOAT,
        cube_flops: int = 0,
        cube_dtype: str = 'bf16',
        vector_ops: int = 0,
        l2_bytes: int = 0,
        ub_bytes: int = 0,
        link_bytes: int = 0,
        link_tier: str = 'd2d_intra_node',
        bottleneck_resource: str = 'hbm',
        tensor_shapes: Mapping[str, BenchJson] = _EMPTY_MAPPING,
        strides: Mapping[str, tuple[int, ...]] = _EMPTY_MAPPING,
        dtypes: Mapping[str, str] = _EMPTY_MAPPING,
        layouts: Mapping[str, str] = _EMPTY_MAPPING,
        measured_us: Metric[float] = _UNOBSERVED_FLOAT,
        measured_p99_us: Metric[float] = _UNOBSERVED_FLOAT,
        measured_mfu_pct: Metric[float] = _UNOBSERVED_FLOAT,
        measured_mbu_rw_pct: Metric[float] = _UNOBSERVED_FLOAT,
        measured_mbu_read_pct: Metric[float] = _UNOBSERVED_FLOAT,
        measured_link_bu_pct: Metric[float] = _UNOBSERVED_FLOAT,
        ape_pct: Metric[float] = _UNOBSERVED_FLOAT,
        within_tolerance: Metric[bool] = _UNOBSERVED_BOOL,
        l_star_inverted: Metric[bool] = _UNOBSERVED_BOOL,
        env_fingerprint_id: Slot[str] = EMPTY_SLOT,
        capture_uri: Slot[str] = EMPTY_SLOT,
        stage: str = 'before',
        clock_operator: ClockOperator = 'elapsed_span',
        normalized_clock_mhz: Metric[float] = _UNOBSERVED_FLOAT,
        participating_ranks: tuple[int, ...] = (),
        timed_nodes: tuple[str, ...] = (),
        sim_vec_mfu_pct: Metric[float] = _UNOBSERVED_FLOAT,
        achieved_bw_gbps: Metric[float] = _UNOBSERVED_BANDWIDTH,
    ) -> OperatorMatrixRow:
        """[Cohesive-Pipeline] Validate and normalize the fields of one operator matrix row."""
        cell_id = _req_nonempty_str(cell_id, "matrix_row_cell_id_required")
        sku = _req_nonempty_str(sku, "matrix_row_sku_required")
        soc_arch = _req_soc_arch(soc_arch, "matrix_row_soc_arch_invalid")
        phase = _req_phase(phase)
        seq_len = _req_int(seq_len, "matrix_row_seq_len_invalid", minimum=Slot.of(1))
        seq_point_kind = _req_cliff_kind(seq_point_kind)
        concurrency = _req_int(concurrency, "matrix_row_concurrency_invalid", minimum=Slot.of(1))
        native_layer = _req_int(native_layer, "matrix_row_native_layer_invalid", minimum=Slot.of(0))
        model_scope = _req_model_scope(model_scope)
        replica = _req_int(replica, "matrix_row_replica_invalid", minimum=Slot.of(0))
        rank = _validate_slot(rank, lambda value: _req_int(value, "matrix_row_rank_invalid", minimum=Slot.of(0)))
        op_id = _req_nonempty_str(op_id, "matrix_row_op_id_required")
        occurrence_count = _req_int(occurrence_count, "matrix_row_occ_invalid", minimum=Slot.of(1))
        capture_mode = _req_capture_mode(capture_mode)
        formula_symbolic = _req_nonempty_str(formula_symbolic, "matrix_row_formula_required")
        formula_terms = _freeze_json_mapping(formula_terms, "matrix_row_formula_terms_invalid")
        nominal_theo_us = _req_float(nominal_theo_us, "matrix_row_nominal_theo_invalid", minimum=Slot.of(0.0))
        per_call_stage0_us = _req_float(per_call_stage0_us, "matrix_row_stage0_invalid", minimum=Slot.of(0.0))
        model_exposed_stage0_us = _req_float(model_exposed_stage0_us, "matrix_row_exposed_invalid", minimum=Slot.of(0.0))
        step_share_pct = _req_float(step_share_pct, "matrix_row_share_invalid", minimum=Slot.of(0.0))
        l_star_us = _req_float(l_star_us, "matrix_row_lstar_invalid", minimum=Slot.of(0.0))
        hbm_read_bytes = _req_int(hbm_read_bytes, "matrix_row_hbm_read_invalid", minimum=Slot.of(0))
        hbm_write_bytes = _req_int(hbm_write_bytes, "matrix_row_hbm_write_invalid", minimum=Slot.of(0))
        sim_mfu_pct = _req_float(sim_mfu_pct, "matrix_row_sim_mfu_invalid", minimum=Slot.of(0.0))
        sim_mbu_rw_pct = _req_float(sim_mbu_rw_pct, "matrix_row_sim_mbu_rw_invalid", minimum=Slot.of(0.0))
        sim_mbu_read_pct = _req_float(sim_mbu_read_pct, "matrix_row_sim_mbu_read_invalid", minimum=Slot.of(0.0))
        sim_link_bu_pct = _req_float(sim_link_bu_pct, "matrix_row_sim_link_bu_invalid", minimum=Slot.of(0.0))
        achieved_bw_gbps = _validate_metric(achieved_bw_gbps, lambda value: _req_float(
            value, "matrix_row_achieved_bw_invalid", minimum=Slot.of(0.0),
        ))
        accelerator_core = _req_accelerator_core(accelerator_core)
        block_dim = _req_int(block_dim, "matrix_row_block_dim_invalid", minimum=Slot.of(0))
        mix_block_dim = _req_int(mix_block_dim, "matrix_row_mix_block_dim_invalid", minimum=Slot.of(0))
        stream_id = _req_int(stream_id, "matrix_row_stream_id_invalid", minimum=Slot.of(0))
        arithmetic_intensity = _req_float(arithmetic_intensity, "matrix_row_ai_invalid", minimum=Slot.of(0.0))
        bound_type = _req_bound_type(bound_type)
        stage1_us = _validate_metric(stage1_us, lambda value: _req_float(value, "matrix_row_stage1_invalid", minimum=Slot.of(0.0)))
        stage2_us = _validate_metric(stage2_us, lambda value: _req_float(value, "matrix_row_stage2_invalid", minimum=Slot.of(0.0)))
        stage3_us = _validate_metric(stage3_us, lambda value: _req_float(value, "matrix_row_stage3_invalid", minimum=Slot.of(0.0)))
        cube_flops = _req_int(cube_flops, "matrix_row_flops_invalid", minimum=Slot.of(0))
        vector_ops = _req_int(vector_ops, "matrix_row_vec_ops_invalid", minimum=Slot.of(0))
        l2_bytes = _req_int(l2_bytes, "matrix_row_l2_invalid", minimum=Slot.of(0))
        ub_bytes = _req_int(ub_bytes, "matrix_row_ub_invalid", minimum=Slot.of(0))
        link_bytes = _req_int(link_bytes, "matrix_row_link_invalid", minimum=Slot.of(0))
        tensor_shapes = _freeze_json_mapping(tensor_shapes, "matrix_row_shapes_invalid")
        strides = _freeze_strides_map(strides, "matrix_row_strides_invalid")
        dtypes = _freeze_str_map(dtypes, "matrix_row_dtypes_invalid")
        layouts = _freeze_str_map(layouts, "matrix_row_layouts_invalid")
        measured_us = _validate_metric(measured_us, lambda value: _req_float(value, "matrix_row_measured_us_invalid", strictly_positive=True))
        measured_p99_us = _validate_metric(measured_p99_us, lambda value: _req_float(value, "matrix_row_measured_p99_invalid", strictly_positive=True))
        measured_mfu_pct = _validate_metric(measured_mfu_pct, lambda value: _req_float(value, "matrix_row_measured_mfu_invalid", minimum=Slot.of(0.0)))
        measured_mbu_rw_pct = _validate_metric(measured_mbu_rw_pct, lambda value: _req_float(value, "matrix_row_measured_mbu_rw_invalid", minimum=Slot.of(0.0)))
        measured_mbu_read_pct = _validate_metric(measured_mbu_read_pct, lambda value: _req_float(value, "matrix_row_measured_mbu_read_invalid", minimum=Slot.of(0.0)))
        measured_link_bu_pct = _validate_metric(measured_link_bu_pct, lambda value: _req_float(value, "matrix_row_measured_link_bu_invalid", minimum=Slot.of(0.0)))
        ape_pct = _validate_metric(ape_pct, lambda value: _req_float(value, "matrix_row_ape_invalid", minimum=Slot.of(0.0)))
        stage = _req_nonempty_str(stage, "matrix_row_stage_required")
        clock_operator = _req_clock_operator(clock_operator)
        normalized_clock_mhz = _validate_metric(normalized_clock_mhz, lambda value: _req_float(value, "matrix_row_clock_invalid", strictly_positive=True))
        participating_ranks = tuple(_req_int(r, "matrix_row_participating_ranks_invalid", minimum=Slot.of(0)) for r in participating_ranks)
        timed_nodes = tuple(_req_nonempty_str(n, "matrix_row_timed_nodes_invalid") for n in timed_nodes)
        return cls(
            cell_id=cell_id,
            model_id=model_id,
            sku=sku,
            soc_arch=soc_arch,
            phase=phase,
            seq_len=seq_len,
            seq_point_kind=seq_point_kind,
            concurrency=concurrency,
            parallel_arm=parallel_arm,
            layer_archetype_id=layer_archetype_id,
            native_layer=native_layer,
            model_scope=model_scope,
            replica=replica,
            rank=rank,
            op_id=op_id,
            occurrence_count=occurrence_count,
            family=family,
            recipe=recipe,
            abi_backend=abi_backend,
            upstream_abi=upstream_abi,
            bench_builder=bench_builder,
            bench_case_id=bench_case_id,
            capture_mode=capture_mode,
            formula_symbolic=formula_symbolic,
            formula_terms=formula_terms,
            nominal_theo_us=nominal_theo_us,
            per_call_stage0_us=per_call_stage0_us,
            model_exposed_stage0_us=model_exposed_stage0_us,
            step_share_pct=step_share_pct,
            l_star_us=l_star_us,
            hbm_read_bytes=hbm_read_bytes,
            hbm_write_bytes=hbm_write_bytes,
            sim_mfu_pct=sim_mfu_pct,
            sim_mbu_rw_pct=sim_mbu_rw_pct,
            sim_mbu_read_pct=sim_mbu_read_pct,
            sim_link_bu_pct=sim_link_bu_pct,
            op_name=op_name,
            op_type=op_type,
            kernel_name=kernel_name,
            accelerator_core=accelerator_core,
            block_dim=block_dim,
            mix_block_dim=mix_block_dim,
            stream_id=stream_id,
            input_shapes=input_shapes,
            input_data_types=input_data_types,
            input_formats=input_formats,
            output_shapes=output_shapes,
            output_data_types=output_data_types,
            output_formats=output_formats,
            arithmetic_intensity=arithmetic_intensity,
            bound_type=bound_type,
            stage1_us=stage1_us,
            stage2_us=stage2_us,
            stage3_us=stage3_us,
            cube_flops=cube_flops,
            cube_dtype=cube_dtype,
            vector_ops=vector_ops,
            l2_bytes=l2_bytes,
            ub_bytes=ub_bytes,
            link_bytes=link_bytes,
            link_tier=link_tier,
            bottleneck_resource=bottleneck_resource,
            tensor_shapes=tensor_shapes,
            strides=strides,
            dtypes=dtypes,
            layouts=layouts,
            measured_us=measured_us,
            measured_p99_us=measured_p99_us,
            measured_mfu_pct=measured_mfu_pct,
            measured_mbu_rw_pct=measured_mbu_rw_pct,
            measured_mbu_read_pct=measured_mbu_read_pct,
            measured_link_bu_pct=measured_link_bu_pct,
            ape_pct=ape_pct,
            within_tolerance=within_tolerance,
            l_star_inverted=l_star_inverted,
            env_fingerprint_id=env_fingerprint_id,
            capture_uri=capture_uri,
            stage=stage,
            clock_operator=clock_operator,
            normalized_clock_mhz=normalized_clock_mhz,
            participating_ranks=participating_ranks,
            timed_nodes=timed_nodes,
            sim_vec_mfu_pct=sim_vec_mfu_pct,
            achieved_bw_gbps=achieved_bw_gbps,
        )

    @property
    def hbm_total_bytes(self) -> int:
        return self.hbm_read_bytes + self.hbm_write_bytes

    @property
    def sim_mbu_pct(self) -> float:
        """Physical HBM bus utilization alias (``Read + Write``)."""
        return self.sim_mbu_rw_pct

    @property
    def measured_mbu_pct(self) -> Metric[float]:
        """Measured physical HBM bus utilization alias (``Read + Write``)."""
        return self.measured_mbu_rw_pct

    def occurrence_key(self, stage: Slot[str] = EMPTY_SLOT) -> tuple[str, str, str, int, int, Slot[int], str]:
        use_stage = self.stage if not stage.present else _req_nonempty_str(stage.value, "matrix_row_stage_required")
        return (self.cell_id, use_stage, self.model_scope, self.native_layer, self.replica, self.rank, self.op_id)

    def to_dict(self) -> JsonObject:
        return {
            "cell_id": self.cell_id,
            "stage": self.stage,
            "model_id": self.model_id,
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "phase": self.phase,
            "seq_len": self.seq_len,
            "seq_point_kind": self.seq_point_kind,
            "concurrency": self.concurrency,
            "parallel_arm": self.parallel_arm,
            "layer_archetype_id": self.layer_archetype_id,
            "native_layer": self.native_layer,
            "model_scope": self.model_scope,
            "replica": self.replica,
            "rank": _slot_json(self.rank),
            "op_id": self.op_id,
            "occurrence_count": self.occurrence_count,
            "family": self.family,
            "recipe": self.recipe,
            "abi_backend": self.abi_backend,
            "upstream_abi": self.upstream_abi,
            "bench_builder": self.bench_builder,
            "bench_case_id": self.bench_case_id,
            "capture_mode": self.capture_mode,
            "clock_operator": self.clock_operator,
            "normalized_clock_mhz": metric_v1_value(self.normalized_clock_mhz),
            "participating_ranks": list(self.participating_ranks),
            "timed_nodes": list(self.timed_nodes),
            "formula_symbolic": self.formula_symbolic,
            "formula_terms": _plain_json(self.formula_terms),
            "nominal_theo_us": self.nominal_theo_us,
            "per_call_stage0_us": self.per_call_stage0_us,
            "model_exposed_stage0_us": self.model_exposed_stage0_us,
            "step_share_pct": self.step_share_pct,
            "stage1_us": metric_v1_value(self.stage1_us),
            "stage2_us": metric_v1_value(self.stage2_us),
            "stage3_us": metric_v1_value(self.stage3_us),
            "l_star_us": self.l_star_us,
            "cube_flops": self.cube_flops,
            "cube_dtype": self.cube_dtype,
            "vector_ops": self.vector_ops,
            "hbm_read_bytes": self.hbm_read_bytes,
            "hbm_write_bytes": self.hbm_write_bytes,
            "hbm_total_bytes": self.hbm_total_bytes,
            "l2_bytes": self.l2_bytes,
            "ub_bytes": self.ub_bytes,
            "link_bytes": self.link_bytes,
            "link_tier": self.link_tier,
            "bottleneck_resource": self.bottleneck_resource,
            "sim_mfu_pct": self.sim_mfu_pct,
            "sim_mbu_pct": self.sim_mbu_pct,
            "sim_mbu_rw_pct": self.sim_mbu_rw_pct,
            "sim_mbu_read_pct": self.sim_mbu_read_pct,
            "sim_link_bu_pct": self.sim_link_bu_pct,
            "sim_vec_mfu_pct": metric_v1_value(self.sim_vec_mfu_pct),
            "achieved_bw_gbps": metric_v1_value(self.achieved_bw_gbps),
            "op_name": self.op_name,
            "op_type": self.op_type,
            "kernel_name": self.kernel_name,
            "accelerator_core": self.accelerator_core,
            "block_dim": self.block_dim,
            "mix_block_dim": self.mix_block_dim,
            "stream_id": self.stream_id,
            "input_shapes": self.input_shapes,
            "input_data_types": self.input_data_types,
            "input_formats": self.input_formats,
            "output_shapes": self.output_shapes,
            "output_data_types": self.output_data_types,
            "output_formats": self.output_formats,
            "arithmetic_intensity": self.arithmetic_intensity,
            "bound_type": self.bound_type,
            "tensor_shapes": _plain_json(self.tensor_shapes),
            "strides": {k: list(v) for k, v in sorted(self.strides.items())},
            "dtypes": dict(sorted(self.dtypes.items())),
            "layouts": dict(sorted(self.layouts.items())),
            "measured_us": metric_v1_value(self.measured_us),
            "measured_p99_us": metric_v1_value(self.measured_p99_us),
            "measured_mfu_pct": metric_v1_value(self.measured_mfu_pct),
            "measured_mbu_pct": metric_v1_value(self.measured_mbu_pct),
            "measured_mbu_rw_pct": metric_v1_value(self.measured_mbu_rw_pct),
            "measured_mbu_read_pct": metric_v1_value(self.measured_mbu_read_pct),
            "measured_link_bu_pct": metric_v1_value(self.measured_link_bu_pct),
            "ape_pct": metric_v1_value(self.ape_pct),
            "within_tolerance": metric_v1_value(self.within_tolerance),
            "l_star_inverted": metric_v1_value(self.l_star_inverted),
            "env_fingerprint_id": _slot_json(self.env_fingerprint_id),
            "capture_uri": _slot_json(self.capture_uri),
        }

    def to_outward_dict(self) -> JsonObject:
        """Project clean outward ``msprof``-aligned row free of internal simulator tokens."""
        out: JsonObject = {
            "model_id": self.model_id,
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "phase": self.phase,
            "seq_len": self.seq_len,
            "concurrency": self.concurrency,
            "parallel_arm": self.parallel_arm,
            "op_name": self.op_name or self.op_id,
            "op_type": self.op_type or self.family,
            "kernel_name": self.kernel_name or self.upstream_abi,
            "accelerator_core": self.accelerator_core,
            "block_dim": self.block_dim,
            "mix_block_dim": self.mix_block_dim,
            "stream_id": self.stream_id,
            "input_shapes": self.input_shapes,
            "input_data_types": self.input_data_types,
            "input_formats": self.input_formats,
            "output_shapes": self.output_shapes,
            "output_data_types": self.output_data_types,
            "output_formats": self.output_formats,
            "occurrence_count": self.occurrence_count,
            "formula_symbolic": self.formula_symbolic,
            "formula_terms": _plain_json(self.formula_terms),
            "cube_flops": self.cube_flops,
            "vector_ops": self.vector_ops,
            "hbm_read_bytes": self.hbm_read_bytes,
            "hbm_write_bytes": self.hbm_write_bytes,
            "hbm_total_bytes": self.hbm_total_bytes,
            "link_bytes": self.link_bytes,
            "arithmetic_intensity": self.arithmetic_intensity,
            "bound_type": self.bound_type,
            "nominal_theo_us": self.nominal_theo_us,
            "estimated_per_call_us": self.per_call_stage0_us,
            "estimated_exposed_us": self.model_exposed_stage0_us,
            "step_share_pct": self.step_share_pct,
            "sim_mfu_pct": self.sim_mfu_pct,
            "sim_mbu_rw_pct": self.sim_mbu_rw_pct,
            "sim_mbu_read_pct": self.sim_mbu_read_pct,
            "sim_link_bu_pct": self.sim_link_bu_pct,
            "achieved_bw_gbps": metric_v1_value(self.achieved_bw_gbps),
            "measured_us": metric_v1_value(self.measured_us),
            "measured_p99_us": metric_v1_value(self.measured_p99_us),
            "measured_mfu_pct": metric_v1_value(self.measured_mfu_pct),
            "measured_mbu_rw_pct": metric_v1_value(self.measured_mbu_rw_pct),
            "measured_mbu_read_pct": metric_v1_value(self.measured_mbu_read_pct),
            "measured_link_bu_pct": metric_v1_value(self.measured_link_bu_pct),
            "ape_pct": metric_v1_value(self.ape_pct),
        }
        assert_no_outward_internal_tokens(canonical_json(out), context="OperatorMatrixRow.to_outward_dict")
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> OperatorMatrixRow:
        return cls.create(
            cell_id=_wire_string(raw["cell_id"], "cell_id_invalid"),
            model_id=_wire_string(raw["model_id"], "model_id_invalid"),
            sku=_wire_string(raw["sku"], "sku_invalid"),
            soc_arch=_req_soc_arch(raw["soc_arch"], "soc_arch_invalid"),
            phase=_req_phase(raw["phase"]),
            seq_len=_req_int(raw["seq_len"], "seq_len_invalid"),
            seq_point_kind=_req_cliff_kind(raw["seq_point_kind"]),
            concurrency=_req_int(raw["concurrency"], "concurrency_invalid"),
            parallel_arm=_wire_string(raw["parallel_arm"], "parallel_arm_invalid"),
            layer_archetype_id=_wire_string(raw["layer_archetype_id"], "layer_archetype_id_invalid"),
            native_layer=_req_int(raw["native_layer"], "native_layer_invalid"),
            model_scope=_req_model_scope(raw["model_scope"]),
            replica=_req_int(raw["replica"], "replica_invalid"),
            rank=_decode_slot(raw.get("rank", JsonNull.NULL), lambda item: _req_int(item, "rank_invalid")),
            op_id=_wire_string(raw["op_id"], "op_id_invalid"),
            occurrence_count=_req_int(raw["occurrence_count"], "occurrence_count_invalid"),
            family=_wire_string(raw["family"], "family_invalid"),
            recipe=_wire_string(raw["recipe"], "recipe_invalid"),
            abi_backend=_wire_string(raw["abi_backend"], "abi_backend_invalid"),
            upstream_abi=_wire_string(raw["upstream_abi"], "upstream_abi_invalid"),
            bench_builder=_wire_string(raw["bench_builder"], "bench_builder_invalid"),
            bench_case_id=_wire_string(raw["bench_case_id"], "bench_case_id_invalid"),
            capture_mode=_req_capture_mode(raw["capture_mode"]),
            formula_symbolic=_wire_string(raw["formula_symbolic"], "formula_symbolic_invalid"),
            formula_terms=_wire_mapping(raw["formula_terms"], "formula_terms_invalid"),
            nominal_theo_us=_req_float(raw["nominal_theo_us"], "nominal_theo_us_invalid"),
            per_call_stage0_us=_req_float(raw["per_call_stage0_us"], "per_call_stage0_us_invalid"),
            model_exposed_stage0_us=_req_float(raw["model_exposed_stage0_us"], "model_exposed_stage0_us_invalid"),
            step_share_pct=_req_float(raw["step_share_pct"], "step_share_pct_invalid"),
            l_star_us=_req_float(raw["l_star_us"], "l_star_us_invalid"),
            hbm_read_bytes=_req_int(raw["hbm_read_bytes"], "hbm_read_bytes_invalid"),
            hbm_write_bytes=_req_int(raw["hbm_write_bytes"], "hbm_write_bytes_invalid"),
            sim_mfu_pct=_req_float(raw["sim_mfu_pct"], "sim_mfu_pct_invalid"),
            sim_mbu_rw_pct=_req_float(raw["sim_mbu_rw_pct"], "sim_mbu_rw_pct_invalid"),
            sim_mbu_read_pct=_req_float(raw["sim_mbu_read_pct"], "sim_mbu_read_pct_invalid"),
            sim_link_bu_pct=_req_float(raw.get("sim_link_bu_pct", 0.0), "sim_link_bu_pct_invalid"),
            op_name=_wire_string(raw.get("op_name", ''), "op_name_invalid"),
            op_type=_wire_string(raw.get("op_type", ''), "op_type_invalid"),
            kernel_name=_wire_string(raw.get("kernel_name", ''), "kernel_name_invalid"),
            accelerator_core=_req_accelerator_core(raw.get("accelerator_core", 'AI_CORE')),
            block_dim=_req_int(raw.get("block_dim", 1), "block_dim_invalid"),
            mix_block_dim=_req_int(raw.get("mix_block_dim", 0), "mix_block_dim_invalid"),
            stream_id=_req_int(raw["stream_id"], "stream_id_invalid"),
            input_shapes=_wire_string(raw.get("input_shapes", ''), "input_shapes_invalid"),
            input_data_types=_wire_string(raw.get("input_data_types", ''), "input_data_types_invalid"),
            input_formats=_wire_string(raw.get("input_formats", ''), "input_formats_invalid"),
            output_shapes=_wire_string(raw.get("output_shapes", ''), "output_shapes_invalid"),
            output_data_types=_wire_string(raw.get("output_data_types", ''), "output_data_types_invalid"),
            output_formats=_wire_string(raw.get("output_formats", ''), "output_formats_invalid"),
            arithmetic_intensity=_req_float(raw.get("arithmetic_intensity", 0.0), "arithmetic_intensity_invalid"),
            bound_type=_req_bound_type(raw.get("bound_type", 'Memory Bound (HBM)')),
            stage1_us=_decode_metric(raw.get("stage1_us", JsonNull.NULL), lambda item: _req_float(item, "stage1_us_invalid")),
            stage2_us=_decode_metric(raw.get("stage2_us", JsonNull.NULL), lambda item: _req_float(item, "stage2_us_invalid")),
            stage3_us=_decode_metric(raw.get("stage3_us", JsonNull.NULL), lambda item: _req_float(item, "stage3_us_invalid")),
            cube_flops=_req_int(raw.get("cube_flops", 0), "cube_flops_invalid"),
            cube_dtype=_wire_string(raw.get("cube_dtype", 'bf16'), "cube_dtype_invalid"),
            vector_ops=_req_int(raw.get("vector_ops", 0), "vector_ops_invalid"),
            l2_bytes=_req_int(raw.get("l2_bytes", 0), "l2_bytes_invalid"),
            ub_bytes=_req_int(raw.get("ub_bytes", 0), "ub_bytes_invalid"),
            link_bytes=_req_int(raw.get("link_bytes", 0), "link_bytes_invalid"),
            link_tier=_wire_string(raw.get("link_tier", 'd2d_intra_node'), "link_tier_invalid"),
            bottleneck_resource=_wire_string(raw.get("bottleneck_resource", 'hbm'), "bottleneck_resource_invalid"),
            tensor_shapes=_wire_mapping(raw.get("tensor_shapes", {}), "tensor_shapes_invalid"),
            strides=_freeze_strides_map(raw.get("strides", {}), "strides_invalid"),
            dtypes=_freeze_str_map(raw.get("dtypes", {}), "dtypes_invalid"),
            layouts=_freeze_str_map(raw.get("layouts", {}), "layouts_invalid"),
            measured_us=_decode_metric(raw.get("measured_us", JsonNull.NULL), lambda item: _req_float(item, "measured_us_invalid")),
            measured_p99_us=_decode_metric(raw.get("measured_p99_us", JsonNull.NULL), lambda item: _req_float(item, "measured_p99_us_invalid")),
            measured_mfu_pct=_decode_metric(raw.get("measured_mfu_pct", JsonNull.NULL), lambda item: _req_float(item, "measured_mfu_pct_invalid")),
            measured_mbu_rw_pct=_decode_metric(raw.get("measured_mbu_rw_pct", JsonNull.NULL), lambda item: _req_float(item, "measured_mbu_rw_pct_invalid")),
            measured_mbu_read_pct=_decode_metric(raw.get("measured_mbu_read_pct", JsonNull.NULL), lambda item: _req_float(item, "measured_mbu_read_pct_invalid")),
            measured_link_bu_pct=_decode_metric(raw.get("measured_link_bu_pct", JsonNull.NULL), lambda item: _req_float(item, "measured_link_bu_pct_invalid")),
            ape_pct=_decode_metric(raw.get("ape_pct", JsonNull.NULL), lambda item: _req_float(item, "ape_pct_invalid")),
            within_tolerance=_decode_metric(raw.get("within_tolerance", JsonNull.NULL), lambda item: _wire_bool(item, "within_tolerance_invalid")),
            l_star_inverted=_decode_metric(raw.get("l_star_inverted", JsonNull.NULL), lambda item: _wire_bool(item, "l_star_inverted_invalid")),
            env_fingerprint_id=_decode_slot(raw.get("env_fingerprint_id", JsonNull.NULL), lambda item: _wire_string(item, "env_fingerprint_id_invalid")),
            capture_uri=_decode_slot(raw.get("capture_uri", JsonNull.NULL), lambda item: _wire_string(item, "capture_uri_invalid")),
            stage=_wire_string(raw.get("stage", 'before'), "stage_invalid"),
            clock_operator=_req_clock_operator(raw.get("clock_operator", 'elapsed_span')),
            normalized_clock_mhz=_decode_metric(raw.get("normalized_clock_mhz", JsonNull.NULL), lambda item: _req_float(item, "normalized_clock_mhz_invalid")),
            participating_ranks=_freeze_int_tuple(raw.get("participating_ranks", ()), "participating_ranks_invalid"),
            timed_nodes=_freeze_str_tuple(raw.get("timed_nodes", ()), "timed_nodes_invalid"),
            sim_vec_mfu_pct=_decode_metric(raw.get("sim_vec_mfu_pct", JsonNull.NULL), lambda item: _req_float(item, "sim_vec_mfu_pct_invalid")),
            achieved_bw_gbps=_decode_metric(raw.get("achieved_bw_gbps", JsonNull.NULL), lambda item: _req_float(item, "matrix_row_achieved_bw_invalid")),
        )


@dataclass(frozen=True, slots=True)
class StepSummary:
    """Whole-step matrix summary exposing both algorithmic ``model_mbu_pct`` and physical ``hbm_bus_util_pct``."""

    cell_id: str
    model_id: str
    sku: str
    soc_arch: SocArch
    phase: PhaseKind
    seq_len: int
    concurrency: int
    parallel_arm: str
    num_dies: int
    admissible: bool
    sim_step_us: Metric[float]
    l_star_step_us: Metric[float]
    active_weight_bytes: int
    kv_read_bytes: int
    new_kv_write_bytes: int
    total_step_hbm_rw_bytes: int
    total_step_cube_flops: int
    model_mbu_pct: float
    hbm_bus_util_pct: float
    step_sim_mfu_pct: float
    total_step_link_bytes: int = 0
    step_sim_link_bu_pct: float = 0.0
    measured_step_us: Metric[float] = Metric.unobserved()
    step_delta_us: Metric[float] = Metric.unobserved()
    measured_model_mbu_pct: Metric[float] = Metric.unobserved()
    measured_hbm_bus_util_pct: Metric[float] = Metric.unobserved()
    step_measured_mfu_pct: Metric[float] = Metric.unobserved()
    step_measured_link_bu_pct: Metric[float] = Metric.unobserved()
    dag_replayed: bool = False
    cube_dtype: str = "bf16"
    link_tier: str = "d2d_intra_node"
    env_fingerprint_id: Slot[str] = EMPTY_SLOT
    model_traffic_ranks: tuple[int, ...] = ()
    model_hbm_peak_bytes_per_s: Metric[float] = Metric.unobserved()
    operator_coverage: tuple[MatrixOperatorCoverage, ...] = ()

    @classmethod
    def create(
        cls,
        cell_id: str,
        model_id: str,
        sku: str,
        soc_arch: SocArch,
        phase: PhaseKind,
        seq_len: int,
        concurrency: int,
        parallel_arm: str,
        num_dies: int,
        admissible: bool,
        sim_step_us: Metric[float],
        l_star_step_us: Metric[float],
        active_weight_bytes: int,
        kv_read_bytes: int,
        new_kv_write_bytes: int,
        total_step_hbm_rw_bytes: int,
        total_step_cube_flops: int,
        model_mbu_pct: float,
        hbm_bus_util_pct: float,
        step_sim_mfu_pct: float,
        total_step_link_bytes: int = 0,
        step_sim_link_bu_pct: float = 0.0,
        measured_step_us: Metric[float] = _UNOBSERVED_FLOAT,
        step_delta_us: Metric[float] = _UNOBSERVED_FLOAT,
        measured_model_mbu_pct: Metric[float] = _UNOBSERVED_FLOAT,
        measured_hbm_bus_util_pct: Metric[float] = _UNOBSERVED_FLOAT,
        step_measured_mfu_pct: Metric[float] = _UNOBSERVED_FLOAT,
        step_measured_link_bu_pct: Metric[float] = _UNOBSERVED_FLOAT,
        dag_replayed: bool = False,
        cube_dtype: str = 'bf16',
        link_tier: str = 'd2d_intra_node',
        env_fingerprint_id: Slot[str] = EMPTY_SLOT,
        model_traffic_ranks: tuple[int, ...] = (),
        model_hbm_peak_bytes_per_s: Metric[float] = _UNOBSERVED_FLOAT,
        operator_coverage: tuple[MatrixOperatorCoverage, ...] = (),
    ) -> StepSummary:
        cell_id = _req_nonempty_str(cell_id, "step_summary_cell_id_required")
        sku = _req_nonempty_str(sku, "step_summary_sku_required")
        soc_arch = _req_soc_arch(soc_arch, "step_summary_soc_arch_invalid")
        phase = _req_phase(phase)
        seq_len = _req_int(seq_len, "step_summary_seq_len_invalid", minimum=Slot.of(1))
        concurrency = _req_int(concurrency, "step_summary_conc_invalid", minimum=Slot.of(1))
        num_dies = _req_int(num_dies, "step_summary_num_dies_invalid", minimum=Slot.of(1))
        if admissible:
            _req_float(metric_v1_value(sim_step_us), "step_summary_sim_step_invalid", minimum=Slot.of(0.0))
            _req_float(metric_v1_value(l_star_step_us), "step_summary_lstar_invalid", minimum=Slot.of(0.0))
        else:
            sim_step_us = Metric.not_applicable()
            l_star_step_us = Metric.not_applicable()
        model_traffic_ranks = tuple(model_traffic_ranks)
        active_weight_bytes = _req_int(active_weight_bytes, "step_summary_active_weight_bytes_invalid", minimum=Slot.of(0))
        kv_read_bytes = _req_int(kv_read_bytes, "step_summary_kv_read_bytes_invalid", minimum=Slot.of(0))
        new_kv_write_bytes = _req_int(new_kv_write_bytes, "step_summary_new_kv_write_bytes_invalid", minimum=Slot.of(0))
        total_step_hbm_rw_bytes = _req_int(total_step_hbm_rw_bytes, "step_summary_total_step_hbm_rw_bytes_invalid", minimum=Slot.of(0))
        total_step_cube_flops = _req_int(total_step_cube_flops, "step_summary_total_step_cube_flops_invalid", minimum=Slot.of(0))
        total_step_link_bytes = _req_int(total_step_link_bytes, "step_summary_total_step_link_bytes_invalid", minimum=Slot.of(0))
        model_mbu_pct = _req_float(model_mbu_pct, "step_summary_model_mbu_pct_invalid", minimum=Slot.of(0.0))
        hbm_bus_util_pct = _req_float(hbm_bus_util_pct, "step_summary_hbm_bus_util_pct_invalid", minimum=Slot.of(0.0))
        step_sim_mfu_pct = _req_float(step_sim_mfu_pct, "step_summary_step_sim_mfu_pct_invalid", minimum=Slot.of(0.0))
        step_sim_link_bu_pct = _req_float(step_sim_link_bu_pct, "step_summary_step_sim_link_bu_pct_invalid", minimum=Slot.of(0.0))
        measured_step_us = _validate_metric(measured_step_us, lambda value: _req_float(value, "step_summary_meas_step_invalid", strictly_positive=True))
        step_delta_us = _validate_metric(step_delta_us, lambda value: _req_float(value, "step_summary_delta_invalid"))
        measured_model_mbu_pct = _validate_metric(measured_model_mbu_pct, lambda value: _req_float(value, "step_summary_measured_model_mbu_pct_invalid", minimum=Slot.of(0.0)))
        measured_hbm_bus_util_pct = _validate_metric(measured_hbm_bus_util_pct, lambda value: _req_float(value, "step_summary_measured_hbm_bus_util_pct_invalid", minimum=Slot.of(0.0)))
        step_measured_mfu_pct = _validate_metric(step_measured_mfu_pct, lambda value: _req_float(value, "step_summary_step_measured_mfu_pct_invalid", minimum=Slot.of(0.0)))
        step_measured_link_bu_pct = _validate_metric(step_measured_link_bu_pct, lambda value: _req_float(value, "step_summary_step_measured_link_bu_pct_invalid", minimum=Slot.of(0.0)))
        return cls(
            cell_id=cell_id,
            model_id=model_id,
            sku=sku,
            soc_arch=soc_arch,
            phase=phase,
            seq_len=seq_len,
            concurrency=concurrency,
            parallel_arm=parallel_arm,
            num_dies=num_dies,
            admissible=admissible,
            sim_step_us=sim_step_us,
            l_star_step_us=l_star_step_us,
            active_weight_bytes=active_weight_bytes,
            kv_read_bytes=kv_read_bytes,
            new_kv_write_bytes=new_kv_write_bytes,
            total_step_hbm_rw_bytes=total_step_hbm_rw_bytes,
            total_step_cube_flops=total_step_cube_flops,
            model_mbu_pct=model_mbu_pct,
            hbm_bus_util_pct=hbm_bus_util_pct,
            step_sim_mfu_pct=step_sim_mfu_pct,
            total_step_link_bytes=total_step_link_bytes,
            step_sim_link_bu_pct=step_sim_link_bu_pct,
            measured_step_us=measured_step_us,
            step_delta_us=step_delta_us,
            measured_model_mbu_pct=measured_model_mbu_pct,
            measured_hbm_bus_util_pct=measured_hbm_bus_util_pct,
            step_measured_mfu_pct=step_measured_mfu_pct,
            step_measured_link_bu_pct=step_measured_link_bu_pct,
            dag_replayed=dag_replayed,
            cube_dtype=cube_dtype,
            link_tier=link_tier,
            env_fingerprint_id=env_fingerprint_id,
            model_traffic_ranks=model_traffic_ranks,
            model_hbm_peak_bytes_per_s=model_hbm_peak_bytes_per_s,
            operator_coverage=operator_coverage,
        )

    @property
    def irreducible_model_bytes(self) -> int:
        return self.active_weight_bytes + self.kv_read_bytes + self.new_kv_write_bytes

    def to_dict(self) -> JsonObject:
        return {
            "cell_id": self.cell_id,
            "model_id": self.model_id,
            "sku": self.sku,
            "soc_arch": self.soc_arch,
            "phase": self.phase,
            "seq_len": self.seq_len,
            "concurrency": self.concurrency,
            "parallel_arm": self.parallel_arm,
            "num_dies": self.num_dies,
            "admissible": self.admissible,
            "sim_step_us": metric_v1_value(self.sim_step_us),
            "l_star_step_us": metric_v1_value(self.l_star_step_us),
            "active_weight_bytes": self.active_weight_bytes,
            "kv_read_bytes": self.kv_read_bytes,
            "new_kv_write_bytes": self.new_kv_write_bytes,
            "irreducible_model_bytes": self.irreducible_model_bytes,
            "total_step_hbm_rw_bytes": self.total_step_hbm_rw_bytes,
            "total_step_cube_flops": self.total_step_cube_flops,
            "total_step_link_bytes": self.total_step_link_bytes,
            "model_mbu_pct": self.model_mbu_pct,
            "model_traffic_ranks": list(self.model_traffic_ranks),
            "model_hbm_peak_bytes_per_s": metric_v1_value(self.model_hbm_peak_bytes_per_s),
            "operator_coverage": [op.to_dict() for op in self.operator_coverage],
            "hbm_bus_util_pct": self.hbm_bus_util_pct,
            "step_sim_mfu_pct": self.step_sim_mfu_pct,
            "step_sim_link_bu_pct": self.step_sim_link_bu_pct,
            "measured_step_us": metric_v1_value(self.measured_step_us),
            "step_delta_us": metric_v1_value(self.step_delta_us),
            "measured_model_mbu_pct": metric_v1_value(self.measured_model_mbu_pct),
            "measured_hbm_bus_util_pct": metric_v1_value(self.measured_hbm_bus_util_pct),
            "step_measured_mfu_pct": metric_v1_value(self.step_measured_mfu_pct),
            "step_measured_link_bu_pct": metric_v1_value(self.step_measured_link_bu_pct),
            "dag_replayed": self.dag_replayed,
            "cube_dtype": self.cube_dtype,
            "link_tier": self.link_tier,
            "env_fingerprint_id": _slot_json(self.env_fingerprint_id),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> StepSummary:
        return cls.create(
            cell_id=_wire_string(raw["cell_id"], "cell_id_invalid"),
            model_id=_wire_string(raw["model_id"], "model_id_invalid"),
            sku=_wire_string(raw["sku"], "sku_invalid"),
            soc_arch=_req_soc_arch(raw["soc_arch"], "soc_arch_invalid"),
            phase=_req_phase(raw["phase"]),
            seq_len=_req_int(raw["seq_len"], "seq_len_invalid"),
            concurrency=_req_int(raw["concurrency"], "concurrency_invalid"),
            parallel_arm=_wire_string(raw["parallel_arm"], "parallel_arm_invalid"),
            num_dies=_req_int(raw["num_dies"], "num_dies_invalid"),
            admissible=_wire_bool(raw["admissible"], "admissible_invalid"),
            sim_step_us=_decode_metric(raw.get("sim_step_us", JsonNull.NULL), lambda item: _req_float(item, "sim_step_us_invalid")),
            l_star_step_us=_decode_metric(raw.get("l_star_step_us", JsonNull.NULL), lambda item: _req_float(item, "l_star_step_us_invalid")),
            active_weight_bytes=_req_int(raw["active_weight_bytes"], "active_weight_bytes_invalid"),
            kv_read_bytes=_req_int(raw["kv_read_bytes"], "kv_read_bytes_invalid"),
            new_kv_write_bytes=_req_int(raw["new_kv_write_bytes"], "new_kv_write_bytes_invalid"),
            total_step_hbm_rw_bytes=_req_int(raw["total_step_hbm_rw_bytes"], "total_step_hbm_rw_bytes_invalid"),
            total_step_cube_flops=_req_int(raw["total_step_cube_flops"], "total_step_cube_flops_invalid"),
            model_mbu_pct=_req_float(raw["model_mbu_pct"], "model_mbu_pct_invalid"),
            hbm_bus_util_pct=_req_float(raw["hbm_bus_util_pct"], "hbm_bus_util_pct_invalid"),
            step_sim_mfu_pct=_req_float(raw["step_sim_mfu_pct"], "step_sim_mfu_pct_invalid"),
            total_step_link_bytes=_req_int(raw.get("total_step_link_bytes", 0), "total_step_link_bytes_invalid"),
            step_sim_link_bu_pct=_req_float(raw.get("step_sim_link_bu_pct", 0.0), "step_sim_link_bu_pct_invalid"),
            measured_step_us=_decode_metric(raw.get("measured_step_us", JsonNull.NULL), lambda item: _req_float(item, "measured_step_us_invalid")),
            step_delta_us=_decode_metric(raw.get("step_delta_us", JsonNull.NULL), lambda item: _req_float(item, "step_delta_us_invalid")),
            measured_model_mbu_pct=_decode_metric(raw.get("measured_model_mbu_pct", JsonNull.NULL), lambda item: _req_float(item, "measured_model_mbu_pct_invalid")),
            measured_hbm_bus_util_pct=_decode_metric(raw.get("measured_hbm_bus_util_pct", JsonNull.NULL), lambda item: _req_float(item, "measured_hbm_bus_util_pct_invalid")),
            step_measured_mfu_pct=_decode_metric(raw.get("step_measured_mfu_pct", JsonNull.NULL), lambda item: _req_float(item, "step_measured_mfu_pct_invalid")),
            step_measured_link_bu_pct=_decode_metric(raw.get("step_measured_link_bu_pct", JsonNull.NULL), lambda item: _req_float(item, "step_measured_link_bu_pct_invalid")),
            dag_replayed=_wire_bool(raw.get("dag_replayed", False), "dag_replayed_invalid"),
            cube_dtype=_wire_string(raw.get("cube_dtype", 'bf16'), "cube_dtype_invalid"),
            link_tier=_wire_string(raw.get("link_tier", 'd2d_intra_node'), "link_tier_invalid"),
            env_fingerprint_id=_decode_slot(raw.get("env_fingerprint_id", JsonNull.NULL), lambda item: _wire_string(item, "env_fingerprint_id_invalid")),
            model_traffic_ranks=_freeze_int_tuple(raw.get("model_traffic_ranks", ()), "model_traffic_ranks_invalid"),
            model_hbm_peak_bytes_per_s=_decode_metric(raw.get("model_hbm_peak_bytes_per_s", JsonNull.NULL), lambda item: _req_float(item, "model_hbm_peak_bytes_per_s_invalid")),
            operator_coverage=tuple(MatrixOperatorCoverage.from_mapping(record) for record in _wire_rows(raw.get("operator_coverage", ()), "operator_coverage_invalid")),
        )


@dataclass(frozen=True, slots=True)
class MatrixCellDisposition:
    """One outcome for a requested matrix cell, including unevaluated arms."""

    cell_id: str
    model_id: str
    sku: str
    phase: PhaseKind
    seq_len: int
    requested_concurrency: int | Literal["auto_max"]
    parallel_arm: str
    stage: str
    disposition: Literal["admitted", "topology_rejected", "capacity_rejected", "coalesced"]
    reason: str
    resolved_concurrency: Slot[int] = EMPTY_SLOT
    equivalent_cell_id: Slot[str] = EMPTY_SLOT

    def to_dict(self) -> JsonObject:
        return {
            "cell_id": self.cell_id,
            "model_id": self.model_id,
            "sku": self.sku,
            "phase": self.phase,
            "seq_len": self.seq_len,
            "requested_concurrency": self.requested_concurrency,
            "parallel_arm": self.parallel_arm,
            "stage": self.stage,
            "disposition": self.disposition,
            "reason": self.reason,
            "resolved_concurrency": _slot_json(self.resolved_concurrency),
            "equivalent_cell_id": _slot_json(self.equivalent_cell_id),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> MatrixCellDisposition:
        return cls(
            cell_id=_wire_string(raw["cell_id"], "cell_id_invalid"),
            model_id=_wire_string(raw["model_id"], "model_id_invalid"),
            sku=_wire_string(raw["sku"], "sku_invalid"),
            phase=_req_phase(raw["phase"]),
            seq_len=_req_int(raw["seq_len"], "seq_len_invalid"),
            requested_concurrency=_concurrency(raw["requested_concurrency"]),
            parallel_arm=_wire_string(raw["parallel_arm"], "parallel_arm_invalid"),
            stage=_wire_string(raw["stage"], "stage_invalid"),
            disposition=_disposition(raw["disposition"]),
            reason=_wire_string(raw["reason"], "reason_invalid"),
            resolved_concurrency=_decode_slot(raw.get("resolved_concurrency", JsonNull.NULL), lambda item: _req_int(item, "resolved_concurrency_invalid")),
            equivalent_cell_id=_decode_slot(raw.get("equivalent_cell_id", JsonNull.NULL), lambda item: _wire_string(item, "equivalent_cell_id_invalid")),
        )


@dataclass(frozen=True, slots=True)
class MatrixOperatorCoverage:
    """Evaluated operator occurrence without an executable acquisition case."""

    cell_id: str
    op_id: str
    family: str
    recipe: str
    occurrence_count: int
    duration_us: float
    reason: str

    def to_dict(self) -> JsonObject:
        return {
            "cell_id": self.cell_id,
            "op_id": self.op_id,
            "family": self.family,
            "recipe": self.recipe,
            "occurrence_count": self.occurrence_count,
            "duration_us": self.duration_us,
            "reason": self.reason,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> MatrixOperatorCoverage:
        return cls(
            cell_id=_wire_string(raw["cell_id"], "cell_id_invalid"),
            op_id=_wire_string(raw["op_id"], "op_id_invalid"),
            family=_wire_string(raw["family"], "family_invalid"),
            recipe=_wire_string(raw["recipe"], "recipe_invalid"),
            occurrence_count=_req_int(raw["occurrence_count"], "occurrence_count_invalid"),
            duration_us=_req_float(raw["duration_us"], "duration_us_invalid"),
            reason=_wire_string(raw["reason"], "reason_invalid"),
        )


@dataclass(frozen=True, slots=True)
class OperatorMatrixManifest:
    """Outward-facing ``mindie-sim.operator-matrix/1`` deliverable manifest."""

    spec: MatrixSpec
    nominal_specs: Mapping[str, HardwareNominalSpec]
    cliffs: tuple[SeqCliffPoint, ...]
    hbm_receipts: tuple[HbmAdmissibilityReceipt, ...]
    rows: tuple[OperatorMatrixRow, ...]
    step_summaries: tuple[StepSummary, ...]
    reverse_index: Mapping[str, tuple[ReverseIndexEntry, ...]]
    canonical_keys: Mapping[str, CanonicalKernelKey] = field(default_factory=lambda: MappingProxyType({}))
    plan_sha256: Slot[str] = EMPTY_SLOT
    campaign_id: Slot[str] = EMPTY_SLOT
    env_fingerprint_id: Slot[str] = EMPTY_SLOT
    schema: Literal["mindie-sim.operator-matrix/1"] = OPERATOR_MATRIX_SCHEMA
    cell_dispositions: tuple[MatrixCellDisposition, ...] = ()

    @property
    def operator_coverage(self) -> tuple[MatrixOperatorCoverage, ...]:
        return tuple(op for step in self.step_summaries for op in step.operator_coverage)

    @classmethod
    def create(
        cls,
        spec: MatrixSpec,
        nominal_specs: Mapping[str, HardwareNominalSpec],
        cliffs: tuple[SeqCliffPoint, ...],
        hbm_receipts: tuple[HbmAdmissibilityReceipt, ...],
        rows: tuple[OperatorMatrixRow, ...],
        step_summaries: tuple[StepSummary, ...],
        reverse_index: Mapping[str, tuple[ReverseIndexEntry, ...]],
        canonical_keys: Mapping[str, CanonicalKernelKey] = _EMPTY_MAPPING,
        plan_sha256: Slot[str] = EMPTY_SLOT,
        campaign_id: Slot[str] = EMPTY_SLOT,
        env_fingerprint_id: Slot[str] = EMPTY_SLOT,
        schema: Literal['mindie-sim.operator-matrix/1'] = OPERATOR_MATRIX_SCHEMA,
        cell_dispositions: tuple[MatrixCellDisposition, ...] = (),
    ) -> OperatorMatrixManifest:
        if schema != OPERATOR_MATRIX_SCHEMA:
            raise ModelingError(f"operator_matrix_schema_invalid:{schema!r}")
        if not isinstance(spec, MatrixSpec):
            raise ModelingError("operator_matrix_spec_invalid")
        nom = {str(k): v for k, v in sorted(nominal_specs.items())}
        for v in nom.values():
            if not isinstance(v, HardwareNominalSpec):
                raise ModelingError("operator_matrix_nominal_spec_invalid")
        nominal_specs = MappingProxyType(nom)
        cliffs = tuple(cliffs)
        hbm_receipts = tuple(hbm_receipts)
        rows = tuple(rows)
        step_summaries = tuple(step_summaries)
        rev = {str(k): tuple(v) for k, v in sorted(reverse_index.items())}
        reverse_index = MappingProxyType(rev)
        ckeys = {
            str(k): v
            for k, v in sorted(canonical_keys.items())
        }
        canonical_keys = MappingProxyType(ckeys)
        if plan_sha256.present:
            plan_sha256 = _validate_slot(plan_sha256, lambda value: _validate_sha256_hex(value, "operator_matrix_plan_sha256_invalid"))
        return cls(
            spec=spec,
            nominal_specs=nominal_specs,
            cliffs=cliffs,
            hbm_receipts=hbm_receipts,
            rows=rows,
            step_summaries=step_summaries,
            reverse_index=reverse_index,
            canonical_keys=canonical_keys,
            plan_sha256=plan_sha256,
            campaign_id=campaign_id,
            env_fingerprint_id=env_fingerprint_id,
            schema=schema,
            cell_dispositions=cell_dispositions,
        )

    def to_dict(self) -> JsonObject:
        return {
            "schema": self.schema,
            "spec": self.spec.to_dict(),
            "nominal_specs": {k: v.to_dict() for k, v in sorted(self.nominal_specs.items())},
            "cliffs": [c.to_dict() for c in self.cliffs],
            "hbm_receipts": [r.to_dict() for r in self.hbm_receipts],
            "rows": [r.to_dict() for r in self.rows],
            "step_summaries": [s.to_dict() for s in self.step_summaries],
            "cell_dispositions": [c.to_dict() for c in self.cell_dispositions],
            "operator_coverage": [op.to_dict() for op in self.operator_coverage],
            "reverse_index": {
                cid: [e.to_dict() for e in entries]
                for cid, entries in sorted(self.reverse_index.items())
            },
            "canonical_keys": {
                cid: ck.to_canonical_dict()
                for cid, ck in sorted(self.canonical_keys.items())
            },
            "plan_sha256": _slot_json(self.plan_sha256),
            "campaign_id": _slot_json(self.campaign_id),
            "env_fingerprint_id": _slot_json(self.env_fingerprint_id),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, BenchJson]) -> OperatorMatrixManifest:
        """Deserialize a cold ``OperatorMatrixManifest`` preserving exact ``canonical_keys``."""
        if not isinstance(raw, Mapping):
            raise ModelingError("operator_matrix_manifest_requires_mapping")
        schema = raw.get("schema", OPERATOR_MATRIX_SCHEMA)
        if schema != OPERATOR_MATRIX_SCHEMA:
            raise ModelingError(f"operator_matrix_schema_invalid:{schema!r}")
        return cls.create(
            spec=MatrixSpec.from_mapping(_wire_mapping(raw["spec"], "operator_matrix_spec_invalid")),
            nominal_specs={
                str(key): HardwareNominalSpec.from_mapping(_wire_mapping(spec, "nominal_spec_invalid"))
                for key, spec in _wire_mapping(raw.get("nominal_specs", {}), "nominal_specs_invalid").items()
            },
            cliffs=tuple(SeqCliffPoint.from_mapping(row) for row in _wire_rows(raw.get("cliffs", ()), "cliffs_invalid")),
            hbm_receipts=tuple(
                HbmAdmissibilityReceipt.from_mapping(row)
                for row in _wire_rows(raw.get("hbm_receipts", ()), "hbm_receipts_invalid")
            ),
            rows=tuple(OperatorMatrixRow.from_mapping(row) for row in _wire_rows(raw.get("rows", ()), "rows_invalid")),
            step_summaries=tuple(
                StepSummary.from_mapping(row)
                for row in _wire_rows(raw.get("step_summaries", ()), "step_summaries_invalid")
            ),
            cell_dispositions=tuple(
                MatrixCellDisposition.from_mapping(row)
                for row in _wire_rows(raw.get("cell_dispositions", ()), "cell_dispositions_invalid")
            ),
            reverse_index={
                str(cid): tuple(ReverseIndexEntry.from_mapping(row) for row in _wire_rows(entries, "reverse_index_entries_invalid"))
                for cid, entries in _wire_mapping(raw.get("reverse_index", {}), "reverse_index_invalid").items()
            },
            canonical_keys={
                str(cid): CanonicalKernelKey.from_mapping(_wire_mapping(key, "canonical_key_invalid"))
                for cid, key in _wire_mapping(raw.get("canonical_keys", {}), "canonical_keys_invalid").items()
            },
            plan_sha256=_decode_slot(raw.get("plan_sha256", JsonNull.NULL), lambda item: _wire_string(item, "plan_sha256_invalid")),
            campaign_id=_decode_slot(raw.get("campaign_id", JsonNull.NULL), lambda item: _wire_string(item, "campaign_id_invalid")),
            env_fingerprint_id=_decode_slot(raw.get("env_fingerprint_id", JsonNull.NULL), lambda item: _wire_string(item, "env_fingerprint_id_invalid")),
        )
