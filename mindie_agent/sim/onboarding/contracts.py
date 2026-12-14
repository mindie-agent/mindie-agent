# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Define ISA-specific cliff plans and certify timing, provenance, and Lean lower bounds."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.backends.ascend import ResolvedSkuProfile as ResolvedSkuProfile
from mindie_agent.sim.catalog.context_parallel import validate_cp_geometry
from mindie_agent.sim.feature_mechanisms import read_stack_manifest
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.ceiling_ir import (
    DagEdge,
    DualBoundCertificate,
    EventDagSpec,
    FarkasCertificate,
)
from mindie_agent.sim.ir.total_values import JsonNull, Slot
from mindie_agent.sim.modeling import ResourceChoiceProgram, check_bound_certificate
from mindie_agent.sim.observations import multilevel
from mindie_agent.sim.observations.acquisition import (
    sanitize_public_warning as sanitize_public_warning,
)
from mindie_agent.sim.observations.multilevel import (
    SHA256_HEX_LENGTH,
    FrozenFitManifest,
    FrozenFitParameter,
)
from mindie_agent.sim.schema import defaults
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.json_wire import PlainJsonValue
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import STACK_HOOKS

from .scoped_profiles import resolve_sku_profile

if TYPE_CHECKING:
    from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
    from mindie_agent.sim.ir.feature_plan import SubgraphRegion

# Keep Python wire documents intact when hashing, including tuples and explicit nulls.
_DocumentValue: typing.TypeAlias = (None | JsonNull | bool | int | float | str | Sequence["_DocumentValue"] | Mapping[str, "_DocumentValue"])
_Document: typing.TypeAlias = Mapping[str, _DocumentValue]
_DocumentDict: typing.TypeAlias = dict[str, _DocumentValue]

CONTEXT_MAX_TOKENS = defaults.CONTEXT_MAX_TOKENS
CONTEXT_MIN_TOKENS = defaults.CONTEXT_MIN_TOKENS
DEFAULT_CLEANUP_GRACE_S = defaults.DEFAULT_CLEANUP_GRACE_S
DEFAULT_FABRIC_BUDGET_S = defaults.DEFAULT_FABRIC_BUDGET_S
DEFAULT_HELDOUT_APE_THRESHOLD_PCT = defaults.DEFAULT_HELDOUT_APE_THRESHOLD_PCT
DEFAULT_L0_BUDGET_S = defaults.DEFAULT_L0_BUDGET_S
DEFAULT_PROBE_TIMEOUT_S = defaults.DEFAULT_PROBE_TIMEOUT_S

SKU_ONBOARDING_RECEIPT_SCHEMA = "mindie-sim.sku-onboarding-receipt/1"
OPERATOR_ONBOARDING_RECEIPT_SCHEMA = "mindie-sim.operator-onboarding-receipt/1"
CLIFF_PLAN_SCHEMA = "mindie-sim.cliff-bench-plan/2"
SOC_PROBE_SCHEMA = "mindie-sim.soc-probe/1"
ONBOARDING_CAPTURE_SCHEMA = "mindie-sim.onboarding-capture/1"
TRAIN_OBSERVATION_MANIFEST_SCHEMA = "mindie-sim.train-observation-manifest/1"
OBSERVATION_STACK_PACKAGE = STACK_HOOKS.get().default_stack_id.replace("-", "_")
OBSERVATION_REVISION_FIELD = f"{OBSERVATION_STACK_PACKAGE}_revision"
VALID_CLOCK_OPERATORS: tuple[str, ...] = ("busy_union", "elapsed_span")
DEFAULT_CLOCK_OPERATOR = "elapsed_span"
STANDARD_LEVEL_BOUNDARY_KINDS: Mapping[str, str] = {"L1": "device_kernel", "L2": "fx_region", "L3": "model_step"}
FORBIDDEN_CALLER_PREDICTION_KEYS: frozenset[str] = frozenset({"predicted_ns", "predicted_ms", "predicted_us", "predicted_s", "predicted_duration"})

ARCH_PRESET_22, ARCH_PRESET_35 = "npu_arch_2201", "npu_arch_3510"
DEFAULT_PHYSICAL_ATOL_NS = 2000
ANCHOR_CONTEXT_GRID: tuple[int, ...] = (512, 2048, 8192, 32768, 131072, 262144, 409600)
OFF_GRID_CLIFF_HELDOUT_GRID: tuple[int, ...] = (768, 2049, 4097, 24576, 98304, 200000, 350000, 400000)
DEFAULT_SPARSE_TOPK = 2048
LIGHTNING_TOPK_ABOVE_THRESHOLD, LIGHTNING_TOPK_DIVISOR, LIGHTNING_TOPK_MAX_VALUE = 2048, 1024, 8192
QLI_SMALL_M_TOPK_THRESHOLD = 64
DEFAULT_TILE_DIM = 128
COLD_RING_L2_MULTIPLIER = 3
PERCENT_SCALE = 100.0
NS_PER_MS = 1_000_000
MIB_BYTES = 1024 * 1024
GIB_BYTES = 1024 * 1024 * 1024
MAX_READ_JSON_BYTES = 50 * MIB_BYTES
DISPLAY_ROUND_DIGITS = 4
HEX_COMMIT_LEN = 40
SHORT_DIGEST_LEN = 16
DEFAULT_SSH_CONNECT_TIMEOUT_S, DEFAULT_GATE_SUBPROCESS_TIMEOUT_S = 8, 120
DEFAULT_OUTER_TIMEOUT_S = DEFAULT_L0_BUDGET_S + DEFAULT_FABRIC_BUDGET_S + DEFAULT_CLEANUP_GRACE_S
DEFAULT_TILING_BATCH_AXIS: tuple[int, ...] = (1, 16, 64, 128)
DEFAULT_TILING_QUERY_AXIS: tuple[int, ...] = (1, 2, 4, 8, 2048, 8192)
_CROSS_DECODE_PAIRS: tuple[tuple[int, int], ...] = ((16, 4097), (64, 24576), (128, 98304))
_CROSS_MTP_PAIRS: tuple[tuple[int, int], ...] = ((2, 2049), (4, 24576), (8, 98304))
_CROSS_CHUNK_PAIRS: tuple[tuple[int, int], ...] = ((2048, 98304), (8192, 200000))
_CROSS_PARALLEL_SPECS: tuple[tuple[str, int], ...] = (("tp2_pcp2_dcp2", 200000), ("tp2_pcp2_dcp4", 400000))
_SPARSE_INDEXER_FAMILIES = frozenset({"sparse_indexer", "lightning_indexer", "indexer"})
_LIGHTNING_V1_ALIASES = frozenset({"npu_lightning_indexer", "lightning_indexer"})
_BF16_INDEXER_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16"})
_QUANT_INDEXER_DTYPES = frozenset({"int8", "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "mxfp4"})
_AIV_OPERATOR_FAMILIES = frozenset({"rmsnorm", "rms_norm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant", "layernorm", "layer_norm", "swiglu", "silu", "gelu", "rotary", "elementwise", "quantize", "dynamic_quant", "dynamic_mx_quant", "cast", "softmax", "topk", "attention_merge", "kv_compress_epilog", "dcp_query_pack", "dcp_output_pack", "routing", "moe_init_routing"})
_ATTENTION_CLIFF_FAMILIES = frozenset({"attention", "paged_mla", "mla", "flash_attention"})
_GQA_BACKEND_KINDS = frozenset({"gqa", "mha", "mqa"})
_CORE_COORD_KEYS: tuple[str, ...] = ("context_len", "tokens", "batch_size", "query_tokens", "topk", "batch_x_kv_heads")
_IPV4_QUAD_RE = re.compile(r"(?<!\d)\d{1,3}(?:[._-]\d{1,3}){3}(?!\d)")
_SAFE_SOC_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,63}$")
_EMAIL_OR_USER_HOST_RE = re.compile(r"(?:^|[\s\"'(<:,=])[A-Za-z_][A-Za-z0-9._%+-]*@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?=$|[\s\"')>,;])"
    r"|[A-Za-z_][A-Za-z0-9._-]*@(?:\d{1,3}\.){3}\d{1,3}")
_HOME_ENV_RE = re.compile(r"\$\{?HOME\}?")
_TOPO_TOKEN_RE = re.compile(r"(tp|pp|dp|ep|pcp|dcp)(\d+)")
_VIOLATION_COUNT_RE = re.compile(r"(?:violations|findings):\s*(\d+)")
_OPAQUE_HEX_LEN = 12
_OPAQUE_ALIAS_RE = re.compile(r"^ep-[0-9a-f]{12}$")
_OPAQUE_CAMPAIGN_RE = re.compile(r"^camp-[0-9a-f]{12}$")
_OPAQUE_RUN_RE = re.compile(r"^run-[0-9a-f]{12}$")
_OPAQUE_LEASE_RE = re.compile(r"^lease-[0-9a-f]{16}$")
_SAFE_HEX_CAPTURE_NAME_RE = re.compile(r"^[0-9a-f]{64}(?:\.jsonl?)?$")
_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_DIAGNOSE_ESCALATED_EXIT = 1
_PREVIEW_LINES = 8
_MIN_REVISION_PREFIX_LEN = 8
_PREVIEW_CHAR_LIMIT = 320
_TIMING_TRIPLE_LEN, _TIMING_QUAD_LEN = 3, 4
_LINEAGE_EDGE_PAIR_LEN = 2
_MAX_MISSING_CASES_IN_MSG = 8
if sys.platform == "win32":
    _SUBPROCESS_NO_WINDOW = subprocess.CREATE_NO_WINDOW
else:
    _SUBPROCESS_NO_WINDOW = 0

class _WindowKwargs(typing.TypedDict, total=False):
    creationflags: int
_ONBOARDING_FAMILY_DEFAULTS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "attention": ("attention", "latent_attention0"),
    "indexer": ("indexer", "lightning_indexer"),
    "sparse_indexer": ("indexer", "lightning_indexer"),
    "lightning_indexer": ("indexer", "lightning_indexer"),
    "rmsnorm": ("rmsnorm", "rmsnorm"),
    "add_rmsnorm": ("add_rmsnorm", "add_rmsnorm"),
    "layernorm": ("layernorm", "layernorm"),
    "swiglu": ("swiglu", "swiglu"),
    "rotary": ("elementwise", "rotary"),
    "gemm": ("gemm", "linear"),
    "matmul": ("gemm", "linear"),
    "linear": ("gemm", "linear"),
    "grouped_gemm": ("grouped_gemm", "grouped_matmul"),
    "routing": ("moe_init_routing", "moe_init_routing_v3"),
    "moe_init_routing": ("moe_init_routing", "moe_init_routing_v3"),
    "kv_compress_epilog": ("kv_compress_epilog", "kv_store"),
    "attention_merge": ("attention_merge", "dcp_lse_merge"),
    "dcp_allgather": ("dcp_allgather", "dcp_allgather"),
    "allgather": ("allgather", "allgather"),
    "allreduce": ("allreduce", "allreduce"),
    "alltoall": ("alltoall", "alltoall"),
    "reduce_scatter": ("reduce_scatter", "reduce_scatter"),
    "dcp_query_pack": ("elementwise", "dcp_query_pack"),
    "dcp_output_pack": ("elementwise", "dcp_output_pack"),
})

_BUILDER_REGISTRY_ABI_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "absorbed_mla": (cann_symbols.FusedInferAttentionScore,),
    "lightning_indexer": (cann_symbols.LightningIndexer, cann_symbols.QuantLightningIndexerV2),
    "rms_norm": ("torch_npu.npu_rms_norm",),
    "add_rms_norm": ("torch_npu.npu_add_rms_norm", "AddRmsNormBias"),
    "layer_norm": ("_layer_norm_fwd_1pass_kernel_npu",),
    "swiglu": (cann_symbols.SwiGlu,),
    "rotary_embedding": ("torch_npu.npu_rotary_mul",),
    "matmul": (cann_symbols.Matmul,),
    "grouped_matmul": (cann_symbols.GroupedMatmul,),
    "moe_init_routing": ("torch_npu.npu_moe_init_routing_v2",),
    "kv_compress_epilog": (cann_symbols.KvRmsNormRopeCacheV2,),
    "dcp_lse_attention_merge": (cann_symbols.RingAttentionUpdateV2,),
    "all_gather": ("hcom_allGather",),
    "all_reduce": ("hcom_allReduce",),
    "all_to_all": ("hcom_alltoall", "hcom_alltoallv"),
    "all_to_all_v": ("hcom_alltoallv", "hcom_alltoall"),
    "reduce_scatter": ("hcom_reduceScatter",),
    "dcp_query_pack": ("_q_gather_prep_head_major_kernel",),
    "dcp_output_pack": ("_pack_dcp_output_lse_kernel", "_pack_dcp_output_lse_batched_kernel"),
})


def is_onboarding_family(family: str) -> bool:
    """Return True when ``family`` has a canonical onboarding builder/ABI mapping."""
    return str(family or "").strip() in _ONBOARDING_FAMILY_DEFAULTS


def resolve_onboarding_builder_and_abi(
    arch: str,
    family: str,
    recipe: str = "",
    *,
    prefer_quant_indexer: bool = False,
) -> tuple[str, str, str, str]:
    """Resolve ``(pfam, prec, builder, probed_abi_symbol)`` via canonical builder + ProbedAbiRegistry."""
    from mindie_agent.sim.export.matrix_projection import resolve_builder_strict

    fam_key = str(family or "").strip()
    if fam_key in _ONBOARDING_FAMILY_DEFAULTS:
        pfam, default_rec = _ONBOARDING_FAMILY_DEFAULTS[fam_key]
    else:
        # Direct leaf requests are resolved by the strict builder registry below.
        pfam, default_rec = fam_key, recipe.strip() or fam_key
    prec = str(recipe or "").strip() or default_rec
    resolve_rec = "all_to_all" if (fam_key == "alltoall" and prec == "alltoall") else prec
    builder, upstream_abi = resolve_builder_strict(pfam, resolve_rec, "", ())
    cands = _BUILDER_REGISTRY_ABI_IDS.get(builder)
    if cands is None:
        cands = (upstream_abi,)
    if builder == "lightning_indexer" and prefer_quant_indexer:
        cands = (cann_symbols.QuantLightningIndexerV2, cann_symbols.LightningIndexer)
    reg = resolve_abi_registry()
    for abi_id in cands:
        hits = reg.lookup(abi_id, arch, available_only=True)
        if hits:
            return pfam, default_rec, builder, str(hits[0].symbol_or_kernel)
    raise UnmodeledCapabilityError(
        capability="profiler_abi",
        entry=f"{arch}:{fam_key}",
        code="profiler_abi_unavailable",
        message=f"profiler_abi_unavailable:arch={arch}:family={fam_key}:candidates={list(cands)}",
    )


def _is_list_or_tuple(value: _DocumentValue) -> typing.TypeGuard[Sequence[_DocumentValue]]:
    return isinstance(value, (list, tuple))
def _as_int(value: _DocumentValue | bytes | bytearray | typing.SupportsInt | typing.SupportsIndex) -> int:
    if isinstance(value, (int, float, str, bytes, bytearray, typing.SupportsInt, typing.SupportsIndex)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")

_DECIMAL_INTEGER = re.compile(r"[+-]?(\d(?:_?\d)*)")

def _optional_wire_int(value: _DocumentValue | bytes | bytearray) -> int | None:
    match value:
        case bool():
            return None
        case int():
            return int(value)
        case float():
            return int(value) if not math.isnan(value) else None
        case str() | bytes() | bytearray():
            text = value if isinstance(value, str) else bytes(value).decode("ascii", errors="replace")
            # int() rejects the four ASCII separators that str.strip() recognizes.
            digits = _DECIMAL_INTEGER.fullmatch(text.strip()) if not any(c in text for c in "\x1c\x1d\x1e\x1f") else None
            limit = sys.get_int_max_str_digits()
            if digits is not None:
                numeral: str = digits[1]
                if not limit or len(numeral) - numeral.count("_") <= limit:
                    return int(value)
    return None
def _as_float(value: _DocumentValue | typing.SupportsFloat | typing.SupportsIndex) -> float:
    if isinstance(value, (int, float, str, bytes, bytearray, typing.SupportsFloat, typing.SupportsIndex)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")
def _wire_items(value: _DocumentValue | Iterable[_DocumentValue]) -> Iterable[_DocumentValue]:
    if isinstance(value, Iterable):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")
def _document(value: _DocumentValue) -> _Document:
    if isinstance(value, Mapping):
        return value
    raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")
def _copy_document(value: _DocumentValue) -> _DocumentDict:
    if isinstance(value, Mapping):
        return dict(value)
    pairs: list[tuple[str, _DocumentValue]] = []
    for index, item in enumerate(_wire_items(value)):
        if not isinstance(item, (Mapping, Sequence)):
            raise TypeError(f"cannot convert dictionary update sequence element #{index} to a sequence")
        pair = tuple(item)
        if len(pair) != 2:
            raise ValueError(f"dictionary update sequence element #{index} has length {len(pair)}; 2 is required")
        key, element = pair
        if not isinstance(key, str):
            raise TypeError("onboarding document keys must be strings")
        pairs.append((key, element))
    return dict(pairs)
def _wire_field(value: _DocumentValue, key: str) -> _DocumentValue:
    match value:
        case Mapping():
            return value[key]
        case str():
            raise TypeError("string indices must be integers, not 'str'")
        case Sequence():
            raise TypeError(f"{type(value).__name__} indices must be integers or slices, not str")
    raise TypeError(f"'{type(value).__name__}' object is not subscriptable")
def _dataclass_document(value: SiliconProfileConflict | SocProbeRecord | CliffPointSpec | LeanBoundCheckRow | FrozenFitManifest | SubgraphRegion) -> _DocumentDict:
    document: _DocumentDict = asdict(value)
    return document
def _compact_invocation(abi: AbiInvocationSpec) -> _DocumentDict:
    document: _DocumentDict = abi.to_compact_dict()
    return document
def _json_loads(text: str) -> PlainJsonValue:
    value: PlainJsonValue = json.loads(text)
    return value

def subprocess_window_kwargs() -> _WindowKwargs:
    return {"creationflags": _SUBPROCESS_NO_WINDOW} if _SUBPROCESS_NO_WINDOW else {}
def canonical_json_bytes(payload: _DocumentValue) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
def _opaque_tag(raw: str, prefix: str, pattern: re.Pattern[str], fallback: str) -> str:
    text = (raw or "").strip()
    return text or fallback if not text or pattern.fullmatch(text) else f"{prefix}-{sha256_bytes(text.encode())[:_OPAQUE_HEX_LEN]}"
def sanitize_public_alias(raw: str, fallback: str = "local") -> str:
    return _opaque_tag(raw, "ep", _OPAQUE_ALIAS_RE, fallback)
def sanitize_public_campaign_id(raw: str, fallback: str = "camp-default") -> str:
    return _opaque_tag(raw, "camp", _OPAQUE_CAMPAIGN_RE, fallback)
def sanitize_public_run_id(raw: str, fallback: str = "run-000000000000") -> str:
    return _opaque_tag(raw, "run", _OPAQUE_RUN_RE, fallback)

def sanitize_public_capture_uri(raw: str, *, raw_sha256: str = "", default_prefix: str = "capture://onboarding") -> str:
    text = str(raw or "").strip()
    if text:
        clean = multilevel.sanitize_capture_uri(text)
        if clean.startswith("capture://"):
            parts = [p for p in clean[len("capture://"):].strip("/").split("/") if p]
            if len(parts) == 2 and parts[0] in {"train", "heldout", "onboarding", "soc-probe", "l0"} and _SAFE_HEX_CAPTURE_NAME_RE.fullmatch(parts[1]):
                return f"capture://{parts[0]}/{parts[1]}"
    dig = str(raw_sha256 or "").strip().lower()
    tail = f"{dig}.json" if len(dig) == SHA256_HEX_LENGTH else f"{sha256_bytes((text or 'cap').encode())[:SHORT_DIGEST_LEN]}.json"
    return f"{default_prefix.rstrip('/')}/{tail}"
def build_capture_uri(namespace: str, payload: bytes) -> str:
    ns = re.sub(r"[^a-z0-9._/-]+", "-", (namespace or "onboarding").strip().lower()).strip("-/") or "onboarding"
    return multilevel.sanitize_capture_uri(f"capture://{ns}/{sha256_bytes(payload)}")

def sanitize_lease_for_receipt(lease: _Document | None) -> _DocumentDict:
    if not isinstance(lease, Mapping):
        return {}
    out: _DocumentDict = {"lease_mode": str(lease["lease_mode"])} if lease.get("lease_mode") is not None else {}
    raw_id = str(lease.get("lease_id") or lease.get("lease_digest") or "").strip()
    if raw_id:
        out["lease_digest"] = raw_id if _OPAQUE_LEASE_RE.fullmatch(raw_id) else f"lease-{sha256_bytes(raw_id.encode())[:SHORT_DIGEST_LEN]}"
    for field in ("fence_token", "ttl_seconds"):
        if (value := lease.get(field)) is not None and not isinstance(value, bool):
            out[field] = _as_int(value)
    if _is_list_or_tuple(devices := lease.get("devices")):
        out["device_count"] = len(devices)
    elif lease.get("device_count") is not None and not isinstance(lease["device_count"], bool):
        out["device_count"] = _as_int(lease["device_count"])
    if bool(lease.get("receipt_unconfirmed")):
        out["receipt_unconfirmed"] = True
    if lease.get("receipt_warning"):
        out["receipt_warning"] = sanitize_public_warning(str(lease["receipt_warning"]))
    return out

def collect_receipt_warnings(*records: _Document | None) -> tuple[bool, str]:
    unconfirmed, warnings = False, []
    for rec in records:
        if isinstance(rec, Mapping):
            unconfirmed = unconfirmed or bool(rec.get("receipt_unconfirmed"))
            msg = sanitize_public_warning(str(rec.get("receipt_warning") or ""))
            if msg and msg not in warnings:
                warnings.append(msg)
    return unconfirmed, "; ".join(warnings)
def _finish_report(report: _DocumentDict, lease: _Document, field: str, output: str | Path | None) -> _DocumentDict:
    unconfirmed, warning = collect_receipt_warnings(lease)
    if unconfirmed or warning:
        report["receipt_unconfirmed"], report["receipt_warning"] = unconfirmed, warning
    assert_sanitized_payload(report, field_name=field)
    if output is not None:
        write_atomic_json(output, report)
    return report

def assert_sanitized_payload(payload: _DocumentValue, *, field_name: str = "payload") -> None:
    if isinstance(payload, str):
        multilevel.validate_provenance_text(payload, field_name=field_name)
        for rx, code in ((_IPV4_QUAD_RE, "private_ipv4_rejected"), (_EMAIL_OR_USER_HOST_RE, "private_user_host_rejected"), (_HOME_ENV_RE, "private_home_env_rejected")):
            _require(not rx.search(payload), f"{code}:{field_name}")
    elif isinstance(payload, Mapping):
        for k, v in payload.items():
            assert_sanitized_payload(v, field_name=f"{field_name}.{k}")
    elif _is_list_or_tuple(payload):
        for i, item in enumerate(payload):
            assert_sanitized_payload(item, field_name=f"{field_name}[{i}]")

def read_bounded_json(path: str | Path) -> PlainJsonValue:
    target = Path(path)
    try:
        _require(not (target.stat().st_size > MAX_READ_JSON_BYTES), f"onboarding_json_exceeds_50_mib:{target.name}")
        raw = target.read_bytes()
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"onboarding_json_read_failed:{target.name}:{exc}") from exc
    _require(not (len(raw) > MAX_READ_JSON_BYTES), f"onboarding_json_exceeds_50_mib:{target.name}")
    try:
        return _json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ModelingError(f"onboarding_json_invalid:{target.name}:{exc}") from exc

def write_atomic_bytes(path: str | Path, data: bytes) -> Path:
    target = Path(path)
    try:
        atomic_write_bytes(target, data)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"onboarding_json_write_failed:{target.name}:{exc}") from exc
    return target

def write_atomic_json(path: str | Path, payload: _DocumentValue) -> Path:
    return write_atomic_bytes(path, (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ModelingError(message)


def _int_at_least(value: _DocumentValue, minimum: int) -> bool:
    return type(value) is int and value >= minimum

@dataclass(frozen=True, slots=True)
class TimeoutBudget:
    """Bounded execution budget enforcing ``outer >= sum(inner) + cleanup_grace``."""

    inner_budgets_s: tuple[tuple[str, int], ...]
    cleanup_grace_s: int = DEFAULT_CLEANUP_GRACE_S
    outer_timeout_s: int = DEFAULT_OUTER_TIMEOUT_S

    def __post_init__(self) -> None:
        _require(bool(self.inner_budgets_s), "timeout_budget_empty_inner")
        for label, budget in self.inner_budgets_s:
            _require(bool(label) and _int_at_least(budget, 1), f"timeout_budget_inner_invalid:{label}:{budget}")
        grace = self.cleanup_grace_s
        _require(_int_at_least(grace, 1), f"timeout_budget_grace_invalid:{grace}")
        minimum = self.total_inner_s + grace
        outer = self.outer_timeout_s
        _require(_int_at_least(outer, minimum), f"timeout_budget_outer_too_small:outer={outer}:min_required={minimum}")
    @property
    def total_inner_s(self) -> int:
        return sum(v for _, v in self.inner_budgets_s)
    def to_dict(self) -> _DocumentDict:
        return {"inner_budgets_s": {k: v for k, v in self.inner_budgets_s}, "cleanup_grace_s": self.cleanup_grace_s, "outer_timeout_s": self.outer_timeout_s}

@dataclass(frozen=True, slots=True)
class SiliconProfileConflict:
    field: str
    silicon_value: _DocumentValue
    profile_value: _DocumentValue
    detail: str

    def to_dict(self) -> _DocumentDict:
        return _dataclass_document(self)

@dataclass(frozen=True, slots=True)
class SocProbeRecord:
    soc_name: str
    arch_preset: str
    architecture: str
    aic_count: int
    aiv_count: int
    hbm_bytes: int
    l2_bytes: int
    ub_bytes: int
    dies_per_package: int
    ranks_per_node: int
    aicore_freq_mhz: int = 0
    l1_bytes: int = 0
    l0a_bytes: int = 0
    l0b_bytes: int = 0
    l0c_bytes: int = 0
    endpoint_alias: str = "local"
    cann_version: str = "unmeasured"
    platform_ini_sha256: str = ""
    capture_uri: str = ""
    fabric_channels: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        _require(bool(_SAFE_SOC_NAME_RE.fullmatch(self.soc_name)), f"soc_name_invalid:{self.soc_name!r}")
        for field, value in (("aic_count", self.aic_count), ("aiv_count", self.aiv_count),
            ("dies_per_package", self.dies_per_package), ("ranks_per_node", self.ranks_per_node),):
            _require(_int_at_least(value, 0), f"soc_probe_field_invalid:{field}:{value}")
    def to_dict(self) -> _DocumentDict:
        return {**_dataclass_document(self), "schema": SOC_PROBE_SCHEMA, "fabric_channels": dict(self.fabric_channels)}

@dataclass(frozen=True, slots=True)
class AbiDivisibilityRule:
    axis: str
    above_threshold: int
    divisor: int
    max_value: int | None = None
    arch_presets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(bool(self.axis) and _int_at_least(self.divisor, 1) and _int_at_least(self.above_threshold, 0),
            f"abi_rule_invalid:{self.axis}:{self.above_threshold}:{self.divisor}",)
        _require(self.max_value is None or _int_at_least(self.max_value, 1), f"abi_rule_max_invalid:{self.axis}:{self.max_value}")
    def applies_to(self, arch_preset: str) -> bool:
        return not self.arch_presets or (bool(arch_preset) and arch_preset in self.arch_presets)
    def check(self, value: int) -> tuple[bool, str]:
        if not _int_at_least(value, 1):
            return False, f"abi_nonpositive_value:{self.axis}={value}"
        if self.max_value is not None and value > self.max_value:
            return False, f"abi_max_violation:{self.axis}={value}:max={self.max_value}"
        if value > self.above_threshold and self.divisor > 1 and (value % self.divisor) != 0:
            return False, f"abi_divisibility_violation:{self.axis}={value}:above={self.above_threshold}:divisor={self.divisor}"
        return True, ""
    def to_dict(self) -> _DocumentDict:
        return {"axis": self.axis, "above_threshold": self.above_threshold, "divisor": self.divisor, "max_value": self.max_value, "arch_presets": list(self.arch_presets)}

def default_topk_abi_rule(*, above_threshold: int = LIGHTNING_TOPK_ABOVE_THRESHOLD, divisor: int = LIGHTNING_TOPK_DIVISOR,
    max_value: int = LIGHTNING_TOPK_MAX_VALUE, arch_presets: tuple[str, ...] = (ARCH_PRESET_22,),) -> AbiDivisibilityRule:
    return AbiDivisibilityRule("topk", above_threshold, divisor, max_value, arch_presets)

@dataclass(frozen=True, slots=True)
class TilingAxes:
    tile_dims: tuple[int, ...] = (DEFAULT_TILE_DIM,)
    core_product_axes: tuple[str, ...] = ("tokens", "batch_x_kv_heads")
    phase_thresholds: tuple[tuple[str, int], ...] = ()
    abi_divisibility: tuple[AbiDivisibilityRule, ...] = ()
    batch_axis: tuple[int, ...] = DEFAULT_TILING_BATCH_AXIS
    query_tokens_axis: tuple[int, ...] = DEFAULT_TILING_QUERY_AXIS
    enforce_topk_le_context_archs: tuple[str, ...] = ()
    core_axis_units: tuple[tuple[str, typing.Literal["aic", "aiv"]], ...] = ()

    def to_dict(self) -> _DocumentDict:
        return {"tile_dims": list(self.tile_dims), "core_product_axes": list(self.core_product_axes),
            "phase_thresholds": dict(self.phase_thresholds), "abi_divisibility": [r.to_dict() for r in self.abi_divisibility],
            "batch_axis": list(self.batch_axis), "query_tokens_axis": list(self.query_tokens_axis),
            "enforce_topk_le_context_archs": list(self.enforce_topk_le_context_archs), "core_axis_units": dict(self.core_axis_units),}

def _uses_lightning_v1(clean: str, *, arch_preset: str, upstream_abi: str, query_dtype: str, cache_dtype: str) -> bool:
    if abi := upstream_abi.strip().lower():
        _, _, _, lightning_v1 = resolve_onboarding_builder_and_abi("A5", "indexer")
        return abi in _LIGHTNING_V1_ALIASES or abi == lightning_v1.lower()
    dtypes = {str(dt or "").strip().lower() for dt in (query_dtype, cache_dtype) if str(dt or "").strip()}
    if dtypes & _QUANT_INDEXER_DTYPES:
        return False
    if (dtypes and dtypes <= _BF16_INDEXER_DTYPES) or clean in {"lightning_indexer", "indexer"}:
        return True
    return clean != "sparse_indexer" or arch_preset != ARCH_PRESET_35

def family_default_tiling_axes(family: str, *, tile_dim: int, arch_preset: str = "", topk_threshold: int | None = None,
    upstream_abi: str = "", query_dtype: str = "", cache_dtype: str = "",) -> TilingAxes:
    clean = str(family or "").strip()
    if clean in _SPARSE_INDEXER_FAMILIES or topk_threshold is not None:
        tk = int(topk_threshold) if topk_threshold is not None else LIGHTNING_TOPK_ABOVE_THRESHOLD
        uses_lightning_v1 = _uses_lightning_v1(clean, arch_preset=arch_preset, upstream_abi=upstream_abi, query_dtype=query_dtype, cache_dtype=cache_dtype)
        rules: tuple[AbiDivisibilityRule, ...] = ((default_topk_abi_rule(divisor=LIGHTNING_TOPK_DIVISOR, arch_presets=()),) if uses_lightning_v1
            else (default_topk_abi_rule(divisor=1, arch_presets=()), default_topk_abi_rule(divisor=LIGHTNING_TOPK_DIVISOR, arch_presets=(ARCH_PRESET_22,))))
        thr: tuple[tuple[str, int], ...] = ((("topk", tk), ("topk", QLI_SMALL_M_TOPK_THRESHOLD))
            if (clean in _SPARSE_INDEXER_FAMILIES and arch_preset == ARCH_PRESET_35 and tk != QLI_SMALL_M_TOPK_THRESHOLD) else (("topk", tk),))
        return TilingAxes(tile_dims=(int(tile_dim),), phase_thresholds=thr, abi_divisibility=rules)
    if clean in _ATTENTION_CLIFF_FAMILIES:
        return TilingAxes(tile_dims=(int(tile_dim),), core_product_axes=("batch_x_kv_heads",))
    return TilingAxes(tile_dims=(int(tile_dim),))

def validate_abi(point: _Document, axes: TilingAxes, *, arch_preset: str = "") -> tuple[bool, str]:
    axis_name = str(point.get("axis") or "").strip()
    resolved: dict[str, int] = {}
    if axis_name and point.get("value") is not None:
        value = point["value"]
        if type(value) is not int:
            return False, f"abi_type_violation:{axis_name}={value!r}"
        resolved[axis_name] = value
    coordinate_keys: dict[str, None] = dict.fromkeys((*_CORE_COORD_KEYS, *(r.axis for r in axes.abi_divisibility)))
    for key in coordinate_keys:
        if key not in point or (value := point[key]) is None:
            continue
        if type(value) is not int:
            return False, f"abi_type_violation:{key}={value!r}"
        resolved[key] = value
    for rule in axes.abi_divisibility:
        if rule.applies_to(arch_preset) and rule.axis in resolved:
            ok, reason = rule.check(resolved[rule.axis])
            if not ok:
                return False, reason
    if arch_preset and arch_preset in axes.enforce_topk_le_context_archs and "topk" in resolved and "context_len" in resolved and resolved["topk"] > resolved["context_len"]:
        return False, f"abi_topk_exceeds_context:topk={resolved['topk']}>context={resolved['context_len']}"
    return True, ""

@dataclass(frozen=True, slots=True)
class CliffPointSpec:
    point_id: str
    split: typing.Literal["train", "heldout", "abi_rejection"]
    axis: str
    value: int
    regime_tag: str
    rationale: str
    batch_size: int = 1
    query_tokens: int = 1
    topk: int | None = None
    parallel_topology: str = "tp1"
    clock_operator: str = DEFAULT_CLOCK_OPERATOR
    abi_expected_error: str = ""

    def to_dict(self) -> _DocumentDict:
        return _dataclass_document(self)

@dataclass(frozen=True, slots=True)
class OperatorCliffParameters:
    operator_id: str
    family: str
    tile_dim: int
    core_count: int
    l2_bytes: int
    bytes_per_token: int = 0
    topk_threshold: int | None = None
    context_min: int = CONTEXT_MIN_TOKENS
    context_max: int = CONTEXT_MAX_TOKENS
    tiling_axes: TilingAxes | None = None
    vector_core_count: int | None = None
    local_kv_heads: int = 1

@dataclass(frozen=True, slots=True)
class CliffBenchPlan:
    target_id: str
    sku: str
    train_lineage_root: str
    heldout_lineage_root: str
    train_points: tuple[CliffPointSpec, ...]
    heldout_points: tuple[CliffPointSpec, ...]
    plan_sha256: str
    abi_rejection_points: tuple[CliffPointSpec, ...] = ()
    arch_preset: str = ""
    tiling_axes: TilingAxes | None = None
    family: str = ""
    campaign_id: str = ""

    def to_dict(self) -> _DocumentDict:
        return {"schema": CLIFF_PLAN_SCHEMA, "target_id": self.target_id, "sku": self.sku, "family": self.family, "campaign_id": self.campaign_id,
            "arch_preset": self.arch_preset, "tiling_axes": self.tiling_axes.to_dict() if self.tiling_axes is not None else None,
            "train_lineage_root": self.train_lineage_root, "heldout_lineage_root": self.heldout_lineage_root,
            "train_points": [p.to_dict() for p in self.train_points], "heldout_points": [p.to_dict() for p in self.heldout_points],
            "abi_rejection_points": [p.to_dict() for p in self.abi_rejection_points], "plan_sha256": self.plan_sha256,}

def validate_parallel_topology(topo: str, *, backend_kind: str = "") -> int:
    text = str(topo or "tp1").strip().lower()
    tokens: list[tuple[str, str]] = _TOPO_TOKEN_RE.findall(text)
    _require(not (not tokens or "_".join(f"{k}{v}" for k, v in tokens) != text), f"parallel_topology_invalid:{topo}")
    axes = {k: int(v) for k, v in tokens}
    _require(len(axes) == len(tokens), f"parallel_topology_duplicate_axis:{topo}")
    _require(all(value >= 1 for value in axes.values()), f"parallel_topology_nonpositive:{topo}")
    tp, dp, pp, ep, pcp, dcp = (axes.get(k, 1) for k in ("tp", "dp", "pp", "ep", "pcp", "dcp"))
    _require(not (dcp > 1 and pcp == 1 and (tp % dcp != 0)), f"dcp_tp_domain_invalid:dcp={dcp}:tp={tp}:{topo}")
    _require(not (dcp > 1 and pcp > 1 and (dcp % pcp != 0)), f"dcp_pcp_domain_invalid:dcp={dcp}:pcp={pcp}:{topo}")
    _require(not (dcp > 1 and dcp > tp * pcp), f"parallel_topology_invalid:{topo}")
    spec = ParallelSpec(dp=dp, tp=tp, ep=ep, pp=pp, cp=Slot.of(dcp), dcp=Slot.of(dcp), pcp=pcp)
    spec.validate_expert_placement()
    validate_cp_geometry(spec)
    if dcp > 1 and pcp > 1:
        allowed = {pcp} if str(backend_kind or "").strip().lower() in _GQA_BACKEND_KINDS else {pcp, tp * pcp}
        if dcp not in allowed:
            raise ModelingError(f"dcp_pcp_backend_domain_invalid:dcp={dcp}:pcp={pcp}:tp={tp}:allowed={sorted(allowed)}:{topo}")
    return spec.world_size

def required_ranks_for_plan(plan_doc: _Document) -> int:
    points = (point for split in ("train_points", "heldout_points", "abi_rejection_points")
              for point in _wire_items(plan_doc.get(split) or ()) if isinstance(point, Mapping))
    return max((validate_parallel_topology(str(point.get("parallel_topology") or "tp1")) for point in points), default=1)
def _resolve_plan_arch_preset(sku: str, arch_preset: str, profile_override: ResolvedSkuProfile | None) -> str:
    if arch_preset.strip():
        return arch_preset.strip()
    prof = resolve_sku_profile(sku, profile_override)
    if prof is None:
        raise ModelingError(f"unknown_sku_profile:{sku}")
    dev = _document(prof.declaration["device"])
    preset = _document(dev["compute_arch"])["preset"]
    if not isinstance(preset, str) or not preset:
        raise ModelingError(f"sku_profile_missing_arch_preset:{sku}")
    return preset
def _cliff_plan_digest(doc: _Document) -> str:
    return sha256_bytes(canonical_json_bytes({key: value for key, value in doc.items() if key != "plan_sha256"}))

def verify_cliff_plan_integrity(plan_doc: _Document) -> str:
    _require(plan_doc.get("schema") == CLIFF_PLAN_SCHEMA, f"cliff_plan_schema_unknown:{plan_doc.get('schema')}")
    expected = str(plan_doc.get("plan_sha256") or "").strip().lower()
    actual = _cliff_plan_digest(plan_doc)
    _require(expected == actual, f"cliff_plan_sha256_tampered:expected={expected[:SHORT_DIGEST_LEN]}:actual={actual[:SHORT_DIGEST_LEN]}")
    point_ids: set[_DocumentValue] = set()
    for split, key in (("train", "train_points"), ("heldout", "heldout_points"), ("abi_rejection", "abi_rejection_points")):
        for point in _wire_items(plan_doc[key]):
            point_id = _wire_field(point, "point_id")
            _require(bool(point_id) and _wire_field(point, "split") == split and point_id not in point_ids, f"cliff_plan_point_identity_invalid:{point_id}:{split}")
            point_ids.add(point_id)
    return actual
def _resolve_vector_core_count(sku: str, core_count: int, explicit_aiv: int | None, profile_override: ResolvedSkuProfile | None) -> int:
    if explicit_aiv is not None and int(explicit_aiv) > 0:
        return int(explicit_aiv)
    prof = resolve_sku_profile(sku, profile_override)
    if prof is None:
        raise ModelingError(f"unknown_sku_profile:{sku}")
    dev = _document(prof.declaration["device"])
    vector = _document(dev["resource_units"])["vector"]
    compute = dev["compute_units"]
    if not isinstance(vector, (int, float)) or not isinstance(compute, (int, float)):
        raise TypeError("sku_profile_core_counts_must_be_numeric")
    return max(1, round(core_count * vector / compute))
def _axis_core_unit(family: str, c_axis: str, axes: TilingAxes) -> typing.Literal["aic", "aiv"]:
    default: typing.Literal["aic", "aiv"] = "aiv" if (family == "sku_suite" and c_axis == "tokens") or family in _AIV_OPERATOR_FAMILIES else "aic"
    units = dict(axes.core_axis_units)
    return units.get(c_axis, default)
def _axis_rules(axes: TilingAxes, axis: str, arch_preset: str) -> tuple[AbiDivisibilityRule, ...]:
    return tuple(rule for rule in axes.abi_divisibility if rule.axis == axis and rule.applies_to(arch_preset))
def _active_divisors(rules: Iterable[AbiDivisibilityRule], value: int) -> tuple[int, ...]:
    return tuple(rule.divisor for rule in rules if rule.divisor > 1 and value > rule.above_threshold)
def _align_wave_value(prod: int, direction: int, axis: str, axes: TilingAxes, arch_preset: str) -> int | None:
    val = prod + direction
    rules = _axis_rules(axes, axis, arch_preset)
    cap = min((rule.max_value for rule in rules if rule.max_value is not None), default=None)
    while val >= 1:
        if cap is not None and direction > 0 and val > cap:
            return None
        step = math.lcm(*_active_divisors(rules, val))
        if val % step == 0:
            return val
        val = (val // step) * step if direction < 0 else ((val + step - 1) // step) * step
    return None
def _next_admissible_divisible(axis: str, value: int, axes: TilingAxes, arch_preset: str) -> int | None:
    divs = _active_divisors(_axis_rules(axes, axis, arch_preset), value)
    if not divs:
        return None
    step = math.lcm(*divs)
    cand = ((value + step - 1) // step) * step
    return cand if (cand > value and validate_abi({"axis": axis, "value": cand}, axes, arch_preset=arch_preset)[0]) else None

def synthesize_operator_cliff_plan(params: OperatorCliffParameters, *, sku: str, campaign_id: str = "onboard",
    arch_preset: str = "", profile_override: ResolvedSkuProfile | None = None,) -> CliffBenchPlan:
    resolved_arch = _resolve_plan_arch_preset(sku, arch_preset, profile_override)
    kv_heads = params.local_kv_heads
    _require(_int_at_least(kv_heads, 1), f"cliff_plan_local_kv_heads_invalid:{kv_heads}")
    axes = params.tiling_axes or family_default_tiling_axes(params.family, tile_dim=int(params.tile_dim), arch_preset=resolved_arch, topk_threshold=params.topk_threshold)
    if kv_heads > 1:
        axes = replace(axes, abi_divisibility=(*axes.abi_divisibility, AbiDivisibilityRule("batch_x_kv_heads", 0, kv_heads)))
    clean_camp = sanitize_public_campaign_id(campaign_id, "camp-onboard")
    train_root = f"{clean_camp}-{sha256_bytes(f'train:{sku}:{params.operator_id}:{clean_camp}'.encode())[:SHORT_DIGEST_LEN]}"
    held_root = f"{clean_camp}-{sha256_bytes(f'heldout:{sku}:{params.operator_id}:{clean_camp}'.encode())[:SHORT_DIGEST_LEN]}"
    train_pts: list[CliffPointSpec] = []
    held_pts: list[CliffPointSpec] = []
    abi_rejs: list[CliffPointSpec] = []
    seen_ho: set[tuple[str, int, int, int, int | None, str]] = set()
    seen_rej: set[tuple[str, int, int, int, int | None, str]] = set()

    def _add(pid: str, axis: str, val: int, tag: str, why: str, *, b: int = 1, q: int = 1, tk: int | None = None, topo: str = "tp1") -> bool:
        validate_parallel_topology(topo)
        ok, err = validate_abi({"axis": axis, "value": val, "batch_size": b, "query_tokens": q, "topk": tk}, axes, arch_preset=resolved_arch)
        key = (axis, val, b, q, tk, topo)
        if not ok and key not in seen_rej:
            seen_rej.add(key)
            abi_rejs.append(CliffPointSpec(f"abi_reject_{pid}", "abi_rejection", axis, val, f"{tag}_abi_reject", why, b, q, tk, topo, DEFAULT_CLOCK_OPERATOR, err))
        elif ok and key not in seen_ho:
            seen_ho.add(key)
            held_pts.append(CliffPointSpec(pid, "heldout", axis, val, tag, why, b, q, tk, topo))
        return ok

    def _in_ctx(ctx_val: int) -> bool:
        return params.context_min <= ctx_val <= params.context_max
    train_pts.extend(CliffPointSpec(f"anchor_ctx_{c}", "train", "context_len", c, "anchor_grid", "Anchor context grid") for c in ANCHOR_CONTEXT_GRID if _in_ctx(c))
    for c in OFF_GRID_CLIFF_HELDOUT_GRID:
        if _in_ctx(c):
            _add(f"offgrid_ctx_{c}", "context_len", c, "off_grid_heldout", "Off-grid context cliff")
    for b, c in _CROSS_DECODE_PAIRS:
        if _in_ctx(c):
            _add(f"cross_b{b}_ctx_{c}", "context_len", c, "high_batch_decode_2d", "High-batch decode 2D", b=b)
    for pairs, prefix, tag, why in ((_CROSS_MTP_PAIRS, "cross_mtp_q", "mtp_decode_2d", "MTP decode 2D"), (_CROSS_CHUNK_PAIRS, "cross_chunk_q", "chunked_prefill_2d", "Chunked prefill 2D")):
        for q, c in pairs:
            if _in_ctx(c):
                _add(f"{prefix}{q}_ctx_{c}", "context_len", c, tag, why, q=q)
    for topo, c in _CROSS_PARALLEL_SPECS:
        if _in_ctx(c):
            _add(f"cross_{topo}_ctx_{c}", "context_len", c, "parallel_split_2d", "Multi-rank TP/PCP/DCP", topo=topo)
    aic_cores = max(1, int(params.core_count))
    aiv_cores = _resolve_vector_core_count(sku, aic_cores, params.vector_core_count, profile_override)
    for td in axes.tile_dims:
        for delta, suffix in ((-1, "minus1"), (0, "exact"), (1, "plus1")):
            if td + delta >= 1:
                _add(f"tile_{td}_{suffix}_{td + delta}", "tokens", td + delta, "tile_boundary", f"Tile boundary {td}{delta:+d}")
        for c_axis in axes.core_product_axes:
            unit = _axis_core_unit(params.family, c_axis, axes)
            prod = (aiv_cores if unit == "aiv" else aic_cores) * td
            for direction, suffix in ((-1, "minus1"), (1, "plus1")):
                if (val := _align_wave_value(prod, direction, c_axis, axes, resolved_arch)) is not None:
                    b_wave = (val // kv_heads) if (c_axis == "batch_x_kv_heads" and kv_heads > 1 and val % kv_heads == 0) else 1
                    _add(f"cores_wave_{c_axis}_{td}_{suffix}_{val}", c_axis, val, "core_wave_boundary", f"Core wave ({unit.upper()}) {prod}{val - prod:+d}", b=b_wave)
    for p_axis, thr in axes.phase_thresholds:
        for delta, suffix in ((-1, "minus1"), (1, "plus1")):
            if (v := thr + delta) >= 1:
                is_tk = p_axis == "topk"
                accepted = _add(f"topk_attr_{v}" if is_tk else f"phase_{p_axis}_{suffix}_{v}", "context_len" if is_tk else p_axis, max(v, CONTEXT_MIN_TOKENS) if is_tk else v, "topk_phase_cliff" if is_tk else "phase_threshold", f"{'Top-K' if is_tk else 'Phase threshold'} {thr}{delta:+d}", tk=v if is_tk else None)
                if not accepted and delta > 0 and (nv := _next_admissible_divisible(p_axis, v, axes, resolved_arch)) is not None:
                    _add(f"topk_attr_{nv}" if is_tk else f"phase_{p_axis}_admissible_{nv}", "context_len" if is_tk else p_axis, max(nv, CONTEXT_MIN_TOKENS) if is_tk else nv, "topk_phase_cliff" if is_tk else "phase_threshold", f"{'Top-K' if is_tk else 'Phase'} next admissible ({nv})", tk=nv if is_tk else None)
    for rule in axes.abi_divisibility:
        if rule.applies_to(resolved_arch) and rule.max_value is not None:
            over, is_tk = rule.max_value + 1, rule.axis == "topk"
            _add(f"{rule.axis}_over_max_{over}", "context_len" if is_tk else rule.axis, max(over, CONTEXT_MIN_TOKENS) if is_tk else over, "abi_max_boundary", f"ABI max+1 ({over})", tk=over if is_tk else None)
    plan = CliffBenchPlan(target_id=params.operator_id, sku=sku, train_lineage_root=train_root, heldout_lineage_root=held_root,
        train_points=tuple(train_pts), heldout_points=tuple(held_pts), plan_sha256="",
        abi_rejection_points=tuple(abi_rejs), arch_preset=resolved_arch, tiling_axes=axes, family=params.family, campaign_id=clean_camp,)
    return replace(plan, plan_sha256=_cliff_plan_digest(plan.to_dict()))

def synthesize_sku_512_400k_plan(*, sku: str, core_count: int, l2_bytes: int, tile_dim: int = DEFAULT_TILE_DIM, campaign_id: str = "sku-512-400k",
    arch_preset: str = "", profile_override: ResolvedSkuProfile | None = None, vector_core_count: int | None = None, ) -> CliffBenchPlan:
    resolved_arch = _resolve_plan_arch_preset(sku, arch_preset, profile_override)
    base_axes = family_default_tiling_axes("lightning_indexer", tile_dim=tile_dim, arch_preset=resolved_arch, topk_threshold=DEFAULT_SPARSE_TOPK, query_dtype="bf16", cache_dtype="bf16")
    axes = replace(base_axes, core_axis_units=(("tokens", "aiv"), ("batch_x_kv_heads", "aic")))
    return synthesize_operator_cliff_plan(
        OperatorCliffParameters(f"sku:{sku}:512_400k", "sku_suite", tile_dim, core_count, l2_bytes, topk_threshold=DEFAULT_SPARSE_TOPK, tiling_axes=axes, vector_core_count=vector_core_count),
        sku=sku, campaign_id=campaign_id, arch_preset=resolved_arch, profile_override=profile_override,)

def evaluate_abi_rejections(planned_rejections: Sequence[_Document], observed_rejections: Sequence[_Document] | None,) -> _DocumentDict:
    if not planned_rejections:
        return {"ok": True, "status": "inapplicable", "required": 0, "verified": 0, "missing": [], "mismatches": []}
    by_id = {str(r.get("point_id") or r.get("case_id") or ""): r for r in (observed_rejections or ()) if isinstance(r, Mapping)}
    missing, mismatches, verified = [], [], 0
    for pt in planned_rejections:
        pid, exp = str(pt.get("point_id") or ""), str(pt.get("abi_expected_error") or "").strip()
        obs = by_id.get(pid)
        if obs is None:
            missing.append(pid)
        elif not bool(obs.get("rejected")):
            mismatches.append(f"{pid}:not_rejected")
        elif exp and exp not in (err := str(obs.get("abi_error") or "").strip()):
            mismatches.append(f"{pid}:expected={exp}:got={err}")
        else:
            verified += 1
    ok = not missing and not mismatches
    return {"ok": ok, "status": "pass" if ok else "fail", "required": len(planned_rejections), "verified": verified, "missing": missing, "mismatches": mismatches}

@dataclass(frozen=True, slots=True)
class GateCheckOutcome:
    name: str
    passed: bool
    status: str
    detail: str
    metrics: tuple[tuple[str, _DocumentValue], ...] = ()

    def to_dict(self) -> _DocumentDict:
        return {"name": self.name, "passed": self.passed, "status": self.status, "detail": self.detail, "metrics": dict(self.metrics)}

@dataclass(frozen=True, slots=True)
class LeanBoundCheckRow:
    case_id: str
    l_star_lean_ns: int
    t_sim_ns: int
    t_silicon_p99_ns: int
    certificate_checked: bool
    certificate_valid: bool
    sim_inverted: bool
    silicon_inverted: bool

    def to_dict(self) -> _DocumentDict:
        return _dataclass_document(self)

@dataclass(frozen=True, slots=True)
class OnboardingReceipt:
    schema: str
    target_kind: typing.Literal["sku", "operator"]
    target_id: str
    sku: str
    status: str
    ok: bool
    created_utc: str
    gates: tuple[GateCheckOutcome, ...]
    artifacts: tuple[tuple[str, str], ...]
    summary: tuple[tuple[str, _DocumentValue], ...]
    receipt_sha256: str = ""
    receipt_unconfirmed: bool = False
    receipt_warning: str = ""

    def to_unsigned_dict(self) -> _DocumentDict:
        out: _DocumentDict = {"schema": self.schema, "target_kind": self.target_kind, "target_id": self.target_id,
            "sku": self.sku, "status": self.status, "ok": self.ok, "created_utc": self.created_utc,
            "gates": [g.to_dict() for g in self.gates], "artifacts": dict(self.artifacts), "summary": dict(self.summary),}
        if self.receipt_unconfirmed or self.receipt_warning:
            out["receipt_unconfirmed"], out["receipt_warning"] = self.receipt_unconfirmed, self.receipt_warning
        return out
    def to_dict(self) -> _DocumentDict:
        return {**self.to_unsigned_dict(), "receipt_sha256": self.receipt_sha256}
def compute_receipt_sha256(unsigned_receipt: _Document) -> str:
    return sha256_bytes(canonical_json_bytes({k: v for k, v in unsigned_receipt.items() if k != "receipt_sha256"}))
def verify_receipt_sha256(receipt: _Document) -> bool:
    claimed = str(receipt.get("receipt_sha256") or "").strip().lower()
    return len(claimed) == SHA256_HEX_LENGTH and claimed == compute_receipt_sha256(receipt)

def seal_onboarding_receipt(*, schema: str, target_kind: typing.Literal["sku", "operator"], target_id: str, sku: str,
    status: str, ok: bool, gates: Sequence[GateCheckOutcome], artifacts: Mapping[str, str],
    summary: _Document, receipt_unconfirmed: bool = False, receipt_warning: str = "",) -> OnboardingReceipt:
    draft = OnboardingReceipt(schema, target_kind, target_id, sku, status, ok, utc_now_iso(), tuple(gates),
        tuple(sorted((str(k), str(v)) for k, v in artifacts.items())), tuple(sorted((str(k), v) for k, v in summary.items())),
        receipt_unconfirmed=bool(receipt_unconfirmed), receipt_warning=sanitize_public_warning(receipt_warning) if receipt_warning else "",)
    unsigned = draft.to_unsigned_dict()
    assert_sanitized_payload(unsigned, field_name="onboarding_receipt")
    return replace(draft, receipt_sha256=compute_receipt_sha256(unsigned))

def validate_strict_threshold_pct(threshold_pct: float) -> float:
    _require(not isinstance(threshold_pct, bool) and isinstance(threshold_pct, (int, float))
             and math.isfinite(float(threshold_pct)), f"threshold_pct_invalid:{threshold_pct!r}")
    val = float(threshold_pct)
    _require(0.0 < val <= DEFAULT_HELDOUT_APE_THRESHOLD_PCT, f"threshold_pct_exceeds_strict_release_cap:{val}:max={DEFAULT_HELDOUT_APE_THRESHOLD_PCT}")
    return val
def validate_strict_atol_ns(atol_ns: int) -> int:
    _require(not isinstance(atol_ns, bool) and isinstance(atol_ns, int), f"atol_ns_invalid:{atol_ns!r}")
    _require(0 <= atol_ns <= DEFAULT_PHYSICAL_ATOL_NS, f"atol_ns_exceeds_strict_release_cap:{atol_ns}:max={DEFAULT_PHYSICAL_ATOL_NS}")
    return atol_ns
def exceeds_physical_tolerance(predicted_ns: int, measured_ns: int, *, threshold_pct: float = DEFAULT_HELDOUT_APE_THRESHOLD_PCT, atol_ns: int = DEFAULT_PHYSICAL_ATOL_NS, allow_signed: bool = False) -> bool:
    if not allow_signed and (measured_ns <= 0 or predicted_ns <= 0):
        return True
    return float(abs(int(predicted_ns) - int(measured_ns))) > max((float(threshold_pct) / PERCENT_SCALE) * float(abs(measured_ns)), float(atol_ns))
def program_dag_sha256(program: _Document, dag: _Document) -> str:
    return sha256_bytes(canonical_json_bytes({"program": dict(program), "dag": dict(dag)}))
def parse_lineage_edges(raw_edges: _DocumentValue) -> tuple[tuple[str, str], ...]:
    """Parse ``(parent, child)`` lineage edge declarations from JSON/mapping sources."""
    edges: list[tuple[str, str]] = []
    for edge in _wire_items(raw_edges or ()):
        if isinstance(edge, Mapping):
            parent, child = str(edge.get("parent") or "").strip(), str(edge.get("child") or "").strip()
        elif isinstance(edge, Sequence) and not isinstance(edge, (str, bytes)) and len(edge) == _LINEAGE_EDGE_PAIR_LEN:
            parent, child = str(edge[0]).strip(), str(edge[1]).strip()
        else:
            parent, child = "", ""
        _require(bool(parent and child), "frozen_fit_lineage_edge_invalid")
        edges.append((parent, child))
    return tuple(edges)
def _fit_manifest_digest(manifest: FrozenFitManifest) -> str:
    doc = _dataclass_document(manifest)
    return sha256_bytes(canonical_json_bytes(doc))

def load_frozen_fit_manifest(fits_source: str | Path | _Document | FrozenFitManifest | None, *, default_fit_id: str = "onboarding-fits") -> tuple[FrozenFitManifest, str]:
    """Load and canonically digest a ``FrozenFitManifest`` from a path, mapping, or instance."""
    if fits_source is None:
        return FrozenFitManifest(default_fit_id, "mindie-frozen-fits/1", ()), ""
    if isinstance(fits_source, FrozenFitManifest):
        return fits_source, _fit_manifest_digest(fits_source)
    raw = fits_source if isinstance(fits_source, Mapping) else read_bounded_json(fits_source)
    if not isinstance(raw, Mapping):
        raise ModelingError("frozen_fit_manifest_not_mapping")
    params: list[FrozenFitParameter] = []
    for item in _wire_items(raw.get("parameters") or ()):
        if not isinstance(item, Mapping):
            raise ModelingError("frozen_fit_parameter_invalid")
        pid = str(item.get("parameter_id") or "").strip()
        _require(bool(pid), "frozen_fit_parameter_id_missing")
        params.append(FrozenFitParameter(pid, tuple(str(d).strip() for d in _wire_items(item.get("training_digests") or ()) if str(d).strip()), str(item.get("source_uri") or "").strip()))
    manifest = FrozenFitManifest(str(raw.get("fit_id") or default_fit_id).strip(), str(raw.get("schema_version") or "mindie-frozen-fits/1").strip(), tuple(params), parse_lineage_edges(raw.get("lineage_edges") or ()))
    return manifest, _fit_manifest_digest(manifest)

def verify_fits_disjoint_from_residuals(fits: FrozenFitManifest, score_doc: _Document) -> None:
    """Reject any frozen-fit parameter whose lineage overlaps heldout residual digests or roots."""
    if not fits.parameters:
        return
    heldout_tokens: set[str] = set()
    for row in _wire_items(score_doc.get("residuals") or ()):
        if isinstance(row, Mapping) and str(row.get("split") or "") == "heldout":
            heldout_tokens.update(multilevel.normalize_lineage_token(str(v).strip()) for v in (*(row.get(k) for k in ("raw_sha256", "acquisition_root", "run_uid")), *_wire_items(row.get("parent_digests") or ())) if str(v or "").strip())
    lineage = score_doc.get("lineage")
    extra_edges: tuple[tuple[str, str], ...] = ()
    if isinstance(lineage, Mapping):
        heldout_tokens.update(multilevel.normalize_lineage_token(str(t).strip()) for t in _wire_items(lineage.get("heldout_roots") or ()) if str(t or "").strip())
        if lineage.get("lineage_edges"):
            extra_edges = parse_lineage_edges(lineage.get("lineage_edges"))
    if not heldout_tokens:
        return
    adj: dict[str, set[str]] = {}
    for parent, child in (*fits.lineage_edges, *extra_edges):
        np_tok, nc_tok = multilevel.normalize_lineage_token(parent), multilevel.normalize_lineage_token(child)
        adj.setdefault(np_tok, set()).add(nc_tok)
        adj.setdefault(nc_tok, set()).add(np_tok)
    closure, queue = set(heldout_tokens), list(heldout_tokens)
    while queue:
        for nxt in adj.get(queue.pop(), ()):
            if nxt not in closure:
                closure.add(nxt)
                queue.append(nxt)
    for param in fits.parameters:
        if (overlap := sorted({multilevel.normalize_lineage_token(d) for d in param.training_digests if d and d.strip()} & closure)):
            raise ModelingError(f"lineage_fit_heldout_leakage:parameter={param.parameter_id}:roots={','.join(overlap)}")

_cache_revision: Callable[[Callable[[str], str]], Callable[[str], str]] = lru_cache

@_cache_revision
def _pinned_observation_revision(stack_pkg: str) -> str:
    path = Path(__file__).resolve().parents[1] / "_data" / "stacks" / f"{stack_pkg}.json"
    manifest = read_stack_manifest(path)
    pinned = manifest.get("manifest_revision")
    if not isinstance(pinned, str) or not pinned.strip():
        raise ModelingError(f"stack_manifest_revision_required:{stack_pkg}")
    return pinned.strip().lower()
def _revisions_match(left: str, right: str) -> bool:
    return left == right or (min(len(left), len(right)) >= _MIN_REVISION_PREFIX_LEN and (left.startswith(right) or right.startswith(left)))

def observation_revision_mismatch(row: _Document, *, stack_pkg: str = OBSERVATION_STACK_PACKAGE) -> str:
    """Check the capture's declared revisions against the packaged stack manifest."""
    payload = row.get("payload")
    pairs: list[tuple[str, str]] = []
    for label, source in (("", row), ("payload.", payload)):
        if not isinstance(source, Mapping):
            continue
        if revision := str(source.get(OBSERVATION_REVISION_FIELD) or "").strip().lower():
            pairs.append((f"{label}{OBSERVATION_REVISION_FIELD}", revision))
        stacks = source.get("stack")
        stack = stacks.get(stack_pkg) if isinstance(stacks, Mapping) else None
        if isinstance(stack, Mapping) and (revision := str(stack.get("revision") or "").strip().lower()):
            pairs.append((f"{label}stack.{stack_pkg}.revision", revision))
    if not pairs and str(row.get("level") or "").strip().upper() == "L0":
        return ""
    pinned = _pinned_observation_revision(stack_pkg)
    width = _MIN_REVISION_PREFIX_LEN
    if not pairs:
        return f"missing_observation_revision:pinned={pinned[:width]}"
    field, revision = pairs[0]
    for other_field, other_revision in pairs[1:]:
        if not _revisions_match(revision, other_revision):
            return f"conflicting_observation_revisions:{field}={revision[:width]}:{other_field}={other_revision[:width]}"
    for field, revision in pairs:
        if not _revisions_match(revision, pinned):
            return f"cross_commit_provenance_mismatch:{field}={revision[:width]}:pinned={pinned[:width]}"
    return ""

def verify_capture_file_identity(raw_bytes: bytes, *, cid: str, sku: str = "", split: str = "", level: str = "",
    measured_ns: int | None = None, measured_p99_ns: int | None = None, clock_operator: str = "", stack_revision: str = "", cann_toolkit: str = "",) -> str:
    """Verify capture file JSON content matches the residual's case identity, measurements, and build."""
    try:
        doc = _json_loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return f"capture_file_json_invalid:{cid}"
    if not isinstance(doc, Mapping):
        return f"capture_file_json_invalid:{cid}"
    cap_cid = str(doc.get("case_id") or "").strip()
    if not cap_cid or cap_cid != cid:
        return f"capture_file_identity_mismatch:{cid}:case_id={cap_cid or 'missing'}"
    identity_fields: tuple[tuple[str, str, Callable[[str], str]], ...] = (("sku", sku, str.strip), ("split", split, lambda s: s.strip().lower()),
        ("level", level, lambda s: s.strip().upper()), ("clock_operator", clock_operator, str.strip),
        (OBSERVATION_REVISION_FIELD, stack_revision, lambda s: s.strip().lower()), ("cann_toolkit", cann_toolkit, str.strip),)
    for key, exp, norm in identity_fields:
        if exp and (got := norm(str(doc.get(key) or ""))) and got != norm(exp):
            return f"capture_file_identity_mismatch:{cid}:{key}={got}"
    for key, exp_num in (("measured_ns", measured_ns), ("measured_p99_ns", measured_p99_ns)):
        if exp_num is not None and doc.get(key) is not None and int(round(_as_float(doc[key]))) != int(exp_num):
            return f"capture_file_identity_mismatch:{cid}:{key}"
    return ""

def _verify_residual_capture_files(residuals: Sequence[_Document], capture_root: str | Path | None, require_capture_files: bool,) -> tuple[bool, int, str, str]:
    if capture_root is None:
        return (False, 0, "capture_file_missing:capture_root_not_provided", "") if require_capture_files else (True, 0, "optional_not_requested", "")
    root = Path(capture_root)
    if not root.is_dir():
        return False, 0, f"capture_file_missing:{root.name}", ""
    if not residuals:
        return False, 0, "capture_file_missing:no_residuals", ""
    verified_pairs, violations = [], []
    for row in residuals:
        cid, raw_sha = str(row.get("case_id") or ""), str(row.get("raw_sha256") or "").strip().lower()
        if not _HEX_64_RE.fullmatch(raw_sha):
            violations.append(f"capture_raw_sha256_invalid:{cid}")
            continue
        cand = root / f"{raw_sha}.json"
        if not cand.is_file():
            violations.append(f"capture_file_missing:{cid}:{raw_sha[:SHORT_DIGEST_LEN]}")
            continue
        try:
            if cand.stat().st_size > MAX_READ_JSON_BYTES:
                violations.append(f"capture_file_exceeds_50_mib:{cid}")
                continue
            raw_bytes = cand.read_bytes()
        except TimeoutError:
            raise
        except OSError:
            violations.append(f"capture_file_read_failed:{cid}")
            continue
        if sha256_bytes(raw_bytes).lower() != raw_sha:
            violations.append(f"capture_file_sha256_mismatch:{cid}")
            continue
        id_err = verify_capture_file_identity(raw_bytes, cid=cid, sku=str(row.get("sku") or "").strip(), split=str(row.get("split") or "").strip(),
            level=str(row.get("level") or "").strip(), measured_ns=_as_int(row["measured_ns"]) if row.get("measured_ns") is not None else None,
            measured_p99_ns=_as_int(row["measured_p99_ns"]) if row.get("measured_p99_ns") is not None else None,
            clock_operator=str(row.get("clock_operator") or "").strip(), stack_revision=str(row.get(OBSERVATION_REVISION_FIELD) or "").strip(),
            cann_toolkit=str(row.get("cann_toolkit") or "").strip(),)
        if id_err:
            violations.append(id_err)
            continue
        verified_pairs.append((cid, raw_sha))
    if violations:
        return False, len(verified_pairs), "; ".join(violations[:_PREVIEW_LINES]), ""
    return True, len(verified_pairs), f"{len(verified_pairs)}/{len(residuals)} capture files verified", sha256_bytes(canonical_json_bytes(sorted(verified_pairs)))
def _strict_int(val: _DocumentValue, name: str) -> int:
    if type(val) is not int:
        raise ModelingError(f"lean_witness_non_int:{name}:{val!r}")
    return val

def _witness_array(value: _DocumentValue) -> Sequence[_DocumentValue]:
    if not isinstance(value, (tuple, list)):
        raise ModelingError("lean_certificate_array_required")
    return value


def _parse_certificate_witness(row: _Document) -> tuple[ResourceChoiceProgram, EventDagSpec, DualBoundCertificate] | None:
    p_raw, d_raw, c_raw = row.get("program"), row.get("dag"), row.get("certificate")
    if p_raw is None and d_raw is None and c_raw is None:
        return None
    if not (isinstance(p_raw, Mapping) and isinstance(d_raw, Mapping) and isinstance(c_raw, Mapping)):
        raise ModelingError("lean_certificate_witness_incomplete")
    if set(c_raw) - {"farkas", "path_edges", "sink_node_id", "l_star_lean_ns"}:
        raise ModelingError("lean_certificate_unrecognized_fields")
    prog = ResourceChoiceProgram(_strict_int(p_raw["num_resources"], "num_resources"),
        tuple(_strict_int(value, "global_work") for value in _witness_array(p_raw["global_work"])), tuple(
            tuple(tuple(_strict_int(value, "site_modes") for value in _witness_array(mode)) for mode in _witness_array(site))
            for site in _witness_array(p_raw.get("site_modes", ()))),)
    _require(prog.num_resources > 0, "lean_certificate_no_resources")
    quanta = tuple(_strict_int(value, "node_quantum_ns") for value in _witness_array(d_raw["node_quantum_ns"]))
    edges = tuple(DagEdge(_strict_int(_wire_field(edge, "src"), "src"), _strict_int(_wire_field(edge, "dst"), "dst"),
            _strict_int(_wire_field(edge, "wire_ns"), "wire_ns"),) for edge in _witness_array(d_raw.get("edges", ())))
    f_raw = c_raw["farkas"]
    _require(isinstance(f_raw, Mapping), "lean_certificate_farkas_invalid")
    scale = _strict_int(_wire_field(f_raw, "scale_d"), "scale_d")
    fields = _document(f_raw)
    farkas = FarkasCertificate(scale, tuple(_strict_int(value, "lambda_num") for value in _witness_array(fields["lambda_num"])),
        tuple(_strict_int(value, "mu_num") for value in _witness_array(fields.get("mu_num", ()))), _strict_int(fields["lower_bound_ns"], "lower_bound_ns"),)
    sink = _strict_int(c_raw["sink_node_id"], "sink_node_id")
    _require(0 <= sink < len(quanta), f"lean_certificate_sink_out_of_range:{sink}")
    dag = EventDagSpec(quanta, edges)
    certificate = DualBoundCertificate(farkas, tuple(_strict_int(value, "path_edges") for value in _witness_array(c_raw.get("path_edges", ()))), sink,
        _strict_int(c_raw["l_star_lean_ns"], "l_star_lean_ns"),)
    return prog, dag, certificate

def check_lean_non_inversion(rows: Sequence[_Document], *, require_non_empty: bool = True, verify_certificates: bool = True,
    require_captured_p99: bool = True, require_program_dag_join: bool = True, expected_case_timings: Mapping[str, tuple[_DocumentValue, ...]] | None = None,
) -> tuple[bool, tuple[LeanBoundCheckRow, ...], tuple[str, ...]]:
    """Enforce ``0 < L*_Lean <= min(T_sim, T_silicon_p99)`` and valid Lean certificates."""
    if not rows:
        return (False, (), ("lean_bounds_missing",)) if require_non_empty else (True, (), ())
    checked, violations, seen_ids = [], [], set()
    for idx, row in enumerate(rows):
        cid = str(row.get("case_id") or f"case-{idx}")
        dup_case = cid in seen_ids
        seen_ids.add(cid)
        raw_vals = (row.get("l_star_lean_ns"), row.get("t_sim_ns"), row.get("t_silicon_p99_ns"))
        if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in raw_vals):
            violations.append(f"lean_bound_fields_invalid:{cid}")
            checked.append(LeanBoundCheckRow(cid, -1, 0, 0, False, False, True, True))
            continue
        l_star, t_sim, t_p99 = (int(round(_as_float(v))) for v in raw_vals)
        cert_checked, cert_valid, witness_sha = False, l_star > 0 and t_sim > 0 and t_p99 > 0, ""
        if dup_case:
            cert_valid = False
            violations.append(f"lean_witness_duplicate_case:{cid}")
        try:
            witness = _parse_certificate_witness(row)
        except (ModelingError, KeyError, TypeError, ValueError) as exc:
            witness, cert_valid = None, False
            violations.append(f"lean_certificate_malformed:{cid}:{exc}")
        if witness is not None:
            cert_checked, witness_sha = True, program_dag_sha256(_document(row["program"]), _document(row["dag"]))
            if not (check_bound_certificate(*witness) and witness[2].l_star_lean_ns == l_star):
                cert_valid = False
                violations.append(f"lean_certificate_invalid:{cid}")
        elif verify_certificates:
            cert_valid = False
            violations.append(f"lean_certificate_missing:{cid}")
        if expected_case_timings is not None and cid not in expected_case_timings:
            cert_valid = False
            violations.append(f"lean_witness_unexpected_case:{cid}")
        elif expected_case_timings is not None:
            entry = expected_case_timings[cid]
            exp_sim, exp_meas = _as_int(entry[0]), _as_int(entry[1])
            exp_p99 = _as_int(entry[2]) if len(entry) >= _TIMING_TRIPLE_LEN and entry[2] is not None else None
            exp_sha = str(entry[3] or "").strip().lower() if len(entry) >= _TIMING_QUAD_LEN else ""
            exp_sha_ok = bool(_HEX_64_RE.fullmatch(exp_sha))
            wit_sha_ok = bool(_HEX_64_RE.fullmatch(witness_sha))
            checks = ((t_sim != exp_sim, f"lean_witness_t_sim_mismatch:{cid}:witness={t_sim}:scored={exp_sim}"),
                (require_captured_p99 and (exp_p99 is None or exp_p99 <= 0), f"lean_captured_p99_missing:{cid}"),
                (exp_p99 is not None and t_p99 != exp_p99, f"lean_witness_p99_mismatch:{cid}:witness={t_p99}:captured={exp_p99}"),
                (t_p99 < exp_meas, f"lean_witness_p99_below_measured:{cid}"),
                (bool(require_program_dag_join and not exp_sha_ok), f"lean_scored_program_dag_sha256_missing:{cid}"),
                (bool(require_program_dag_join and not wit_sha_ok), f"lean_witness_program_dag_sha256_missing:{cid}"),
                (bool(require_program_dag_join and exp_sha_ok and wit_sha_ok and witness_sha != exp_sha), f"lean_witness_program_dag_mismatch:{cid}"),)
            for failed, msg in checks:
                if failed:
                    cert_valid = False
                    violations.append(msg)
        sim_inv, sil_inv = l_star > t_sim, l_star > t_p99
        if sim_inv:
            violations.append(f"lean_sim_inversion:{cid}:l_star={l_star}>t_sim={t_sim}")
        if sil_inv:
            violations.append(f"lean_silicon_p99_inversion:{cid}:l_star={l_star}>t_p99={t_p99}")
        if l_star <= 0 or t_sim <= 0 or t_p99 <= 0:
            cert_valid = False
            violations.append(f"lean_nonpositive_timing:{cid}")
        checked.append(LeanBoundCheckRow(cid, l_star, t_sim, t_p99, cert_checked, cert_valid, sim_inv, sil_inv))
    if expected_case_timings is not None and (missing := sorted(set(expected_case_timings) - seen_ids)):
        violations.append(f"lean_witness_missing_for_cases:{','.join(missing[:_MAX_MISSING_CASES_IN_MSG])}")
    return not violations, tuple(checked), tuple(violations)

def resolve_repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "mindie_agent" / "sim").is_dir() and (parent / "scripts").is_dir():
            return parent
    return here.parents[3]

def run_python_script(script: Path, args: Sequence[str], *, cwd: Path, timeout_s: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([sys.executable, "-B", str(script), *args], cwd=str(cwd),
            capture_output=True, text=True, timeout=timeout_s, check=False, **subprocess_window_kwargs(),)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"onboarding_gate_timeout:{script.name}:{timeout_s}s") from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"onboarding_gate_exec_failed:{script.name}:{exc}") from exc
def _gate_script(repo_root: str | Path | None, rel_script: str, gate_name: str) -> tuple[Path, Path] | GateCheckOutcome:
    root = resolve_repo_root(repo_root)
    script = root / rel_script
    return GateCheckOutcome(gate_name, False, "script_missing", f"{rel_script} missing") if not script.is_file() else (root, script)
def _extend_ref_args(args: list[str], refs_root: str | Path | None, repo_map: Mapping[str, str | Path] | None) -> None:
    if refs_root is not None:
        args.extend(["--refs-root", str(Path(refs_root).resolve())])
    for name, path_val in sorted((repo_map or {}).items()):
        args.extend(["--repo-map", f"{name}={Path(path_val).resolve()}"])

def run_arch_governance_gate(repo_root: str | Path | None = None, *, strict: bool = True, refs_root: str | Path | None = None, repo_map: Mapping[str, str | Path] | None = None, timeout_s: int = DEFAULT_GATE_SUBPROCESS_TIMEOUT_S) -> GateCheckOutcome:
    gate = _gate_script(repo_root, "scripts/check_arch_governance.py", "arch_governance")
    if isinstance(gate, GateCheckOutcome):
        return gate
    root, script = gate
    args = ["--root", str(root), *(["--strict"] if strict else [])]
    _extend_ref_args(args, refs_root, repo_map)
    done = run_python_script(script, args, cwd=root, timeout_s=timeout_s)
    text = (done.stdout or "") + ("\n" + done.stderr if done.stderr else "")
    m = _VIOLATION_COUNT_RE.search(text)
    cnt = int(text[m.start(1):m.end(1)]) if m else (0 if done.returncode == 0 else 1)
    ok = done.returncode == 0 and cnt == 0
    return GateCheckOutcome("arch_governance", ok, "pass" if ok else "fail", "0 violations" if ok else "; ".join(ln for ln in text.splitlines() if ln.strip())[:_PREVIEW_CHAR_LIMIT], (("violations", cnt), ("returncode", done.returncode)))

def run_test_orthogonality_gate(repo_root: str | Path | None = None, *, strict: bool = True, base: str | None = None, timeout_s: int = DEFAULT_GATE_SUBPROCESS_TIMEOUT_S) -> GateCheckOutcome:
    gate = _gate_script(repo_root, "scripts/check_test_orthogonality.py", "test_orthogonality")
    if isinstance(gate, GateCheckOutcome):
        return gate
    root, script = gate
    done = run_python_script(script, ["--root", str(root), "--format", "json", *(["--base", str(base)] if base else (["--strict"] if strict else ["--base", "HEAD"]))], cwd=root, timeout_s=timeout_s)
    fails, detail = (0 if done.returncode == 0 else 1), "0 findings"
    try:
        parsed = _document(_json_loads(done.stdout))
        findings = (_document(item) for item in _wire_items(parsed.get("findings") or []))
        bad = [f for f in findings if f.get("severity", "fail") == "fail"]
        fails, detail = len(bad), "; ".join(f"{f.get('path')}:{f.get('code')}" for f in bad[:_PREVIEW_LINES]) if bad else "0 findings"
    except ValueError:
        if done.returncode != 0:
            detail = (done.stderr or done.stdout or "orthogonality_gate_error").strip()
    ok = done.returncode == 0 and fails == 0
    return GateCheckOutcome("test_orthogonality", ok, "pass" if ok else "fail", detail, (("findings", fails), ("returncode", done.returncode)))

def run_tail_cluster_diagnosis(residuals: Sequence[_Document], *, repo_root: str | Path | None = None, threshold_pct: float = DEFAULT_HELDOUT_APE_THRESHOLD_PCT, lineage: Sequence[_Document] = (), engine_receipts: Sequence[_Document] = (), output_path: str | Path | None = None, timeout_s: int = DEFAULT_GATE_SUBPROCESS_TIMEOUT_S) -> PlainJsonValue:
    cand = resolve_repo_root(repo_root)
    exec_root = cand if (cand / "mindie_sim" / "observations" / "multilevel.py").is_file() else resolve_repo_root(None)
    script = exec_root / "scripts" / "diagnose_tail_cluster.py"
    if not script.is_file():
        return {"schema": "mindie-sim.tail-cluster-diagnosis/1", "status": "diagnostic_script_unavailable", "cluster_count": 0, "clusters": []}
    with tempfile.TemporaryDirectory(prefix="msim-diag-") as tmp_dir:
        tmp = Path(tmp_dir)
        args = ["--residuals", str(write_atomic_json(tmp / "residuals.json", {"residuals": list(residuals)})), "--threshold-pct", str(float(threshold_pct))]
        if lineage:
            args.extend(["--lineage", str(write_atomic_json(tmp / "lineage.json", {"lineage": list(lineage)}))])
        if engine_receipts:
            args.extend(["--engine-receipts", str(write_atomic_json(tmp / "receipts.json", {"receipts": list(engine_receipts)}))])
        done = run_python_script(script, args, cwd=exec_root, timeout_s=timeout_s)
    if done.returncode not in (0, _DIAGNOSE_ESCALATED_EXIT) or not (done.stdout or "").strip():
        raise ModelingError(f"diagnose_tail_cluster_failed:rc={done.returncode}")
    report = _json_loads(done.stdout)
    assert_sanitized_payload(report, field_name="tail_diagnosis.report")
    if output_path is not None:
        write_atomic_json(output_path, report)
    return report

def finalize_stage4_certification(*, schema: str, target_kind: typing.Literal["sku", "operator"], target_id: str, sku: str, score_doc: _Document,
    lean_bounds_json: str | Path | Sequence[_Document] | None, cap_pct: float, eff_atol: int, pre_gates: Sequence[GateCheckOutcome] = (),
    ape_gate_name: str, artifacts: Mapping[str, str], extra_warning_records: Sequence[_Document | None] = (), capture_root: str | Path | None = None,
    require_capture_files: bool = False, repo_root: str | Path | None = None, run_repo_gates: bool = True, orthogonality_base: str | None = None,
    out_receipt: str | Path | None = None, diagnosis_out: str | Path | None = None, ) -> tuple[bool, str, _DocumentDict, PlainJsonValue]:
    """Shared Stage-4 gate verification (SKU/capture provenance, APE tolerance, certified lower-bound non-inversion, repo gates, tail diagnosis, SHA-256 receipt)."""
    residuals = [_document(row) for row in _wire_items(score_doc.get("residuals") or ())]
    score_sku, plan_obj = str(score_doc.get("sku") or "").strip(), score_doc.get("plan")
    plan_sku = str(plan_obj.get("sku") or "").strip() if isinstance(plan_obj, Mapping) else ""
    foreign_rows = [str(r.get("case_id") or "") for r in residuals if str(r.get("sku") or "").strip() != sku]
    sku_ok = (score_sku == sku) and (not plan_sku or plan_sku == sku) and not foreign_rows
    sku_detail = f"sku={sku}" if sku_ok else f"target_sku_mismatch:expected={sku}:score_sku={score_sku or 'missing'}:foreign_rows={len(foreign_rows)}"
    heldout = [r for r in residuals if r.get("split") == "heldout" and str(r.get("status") or "ok") == "ok" and str(r.get("sku") or "").strip() == sku]
    failing = [r for r in heldout if exceeds_physical_tolerance(_as_int(r.get("predicted_ns") or 0), _as_int(r.get("measured_ns") or 0), threshold_pct=cap_pct, atol_ns=eff_atol, allow_signed=(str(r.get("boundary_kind") or "") == "paired_rung_delta"))]
    ape_ok = sku_ok and bool(score_doc.get("ok")) and bool(heldout) and not failing
    gates: list[GateCheckOutcome] = [*pre_gates,
        GateCheckOutcome("target_sku_provenance", sku_ok, "pass" if sku_ok else "fail", sku_detail, (("expected_sku", sku), ("score_sku", score_sku), ("foreign_row_count", len(foreign_rows)))),
        GateCheckOutcome(ape_gate_name, ape_ok, "pass" if ape_ok else "fail", f"{len(heldout) - len(failing)}/{len(heldout)} heldout within max({cap_pct}%, {eff_atol}ns)", (("heldout_count", len(heldout)), ("failing_count", len(failing)))),
    ]
    eff_artifacts = dict(artifacts)
    if require_capture_files or capture_root is not None:
        cap_ok, cap_cnt, cap_detail, cap_bundle_sha = _verify_residual_capture_files(residuals, capture_root, require_capture_files)
        gates.append(GateCheckOutcome("capture_files_sha256", cap_ok, "pass" if cap_ok else "fail", cap_detail, (("verified_count", cap_cnt), ("required", bool(require_capture_files)))))
        if cap_bundle_sha:
            eff_artifacts["verified_captures_sha256"] = cap_bundle_sha
    if lean_bounds_json is None:
        lean_rows: list[_DocumentValue] = []
    elif isinstance(lean_bounds_json, Sequence) and not isinstance(lean_bounds_json, str):
        lean_rows = list(lean_bounds_json)
    else:
        lean_rows = list(_wire_items(read_bounded_json(lean_bounds_json)))
    lean_records = [_document(row) for row in lean_rows]
    exp_timings = {str(r["case_id"]): (_as_int(r["predicted_ns"]), _as_int(r["measured_ns"]), r.get("measured_p99_ns"), r.get("program_dag_sha256")) for r in heldout}
    lean_ok, lean_checked, lean_viols = check_lean_non_inversion(lean_records, expected_case_timings=exp_timings)
    gates.append(GateCheckOutcome("lean_optimality_non_inversion", lean_ok, "pass" if lean_ok else "fail", "0 inversions" if lean_ok else "; ".join(lean_viols[:_PREVIEW_LINES]), (("checked", len(lean_checked)), ("violations", len(lean_viols)))))
    if run_repo_gates:
        gates.extend((run_arch_governance_gate(repo_root=repo_root, strict=True), run_test_orthogonality_gate(repo_root=repo_root, strict=(orthogonality_base is None), base=orthogonality_base)))
    diagnosis = run_tail_cluster_diagnosis(residuals, repo_root=repo_root, threshold_pct=cap_pct, output_path=diagnosis_out) if failing else None
    all_ok, acq_mode = all(g.passed for g in gates), str(score_doc.get("acquisition_mode") or "offline_reverify")
    status = ("silicon_certified" if acq_mode == "live_silicon" else "offline_reverify") if all_ok else "failed"
    rec_u, rec_w = collect_receipt_warnings(score_doc, *extra_warning_records)
    receipt = seal_onboarding_receipt(
        schema=schema, target_kind=target_kind, target_id=target_id, sku=sku, status=status, ok=all_ok, gates=gates, artifacts=eff_artifacts,
        summary={"heldout_count": len(heldout), "failing_count": len(failing), "threshold_pct": cap_pct, "atol_ns": eff_atol, "acquisition_mode": acq_mode},
        receipt_unconfirmed=rec_u, receipt_warning=rec_w,).to_dict()
    if out_receipt is not None:
        write_atomic_json(out_receipt, receipt)
    return all_ok, status, receipt, diagnosis
