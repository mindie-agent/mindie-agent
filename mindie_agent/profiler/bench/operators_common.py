# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared error contracts, kernel resolution and cold-ring helpers for bench ops.

[Role]
  Provide ``BenchUnmodeledOperatorError`` (``UnmodeledCapabilityError``)
  carrying ``mindie-unmodeled-structure-hint/1``, ``inspect.signature``-free
  kernel resolution across ``torch_npu`` / ``torch.ops._C_ascend`` /
  ``cann_ops_transformer`` / ``fla``, and multi-slot cold-ring rotation.

[Invariants]
  * Zero ``inspect.signature`` calls (Iron Rule 4); kernel lookup uses explicit
    namespace attributes only.
  * Missing kernels or missing NPU runtime surfaces raise
    ``BenchUnmodeledOperatorError`` immediately—never ``None`` or composite
    PyTorch fallbacks.
  * Cold-ring builders never catch ``RuntimeError`` to degrade to L2-hot
    tensors; multi-slot rings rotate inputs, weights and outputs per repeat.

[Timeouts & Locks]
  Pure in-memory setup outside the timed window; no locks or threads.

[Side-Effect Policy]
  Allocates tensors only on the caller-provided ``torch`` handle.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import math
import os
import sys
import types
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindie_agent.profiler.sources.events import ProfilerUsageError

from .profiles import profile_section

if TYPE_CHECKING:
    from mindie_agent.contracts.ir import DispatchProof

    from .qualify import LaunchScope

_LOGGER = logging.getLogger(__name__)

UNMODELED_HINT_SCHEMA = "mindie-unmodeled-structure-hint/1"
OP_CFG = profile_section("operators")
TIMING_CFG = profile_section("timing")

DTYPE_NAMES: dict[str, str] = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
    "int8": "int8",
    "int32": "int32",
    "int64": "int64",
    "uint64": "uint64",
    "uint8": "uint8",
    "bool": "bool",
    "w4a8": "int8",
    "int4": "int8",
    "fp8": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
    "float8_e4m3fn": "float8_e4m3fn",
    "fp8_e5m2": "float8_e5m2",
    "float8_e5m2": "float8_e5m2",
    "mxfp8": "int8",
    "mxfp4": "int8",
    "fp4_e2m1": "uint8",
    "float4_e2m1": "uint8",
    "float4_e2m1fn_x2": "uint8",
    "hif8": "uint8",
}
ELEMENT_BYTES: dict[str, int] = {
    str(key): int(val) for key, val in TIMING_CFG["element_bytes"].items()
}
ELEMENT_BYTES["uint64"] = ELEMENT_BYTES["int64"]
FLOAT32 = "float32"
BFLOAT16 = "bfloat16"
INT8 = "int8"
INT32 = "int32"
INT64 = "int64"
UINT8 = "uint8"
_FA_COMPRESSED_MASK_DIM = int(OP_CFG["fa_compressed_mask_dim"])
FA_CAUSAL_MASK_SHAPE = (_FA_COMPRESSED_MASK_DIM, _FA_COMPRESSED_MASK_DIM)
FA_CAUSAL_MASK_BYTES = math.prod(FA_CAUSAL_MASK_SHAPE) * ELEMENT_BYTES[UINT8]
FA_CAUSAL_SPARSE_MODE = int(OP_CFG["fa_left_up_causal_sparse_mode"])
FA_RIGHT_DOWN_CAUSAL_SPARSE_MODE = int(OP_CFG["fa_right_down_causal_sparse_mode"])
_ATTENTION_FLOPS_FACTOR = int(profile_section("sku_microbench")["attention_flops_factor"])
_OPS_NAMESPACES = ("npu", "cann_ops_transformer", "_C_ascend", "vllm", "mindie", "xllm_ops", "triton", "catlass")
A5_ONLY_FP8_DTYPES = frozenset({
    "fp8", "fp8_e4m3", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2",
    "mxfp8", "mxfp4", "fp4_e2m1", "float4_e2m1", "float4_e2m1fn_x2", "hif8",
})
_L2_EVICT_MULTIPLE = int(TIMING_CFG["l2_evict_multiple"])


def validate_dtype_for_arch(dtype: str, soc_arch: str | None = None) -> None:
    """Gate native FP8/MXFP8/MXFP4/HiF8 by Ascend arch (enabled on A5, refused on A2/A3)."""
    norm = str(dtype or "").strip().lower()
    arch = str(soc_arch or "").strip().upper()
    if norm in A5_ONLY_FP8_DTYPES and arch != "A5":
        raise ProfilerUsageError(
            f"bench_native_fp8_unsupported_on_{arch.lower() or 'non_a5'}: "
            f"{norm!r} requires Ascend A5 (950); use bf16, fp16, int8, or w4a8 on {arch or 'A2/A3'}"
        )


def verify_cold_eviction(
    touched_bytes_per_repeat: int,
    num_distinct_slots: int,
    l2_bytes: int,
    *,
    explicit_l2_flush: bool = False,
) -> dict[str, Any]:
    """Certify cold-HBM eviction strictly over touched cache lines (> 2x L2 or explicit flush)."""
    distinct_touched = max(0, int(touched_bytes_per_repeat)) * max(1, int(num_distinct_slots))
    threshold = _L2_EVICT_MULTIPLE * max(0, int(l2_bytes))
    verified = bool(explicit_l2_flush or (l2_bytes > 0 and distinct_touched > threshold))
    return {
        "touched_bytes": distinct_touched,
        "required_bytes": threshold,
        "cold_coverage_verified": verified,
        "explicit_l2_flush": bool(explicit_l2_flush),
        "qualified": verified,
    }


def causal_attention_pairs(query_len: int, kv_len: int) -> int:
    """Count pairs on and below the upper-left causal diagonal."""
    diagonal = min(query_len, kv_len)
    return diagonal * (diagonal + 1) // 2 + (query_len - diagonal) * kv_len


def right_aligned_causal_pairs(query_len: int, kv_len: int) -> int:
    """Count pairs on and below the bottom-right causal diagonal (``sparse_mode=3``)."""
    q, k = max(0, int(query_len)), max(0, int(kv_len))
    if k >= q:
        return q * k - q * (q - 1) // 2
    return k * (k + 1) // 2


def matmul_flops(m: int, k: int, n: int) -> int:
    return 2 * m * k * n


def attention_flops(query_key_pairs: int, heads: int, head_dim: int) -> int:
    return _ATTENTION_FLOPS_FACTOR * heads * query_key_pairs * head_dim


class BenchUnmodeledOperatorError(ProfilerUsageError, ValueError):
    """Hard fail-fast error for unknown builders or missing NPU/fla/Triton ops."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        code: str = "bench_builder_unavailable",
    ) -> None:
        normalized = dict(payload)
        normalized.setdefault("schema", UNMODELED_HINT_SCHEMA)
        self.payload: dict[str, Any] = normalized
        self.hint: dict[str, Any] = normalized
        self.code = str(code)
        super().__init__(f"{self.code}: {json.dumps(self.payload, sort_keys=True)}")


UnmodeledCapabilityError = BenchUnmodeledOperatorError


def unmodeled_payload(
    case: Mapping[str, Any],
    *,
    builder: str,
    upstream_abi: str,
    reason: str,
    candidates: Sequence[str] = (),
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-conformant ``mindie-unmodeled-structure-hint/1`` dict."""
    shape = shape_of(case)
    ctx_meta = (context or {}).get("_case_meta")
    sources: list[Mapping[str, Any]] = [case]
    for key in ("metadata", "meta"):
        candidate = case.get(key)
        if isinstance(candidate, Mapping):
            sources.append(candidate)
    if isinstance(ctx_meta, Mapping):
        sources.append(ctx_meta)

    def field(key: str, default: Any) -> Any:
        for source in sources:
            value = source.get(key)
            if value is not None and value != "":
                return value
        return default

    raw_dtypes = field("dtypes", ())
    dtypes = (
        [str(item) for item in raw_dtypes]
        if isinstance(raw_dtypes, (list, tuple))
        else [str(field("dtype", ""))]
    )
    raw_ls = field("local_shape", None)
    local_shape = (
        list(raw_ls)
        if isinstance(raw_ls, (list, tuple)) and raw_ls
        else dict(shape)
    )
    try:
        layer_idx = int(field("layer_idx", -1))
    except (TypeError, ValueError):
        layer_idx = -1
    meta = next((item for item in sources if item is not case), {})
    return {
        "schema": UNMODELED_HINT_SCHEMA,
        "builder": str(builder),
        "upstream_abi": str(upstream_abi),
        "reason": str(reason),
        "candidates_checked": [str(item) for item in candidates],
        "model_id": str(field("model_id", "")),
        "layer_idx": layer_idx,
        "family": str(field("family", "")),
        "recipe": str(field("recipe", "")),
        "implementation": str(field("implementation", field("op", ""))),
        "local_shape": local_shape,
        "dtypes": dtypes,
        "metadata": dict(meta) if isinstance(meta, Mapping) else {},
        "agent_action": (
            "inspect upstream kernel ABI in vllm-ascend/cann/fla and register "
            "explicit PhysicalRecipe + bench operator builder"
        ),
    }


def raise_unmodeled(
    case: Mapping[str, Any],
    *,
    builder: str,
    upstream_abi: str,
    reason: str,
    candidates: Sequence[str] = (),
    code: str = "bench_builder_unavailable",
    context: Mapping[str, Any] | None = None,
) -> None:
    """Raise ``BenchUnmodeledOperatorError`` with full structural provenance."""
    raise BenchUnmodeledOperatorError(
        unmodeled_payload(
            case, builder=builder, upstream_abi=upstream_abi,
            reason=reason, candidates=candidates, context=context,
        ),
        code=code,
    )


def npu_runtime_available() -> bool:
    """Check for the top-level device runtime without importing it."""
    return importlib.util.find_spec("torch_npu") is not None


def has_npu_surface(torch: Any, context: Mapping[str, Any] | None = None) -> bool:
    """Return True when an NPU surface, override table or smoke flag is active."""
    ctx = context or {}
    if ctx.get("allow_cpu_smoke") or ctx.get("op_overrides") or ctx.get("extra_ops"):
        return True
    if ctx.get("torch_npu") is not None or getattr(torch, "npu", None) is not None:
        return True
    ops = getattr(torch, "ops", None)
    return any(getattr(ops, ns, None) is not None for ns in _OPS_NAMESPACES)


def require_npu_surface(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any] | None,
    *,
    builder: str,
    upstream_abi: str,
) -> None:
    """Refuse silent host-CPU execution when no NPU surface is bound."""
    if not has_npu_surface(torch, context):
        raise_unmodeled(
            case, builder=builder, upstream_abi=upstream_abi,
            reason="npu_runtime_surface_unavailable", context=context,
        )


_TRITON_PROPS_READY = False
_VLLM_ASCEND_ENV_BOOTSTRAPPED = False
_VLLM_ASCEND_CUSTOM_OPS_READY = False
_TRITON_UTILS_MODULE = "vllm_ascend.ops.triton.triton_utils"
_VLLM_ASCEND_UTILS_MODULE = "vllm_ascend.utils"
_VLLM_ASCEND_C_MODULE = "vllm_ascend.vllm_ascend_C"
_KV_WRITE_CACHE_BUILDERS = frozenset({
    "scatter_pa_kv_cache",
    "kv_compress_epilog",
    "scatter_index_cache",
    "mla_kv_compressor",
    "key_pool",
    "indexer_quant_cache",
})
_KV_SCAN_INDEXER_BUILDERS = frozenset({"lightning_indexer", "pool_key_indexer"})
_KV_WRITE_POOL_MULTIPLIER = int(OP_CFG["kv_write_pool_multiplier"])
_SIM_BATCH_MLA_MIN_STRIDE_RANK = int(OP_CFG["sim_batch_mla_min_stride_rank"])


def _call_bootstrap_custom_op_env(boot: Callable[..., Any]) -> None:
    """Enable vendor libraries when the bootstrap hook accepts the keyword."""
    code = getattr(boot, "__code__", None)
    if code is not None and not code.co_flags & 0x08:  # CO_VARKEYWORDS
        keyword_params = code.co_varnames[code.co_posonlyargcount:code.co_argcount + code.co_kwonlyargcount]
        if "include_vendor_lib" not in keyword_params:
            boot()
            return
    boot(include_vendor_lib=True)


def _prepend_env_path(var_name: str, entry: str) -> None:
    """Idempotently prepend ``entry`` to a colon-separated environment path variable."""
    existing = os.environ.get(var_name, "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if entry not in parts:
        os.environ[var_name] = os.pathsep.join([entry, *parts]) if parts else entry


def _merge_env_path(existing: str, entries: Sequence[str]) -> str:
    """Idempotently prepend ``entries`` to a colon-separated environment path value."""
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    ordered: list[str] = []
    for entry in entries:
        if entry and entry not in ordered and entry not in parts:
            ordered.append(entry)
    return os.pathsep.join([*ordered, *parts])


def _discover_custom_op_vendor_dirs() -> tuple[list[str], list[str]]:
    """Locate custom CANN OPP vendor dirs & op_api/lib dirs via stdlib ``find_spec``."""
    vendor_dirs: list[str] = []
    lib_dirs: list[str] = []
    for pkg_name, preferred_vendor in (
        ("vllm_ascend", "custom_transformer"),
        ("fla_npu", "fla_npu_transformer"),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except TimeoutError:
            raise
        except (ImportError, ValueError, OSError) as exc:
            _LOGGER.warning("Could not locate optional package %s: %s", pkg_name, str(exc))
            continue
        if spec is None:
            continue
        pkg_dirs: list[str] = []
        if spec.submodule_search_locations:
            pkg_dirs.extend(str(loc) for loc in spec.submodule_search_locations if loc)
        elif spec.origin:
            pkg_dirs.append(os.path.dirname(os.path.abspath(spec.origin)))
        for pkg_dir in pkg_dirs:
            for vendors_root in (
                os.path.join(pkg_dir, "_cann_ops_custom", "vendors"),
                os.path.join(pkg_dir, "opp", "vendors"),
                os.path.join(pkg_dir, "vendors"),
            ):
                if not os.path.isdir(vendors_root):
                    continue
                preferred = os.path.join(vendors_root, preferred_vendor)
                names = sorted(
                    name
                    for name in os.listdir(vendors_root)
                    if os.path.isdir(os.path.join(vendors_root, name))
                )
                candidates = [os.path.join(vendors_root, name) for name in names]
                if os.path.isdir(preferred) and preferred in candidates:
                    candidates = [preferred, *[c for c in candidates if c != preferred]]
                for vendor_path in candidates:
                    if vendor_path not in vendor_dirs:
                        vendor_dirs.append(vendor_path)
                    vendor_lib = os.path.join(vendor_path, "op_api", "lib")
                    if os.path.isdir(vendor_lib) and vendor_lib not in lib_dirs:
                        lib_dirs.append(vendor_lib)
    return vendor_dirs, lib_dirs


def discover_custom_op_env_overrides(
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build pre-exec ``ASCEND_CUSTOM_OPP_PATH`` & ``LD_LIBRARY_PATH`` overrides without importing ``torch_npu``."""
    vendor_dirs, lib_dirs = _discover_custom_op_vendor_dirs()
    if not vendor_dirs and not lib_dirs:
        return {}
    env_src = os.environ if base_env is None else base_env
    overrides: dict[str, str] = {}
    if vendor_dirs:
        overrides["ASCEND_CUSTOM_OPP_PATH"] = _merge_env_path(
            env_src.get("ASCEND_CUSTOM_OPP_PATH", ""), vendor_dirs,
        )
    if lib_dirs:
        overrides["LD_LIBRARY_PATH"] = _merge_env_path(
            env_src.get("LD_LIBRARY_PATH", ""), lib_dirs,
        )
    return overrides


def _bootstrap_vllm_ascend_opp_paths_stdlib() -> bool:
    """Populate ``ASCEND_CUSTOM_OPP_PATH`` & ``LD_LIBRARY_PATH`` via ``find_spec`` without importing ``torch_npu``.

    ``vllm_ascend.utils`` imports ``torch_npu`` at module top level, so locating
    ``<vllm_ascend>/_cann_ops_custom/vendors/custom_transformer`` (and ``fla_npu``
    vendors) via stdlib ``importlib.util.find_spec`` ensures ``ASCEND_CUSTOM_OPP_PATH``
    is set strictly BEFORE ``import torch_npu`` and BEFORE ``aclInit()`` ever execute.
    Avoids ``ctypes.CDLL(..., RTLD_GLOBAL)`` on ``libcust_opapi.so``, which collides
    with CANN's own C++ static destructors (``double free or corruption (!prev)``)
    at process exit on Ascend A5.
    """
    vendor_dirs, lib_dirs = _discover_custom_op_vendor_dirs()
    if not vendor_dirs and not lib_dirs:
        return False
    for vendor_path in reversed(vendor_dirs):
        _prepend_env_path("ASCEND_CUSTOM_OPP_PATH", vendor_path)
    for lib_dir in reversed(lib_dirs):
        _prepend_env_path("LD_LIBRARY_PATH", lib_dir)
    return True


def bootstrap_vllm_ascend_custom_op_env(
    *,
    allow_cpu_smoke: bool = False,
    extra_modules: Mapping[str, Any] | None = None,
) -> bool:
    """Set ``ASCEND_CUSTOM_OPP_PATH`` & vendor lib paths BEFORE ``import torch_npu`` / ``aclInit()``.

    CANN's ``aclInit()`` reads ``ASCEND_CUSTOM_OPP_PATH`` once at runtime init;
    setting it afterward causes ``EZ9903`` (``AttnResFwd``) and ``EZ1008``
    (``HcPre_0``/``HcPost_0``) on live silicon. Uses stdlib ``find_spec`` before
    ``vllm_ascend.utils`` is loaded so ``torch_npu`` is NEVER imported prematurely,
    and delegates to ``vllm_ascend.utils.bootstrap_custom_op_env(include_vendor_lib=True)``
    once ``vllm_ascend.utils`` is loaded. Strictly guarded by ``allow_cpu_smoke``
    so pure-CPU paths stay ``DEV-ZERO-CTX``.
    """
    global _VLLM_ASCEND_ENV_BOOTSTRAPPED
    if allow_cpu_smoke:
        return False
    if isinstance(extra_modules, Mapping) and _VLLM_ASCEND_UTILS_MODULE in extra_modules:
        utils_mod = extra_modules.get(_VLLM_ASCEND_UTILS_MODULE)
        boot = getattr(utils_mod, "bootstrap_custom_op_env", None) if utils_mod is not None else None
        if callable(boot):
            _call_bootstrap_custom_op_env(boot)
            return True
        return False
    if _VLLM_ASCEND_ENV_BOOTSTRAPPED:
        return True
    booted = _bootstrap_vllm_ascend_opp_paths_stdlib()
    loaded_utils = sys.modules.get(_VLLM_ASCEND_UTILS_MODULE)
    if loaded_utils is not None:
        boot = getattr(loaded_utils, "bootstrap_custom_op_env", None)
        if callable(boot):
            _call_bootstrap_custom_op_env(boot)
            booted = True
    if booted:
        _VLLM_ASCEND_ENV_BOOTSTRAPPED = True
    return booted


def _is_live_torch_npu_runtime(torch: Any, context: Mapping[str, Any] | None) -> bool:
    """True only when a real ``torch``/``torch_npu`` runtime (not CPU smoke/stub) is active."""
    ctx = context or {}
    if ctx.get("allow_cpu_smoke"):
        return False
    if not isinstance(torch, types.ModuleType):
        return False
    explicit_npu = ctx.get("torch_npu")
    if isinstance(explicit_npu, types.ModuleType) or isinstance(getattr(torch, "npu", None), types.ModuleType):
        return True
    return isinstance(sys.modules.get("torch_npu"), types.ModuleType)


def ensure_vllm_ascend_custom_ops(
    torch: Any, context: Mapping[str, Any] | None = None
) -> bool:
    """Idempotently bootstrap ``vllm_ascend.vllm_ascend_C`` (``torch.ops._C_ascend``) on live NPU.

    On Ascend A5, ``vllm_ascend.utils.enable_custom_op()`` is a no-op because
    ``RUNTIME_CUSTOM_OPS`` is disabled; calling
    ``bootstrap_custom_op_env(include_vendor_lib=True)`` and importing
    ``vllm_ascend.vllm_ascend_C`` directly registers ``_C_ascend`` ops
    (``attn_res_fwd``, ``npu_hc_pre_v2``, ``npu_hc_pre_v3``, ``npu_hc_post``) across
    both A3 and A5 without importing anything on pure-CPU paths (``DEV-ZERO-CTX``).
    """
    global _VLLM_ASCEND_CUSTOM_OPS_READY, _VLLM_ASCEND_ENV_BOOTSTRAPPED
    ctx = context or {}
    modules = ctx.get("extra_modules")
    if isinstance(modules, Mapping) and (
        _VLLM_ASCEND_UTILS_MODULE in modules or _VLLM_ASCEND_C_MODULE in modules
    ):
        utils_mod = modules.get(_VLLM_ASCEND_UTILS_MODULE)
        boot = getattr(utils_mod, "bootstrap_custom_op_env", None) if utils_mod is not None else None
        if callable(boot):
            _call_bootstrap_custom_op_env(boot)
        return True
    if _VLLM_ASCEND_CUSTOM_OPS_READY:
        return True
    if not _is_live_torch_npu_runtime(torch, ctx):
        return False
    try:
        utils_mod = importlib.import_module(_VLLM_ASCEND_UTILS_MODULE)
    except ImportError as exc:
        _LOGGER.warning("Could not load vLLM Ascend custom operators: %s", str(exc))
        return False
    boot = getattr(utils_mod, "bootstrap_custom_op_env", None)
    if callable(boot):
        _call_bootstrap_custom_op_env(boot)
        _VLLM_ASCEND_ENV_BOOTSTRAPPED = True
    try:
        importlib.import_module(_VLLM_ASCEND_C_MODULE)
    except TimeoutError:
        raise
    except Exception as exc:
        _LOGGER.warning("Could not load vLLM Ascend custom operators: %s", str(exc))
        return False
    _VLLM_ASCEND_CUSTOM_OPS_READY = True
    return True


def ensure_triton_device_properties(
    torch: Any, context: Mapping[str, Any] | None = None
) -> bool:
    """Idempotently call ``vllm_ascend.ops.triton.triton_utils.init_device_properties_triton()``.

    Standalone ``mindie-profiler`` bench workers never instantiate ``NPUWorker``,
    so Triton kernels relying on ``get_vectorcore_num()`` / ``get_aicore_num()`` /
    ``get_ub_size_bytes()`` (e.g. RoPE, ``split_qkv_rmsnorm_rope``, ``fused_gdn_gating``,
    ``muls_add``) otherwise fail with ``Device properties not initialized``.
    """
    global _TRITON_PROPS_READY
    ctx = context or {}
    modules = ctx.get("extra_modules")
    if isinstance(modules, Mapping) and _TRITON_UTILS_MODULE in modules:
        triton_utils = modules[_TRITON_UTILS_MODULE]
        init_fn = getattr(triton_utils, "init_device_properties_triton", None)
        if callable(init_fn):
            init_fn()
            return True
        return False
    if _TRITON_PROPS_READY:
        return True
    if not _is_live_torch_npu_runtime(torch, ctx):
        return False
    try:
        triton_utils = importlib.import_module(_TRITON_UTILS_MODULE)
        init_fn = getattr(triton_utils, "init_device_properties_triton", None)
        if not callable(init_fn):
            return False
        init_fn()
    except TimeoutError:
        raise
    except Exception as exc:
        _LOGGER.warning("Could not initialize Triton device properties: %s", str(exc))
        return False
    _TRITON_PROPS_READY = True
    return True


def _needs_triton_device_properties(op: Any, extra_modules: Sequence[str]) -> bool:
    if any(
        str(mod).startswith((
            "vllm_ascend.ops.triton",
            "vllm_ascend.models.",
            "vllm.third_party.flash_linear_attention",
        ))
        for mod in extra_modules
    ):
        return True
    mod_name = str(getattr(op, "__module__", "") or "")
    if mod_name.startswith((
        "vllm_ascend.ops.triton",
        "vllm_ascend.ops.rotary_embedding",
        "vllm.third_party.flash_linear_attention",
        "triton",
    )):
        return True
    qual = str(getattr(op, "_qualified_op_name", "") or "")
    return qual.startswith("vllm::")


def _lazy_module(name: str, context: Mapping[str, Any] | None) -> Any:
    ctx = context or {}
    modules = ctx.get("extra_modules")
    if isinstance(modules, Mapping) and name in modules:
        return modules[name]
    torch_obj = ctx.get("torch")
    if torch_obj is not None and not isinstance(torch_obj, types.ModuleType):
        return None
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    if not has_npu_surface(torch_obj, ctx):
        return None
    try:
        return importlib.import_module(name)
    except TimeoutError:
        raise
    except Exception as exc:
        _LOGGER.warning("Could not import optional benchmark module %s: %s", name, str(exc))
        return None


def resolve_op(
    torch: Any,
    name: str,
    *,
    context: Mapping[str, Any] | None = None,
    extra_modules: Sequence[str] = (),
    allow_torch_attr: bool = True,
) -> Any:
    """Resolve one operator packet without ``inspect.signature``."""
    ctx = context or {}
    for table_key in ("op_overrides", "extra_ops"):
        overrides = ctx.get(table_key)
        if isinstance(overrides, Mapping) and callable(overrides.get(name)):
            return overrides[name]
    explicit_npu = ctx.get("torch_npu")
    npu_holders = (
        (explicit_npu, getattr(torch, "npu", None))
        if explicit_npu is not None
        else (
            (sys.modules.get("torch_npu"), getattr(torch, "npu", None))
            if isinstance(torch, types.ModuleType)
            else (getattr(torch, "npu", None),)
        )
    )
    for holder in npu_holders:
        candidate = getattr(holder, name, None) if holder is not None else None
        if callable(candidate):
            return candidate
    ops = getattr(torch, "ops", None)
    for ns in _OPS_NAMESPACES:
        container = getattr(ops, ns, None) if ops is not None else None
        candidate = getattr(container, name, None) if container is not None else None
        if callable(candidate):
            return candidate
    for mod_name in ("cann_ops_transformer", *extra_modules):
        mod = _lazy_module(mod_name, {**ctx, "torch": torch})
        candidate = getattr(mod, name, None) if mod is not None else None
        if callable(candidate):
            return candidate
    if allow_torch_attr:
        direct = getattr(torch, name, None)
        if callable(direct):
            return direct
    return None


def resolved_kernel_name(
    torch: Any,
    op: Any,
    candidates: Sequence[str],
    context: Mapping[str, Any],
    *,
    extra_modules: Sequence[str] = (),
) -> str:
    """Resolve the candidate alias that produced the kernel."""
    declared = str(getattr(op, "__name__", "") or "")
    if declared.startswith("npu_") or declared in candidates:
        return declared
    for name in candidates:
        if resolve_op(
            torch, name, context=context, extra_modules=extra_modules, allow_torch_attr=False
        ) is op:
            return name
    return declared


def require_kernel(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any] | None,
    candidates: Sequence[str],
    *,
    builder: str,
    upstream_abi: str,
    extra_modules: Sequence[str] = (),
) -> Callable[..., Any]:
    """Resolve the first installed fused kernel or raise fail-fast."""
    require_npu_surface(torch, case, context, builder=builder, upstream_abi=upstream_abi)
    ctx = context or {}
    for table_key in ("op_overrides", "extra_ops"):
        overrides = ctx.get(table_key)
        if isinstance(overrides, Mapping) and callable(overrides.get(builder)):
            op = overrides[builder]
            if _needs_triton_device_properties(op, extra_modules):
                ensure_triton_device_properties(torch, context)
            return op
    for attempt in range(2):
        for name in candidates:
            op = resolve_op(
                torch, name, context=context, extra_modules=extra_modules, allow_torch_attr=False
            )
            if callable(op):
                if _needs_triton_device_properties(op, extra_modules):
                    ensure_triton_device_properties(torch, context)
                return op
        if attempt == 0 and ensure_vllm_ascend_custom_ops(torch, context):
            continue
        break
    raise_unmodeled(
        case,
        builder=builder,
        upstream_abi=upstream_abi,
        reason=f"missing_kernel:{candidates[0] if candidates else upstream_abi}",
        candidates=candidates,
        context=context,
    )
    raise AssertionError("unreachable")


def torch_dtype(torch: Any, name: Any) -> Any:
    mapped = DTYPE_NAMES.get(str(name or "").strip().lower())
    return getattr(torch, mapped, None) if mapped is not None else None


def resolve_npu_dtype(
    torch: Any,
    context: Mapping[str, Any] | None,
    name: str,
    *,
    fallback_attr: str | None = None,
) -> Any:
    """Resolve CANN/torch_npu semantic dtype enum (e.g. ``float4_e2m1fn_x2``, ``float8_e8m0fnu``)."""
    if fallback_attr is not None and fallback_attr != name:
        raise ProfilerUsageError(f"bench_semantic_dtype_alias_invalid: {name} -> {fallback_attr}")
    ctx = context or {}
    explicit_npu = ctx.get("torch_npu")
    holders = (
        (explicit_npu, getattr(torch, "npu", None), torch)
        if explicit_npu is not None
        else (sys.modules.get("torch_npu"), getattr(torch, "npu", None), torch)
    )
    for holder in holders:
        if holder is None:
            continue
        val = getattr(holder, name, None)
        if (val is not None and not callable(val)
                and val is not getattr(torch, UINT8, None)
                and val is not getattr(torch, INT8, None)):
            return val
    return None


def element_bytes(dtype: Any) -> int:
    if dtype is not None and not isinstance(dtype, (str, bytes, bool)):
        if isinstance(dtype, int):
            return max(1, int(dtype))
        elem_size = getattr(dtype, "element_size", None)
        if callable(elem_size):
            val = elem_size()
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        if not callable(getattr(dtype, "numel", None)):
            for attr in ("itemsize", "nbytes"):
                val = getattr(dtype, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
    norm = str(dtype or "").strip().lower().removeprefix("torch.")
    if norm in ELEMENT_BYTES:
        return ELEMENT_BYTES[norm]
    mapped = DTYPE_NAMES.get(norm)
    if mapped and mapped in ELEMENT_BYTES:
        return ELEMENT_BYTES[mapped]
    return 2


def device_of(context: Mapping[str, Any]) -> str:
    ordinal = ((context or {}).get("device") or {}).get("ordinal", 0)
    return f"npu:{int(ordinal)}"


def shape_of(case: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = case.get("shape")
    return raw if isinstance(raw, Mapping) else {}


def record_actual_shape(context: Mapping[str, Any], **dims: Any) -> None:
    """Report resolved operand dimensions to a caller collecting shape evidence."""
    actual = context.get("_actual_shape")
    if isinstance(actual, dict):
        actual.update(dims)
        node_id = context.get("_active_node_id")
        if node_id:
            node_shapes = actual.setdefault("node_shapes", {})
            if isinstance(node_shapes, dict):
                node_shapes.setdefault(str(node_id), {}).update(dims)


_DISPATCH_DIMENSIONS = frozenset({
    "m", "n", "k", "e", "tokens", "width", "heads", "kv_heads", "head_dim",
    "kv_len", "seq_len",
    "top_k", "topk", "sparse_count", "group_size", "bytes", "nbytes",
})


def _batch_total_kv_len_matches(
    requested: Mapping[str, Any], actual: Mapping[str, Any]
) -> bool:
    if actual.get("kv_len_semantics") != "batch_total":
        return False
    req_kv = _optional_positive_int(requested.get("kv_len"))
    act_kv = _optional_positive_int(actual.get("kv_len"))
    seqs = _optional_positive_int(actual.get("sequences") or requested.get("sequences"))
    if req_kv is None or act_kv is None or seqs is None:
        return False
    if actual.get("total_kv_tokens") is not None:
        total_kv = _optional_positive_int(actual.get("total_kv_tokens"))
        return total_kv is not None and total_kv == req_kv and act_kv == -(-req_kv // seqs)
    return act_kv * seqs == req_kv


def shape_evidence_problem(requested: Mapping[str, Any], actual: Mapping[str, Any]) -> str | None:
    """Reject conflicting geometry and missing declared dispatch dimensions."""
    shared = requested.keys() & actual.keys()
    for key in shared:
        if key == "kv_len" and actual.get("kv_len_semantics") == "batch_total":
            if _batch_total_kv_len_matches(requested, actual):
                continue
            return "mismatch"
        if requested[key] == actual[key]:
            continue
        return "mismatch"
    if requested and (not shared or _DISPATCH_DIMENSIONS.intersection(requested.keys() - shared)):
        return "missing"
    return None


def dim_int(shape: Mapping[str, Any], key: str, default: int | None = None) -> int:
    value = shape.get(key, default)
    parsed = _optional_positive_int(value)
    if parsed is None:
        raise ProfilerUsageError(f"bench_dimension_invalid: {key}={value!r}")
    return parsed


def _optional_positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0 and value.is_integer():
        return int(value)
    return None


def _page_geometry_of(case: Mapping[str, Any], shape: Mapping[str, Any]) -> Mapping[str, Any] | None:
    canonical = case.get("canonical_key")
    canonical_shape = canonical.get("canonical_shapes") if isinstance(canonical, Mapping) else None
    for source in (case, shape, canonical, canonical_shape):
        if isinstance(source, Mapping) and isinstance(geometry := source.get("page_geometry"), Mapping):
            return geometry
    return None


def resolve_kv_block_size(
    case: Mapping[str, Any],
    shape: Mapping[str, Any] | None = None,
    *,
    default: int | None = None,
) -> int:
    """Resolve KV page/block size from page_geometry, shape, case, or CanonicalKernelKey."""
    shp = shape if shape is not None else shape_of(case)
    canonical = case.get("canonical_key")
    canonical = canonical if isinstance(canonical, Mapping) else {}
    keys = ("page_tokens", "block_size", "kv_kernel_block_size", "kv_allocator_block_size")
    declared = set()
    canonical_shape = canonical.get("canonical_shapes")
    for source in (shp, case, canonical, canonical_shape):
        if not isinstance(source, Mapping):
            continue
        declared.update(
            dim_int(source, key) for key in keys
            if key in source and not (
                source is canonical and key in {"kv_kernel_block_size", "kv_allocator_block_size"}
                and source[key] is None
            )
        )
        if "page_geometry" not in source or (source is canonical and source["page_geometry"] is None):
            continue
        geometry = source["page_geometry"]
        if not isinstance(geometry, Mapping):
            raise ProfilerUsageError("bench_kv_page_geometry_invalid")
        declared.update(dim_int(geometry, key) for key in keys if key in geometry)
    if len(declared) > 1:
        raise ProfilerUsageError(f"bench_kv_block_size_conflict: {sorted(declared)}")
    if declared:
        return declared.pop()
    return dim_int({}, "block_size", default)


def resolve_topk_dim(
    shape: Mapping[str, Any],
    default: int,
    *,
    keys: Sequence[str] = ("top_k", "topk", "sparse_count"),
) -> tuple[int, str | None]:
    """Return ``(value, matched_key)`` across canonical top-k / sparse-count aliases."""
    for key in keys:
        if key in shape:
            return dim_int(shape, key, default), key
    return dim_int({}, keys[0] if keys else "top_k", default), None


_HEAD_COUNT_KEYS = ("heads", "q_heads", "num_heads")
_ND_HEAD_KEYS = ("heads", "num_heads", "q_heads", "kv_heads", "num_kv_heads")


def resolve_stride_dims(
    case: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> tuple[int, ...] | None:
    """Recover trailing ``(d_1, ..., d_{R-1})`` from contiguous 3D/4D+ ``strides['input']``."""
    ckey = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    meta = (context or {}).get("_case_meta") if isinstance(context, Mapping) else None
    meta_map = meta if isinstance(meta, Mapping) else {}
    in_stride = _input_strides_of(case, ckey, meta_map)
    if in_stride is None or len(in_stride) <= 2:
        return None
    parsed: list[int] = []
    for raw in in_stride:
        val = _optional_positive_int(raw)
        if val is None:
            return None
        parsed.append(val)
    if parsed[-1] != 1:
        return None
    tail: list[int] = []
    for idx in range(len(parsed) - 1):
        curr, nxt = parsed[idx], parsed[idx + 1]
        if curr < nxt or curr % nxt != 0:
            return None
        tail.append(curr // nxt)
    return tuple(tail)


def resolve_head_count(
    case: Mapping[str, Any],
    shape: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
    *,
    default: int | None = None,
) -> int:
    """Require a consistent head count from explicit dimensions or tensor geometry.

    Existing builder calls may still pass the default keyword. Admission always
    requires physical evidence.
    """
    shp = shape if shape is not None else shape_of(case)
    canonical = case.get("canonical_key")
    canonical = canonical if isinstance(canonical, Mapping) else {}
    meta = (context or {}).get("_case_meta")
    meta = meta if isinstance(meta, Mapping) else {}
    canonical_shape = canonical.get("canonical_shapes")
    layouts = case.get("layouts") or canonical.get("layouts")
    layout = str(
        shp.get("input_layout") or shp.get("query_layout")
        or (layouts.get("input") if isinstance(layouts, Mapping) else None) or case.get("layout") or ""
    ).upper()
    builder = case.get("builder") or canonical.get("bench_builder")
    counts = {
        dim_int(source, key)
        for source in (shp, case, canonical_shape, meta)
        if isinstance(source, Mapping)
        for key in _HEAD_COUNT_KEYS if key in source
    }
    for source in (case, canonical, meta):
        strides = source.get("strides")
        if strides is not None and not isinstance(strides, Mapping):
            raise ProfilerUsageError("bench_head_stride_invalid")
        if isinstance(strides, Mapping) and "input" in strides:
            tail = resolve_stride_dims(source)
            if tail is not None:
                head_axis = -3 if (
                    (len(tail) == 3 and layout == "BNSD")
                    or (len(tail) == 4 and builder == "absorbed_mla")
                ) else -2
                counts.add(tail[head_axis])
            else:
                raw = strides["input"]
                # A contiguous 2D input has no separate head axis.
                if (not isinstance(raw, (tuple, list)) or len(raw) != 2
                        or _optional_positive_int(raw[0]) is None or _optional_positive_int(raw[1]) != 1):
                    raise ProfilerUsageError("bench_head_stride_invalid")
        local = source.get("local_shape")
        if local is not None:
            if not isinstance(local, (list, tuple)) or not local:
                raise ProfilerUsageError("bench_head_local_shape_invalid")
            dims = tuple(dim_int({"local_shape": value}, "local_shape") for value in local)
            if len(dims) > 2:
                head_axis = -3 if (
                    (len(dims) == 4 and layout == "BNSD")
                    or (len(dims) == 5 and builder == "absorbed_mla")
                ) else -2
                counts.add(dims[head_axis])
    if len(counts) != 1:
        raise ProfilerUsageError(f"bench_head_count_unresolved: evidence={sorted(counts)}")
    return counts.pop()


def resolve_indexer_head_dims(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    width: int,
    context: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    """Resolve ``(heads, head_dim)`` for indexer ops from shape, 3D/4D input strides, or slot_stride."""
    explicit_heads = next(
        (_optional_positive_int(shape.get(k)) for k in _HEAD_COUNT_KEYS if shape.get(k) is not None),
        None,
    )
    has_heads = explicit_heads is not None
    has_head_dim = shape.get("head_dim") is not None
    if has_heads and has_head_dim:
        return explicit_heads, dim_int(shape, "head_dim", width)
    stride_tail = resolve_stride_dims(case, context)
    stride_heads: int | None = stride_tail[len(stride_tail) - 2] if (stride_tail and len(stride_tail) >= 2) else None
    stride_head_dim: int | None = stride_tail[-1] if stride_tail else None
    page_geo = _page_geometry_of(case, shape)
    slot_stride = _optional_positive_int(page_geo.get("slot_stride")) if page_geo is not None else None
    if has_head_dim:
        head_dim = dim_int(shape, "head_dim", width)
    elif stride_head_dim is not None:
        head_dim = stride_head_dim
    elif slot_stride is not None and slot_stride < width and width % slot_stride == 0:
        head_dim = slot_stride
    else:
        head_dim = max(1, int(width))
    if has_heads:
        heads = explicit_heads
    elif stride_heads is not None:
        heads = stride_heads
    elif not has_head_dim and slot_stride is not None and head_dim == slot_stride and width % slot_stride == 0:
        heads = max(1, width // slot_stride)
    else:
        heads = 1
    return heads, head_dim


@dataclass(frozen=True)
class KvSequenceGeometry:
    """Single-source per-sequence query & KV geometry for attention, MLA, indexer, and KV builders.

    Contract aligned with ``mindie_sim`` ``canonical_shapes``:
      * ``tokens`` is total query tokens across the batch (``sum(q_lens)``).
      * ``sequences`` is active batch size ``B`` clamped to ``[1, tokens]``.
      * ``kv_len`` and ``seq_len`` are ALWAYS **per-sequence** KV lengths ``S_kv``
        (never divided across ``sequences``).
      * ``total_kv_tokens == sum(kv_lens)`` scales linearly with ``sequences``.
    """

    tokens: int
    sequences: int
    q_lens: tuple[int, ...]
    max_q: int
    cu_q_lens: tuple[int, ...]
    actual_seq_q_tnd: tuple[int, ...]
    per_seq_kv_len: int
    kv_lens: tuple[int, ...]
    max_kv: int
    total_kv_tokens: int
    cu_kv_lens: tuple[int, ...]
    actual_seq_kv_tnd: tuple[int, ...]
    block_size: int
    pages_per_seq: int
    total_blocks: int
    kv_source: str


def _case_work_metric(
    case: Mapping[str, Any], meta_map: Mapping[str, Any], key: str
) -> float:
    """Read a positive numeric work metric (``work_flops`` / ``work_bytes``) from case or meta."""
    for source in (case, meta_map):
        raw = source.get(key)
        if raw is not None and not isinstance(raw, bool):
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.0
            if math.isfinite(val) and val > 0.0:
                return val
    if key == "work_bytes":
        pw = case.get("physical_work")
        if isinstance(pw, Mapping):
            raw_hbm = pw.get("hbm_bytes")
            if raw_hbm is not None and not isinstance(raw_hbm, bool):
                try:
                    val = float(raw_hbm)
                except (TypeError, ValueError):
                    val = 0.0
                if math.isfinite(val) and val > 0.0:
                    return val
    return 0.0


def _input_strides_of(
    case: Mapping[str, Any],
    ckey: Mapping[str, Any],
    meta_map: Mapping[str, Any],
) -> Sequence[Any] | None:
    for source in (case, ckey, meta_map):
        strides = source.get("strides")
        if isinstance(strides, Mapping):
            in_stride = strides.get("input")
            if isinstance(in_stride, Sequence) and not isinstance(in_stride, (str, bytes, bytearray)):
                return in_stride
    return None


def _absorbed_mla_kv_is_batch_total(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    ckey: Mapping[str, Any],
    meta_map: Mapping[str, Any],
    *,
    tokens: int,
    sequences: int,
    max_q: int,
    raw_kv: int,
) -> bool:
    """Detect frozen ``sim`` ``batch_general_mla_ops`` batch-total ``kv_len`` on ``absorbed_mla``.

    Frozen ``sim`` ``operator_matrix.py`` emits ``canonical_shapes["kv_len"] = dims[1]``
    (with no ``"seq_len"`` key) when ``batch_general_mla_ops`` builds a 5D
    ``(total_q, sum(kv_len), heads, qk_dim, v_dim)`` ``local_shape``, whereas
    ``batch_ops`` (3D) and explicit per-sequence callers emit per-sequence ``kv_len``.
    Cross-check ``work_flops``, ``work_bytes``, and input stride rank in priority order.
    """
    if sequences <= 1 or shape.get("seq_len") is not None or raw_kv < sequences:
        return False
    heads = dim_int(shape, "heads", 1)
    latent = dim_int(shape, "kv_lora_rank", dim_int(shape, "latent", int(OP_CFG["mla_latent_dim"])))
    rope = dim_int(shape, "qk_rope_head_dim", dim_int(shape, "rope", int(OP_CFG["mla_rope_dim"])))
    work_flops = _case_work_metric(case, meta_map, "work_flops")
    if work_flops > 0.0:
        per_seq_if_total = max(max_q, raw_kv // sequences)
        pairs_tot = float(sequences * right_aligned_causal_pairs(max_q, per_seq_if_total))
        pairs_per = float(sequences * right_aligned_causal_pairs(max_q, raw_kv))
        dim_sum = float(2 * latent + rope)
        flops_tot = max(1.0, 2.0 * pairs_tot * float(heads) * dim_sum)
        flops_per = max(1.0, 2.0 * pairs_per * float(heads) * dim_sum)
        return abs(math.log(work_flops / flops_tot)) < abs(math.log(work_flops / flops_per))
    work_bytes = _case_work_metric(case, meta_map, "work_bytes")
    if work_bytes > 0.0:
        dtype = require_declared_dtype(case)
        q_eb = element_bytes(dtype)
        kv_field = next((field for field in ("kv_dtype", "cache_dtype") if field in case), "dtype")
        kv_eb = element_bytes(require_declared_dtype(case, field=kv_field))
        q_out_b = float(tokens * heads * (2 * latent + rope) * q_eb)
        kv_row_b = float((latent + rope) * kv_eb)
        bytes_tot = max(1.0, q_out_b + float(raw_kv) * kv_row_b)
        bytes_per = max(1.0, q_out_b + float(sequences * raw_kv) * kv_row_b)
        return abs(math.log(work_bytes / bytes_tot)) < abs(math.log(work_bytes / bytes_per))
    in_stride = _input_strides_of(case, ckey, meta_map)
    if in_stride is not None and len(in_stride) >= _SIM_BATCH_MLA_MIN_STRIDE_RANK:
        try:
            s0, s1 = int(in_stride[0]), int(in_stride[1])
        except (TypeError, ValueError):
            return False
        if s1 > 0 and s0 % s1 == 0 and s0 // s1 == raw_kv:
            return True
    return False


def _active_pages_from_page_geometry(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    meta_map: Mapping[str, Any],
    *,
    builder: str,
    tokens: int,
    sequences: int,
    max_q: int,
    block_size: int,
    num_pages_geo: int,
) -> tuple[int, int, str]:
    """Derive active per-step KV geometry from ``page_geometry`` without allocating global pools."""
    if builder in _KV_WRITE_CACHE_BUILDERS:
        step_pages = max(1, -(-tokens // block_size))
        target_pages = step_pages * _KV_WRITE_POOL_MULTIPLIER
        work_bytes = int(round(_case_work_metric(case, meta_map, "work_bytes")))
        if work_bytes > 0:
            width = dim_int(shape, "width", int(OP_CFG["attention_head_dim"]))
            dtype_field = "kv_dtype" if "kv_dtype" in case else "dtype"
            eb = element_bytes(require_declared_dtype(case, field=dtype_field))
            tensor_factor = 2 if builder == "scatter_pa_kv_cache" else 1
            page_b = max(1, block_size * width * eb * tensor_factor)
            work_pages = max(1, -(-work_bytes // page_b))
            target_pages = min(target_pages, max(step_pages, work_pages * _KV_WRITE_POOL_MULTIPLIER))
        active_blocks = max(step_pages, min(num_pages_geo, target_pages))
        pages_per_seq = max(1, -(-active_blocks // sequences))
        return max(max_q, pages_per_seq * block_size), active_blocks, "page_geometry_write_active"

    geo_pages_per_seq = max(1, -(-num_pages_geo // sequences))
    geo_per_seq_kv = max(max_q, geo_pages_per_seq * block_size)
    if builder in _KV_SCAN_INDEXER_BUILDERS:
        work_flops = _case_work_metric(case, meta_map, "work_flops")
        work_bytes = int(round(_case_work_metric(case, meta_map, "work_bytes")))
        if work_flops > 0.0 or work_bytes > 0:
            width = dim_int(shape, "width", int(OP_CFG["attention_head_dim"]))
            heads, head_dim = resolve_indexer_head_dims(case, shape, width)
            pool_mult = (
                dim_int(shape, "pool_size", int(OP_CFG["pool_key_size_default"]))
                if builder == "pool_key_indexer"
                else 1
            )
            if work_flops > 0.0:
                pairs_per_tok = work_flops / max(1.0, 2.0 * float(tokens * heads * head_dim))
                inferred_per_seq = max(
                    max_q,
                    int(round(pairs_per_tok * float(pool_mult) + float(max_q - 1) * 0.5)),
                )
            else:
                dt_name = require_declared_dtype(case).lower()
                eb = element_bytes(dt_name)
                cache_eb = element_bytes(case.get("kv_dtype") or dt_name)
                scale_eb = (
                    element_bytes("fp16")
                    if dt_name == INT8
                    else (element_bytes(FLOAT32) if dt_name in A5_ONLY_FP8_DTYPES else 0)
                )
                q_bytes = tokens * heads * head_dim * eb
                k_row_b = max(1, head_dim * cache_eb + scale_eb)
                avail_k = (work_bytes - q_bytes) if work_bytes > q_bytes else work_bytes
                est_pool_rows = max(1, int(round(float(avail_k) / float(k_row_b))))
                est_total_kv = max(tokens, est_pool_rows * pool_mult)
                inferred_per_seq = max(max_q, -(-est_total_kv // sequences))
            per_seq_kv = max(max_q, min(geo_per_seq_kv, inferred_per_seq))
            pages_per_seq = max(1, (per_seq_kv + block_size - 1) // block_size)
            return per_seq_kv, sequences * pages_per_seq, "page_geometry_work_active"
    return geo_per_seq_kv, max(sequences * geo_pages_per_seq, num_pages_geo), "page_geometry"


def resolve_kv_sequence_geometry(
    case: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
    *,
    builder: str | None = None,
    tokens_override: int | None = None,
    default_sequences_mode: str = "one",
    default_block_size: int | None = None,
) -> KvSequenceGeometry:
    """Resolve canonical per-sequence query/KV lengths, TND offsets, and paged block counts."""
    shape = shape_of(case)
    tokens = max(1, int(tokens_override)) if tokens_override is not None else dim_int(shape, "tokens", 1)
    ckey = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    meta = (context or {}).get("_case_meta") if isinstance(context, Mapping) else None
    meta_map = meta if isinstance(meta, Mapping) else {}
    ckey_attrs = ckey.get("op_attrs") if isinstance(ckey.get("op_attrs"), Mapping) else {}
    phase = str(case.get("phase") or ckey_attrs.get("phase") or meta_map.get("phase") or "").strip().lower()
    resolved_builder = str(
        builder or case.get("builder") or ckey.get("bench_builder") or ""
    ).strip()

    req_seqs: int | None = None
    for key in ("sequences", "batch", "batch_size"):
        if shape.get(key) is not None:
            req_seqs = dim_int(shape, key, 1)
            break
    if req_seqs is None:
        if default_sequences_mode == "tokens":
            req_seqs = tokens
        elif default_sequences_mode == "decode_tokens":
            parent_batch = _optional_positive_int(
                case.get("batch") if case.get("batch") is not None else meta_map.get("batch")
            )
            req_seqs = parent_batch if parent_batch is not None else (1 if phase == "prefill" else tokens)
        elif default_sequences_mode == "phase_aware":
            bucket = _optional_positive_int(
                case.get("aclgraph_padded_bucket") or ckey.get("aclgraph_padded_bucket")
            )
            req_seqs = bucket if bucket is not None else (tokens if phase == "decode" else 1)
        else:
            req_seqs = 1
    sequences = max(1, min(tokens, req_seqs))
    req_q = dim_int(shape, "q_len") if "q_len" in shape else None
    ceil_q = -(-tokens // sequences)
    max_feasible_q = tokens - sequences + 1
    if req_q is not None and sequences > 1 and ceil_q <= req_q <= max_feasible_q:
        tail_base, tail_rem = divmod(tokens - req_q, sequences - 1)
        q_lens = (
            req_q,
            *(tail_base + (1 if idx < tail_rem else 0) for idx in range(sequences - 1)),
        )
    else:
        base_q, rem_q = divmod(tokens, sequences)
        q_lens = tuple(base_q + (1 if idx < rem_q else 0) for idx in range(sequences))
    max_q = max(q_lens)
    cu_q_list = [0]
    for ql in q_lens:
        cu_q_list.append(cu_q_list[-1] + ql)
    cu_q_lens = tuple(cu_q_list)

    page_geo = _page_geometry_of(case, shape)
    canonical_shape = ckey.get("canonical_shapes")
    explicit_paging = page_geo is not None or any(
        source.get("paged") is True or "block_table" in source or "num_pages" in source
        for source in (case, shape, ckey, canonical_shape)
        if isinstance(source, Mapping)
    )
    raw_kv = dim_int(shape, "kv_len") if "kv_len" in shape else None
    requires_block_size = explicit_paging or (
        resolved_builder in {
            "absorbed_mla", "kv_compress_epilog", "scatter_pa_kv_cache", "mixed_quant_sparse_mla",
        }
        and raw_kv is None
    )
    block_default = None if requires_block_size else (
        default_block_size if default_block_size is not None else int(OP_CFG["paged_block_size_default"])
    )
    block_size = resolve_kv_block_size(case, shape, default=block_default)
    num_pages_geo = dim_int(page_geo, "num_pages") if page_geo is not None and "num_pages" in page_geo else None
    blocks_override: int | None = None
    kv_lens: tuple[int, ...] | None = None

    if raw_kv is not None:
        if resolved_builder == "absorbed_mla" and _absorbed_mla_kv_is_batch_total(
            case,
            shape,
            ckey,
            meta_map,
            tokens=tokens,
            sequences=sequences,
            max_q=max_q,
            raw_kv=raw_kv,
        ):
            base_kv, rem_kv = divmod(raw_kv, sequences)
            kv_lens = tuple(
                max(ql, base_kv + (1 if idx < rem_kv else 0)) for idx, ql in enumerate(q_lens)
            )
            per_seq_kv_len = max(kv_lens)
            kv_source = "kv_len_batch_total"
        else:
            per_seq_kv_len = raw_kv
            kv_source = "kv_len"
    elif "seq_len" in shape:
        per_seq_kv_len = dim_int(shape, "seq_len")
        kv_source = "seq_len"
    elif "context_len" in shape:
        raw_context = shape["context_len"]
        ctx_len = 0 if type(raw_context) is int and raw_context == 0 else dim_int(shape, "context_len")
        kv_lens = tuple(ctx_len + q_len for q_len in q_lens)
        per_seq_kv_len = max(kv_lens)
        kv_source = "context_len"
    elif num_pages_geo is not None:
        per_seq_kv_len, blocks_override, kv_source = _active_pages_from_page_geometry(
            case,
            shape,
            meta_map,
            builder=resolved_builder,
            tokens=tokens,
            sequences=sequences,
            max_q=max_q,
            block_size=block_size,
            num_pages_geo=num_pages_geo,
        )
    else:
        per_seq_kv_len = max_q
        kv_source = "q_len"

    if kv_lens is None:
        kv_lens = tuple(max(ql, per_seq_kv_len) for ql in q_lens)
    max_kv = max(kv_lens)
    total_kv_tokens = sum(kv_lens)
    cu_kv_list = [0]
    for kvl in kv_lens:
        cu_kv_list.append(cu_kv_list[-1] + kvl)
    cu_kv_lens = tuple(cu_kv_list)
    pages_per_seq = max(1, (max_kv + block_size - 1) // block_size)
    total_blocks = sequences * pages_per_seq
    if blocks_override is not None:
        total_blocks = max(total_blocks, blocks_override)

    return KvSequenceGeometry(
        tokens=tokens,
        sequences=sequences,
        q_lens=q_lens,
        max_q=max_q,
        cu_q_lens=cu_q_lens,
        actual_seq_q_tnd=cu_q_lens[1:],
        per_seq_kv_len=per_seq_kv_len,
        kv_lens=kv_lens,
        max_kv=max_kv,
        total_kv_tokens=total_kv_tokens,
        cu_kv_lens=cu_kv_lens,
        actual_seq_kv_tnd=cu_kv_lens[1:],
        block_size=block_size,
        pages_per_seq=pages_per_seq,
        total_blocks=total_blocks,
        kv_source=kv_source,
    )


def dims_2d(
    case: Mapping[str, Any],
    shape: Mapping[str, Any] | None = None,
    *,
    default_width: int | None = None,
) -> tuple[int, int]:
    """Extract ``(tokens, width)`` while reshaping 1D flattened shapes safely."""
    shp = shape if shape is not None else shape_of(case)
    fallback_w = int(default_width or OP_CFG["attention_head_dim"])
    local = case.get("local_shape")
    if isinstance(local, (list, tuple)) and len(local) == 1:
        total = max(1, int(local[0]))
        width = min(total, fallback_w)
        return max(1, total // width), width
    tokens = dim_int(shp, "tokens", 1)
    width = dim_int(shp, "width", fallback_w)
    threshold = int(OP_CFG["dims_1d_split_threshold"])
    if tokens == width and tokens > threshold and "m" not in shp:
        capped = min(tokens, fallback_w)
        return max(1, tokens // capped), capped
    return tokens, width


def resolve_nd_shape(
    case: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
    *,
    default_width: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Resolve true 2D/3D/4D tensor dimensions and matching shape evidence metadata."""
    shp = shape_of(case)
    tokens, width = dims_2d(case, shp, default_width=default_width)
    explicit_heads: int | None = None
    for key in _ND_HEAD_KEYS:
        val = _optional_positive_int(shp.get(key))
        if val is not None:
            explicit_heads = val
            break
    explicit_hd = _optional_positive_int(shp.get("head_dim"))
    explicit_batch = (
        _optional_positive_int(shp.get("batch"))
        if ("batch" in shp and "q_len" not in shp and "sequences" not in shp)
        else None
    )
    stride_tail = resolve_stride_dims(case, context)
    local = case.get("local_shape")
    local_nd: tuple[int, ...] | None = None
    if isinstance(local, (list, tuple)) and len(local) > 2:
        parsed_local = [_optional_positive_int(v) for v in local]
        if all(v is not None for v in parsed_local):
            local_nd = tuple(int(v) for v in parsed_local if v is not None)

    if explicit_heads is not None:
        if explicit_hd is not None:
            last_dim = explicit_hd
        elif (
            stride_tail is not None
            and len(stride_tail) >= 2
            and stride_tail[len(stride_tail) - 2] == explicit_heads
            and (stride_tail[-1] == width or width == explicit_heads * stride_tail[-1] or "width" not in shp)
        ):
            last_dim = stride_tail[-1]
        else:
            last_dim = width
        if (
            stride_tail is not None
            and len(stride_tail) > 2
            and stride_tail[len(stride_tail) - 2] == explicit_heads
            and stride_tail[-1] == last_dim
        ):
            outer = explicit_batch if explicit_batch is not None else (
                1 if stride_tail[0] == tokens else tokens
            )
            dims: tuple[int, ...] = (outer, *stride_tail)
        elif explicit_batch is not None:
            dims = (explicit_batch, tokens, explicit_heads, last_dim)
        else:
            dims = (tokens, explicit_heads, last_dim)
    elif stride_tail is not None and (
        "width" not in shp
        or stride_tail[-1] == width
        or math.prod(stride_tail) == width
    ):
        dims = (tokens, *stride_tail)
    elif local_nd is not None and local_nd[0] == tokens and (
        "width" not in shp or local_nd[-1] == width or math.prod(local_nd[1:]) == width
    ):
        dims = local_nd
    else:
        dims = (tokens, explicit_hd if (explicit_hd is not None and "width" not in shp) else width)

    req_width = _optional_positive_int(shp.get("width"))
    exec_width = (
        int(req_width)
        if (len(dims) > 2 and req_width is not None and req_width == math.prod(dims[1:]))
        else dims[-1]
    )
    actual: dict[str, Any] = {
        "tokens": tokens,
        "width": exec_width,
        "actual_executed_shape": list(dims),
    }
    if len(dims) > 2:
        actual["heads"] = explicit_heads if explicit_heads is not None else dims[len(dims) - 2]
        actual["head_dim"] = dims[-1]
        for key in _ND_HEAD_KEYS:
            if shp.get(key) is not None and key != "heads":
                actual[key] = dim_int(shp, key, 1)
    elif explicit_hd is not None:
        actual["head_dim"] = explicit_hd
    if explicit_batch is not None:
        actual["batch"] = explicit_batch
    return dims, actual


def require_declared_dtype(
    mapping: Mapping[str, Any], *, field: str = "dtype", context: str = "benchmark_case",
) -> str:
    """Return a stripped non-empty dtype declaration, failing closed if absent."""
    raw = mapping.get(field)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{context}_missing_declared_{field}")
    return raw.strip()


def resolve_case_dtype(torch: Any, case: Mapping[str, Any]) -> Any:
    raw = require_declared_dtype(case)
    resolved = torch_dtype(torch, raw)
    if resolved is None:
        raise ProfilerUsageError(f"bench_dtype_unavailable: {raw!r} is not installed")
    return resolved


def zeros(torch: Any, *dims: int, dtype: Any = None, device: str) -> Any:
    factory = getattr(torch, "zeros", None) or getattr(torch, "ones", None)
    return factory(*dims, dtype=dtype, device=device)


def ones(torch: Any, *dims: int, dtype: Any = None, device: str) -> Any:
    factory = getattr(torch, "ones", None)
    return factory(*dims, dtype=dtype, device=device) if callable(factory) else zeros(
        torch, *dims, dtype=dtype, device=device
    )


def randn(torch: Any, *dims: int, dtype: Any = None, device: str) -> Any:
    is_float = getattr(dtype, "is_floating_point", None)
    dtype_str = str(dtype or "").lower()
    if is_float is False or any(tok in dtype_str for tok in ("int", "bool", "float8", "float4")):
        return zeros(torch, *dims, dtype=dtype, device=device)
    factory = getattr(torch, "randn", None) or getattr(torch, "ones", None)
    return factory(*dims, dtype=dtype, device=device) if callable(factory) else zeros(
        torch, *dims, dtype=dtype, device=device
    )


def upstream_inputs(context: Mapping[str, Any]) -> Sequence[Any]:
    """Return the current producer outputs in data-edge order."""
    ctx = context or {}
    live = ctx.get("_live_inputs")
    inputs = live.get("tensors") if isinstance(live, Mapping) else None
    return inputs or ctx.get("_node_inputs") or ()


def upstream_input(
    case: Mapping[str, Any], context: Mapping[str, Any], expected_elements: int | None = None
) -> Any:
    inputs = upstream_inputs(context)
    if not inputs:
        return None
    candidate = inputs[0]
    if expected_elements is None:
        return candidate
    numel = getattr(candidate, "numel", None)
    return candidate if (callable(numel) and int(numel()) == expected_elements) else None


def view_upstream_operand(
    output: Any,
    target: tuple[int, ...],
    *,
    compatible: Callable[[tuple[int, ...]], bool],
    error: str,
    dtype: Any = None,
) -> Any:
    """Validate a producer's primary tensor and adapt its shape without copying."""
    tensor = output[0] if isinstance(output, (tuple, list)) and output else output
    if dtype is not None and getattr(tensor, "dtype", None) is not None and tensor.dtype != dtype:
        raise ProfilerUsageError(error)
    try:
        shape = tuple(tensor.shape)
        if shape == target:
            return tensor
        if compatible(shape):
            return tensor.view(*target)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ProfilerUsageError(error) from exc
    raise ProfilerUsageError(error)


def upstream_2d_input(
    context: Mapping[str, Any], fallback: Any, target: tuple[int, int],
    *, dtype: Any = None, error: str = "bench_upstream_input_mismatch",
) -> Any:
    """Bind one producer's tensor or use the private input when no edge is present."""
    inputs = upstream_inputs(context)
    if not inputs:
        return fallback
    if len(inputs) != 1:
        raise ProfilerUsageError(error)
    return view_upstream_operand(
        inputs[0], target,
        compatible=lambda dims: dims == (target[0] * target[1],) or (
            len(dims) > 1 and dims[-1] == target[1] and math.prod(dims[:-1]) == target[0]
        ),
        error=error, dtype=dtype,
    )


def rotary_query_input(
    context: Mapping[str, Any], fallback: Any, shape: tuple[int, int, int, int], *, dtype: Any = None
) -> Any:
    inputs = upstream_inputs(context)
    if not inputs:
        return fallback
    if len(inputs) != 1:
        raise ProfilerUsageError("bench_rotary_query_count_mismatch")
    _, tokens, heads, head_dim = shape
    return view_upstream_operand(
        inputs[0], shape,
        compatible=lambda dims: dims in ((tokens, heads * head_dim), (tokens, heads, head_dim)),
        error="bench_rotary_query_shape_mismatch", dtype=dtype,
    )


def device_values(torch: Any, values: Sequence[int], *, dtype: Any, device: str) -> Any:
    """Build a device tensor preserving the requested values."""
    factory = getattr(torch, "tensor", None)
    if not callable(factory):
        raise ProfilerUsageError("bench_tensor_factory_missing")
    return factory(list(values), dtype=dtype, device=device)


def _arena_get(arena: Any, key: str, default: Any = None) -> Any:
    return arena.get(key, default) if isinstance(arena, dict) else default


def _aligned_bytes(nbytes: int) -> int:
    cacheline = int(OP_CFG["cacheline_bytes"])
    return -(-max(1, int(nbytes)) // cacheline) * cacheline


def _invocation_stride(arena: Any, ring: Any, per_call_bytes: int) -> int:
    cacheline = int(OP_CFG["cacheline_bytes"])
    pad = int(OP_CFG["sub_offset_pad_cachelines"]) * cacheline
    recorded = int(_arena_get(arena, "inv_stride", 0) or 0)
    if recorded > 0:
        return recorded
    ring_stride = int(ring.plan["slot_stride_bytes"]) if ring is not None else 0
    return _aligned_bytes(max(ring_stride, int(per_call_bytes) + pad))


def _ring_allocated_bytes(ring: Any) -> int:
    if ring is None or not bool(getattr(ring, "allocated", False)):
        return 0
    recorded = getattr(ring, "allocated_bytes", None)
    if isinstance(recorded, int) and not isinstance(recorded, bool):
        return int(recorded)
    return int((getattr(ring, "plan", None) or {}).get("total_bytes") or 0)


def _byte_ledger(context: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the per-case allocation ledger, seeding it with live ring bytes."""
    if not isinstance(context, dict):
        return None
    ledger = context.get("_byte_ledger")
    if not isinstance(ledger, dict):
        allocated = _ring_allocated_bytes(context.get("ring"))
        ledger = {"persistent_bytes": allocated, "peak_bytes": allocated}
        context["_byte_ledger"] = ledger
    return ledger


def _account_alloc_bytes(
    ledger: dict[str, Any] | None, nbytes: int, *, cap: int, over_budget_reason: str,
    workspace_bytes: int = 0, charge: bool = False,
) -> int:
    current = ledger or {}
    previous_peak = int(current.get("peak_bytes") or 0)
    # A ledger seeded with only a peak starts with persistent ring bytes.
    persistent_bytes = int(current.get("persistent_bytes", previous_peak)) + max(0, int(nbytes))
    # Cold and hot inputs coexist while their provider calls execute in sequence.
    max_workspace_bytes = max(int(current.get("max_workspace_bytes") or 0), workspace_bytes)
    peak_bytes = persistent_bytes + max_workspace_bytes
    if cap > 0 and peak_bytes > cap:
        raise ProfilerUsageError(f"bench_vram_budget_exceeded: {over_budget_reason}")
    if charge and ledger is not None:
        ledger.update(
            persistent_bytes=persistent_bytes,
            max_workspace_bytes=max_workspace_bytes,
            peak_bytes=max(previous_peak, peak_bytes),
        )
    return peak_bytes


def check_alloc_bytes(
    context: Mapping[str, Any], nbytes: int, *, reason: str = "operand buffers", workspace_bytes: int = 0,
) -> int:
    """Check prospective peak bytes against the S0 cap without charging them."""
    cap = int((context.get("budget") or {}).get("cap_bytes") or 0)
    return _account_alloc_bytes(
        _byte_ledger(context), nbytes, cap=cap, workspace_bytes=workspace_bytes,
        over_budget_reason=f"{reason} exceed S0 cap",
    )


def charge_alloc_bytes(
    context: Mapping[str, Any], nbytes: int, *, reason: str = "operand buffers", workspace_bytes: int = 0,
) -> None:
    """Charge persistent bytes and reserve the maximum sequential workspace."""
    cap = int((context.get("budget") or {}).get("cap_bytes") or 0)
    _account_alloc_bytes(
        _byte_ledger(context), nbytes, cap=cap, workspace_bytes=workspace_bytes, charge=True,
        over_budget_reason=f"{reason} exceed S0 cap",
    )


def cold_ring_slot_count(
    case: Mapping[str, Any], context: Mapping[str, Any], per_call_bytes: int
) -> int:
    """Compute multi-slot ring length ``>= 3 x L2`` (or ``1`` when ``hot``)."""
    ctx = context or {}
    arena = ctx.get("_ring_arena")
    if isinstance(arena, dict):
        arena["invocation_bytes"] = max(
            int(arena.get("invocation_bytes") or 0), int(per_call_bytes)
        )
    if ctx.get("hot"):
        return 1
    ring = ctx.get("ring")
    active = bool(case.get("cold_ring")) or (
        ring is not None and bool(getattr(ring, "allocated", False))
    )
    if not active:
        return 1
    ring_plan = ctx.get("ring_plan")
    allocated_plan = getattr(ring, "plan", None)
    if ring_plan is None:
        ring_plan = allocated_plan
    plan_fields = ring_plan if isinstance(ring_plan, Mapping) else {}
    required = int(
        plan_fields.get("required_bytes")
        or case.get("cold_ring_bytes")
        or OP_CFG["default_cold_ring_bytes"]
    )
    touched = max(int(OP_CFG["cacheline_bytes"]), int(per_call_bytes))
    slots_wanted = max(2, -(-required // touched))
    slots = min(int(OP_CFG["max_ring_slots"]), slots_wanted)
    cap = int((ctx.get("budget") or {}).get("cap_bytes") or 0)
    ring_total = int(
        (allocated_plan.get("total_bytes") if isinstance(allocated_plan, Mapping) else None)
        or plan_fields.get("total_bytes")
        or 0
    )
    ring_reserved = (
        ring_total if ring is not None and bool(getattr(ring, "allocated", False)) else 0
    )
    if cap > 0 and touched + ring_reserved > cap:
        raise ProfilerUsageError(
            "bench_vram_budget_exceeded: single-slot working set exceeds S0 cap"
        )
    ring_single_slot = bool(
        plan_fields.get("single_slot_fallback")
        or plan_fields.get("explicit_l2_flush_required")
    )
    single_slot_evict = False
    if ring_single_slot or (cap > 0 and touched * 2 + ring_reserved > cap):
        # One slot genuinely fits inside cap while the cold ring downgraded to
        # one slot or 2 slots exceed cap: drop cleanly to slots=1 backed by
        # explicit L2 cache-eviction flush between repeats.
        slots = 1
        single_slot_evict = True
        if ring is not None and bool(getattr(ring, "allocated", False)) and isinstance(arena, dict):
            inv_stride = _invocation_stride(arena, ring, int(per_call_bytes))
            arena["inv_stride"] = inv_stride
            arena["max_ring_fit"] = ring_total // inv_stride
    else:
        if cap > 0:
            slots = min(slots, max(2, (cap - ring_reserved) // touched))
        if ring is not None and bool(getattr(ring, "allocated", False)):
            inv_stride = _invocation_stride(arena, ring, int(per_call_bytes))
            max_fit = ring_total // inv_stride
            if isinstance(arena, dict):
                arena["inv_stride"] = inv_stride
                arena["max_ring_fit"] = max_fit
            if max_fit >= 2:
                slots = min(int(OP_CFG["max_ring_slots"]), max_fit, slots_wanted)
                if cap > 0:
                    slots = min(slots, max(2, (cap - ring_reserved) // inv_stride))
    if isinstance(ctx, dict):
        ctx["_single_slot_l2_flush_required"] = bool(
            ctx.get("_single_slot_l2_flush_required") or single_slot_evict
        )
        if ring_plan is None:
            plan_ok = not single_slot_evict
        else:
            plan_ok = bool(plan_fields.get("qualified", False))
        evict_l2 = int(plan_fields.get("l2_bytes") or 0)
        explicit_flush = bool(ctx.get("explicit_l2_flush"))
        if single_slot_evict:
            qualified_cov = bool(plan_ok and explicit_flush)
        else:
            evict_ok = bool(
                plan_ok
                and (
                    explicit_flush
                    or (evict_l2 > 0 and slots * touched > _L2_EVICT_MULTIPLE * evict_l2)
                    or (evict_l2 == 0 and slots * touched >= required)
                )
            )
            qualified_cov = bool(slots * touched >= required and evict_ok)
        cov_payload: dict[str, Any] = {
            "touched_bytes": slots * touched,
            "required_bytes": required,
            "cold_coverage_verified": qualified_cov,
            "qualified": qualified_cov,
        }
        if single_slot_evict:
            cov_payload.update(
                slots=slots,
                explicit_l2_flush=explicit_flush,
                single_slot_fallback=True,
            )
        ctx["_cold_coverage"] = cov_payload
    return slots


def slice_ring_tensors(
    torch: Any,
    context: Mapping[str, Any],
    *,
    num_slots: int,
    dims: Sequence[int],
    dtype: Any,
    dtype_name: str,
    device: str,
    fill_ones: bool = False,
) -> list[Any]:
    """Slice typed, non-aliasing slot views from ``ColdRing`` or allocate buffers."""
    ctx = context or {}
    hot = bool(ctx.get("hot"))
    count = 1 if hot else max(1, int(num_slots))
    elements = max(1, math.prod(max(1, int(d)) for d in dims))
    nbytes = elements * element_bytes(dtype_name)
    ring = ctx.get("ring")
    arena = ctx.get("_ring_arena")
    maker = ones if fill_ones else zeros
    cap = int((ctx.get("budget") or {}).get("cap_bytes") or 0)

    def fallback_alloc() -> list[Any]:
        tensors: list[Any] = []
        for _ in range(count):
            charge_alloc_bytes(ctx, nbytes, reason="disjoint operand buffers")
            tensors.append(maker(torch, *dims, dtype=dtype, device=device))
        return tensors

    if not (ring is not None and bool(getattr(ring, "allocated", False))):
        return fallback_alloc()

    def shape_slice(sliced: Any, fallback: bool) -> Any:
        if fallback:
            raise ProfilerUsageError(
                "bench_cold_ring_view_unavailable: ColdRing backing lacks narrow/view"
            )
        viewer = getattr(sliced, "view", None)
        shaped = viewer(*dims) if callable(viewer) else sliced
        if fill_ones and callable(getattr(shaped, "fill_", None)):
            shaped.fill_(1)
        return shaped

    aligned = _aligned_bytes(nbytes)
    sub_offset = int(_arena_get(arena, "sub_offset", 0) or 0)
    if hot:
        invocation = int(_arena_get(arena, "invocation_bytes", nbytes) or nbytes)
        reserve = _invocation_stride(arena, ring, invocation)
        sliced, receipt = ring.slice_hot(
            nbytes, offset_bytes=sub_offset, dtype=dtype, reserve_bytes=reserve,
            ledger=_byte_ledger(ctx), cap_bytes=cap,
        )
        if isinstance(arena, dict):
            arena["sub_offset"] = sub_offset + aligned
        return [shape_slice(sliced, bool(receipt.get("view_fallback")))]

    inv_stride = _invocation_stride(arena, ring, nbytes)
    max_fit = int(_arena_get(arena, "max_ring_fit", 0) or 0)
    if max_fit <= 0:
        max_fit = int(ring.plan["total_bytes"]) // inv_stride
    if max_fit >= count and sub_offset + aligned <= inv_stride and isinstance(arena, dict):
        if arena.get("base_slot") is None:
            arena["base_slot"] = int(ring.rotate()["slot_index"]) % max_fit
        base_slot = int(arena["base_slot"])
        tensors: list[Any] = []
        for slot in range(count):
            block = (base_slot + slot) % max_fit
            offset = block * inv_stride + sub_offset
            sliced, receipt = ring.slice_at(
                offset, nbytes, dtype=dtype, slot_index=block
            )
            tensors.append(shape_slice(sliced, bool(receipt.get("view_fallback"))))
        arena["sub_offset"] = sub_offset + aligned
        return tensors
    return fallback_alloc()


def materialize_contiguous_zero_offset(tensor: Any) -> Any:
    """Return a contiguous, zero-storage-offset tensor copy when required by CANN ops."""
    offset_fn = getattr(tensor, "storage_offset", None)
    contig_fn = getattr(tensor, "is_contiguous", None)
    has_offset = callable(offset_fn) and int(offset_fn()) != 0
    non_contig = callable(contig_fn) and not bool(contig_fn())
    if not (has_offset or non_contig):
        return tensor
    if non_contig:
        to_contig = getattr(tensor, "contiguous", None)
        if callable(to_contig):
            tensor = to_contig()
    offset_after = getattr(tensor, "storage_offset", None)
    if callable(offset_after) and int(offset_after()) != 0:
        clone_fn = getattr(tensor, "clone", None)
        if callable(clone_fn):
            tensor = clone_fn()
    return tensor


def cast_weight_nz(
    torch: Any,
    weight: Any,
    context: Mapping[str, Any] | None,
    *,
    case: Mapping[str, Any] | None = None,
    builder: str = "matmul",
    required: bool = False,
    customize_dtype: Any = None,
    input_dtype: Any = None,
    require_exact_format: bool = False,
    nz_variants: tuple[int, ...] = (),
) -> Any:
    """Cast weights to ``ACL_FORMAT_FRACTAL_NZ`` (29) on NPU when available."""
    cast_op = resolve_op(torch, "npu_format_cast", context=context, allow_torch_attr=False)
    nz_code = int(OP_CFG["nz_format_code"])
    code = int((case or {}).get("format_code") or nz_code)
    allow_cpu_smoke = bool((context or {}).get("allow_cpu_smoke"))
    if callable(cast_op):
        weight = materialize_contiguous_zero_offset(weight)
        kwargs = {"customize_dtype": customize_dtype} if customize_dtype is not None else {}
        if input_dtype is not None:
            kwargs["input_dtype"] = input_dtype
        converted = cast_op(weight, code, **kwargs)
        if (require_exact_format or nz_variants) and not allow_cpu_smoke:
            get_format = require_kernel(
                torch, case or {}, context, ("get_npu_format",),
                builder=builder, upstream_abi="get_npu_format",
            )
            actual = int(get_format(converted))
            accepted = (nz_code, *nz_variants)
            if actual not in accepted:
                expected = "|".join(map(str, accepted))
                raise_unmodeled(
                    case or {}, builder=builder, upstream_abi="npu_format_cast",
                    reason=f"weight_format_mismatch:required={expected}:realized={actual}",
                    context=context,
                )
        return converted
    if require_exact_format or nz_variants or customize_dtype is not None or input_dtype is not None or (
        required and not allow_cpu_smoke
    ):
        raise_unmodeled(
            case or {},
            builder=builder,
            upstream_abi="npu_format_cast",
            reason="missing_kernel:npu_format_cast",
            candidates=("npu_format_cast",),
            context=context,
        )
    return weight


@dataclass(frozen=True, slots=True)
class RealizedTensorDescriptor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    storage_format: int
    storage_bytes: int
    device: str
    alignment_bytes: int | None
    storage_offset: int
    storage_id: str


def extract_realized_tensor_descriptors(
    tensors: Mapping[str, Any],
) -> tuple[RealizedTensorDescriptor, ...]:
    """Read the actual tensor view and its underlying allocation outside timing."""
    descriptors = []
    storage_ids: dict[tuple[str, int], str] = {}
    for name, tensor in tensors.items():
        if tensor.device.type == "npu":
            import torch_npu

            storage_format = int(torch_npu.get_npu_format(tensor))
        elif tensor.device.type == "cpu" and str(tensor.layout) == "torch.strided":
            storage_format = 2  # ACL_FORMAT_ND
        else:
            raise ProfilerUsageError(f"bench_unsupported_tensor_storage: {tensor.device}/{tensor.layout}")
        storage = tensor.untyped_storage()
        ptr = tensor.data_ptr()
        device = str(tensor.device)
        address = storage.data_ptr()
        storage_id = storage_ids.setdefault((device, address), name) if address else name
        descriptors.append(RealizedTensorDescriptor(
            name=name,
            dtype=str(tensor.dtype).removeprefix("torch."),
            shape=tuple(tensor.shape),
            strides=tuple(tensor.stride()),
            storage_format=storage_format,
            storage_bytes=storage.nbytes(),
            device=device,
            alignment_bytes=(ptr & -ptr) if ptr else None,
            storage_offset=tensor.storage_offset(),
            storage_id=storage_id,
        ))
    return tuple(descriptors)


def capture_untimed_dispatch_receipt(
    fn: Callable[..., Any], args: Sequence[Any], *, scope: LaunchScope,
) -> DispatchProof:
    """Launch through the runtime's tracing and synchronization boundary."""
    return scope.trace_and_synchronize(lambda: fn(*args))


def wrap_ring_step(
    num_slots: int,
    step_fn: Callable[[int], Any],
    *,
    retain_outputs: bool = False,
    operands: Callable[[int], Mapping[str, Any]] | None = None,
) -> Callable[[], Any]:
    """Rotate ``slot = idx % num_slots`` per repeat and pin ``num_slots - 1`` outputs."""
    fifo: deque[Any] | None = (
        deque(maxlen=num_slots - 1) if retain_outputs and num_slots > 1 else None
    )
    cursor = [0]

    def invoke() -> Any:
        slot = cursor[0] % max(1, num_slots)
        cursor[0] += 1
        out = step_fn(slot)
        if fifo is not None:
            fifo.append(out)
        return out

    if operands is not None:
        def describe_operands() -> tuple[RealizedTensorDescriptor, ...]:
            return extract_realized_tensor_descriptors(operands(cursor[0] % max(1, num_slots)))

        def observe_dispatch(scope: LaunchScope) -> DispatchProof:
            return capture_untimed_dispatch_receipt(step_fn, (cursor[0] % max(1, num_slots),), scope=scope)

        invoke.describe_operands = describe_operands
        invoke.observe_dispatch = observe_dispatch
    return invoke


__all__ = [
    "A5_ONLY_FP8_DTYPES", "BFLOAT16", "BenchUnmodeledOperatorError", "DTYPE_NAMES", "ELEMENT_BYTES",
    "FA_CAUSAL_MASK_BYTES", "FA_CAUSAL_MASK_SHAPE", "FA_CAUSAL_SPARSE_MODE",
    "FA_RIGHT_DOWN_CAUSAL_SPARSE_MODE",
    "FLOAT32", "INT8", "INT32", "INT64", "KvSequenceGeometry", "OP_CFG", "UINT8",
    "UNMODELED_HINT_SCHEMA", "UnmodeledCapabilityError",
    "bootstrap_vllm_ascend_custom_op_env", "capture_untimed_dispatch_receipt", "cast_weight_nz",
    "causal_attention_pairs", "charge_alloc_bytes", "cold_ring_slot_count", "device_of", "device_values",
    "dim_int", "dims_2d", "discover_custom_op_env_overrides", "element_bytes",
    "ensure_triton_device_properties", "ensure_vllm_ascend_custom_ops", "extract_realized_tensor_descriptors",
    "has_npu_surface", "materialize_contiguous_zero_offset", "ones", "raise_unmodeled", "randn",
    "record_actual_shape", "require_declared_dtype", "require_kernel",
    "require_npu_surface", "resolve_case_dtype", "resolve_head_count", "resolve_indexer_head_dims",
    "resolve_kv_block_size", "resolve_kv_sequence_geometry", "resolve_nd_shape",
    "resolve_npu_dtype", "resolve_op", "resolve_stride_dims",
    "resolve_topk_dim", "resolved_kernel_name",
    "right_aligned_causal_pairs", "rotary_query_input", "shape_of",
    "slice_ring_tensors", "torch_dtype", "unmodeled_payload", "upstream_2d_input",
    "upstream_input", "upstream_inputs", "validate_dtype_for_arch", "verify_cold_eviction",
    "view_upstream_operand", "wrap_ring_step", "zeros",
]
