# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural resource-program defaults for device-body probes.

[Role] Select resource pipelines and complete omitted helpers of the same caller.
[Invariants] Explicit software choices win. Selection uses tensor and resource
  geometry, never model labels or measured latency. Unsupported domains retain
  their existing analytic program and a visible selection reason.
[Timeouts & Locks] Bounded model metadata traversal; no I/O or locks.
[Side-Effect Policy] Returns a new immutable case and its selection record.
"""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from math import ceil

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

_GDN_CALLER = "vllm_ascend_gdn_decode"
# Dense paged-MLA source domains. A5 binds FlashMla (aclnnFlashMla) for
# supported head counts; A2/A3 use the FIA page-tile kernel.
MAX_PAGED_MLA_HEADS = 64
FLASH_MLA_SUPPORTED_Q_HEADS = frozenset({8, 12, 64, 96})
PAGED_MLA_A5_PAGE_TILE = 128
ARCH22_PAGED_MLA_PAGE_TILE = 512
# The arch22 split-core tile rounds local heads to these power-of-two ceilings.
ARCH22_PAGED_MLA_HEAD_CEILINGS = frozenset({8, 16})
# Declared absorbed-MLA cache head geometry (latent, rope) of both families.
PAGED_MLA_HEAD_GEOMETRY = (512, 64)
PAGED_MLA_ARCH_FAMILIES = frozenset({"A2", "A3", "A5"})
# Declared domain of the KDA recurrent source: decode-only, at most this many
# query rows per call, and this much UB for its resident state tiles.
KDA_SOURCE_MAX_QUERY_TOKENS = 8
KDA_SOURCE_MIN_UB_BYTES = 65536
MQSMLA_FAMILY = "mqsmla_decode"
MQSMLA_NATIVE_KIND = "aclnnMixedQuantSparseFlashMla"
LIGHTNING_INDEXER_FAMILY = "lightning_indexer"
LIGHTNING_INDEXER_IMPLEMENTATION = "cann_bf16_lightning_indexer_v2_complete"
BF16_INDEX_CACHE_DTYPES = frozenset({"bf16", "bfloat16"})
INDEX_PROBE_ROWS = 1
ARCH22_FAI_TARGET_CORES = 20
ARCH35_FAI_TARGET_CORES = 32
FAI_MAX_HOST_CORES = 64
FAI_MAX_QUERY_TOKENS = 16
FAI_HOST_KV_TILE = 512
FAI_MAX_QUERY_GROUP_ROWS = 128
GQA_QUERY_TILE_CANDIDATES = (64, 32, 16, 8, 4, 2, 1)
GQA_KEY_TILE_CANDIDATES = (128, 64, 32, 16, 8, 4, 2, 1)
GQA_SCORE_ACCUM_BYTES = 4
GQA_ONLINE_STATS_BYTES = 8
_QUANTIZED_GQA_KV_DTYPES = frozenset({
    "int8", "c8", "fp8", "fp8_e4m3", "mxfp8",
    "qk_mxfp8_dynamic_v_mxfp8_per_channel", "fp4", "fp4_e2m1",
})
_KV_DTYPE_ALIASES = {
    "c8": "int8",
    "mxfp8": "fp8_e4m3",
    "qk_mxfp8_dynamic_v_mxfp8_per_channel": "fp8_e4m3",
}


def _kv_cache_element_bytes(kv_dtype: str) -> float:
    norm = str(kv_dtype or "").strip().lower()
    return float(dtype_bytes(_KV_DTYPE_ALIASES.get(norm, norm)))

_GDN_CONV_MIN_UB_BYTES = 188416
_GDN_CONV_WIDTHS = (2, 3, 4)
_GDN_MULTI_TOKEN_CONV_WIDTH = _GDN_CONV_WIDTHS[-1]
_GDN_RESIDENT_MAX_TOKENS = 8
_GDN_RESIDENT_MAX_HEAD_DIM = 512
_GDN_RESIDENT_MAX_HEADS = 256
_GDN_STATE_TILE_ALIGNMENT = 16
_GDN_STATE_TILE_BYTES = _GDN_STATE_TILE_ALIGNMENT * 4
_GDN_QUERY_TILE_BYTES = 16384
_KDA_SOURCE_MAX_HEADS = 256
_KDA_SOURCE_KEY_DIM = 128
_KDA_SOURCE_WIDE_VALUE_DIM = 256
_ATTNRES_UB_RESERVE_BYTES = 32768
_INDEXED_MAX_HEADS = {"int8": 64, "bf16": 128}
_INDEXED_MLA_CACHE_GEOMETRIES = ((512, 64), (512, 0))


def _gdn_source_options(binding):
    if binding == _GDN_CALLER:
        return {}
    if isinstance(binding, dict) and binding.get("implementation") == _GDN_CALLER:
        return binding.get("options", {})
    return None


def _inherit_gdn_store(binding, default=None, carried=None):
    """Inherit one helper of the same caller; explicit empty means DMA.

    Policy leaves inherit independently. Recurrence and other implementation
    options remain whole-entry choices, not recursively merged defaults.
    """
    from .implementation_selection import is_policy

    if is_policy(binding):
        prior = carried if is_policy(carried) else {}
        cases = []
        for case in binding["cases"]:
            previous = next((item["binding"] for item in prior.get("cases", ())
                             if item["domain"] == case["domain"]), None)
            cases.append({**case, "binding": _inherit_gdn_store(
                case["binding"], default, previous)})
        result = {**binding, "cases": cases}
        if "otherwise" in binding:
            result["otherwise"] = _inherit_gdn_store(
                binding["otherwise"], default, prior.get("otherwise"))
        return result
    options = _gdn_source_options(binding)
    if options is None or "gating_beta_store" in options:
        return binding
    prior = _gdn_source_options(carried)
    store = prior.get("gating_beta_store", default) if prior is not None else default
    if store is None:
        return binding
    declaration = {"implementation": binding} if isinstance(binding, str) else binding
    return {**declaration, "options": {**options, "gating_beta_store": deepcopy(store)}}


def _gdn_store_default(case, kernels):
    """Select only the declared BF16 store helper, independently of recurrence."""
    layers = [p for p in case.model.layer_plans if p.attention == "gdn"]
    if (not layers or case.model.activation_dtype != "bf16"
            or any(p.recurrent_state_dtype != "fp32" for p in layers)):
        return None
    declared = kernels.get("families", {}).get("gdn_gating", {})
    outputs = declared.get("outputs", ()) if declared.get("kind") == "tiled_pointwise" else ()
    if len(outputs) == 2 and "queue" in outputs[1]:
        return dict(outputs[1])
    queues = [dict(dict(d.store_queues).get("scalar_store_issue", ()))
              for d in case.machine.dies]
    if (queues and queues[0].get("element_bytes") == 2
            and all(q == queues[0] for q in queues)
            and all("scalar_store_issue" in dict(d.rates) for d in case.machine.dies)):
        return {"bytes_per_element": 2, "resource": "scalar_store_issue", "from_hardware": True}
    return None


def _collective_defaults(case):
    """Consume adapter-declared protocols without overriding caller recipes."""
    protocols = dict(case.machine.collective_protocols)
    mode = case.runtime.collective_startup_mode
    kernels = deepcopy(case.runtime.kernels)
    families = kernels.setdefault("families", {})
    for family in ("alltoall", "alltoallv"):
        if protocols.get(family) == "concurrent" and mode in {"topology", "concurrent"}:
            families.setdefault(family, {"kind": "direct_peer_collective"})
    return replace(case, runtime=replace(case.runtime, kernels=kernels))


DEFAULT_SCOPE = "body"


class TargetGraphSet(dict):
    """A graph mapping plus one shared effective software declaration."""

    def __init__(self, values, *, kernels, selection, scope=DEFAULT_SCOPE):
        self.scope = str(scope)
        self.effective_kernels = deepcopy(kernels)
        self.default_selection = deepcopy(selection)
        super().__init__((rank, TargetOperators._with_declaration(
            ops, self.effective_kernels, self.default_selection, self.scope))
            for rank, ops in values.items())


class TargetOperators(tuple):
    """Tuple-compatible operator sequence with the same declaration carrier."""

    def __new__(cls, values, *, kernels, selection, scope=DEFAULT_SCOPE):
        return cls._with_declaration(values, deepcopy(kernels), deepcopy(selection), scope)

    @classmethod
    def _with_declaration(cls, values, kernels, selection, scope=DEFAULT_SCOPE):
        """Rank extraction shares the parent declaration without per-rank copies."""
        result = super().__new__(cls, values)
        result.scope = str(scope)
        result.effective_kernels = kernels
        result.default_selection = selection
        return result

    def __getitem__(self, key):
        result = super().__getitem__(key)
        return (self._with_declaration(result, self.effective_kernels,
                                      self.default_selection, self.scope)
                if isinstance(key, slice) else result)

    def __getnewargs_ex__(self):
        return (tuple(self),), {"kernels": self.effective_kernels,
                               "selection": self.default_selection,
                               "scope": self.scope}


def execution_policy(case) -> dict:
    """Resolved execution policy stored by ``compose_case`` on the declaration."""
    runtime = getattr(case, "runtime", None)
    metadata = dict(getattr(runtime, "metadata", {}) or {})
    policy = metadata.get("execution_policy")
    return dict(policy) if isinstance(policy, Mapping) else {}


def _strip_automatic_lowerings(case, declared):
    """Remove lowerings that a body default installed beyond the caller's set."""
    kernels = dict(case.runtime.kernels)
    lowerings = kernels.get("lowerings")
    if isinstance(lowerings, Mapping):
        kernels["lowerings"] = {key: value for key, value in lowerings.items()
                                if key in declared}
    return replace(case, runtime=replace(case.runtime, kernels=kernels))


def effective_body_declaration(case, phase, *, tokens=1, scope=DEFAULT_SCOPE,
                              enabled=True):
    """Resolve one effective declaration before either structure or timing lowers it.

    Assembly selection (``scope``) and effective implementation selection are
    separate concerns: both body assembly and model assembly consume the same
    resolved service-program and attention defaults. The resolved scope is
    carried on the returned graph set instead of being re-labelled ``body``.
    """
    if not enabled:
        return case, {"profile": "explicit_declaration_preserved",
                      "scope": str(scope), "reason": "body_defaults_disabled"}
    if str(getattr(case.machine, "arch_family", "")) == "A5":
        # The INT8 packed MLA row is resolved before phase-scoped operator
        # selection so prefill, decode and the serving inventory agree.
        from mindie_agent.sim.compose.operator_defaults import (
            resolve_packed_indexed_mla_cache,
        )
        case = replace(
            case, model=resolve_packed_indexed_mla_cache(case.model))
    case = _collective_defaults(case)
    policy = execution_policy(case)
    declared_lowerings = frozenset(dict(case.runtime.kernels.get("lowerings", {}) or {}))
    case, selection = attention_defaults(case, phase, tokens=tokens)
    if not bool(policy.get("automatic_optional_fusions", True)):
        # ``raw_eager`` (and a caller that disabled recommendations) must never
        # re-acquire an optional fused lowering from the structural defaults.
        case = _strip_automatic_lowerings(case, declared_lowerings)
        selection = {**selection,
                     "automatic_optional_fusions": "disabled_by_execution_policy",
                     "declared_lowerings": sorted(declared_lowerings)}
    programs = case.runtime.kernels.setdefault("programs", {})
    explicit = "matmul" in programs
    if not explicit:
        # Compact the regular K recurrence on the same physical Engine.
        # This is the lowest-priority matrix program: named/source recipes
        # and family choices still win through RecipeBook.select.
        # Compression must not enable the opt-in mapping search. Keep the
        # original 128x128 output-owner grid. K64 is a capacity alternative
        # when two FP32 K128 operand buffers do not fit a declared L0 pool.
        programs["matmul"] = _steady_matmul_default(
            candidates=True, a5=case.machine.sku.startswith("Ascend950"))
        # Grouped matrices already had a mapped Steady fallback before the
        # body default. Do not narrow their independent expert-bank domain.
        families = case.runtime.kernels.setdefault("families", {})
        grouped_explicit = "grouped_gemm" in families
        if not grouped_explicit:
            families["grouped_gemm"] = _steady_matmul_default()
        selection["selections"].append({
            "family": "grouped_gemm",
            "selection": "preserved" if grouped_explicit else "default_installed",
            "reason": "explicit_implementation_preserved" if grouped_explicit
                      else "preserve_existing_grouped_mapping_domain",
            "program": deepcopy(families["grouped_gemm"]),
            "priority": "family_default; named_and_source_recipes_override",
        })
    selection["selections"].append({
        "family": "matmul", "selection": "preserved" if explicit else "default_installed",
        "reason": "explicit_implementation_preserved" if explicit
                  else "compact_finite_k_pipeline_preserving_128_output_grid",
        "program": deepcopy(programs["matmul"]),
        "priority": "program_default; named_source_and_family_recipes_override",
        "contention": "coupled_fluid_approximation_with_finite_owner_buffers",
    })
    return case, selection


DEFAULT_MATMUL_CANDIDATES = (
    (256, 256, 64),
    (128, 256, 128),
    (256, 128, 128),
    (128, 256, 64),
    (128, 128, 128),
    (128, 128, 64),
    (64, 256, 128),
    (64, 128, 128),
    (32, 128, 256),
    (32, 128, 128),
    (32, 64, 256),
    (32, 32, 256),
    (16, 128, 256),
    (16, 64, 256),
)
def _steady_matmul_default(*, candidates=False, a5=False):
    """The compact finite-K matrix program, including symmetric owner cohorts.

    Candidate tiles are declared architecture policy, not a dense-only
    128-output narrowing. The mapping still screens L1/L0A/L0B/L0C capacity.
    """
    program = {"kind": "steady_matmul", "owner_cohorts": True}
    if candidates and a5:
        program["candidates"] = [list(item) for item in DEFAULT_MATMUL_CANDIDATES]
    return program


def service_program_defaults(case):
    """Install the omitted physical programs of one serving step.

    A serving step declares the same operators as the body entry; only the
    request scheduler, cache and delivery boundaries differ.  This supplies the
    same default matrix program/family so the step lowers each declared
    operator through the compact finite-K pipeline instead of the detailed
    per-tile reference.  It never selects attention, scheduling, cache,
    submission or service-regime policy, and an explicit caller declaration is
    preserved verbatim.  The case is returned unchanged (a new runtime dict is
    built) when an install is required, so the caller's input is not mutated.
    """
    case = _collective_defaults(case)
    kernels = case.runtime.kernels
    if "matmul" in (kernels.get("programs") or {}):
        return case
    programs = {**kernels.get("programs", {}),
                "matmul": _steady_matmul_default(
        candidates=True, a5=case.machine.sku.startswith("Ascend950"))}
    families = dict(kernels.get("families", {}))
    families.setdefault("grouped_gemm", _steady_matmul_default())
    return replace(case, runtime=replace(
        case.runtime, kernels={**kernels, "programs": programs,
                               "families": families}))


def consume_target_declaration(case, target):
    """Keep caller hardware/timing; caller kernel entries override carried defaults.

    A complete recipe entry replaces the corresponding entry. The same GDN
    caller retains its carried store helper when that field was omitted.
    Recursively merging an envelope override into a tiled recipe would leave
    obsolete tile fields and change the intended implementation.
    """
    carried = getattr(target, "effective_kernels", None)
    if carried is None and isinstance(target, Mapping):
        declarations = [getattr(items, "effective_kernels", None)
                        for items in target.values()]
        supplied = [value for value in declarations if value is not None]
        if supplied:
            if len(supplied) != len(declarations) or any(value != supplied[0] for value in supplied):
                raise ValueError("body_target_kernel_declarations_differ_between_ranks")
            carried = supplied[0]
    if carried is None:
        return case
    policy = execution_policy(case)
    automatic = bool(policy.get("automatic_optional_fusions", True))
    declared = frozenset(dict(case.runtime.kernels.get("lowerings", {}) or {}))
    kernels = deepcopy(carried)
    for key, value in case.runtime.kernels.items():
        if key in {"recipes", "programs", "families", "lowerings"}:
            entries = deepcopy(value)
            if key == "lowerings":
                if not automatic:
                    # A raw-eager declaration never re-acquires an optional fused
                    # lowering from a carried target declaration.
                    kernels[key] = {name: item for name, item in
                                    kernels.get(key, {}).items()
                                    if name in declared}
                if "gdn_decode" in entries:
                    entries["gdn_decode"] = _inherit_gdn_store(
                        entries["gdn_decode"], carried=kernels.get(key, {}).get("gdn_decode"))
            kernels[key] = {**kernels.get(key, {}), **entries}
        else:
            kernels[key] = deepcopy(value)
    return replace(case, runtime=replace(case.runtime, kernels=kernels))


def _gqa_tiles(case, layers, tokens=1):
    """Select finite tiles whose simultaneously live buffers fit every owner.

    K and V reuse the same tile lifetime after QK, while query/online state
    remain resident. Two window slots may each retain probabilities. This is
    a capacity policy, not a prediction of the vendor's tiling dispatch.
    """
    qb = dtype_bytes(case.model.activation_dtype)
    kv_dtype_norm = str(case.model.quant.kv_dtype or "").strip().lower()
    kb = _kv_cache_element_bytes(kv_dtype_norm)
    kv_needs_conv = kv_dtype_norm in _QUANTIZED_GQA_KV_DTYPES or kb != qb
    tp = max(case.runtime.parallel.tp, 1)
    cores = min((d.compute_units for d in case.machine.dies), default=0)
    is_a5 = case.machine.arch_family == "A5"
    target_cores = min(
        cores, ARCH35_FAI_TARGET_CORES if is_a5 else ARCH22_FAI_TARGET_CORES
    )
    for query in GQA_QUERY_TILE_CANDIDATES:
        for key in GQA_KEY_TILE_CANDIDATES:
            fits = True
            for layer in layers:
                dim = layer.head_dim
                v_dim = int(getattr(layer, "v_head_dim", 0) or 0) or dim
                max_dim = max(dim, v_dim)
                kv_operand_bytes = max(kb, qb)
                ub_conv_bytes = (
                    2 * (key * max_dim * (kb + qb) + key * GQA_SCORE_ACCUM_BYTES)
                    if kv_needs_conv else 0
                )
                sizes = {
                    "l1": query * dim * qb + 2 * key * max_dim * kv_operand_bytes,
                    "l0a": query * dim * qb + 2 * query * key * qb,
                    "l0b": 2 * key * max_dim * kv_operand_bytes,
                    "l0c": 2 * query * max(key, v_dim) * GQA_SCORE_ACCUM_BYTES,
                    "ub": (
                        query * (v_dim * GQA_SCORE_ACCUM_BYTES + GQA_ONLINE_STATS_BYTES)
                        + 2 * query * key * GQA_SCORE_ACCUM_BYTES
                        + ub_conv_bytes
                    ),
                }
                for die in case.machine.dies:
                    capacities = dict(die.buffers)
                    if any(size * ceil(die.compute_units / die.pool_units(pool))
                           > capacities[pool] for pool, size in sizes.items()
                           if pool in capacities):
                        fits = False
                        break
                if not fits:
                    break
            if fits:
                result = {"kind": "staged_gqa_decode", "query_tile": query,
                          "key_tile": key, "slots": 2}
                fai_valid = (
                    case.machine.arch_family in {"A2", "A3", "A5"}
                    and 1 <= target_cores <= FAI_MAX_HOST_CORES
                    and 0 < tokens <= FAI_MAX_QUERY_TOKENS
                    and key <= FAI_HOST_KV_TILE and FAI_HOST_KV_TILE % key == 0
                    and all(
                        layer.num_kv_heads >= tp
                        and (layer.num_heads // tp) % (layer.num_kv_heads // tp) == 0
                        and tokens * ((layer.num_heads // tp) // (layer.num_kv_heads // tp))
                            <= min(FAI_MAX_QUERY_GROUP_ROWS, query)
                        and min(max(1, (FAI_MAX_QUERY_GROUP_ROWS // tokens) // 2 * 2),
                                (layer.num_heads // tp) // (layer.num_kv_heads // tp))
                            == (layer.num_heads // tp) // (layer.num_kv_heads // tp)
                        for layer in layers
                    )
                )
                if fai_valid:
                    result["target_cores"] = target_cores
                    result["kv_mapping"] = "fai_host_arch35" if is_a5 else "fai_host"
                return result
    return None


def _gdn_default(case, phase, tokens, kernels):
    layers = [p for p in case.model.layer_plans if p.attention == "gdn"]
    if not layers:
        return None
    parallel = case.runtime.parallel
    recipes = kernels.get("recipes", {})
    # The analytic caller emits one named recurrence per request. Replacing
    # that caller would remove an explicitly configured recurrent_scan0, etc.
    per_request_scan = any(name.startswith("recurrent_scan")
                           and name[len("recurrent_scan"):].isdigit() for name in recipes)
    explicit = ("gdn_decode" in kernels.get("lowerings", {}) or
                bool({"gdn_gating", "short_convolution", "recurrent_vector"}
                     & kernels.get("families", {}).keys()) or
                bool({"delta_gates", "short_convolution", "qk_l2norm", "recurrent_scan"}
                     & recipes.keys()) or per_request_scan or
                "recurrent_vector" in kernels.get("programs", {}))
    pipes = {"hbm", "vector", "mte2_aic", "mte2_aiv", "mte3"}
    reason = ("explicit_implementation_preserved" if explicit else
              "partitioned_gdn_caller_domain" if phase != "decode" and parallel.pcp != 1 else
              "decode_profile_only" if phase != "decode" else
              "gdn_requires_bf16_inputs_fp32_state" if case.model.activation_dtype != "bf16"
              or any(p.recurrent_state_dtype != "fp32" for p in layers) else
              "gdn_independent_copy_pipes_not_declared" if any(
                  not pipes <= dict(d.rates).keys() for d in case.machine.dies) else
              "gdn_convolution_buffers_outside_declared_capacity" if any(
                  dict(d.buffers).get("ub", 0) < _GDN_CONV_MIN_UB_BYTES for d in case.machine.dies) else "")
    if not reason:
        for plan in layers:
            keys = ceil((plan.linear_key_heads or plan.linear_heads) / parallel.tp)
            heads = ceil((plan.linear_value_heads or plan.linear_heads) / parallel.tp)
            if (heads % keys or plan.conv_kernel not in _GDN_CONV_WIDTHS
                    or tokens > 1 and plan.conv_kernel != _GDN_MULTI_TOKEN_CONV_WIDTH):
                reason = "gdn_head_ratio_or_convolution_outside_source_domain"
                break
    options = {}
    recurrence = "analytical; no reviewed source recurrence for this hardware/domain"
    store = "DMA resource estimate; no compatible physical store queue declared"
    if not reason:
        # arch35's resident-state kernel has a stricter UB/query domain than
        # the shared caller. Keep the caller useful outside that kernel domain.
        from .operators.linear_attention.gdn_recurrent import UB_BYTES
        native = (case.machine.arch_family == "A5" and tokens <= _GDN_RESIDENT_MAX_TOKENS
                  and all(dict(d.buffers).get("ub", 0) >= UB_BYTES for d in case.machine.dies)
                  and all(1 <= (p.linear_key_head_dim or p.linear_head_dim) <= _GDN_RESIDENT_MAX_HEAD_DIM
                          and 1 <= p.linear_head_dim <= _GDN_RESIDENT_MAX_HEAD_DIM
                          and 1 <= ceil((p.linear_value_heads or p.linear_heads) / parallel.tp) <= _GDN_RESIDENT_MAX_HEADS
                          and tokens * ceil(max(p.linear_key_head_dim or p.linear_head_dim,
                                                p.linear_head_dim) / _GDN_STATE_TILE_ALIGNMENT)
                          * _GDN_STATE_TILE_BYTES <= _GDN_QUERY_TILE_BYTES
                          for p in layers))
        if native:
            options["recurrent_implementation"] = "arch35_fp32"
            recurrence = "arch35_fp32; source-compatible resource program, not captured dispatch"
        kernels.setdefault("lowerings", {})["gdn_decode"] = {
            "implementation": "vllm_ascend_gdn_decode", "options": options}
    lowerings = kernels.get("lowerings", {})
    binding = lowerings.get("gdn_decode")
    resolved = _inherit_gdn_store(
        binding, _gdn_store_default(case, kernels) if phase == "decode" else None)
    helper_default = resolved != binding
    if helper_default:
        lowerings["gdn_decode"] = resolved
        store = "declared BF16 scalar store service and finite queue"
    return {"family": "gdn_decode", "selection": "preserved" if reason else "default_installed",
            "reason": reason or "supported_tensor_and_resource_geometry",
            "caller": "non_interleaved_qkvz_ba",
            "recurrence": "explicit_implementation_preserved" if explicit else recurrence,
            "gating_store": ("explicit_implementation_preserved" if explicit and not helper_default
                             else store),
            **({"helper_defaults": ["gating_beta_store"]} if explicit and helper_default else {})}


def _kda_default(case, phase, tokens, kernels):
    layers = [p for p in case.model.layer_plans if p.attention == "kda"]
    if not layers:
        return None
    parallel = case.runtime.parallel
    recipes = kernels.get("recipes", {})
    per_request_scan = any(name.startswith("recurrent_scan")
                           and name[len("recurrent_scan"):].isdigit() for name in recipes)
    raw_bf16 = (case.model.quant.weight_format == "bf16"
                and "moe_dispatch_quantization" not in dict(case.runtime.metadata))
    # Native Ascend A2/A3/A5 KDA decode dispatches RecurrentKda even in BF16.
    # Keep raw BF16 as an explicit-generic guard for foreign non-Ascend domains only.
    native_ascend = case.machine.arch_family in {"A2", "A3", "A5"}
    raw_bf16_generic = raw_bf16 and not native_ascend
    explicit = ("kda" in kernels.get("lowerings", {}) or
                bool({"short_convolution", "recurrent_vector", "recurrent_scan"}
                     & kernels.get("families", {}).keys()) or
                bool({"delta_gates", "short_convolution", "qk_l2norm", "recurrent_scan"}
                     & recipes.keys()) or per_request_scan or
                "recurrent_vector" in kernels.get("programs", {}) or
                bool(case.runtime.tensor_layouts) or raw_bf16_generic)
    pipes = {"hbm", "vector", "mte2_aiv", "mte3"}
    reason = ("explicit_implementation_preserved" if explicit else
              # KDA decode is TP-head-sharded (not context-sharded under DCP),
              # so only PCP > 1 exits the single-context decode source domain.
              "kda_source_requires_decode_only_pcp1" if parallel.pcp != 1 else
              "partitioned_kda_caller_domain" if phase != "decode" and parallel.pcp != 1 else
              "decode_profile_only" if phase != "decode" or not 1 <= tokens <= KDA_SOURCE_MAX_QUERY_TOKENS else
              "kda_requires_bf16_inputs_and_state" if case.model.activation_dtype != "bf16"
              or any(p.recurrent_state_dtype not in {"bf16", "fp32"} for p in layers) else
              "kda_independent_copy_pipes_not_declared" if any(
                  not pipes <= dict(d.rates).keys()
                  or dict(d.buffers).get("ub", 0) < KDA_SOURCE_MIN_UB_BYTES
                  for d in case.machine.dies) else "")
    if not reason:
        for plan in layers:
            keys = ceil((plan.linear_key_heads or plan.linear_heads) / parallel.tp)
            heads = ceil((plan.linear_value_heads or plan.linear_heads) / parallel.tp)
            dk = plan.linear_key_head_dim or plan.linear_head_dim
            dv = plan.linear_head_dim
            if (not 1 <= keys <= heads <= _KDA_SOURCE_MAX_HEADS or heads % keys != 0
                    or dk != _KDA_SOURCE_KEY_DIM or dv not in {_KDA_SOURCE_KEY_DIM, _KDA_SOURCE_WIDE_VALUE_DIM}):
                reason = "kda_head_geometry_outside_source_domain"
                break
    if not reason:
        impl = ("vllm_ascend_recurrent_kda_arch35" if case.machine.arch_family == "A5"
                else "vllm_ascend_recurrent_kda_arch22")
        options = {}
        if case.machine.arch_family == "A5":
            from mindie_agent.sim.prediction.operators.kda.kda_source import (
                resolve as resolve_kda_source,
            )
            bounds = {getattr(p, "kda_gate_lower_bound", None) for p in layers}
            if len(bounds) != 1:
                reason = "kda_gate_lower_bound_not_uniform_across_layers"
            elif phase != "decode":
                reason = "kda_source_decode_only"
            else:
                options = resolve_kda_source(
                    layers[0], arch=case.machine.arch_family, phase=phase,
                    kernels=kernels, activation_dtype=case.model.activation_dtype)
                if options is None:
                    reason = "kda_source_explicit_override_or_gate_invalid"
        if not reason:
            kernels.setdefault("lowerings", {})["kda"] = {
                "implementation": impl, "options": options}
    return {"family": "kda_decode", "selection": "preserved" if reason else "default_installed",
            "reason": reason or "supported_tensor_and_resource_geometry"}


def _attnres_default(case, phase, kernels):
    block = next((p.residual_block_size for p in case.model.layer_plans
                  if p.residual_block_size), 0)
    if block < 1:
        return None
    # Fusing the block would delete these independently declared member
    # programs, so an explicit residual recipe/family keeps the unfused
    # boundary.  Generic matmul/service declarations are not residual choices.
    from mindie_agent.sim.prediction.operators.hyper_connections import family_attnres
    recipes = {"attn_res_fwd", "residual_values_fp32", "rmsnorm",
               "attention_residual_scores", "attention_residual_softmax",
               "attention_residual_mix", "attention_residual_output_cast"}
    families = {"gemm", "rmsnorm", "softmax", "elementwise", "cast"}
    explicit = ("attention_residual" in kernels.get("lowerings", {}) or
                bool(recipes & kernels.get("recipes", {}).keys()) or
                bool(families & kernels.get("families", {}).keys()))
    source_domain = family_attnres.source_eligible(
        case.model, case.machine.arch_family, phase)
    excluded = family_attnres.is_excluded(case.runtime)
    pipes = {"hbm", "vector", "mte2_aiv", "mte3"}
    reason = ("explicit_implementation_preserved" if explicit else
              "excluded_by_runtime_policy" if excluded else
              "attnres_source_domain_unsupported" if not source_domain else
              "attnres_independent_copy_pipes_not_declared" if any(
                  not pipes <= dict(d.rates).keys() or dict(d.buffers).get("ub", 0) <= _ATTNRES_UB_RESERVE_BYTES
                  for d in case.machine.dies) else "")
    if not reason:
        kernels.setdefault("lowerings", {})["attention_residual"] = "vllm_ascend_attn_res_prefix"
    return {"family": "attention_residual", "selection": "preserved" if reason else "default_installed",
            "reason": reason or "supported_tensor_and_resource_geometry"}


def _dense_mla_default(case, phase, tokens, dense_mla, *, kernels, pipes, parallel):
    from mindie_agent.sim.prediction.operators.paged_mla import paged_mla, paged_mla_membase
    recipes, lowerings = kernels["recipes"], kernels["lowerings"]
    explicit = ("attention" in kernels.get("families", {}) or "mla_attention" in recipes
                or any(k in lowerings for k in ("paged_mla_attention", "mla_decode")))
    arch_family = case.machine.arch_family
    is_a5 = arch_family == "A5"
    valid_heads = ((lambda h: 1 <= h <= MAX_PAGED_MLA_HEADS)
                   if is_a5 else (lambda h: h > 0 and (1 << (h - 1).bit_length())
                                  in ARCH22_PAGED_MLA_HEAD_CEILINGS))
    page_tile = PAGED_MLA_A5_PAGE_TILE if is_a5 else ARCH22_PAGED_MLA_PAGE_TILE
    req_buffers = paged_mla.BUFFERS if is_a5 else paged_mla_membase.BUFFERS
    paired_pipes = all(
        all(dict(d.buffers).get(pool, 0) >= needed for pool, needed in req_buffers.items())
        and all(d.units(role) == d.compute_units * ratio for role, ratio in (
            ("mte1", 1), ("mte2_aic", 1), ("fixpipe", 1),
            ("vector", 2), ("mte2_aiv", 2), ("mte3", 2)))
        for d in case.machine.dies
    )
    reason = ("explicit_implementation_preserved" if explicit else
              "partitioned_attention_domain" if phase != "decode" and parallel.pcp != 1 else
              "decode_profile_only" if phase != "decode" else
              "independent_copy_pipes_not_declared" if not (pipes and paired_pipes) else
              "partitioned_attention_domain" if parallel.cp != 1 else
              "paged_mla_source_geometry_outside_reviewed_domain" if (
                  arch_family not in PAGED_MLA_ARCH_FAMILIES
                  or tokens != 1 or case.model.activation_dtype != "bf16"
                  or case.model.quant.kv_dtype != "bf16"
                  or case.runtime.kv_block_size < 1 or page_tile % case.runtime.kv_block_size != 0
                  or any(p.window or p.noncausal_attention
                         or (p.kv_lora_rank, p.qk_rope_head_dim) != PAGED_MLA_HEAD_GEOMETRY
                         or not valid_heads(p.num_heads // max(parallel.tp, 1))
                         for p in dense_mla)) else "")
    if not reason:
        domain = {"phases": ["decode"], "max_query_tokens": {"min": 1, "max": 1}, "sequences": {"min": 1}}
        if is_a5:
            binding = {"implementation": "ascend_paged_mla_decode_arch35",
                       "options": {"dispatch": "source_split_core_v2"}}
        else:
            domain["min_context_tokens"] = {"min": ARCH22_PAGED_MLA_PAGE_TILE}
            binding = {"implementation": "ascend_paged_mla_decode_arch22"}
        lowerings["paged_mla_attention"] = {
            "cases": [{"domain": domain, "binding": binding}],
            "otherwise": "analytical",
        }
    a5_flash_eligible = bool(
        is_a5 and parallel.pcp == 1
        and case.model.activation_dtype in {"bf16", "fp16"}
        and case.model.quant.kv_dtype in {"bf16", "fp16"}
        and all(
            not p.window and not p.noncausal_attention
            and (p.kv_lora_rank, p.qk_rope_head_dim) == PAGED_MLA_HEAD_GEOMETRY
            and (p.num_heads // max(parallel.tp, 1)) in FLASH_MLA_SUPPORTED_Q_HEADS
            and ((p.num_heads // max(parallel.tp, 1)) * max(parallel.cp, 1)) in FLASH_MLA_SUPPORTED_Q_HEADS
            for p in dense_mla
        )
    )
    return {"family": "paged_mla_decode",
            "selection": "preserved" if reason else "default_installed",
            "reason": reason or "supported_tensor_and_resource_geometry",
            **({"abi": "aclnnFlashMla", "native_kind": "FlashMla"}
               if (is_a5 and (not reason or a5_flash_eligible))
               else ({"abi": "aclnnFusedInferAttentionScore", "native_kind": "FusedInferAttentionScore"}
                     if not reason else {}))}


def _is_arch35_machine(machine) -> bool:
    if str(getattr(machine, "arch_family", "") or "").strip().upper() == "A5":
        return True
    for die in getattr(machine, "dies", ()) or ():
        ca = getattr(die, "compute_arch", None)
        preset = str(
            getattr(ca, "preset", "") or getattr(ca, "arch_id", "") or ""
        ).strip()
        if preset in {"npu_arch_3510", "DAV_3510"}:
            return True
    return False


def _die_fia_arch_id(die, arch_family: str) -> str:
    from .operators.attention.common import ARCH22, ARCH35

    ca = getattr(die, "compute_arch", None)
    preset = str(getattr(ca, "preset", "") or getattr(ca, "arch_id", "") or "").strip()
    if preset in {ARCH35, "DAV_3510"}:
        return ARCH35
    if preset in {ARCH22, "DAV_2201"}:
        return ARCH22
    fam = str(arch_family or "").strip().upper()
    if fam == "A5":
        return ARCH35
    if fam in {"A2", "A3"}:
        return ARCH22
    return ""


def _gqa_prefill_default(case, phase, gqa, *, kernels, pipes, parallel):
    """Select governed dense FIA prefill gated by (arch, pipes, width, dtype)."""
    if not gqa or phase != "prefill":
        return None
    from .operators.attention import FIA_RECIPE
    from .operators.attention.common import (
        FIA_ABI,
        FIA_SUPPORTED_DTYPES,
        fia_host_tiling_key,
        normalize_fia_dtype,
    )

    recipes = kernels.get("recipes", {})
    lowerings = kernels.get("lowerings", {})
    explicit = (
        "attention" in kernels.get("families", {})
        or "gqa_attention" in lowerings
        or any(k in recipes for k in ("flash_attention", "flash_attention_prefill", FIA_RECIPE))
    )
    if explicit:
        return {
            "family": "gqa_prefill",
            "selection": "preserved",
            "reason": "explicit_implementation_preserved",
        }
    if not pipes:
        return {
            "family": "gqa_prefill",
            "selection": "preserved",
            "reason": "independent_copy_pipes_not_declared",
        }
    if parallel.cp != 1:
        return {
            "family": "gqa_prefill",
            "selection": "preserved",
            "reason": "partitioned_attention_domain",
        }
    dies = tuple(getattr(case.machine, "dies", ()) or ())
    arch_ids = {_die_fia_arch_id(d, case.machine.arch_family) for d in dies}
    if not dies or "" in arch_ids or len(arch_ids) != 1:
        return {
            "family": "gqa_prefill",
            "selection": "preserved",
            "reason": "gqa_prefill_arch_outside_fia_domain",
        }
    arch_id = next(iter(arch_ids))
    dense_gqa = [p for p in gqa if not p.window and not p.index_topk]
    if not dense_gqa:
        return {
            "family": "gqa_prefill",
            "selection": "preserved",
            "reason": "windowed_or_sparse_gqa_domain",
        }
    act_dtype = normalize_fia_dtype(case.model.activation_dtype)
    kv_dtype_raw = normalize_fia_dtype(case.model.quant.kv_dtype)
    if act_dtype not in FIA_SUPPORTED_DTYPES:
        return {
            "family": "gqa_prefill",
            "selection": "preserved",
            "reason": "gqa_prefill_dtype_outside_fia_domain",
        }
    tiling_keys: set[str] = set()
    for plan in dense_gqa:
        eff_kv = act_dtype if plan.cache_kind == "none" else kv_dtype_raw
        if eff_kv != act_dtype:
            return {
                "family": "gqa_prefill",
                "selection": "preserved",
                "reason": "gqa_prefill_kv_dtype_outside_fia_domain",
            }
        v_dim = int(getattr(plan, "v_head_dim", 0) or plan.head_dim)
        tkey = fia_host_tiling_key(
            arch_id, int(plan.head_dim), v_dim, act_dtype,
            phase="prefill", causal=not plan.noncausal_attention,
        )
        if tkey is None:
            return {
                "family": "gqa_prefill",
                "selection": "preserved",
                "reason": "gqa_prefill_width_outside_fia_domain",
            }
        tiling_keys.add(tkey)
    return {
        "family": "gqa_prefill",
        "selection": "default_installed",
        "reason": "supported_tensor_and_resource_geometry",
        "abi": FIA_ABI,
        "native_kind": "FusedInferAttentionScore",
        "recipe": FIA_RECIPE,
        "tiling_keys": sorted(tiling_keys),
    }


def attention_defaults(case, phase, *, tokens=1):
    prior_kernels = case.runtime.kernels or {}
    prior_keys = {
        section: set((prior_kernels.get(section) or {}).keys())
        for section in ("recipes", "families", "programs", "lowerings")
    }
    kernels = deepcopy(case.runtime.kernels)
    records = []
    required = {"mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe", "vector", "hbm"}
    pipes = all(required <= dict(d.rates).keys() for d in case.machine.dies)
    directional = all({"mte1_l0a", "mte1_l0b"} <= dict(d.service_modes).keys()
                      for d in case.machine.dies)
    parallel = case.runtime.parallel
    floating = {"bf16", "fp16", "fp32", "bfloat16", "float16", "float32"}
    kv_norm = str(case.model.quant.kv_dtype or "").strip().lower()
    gqa = [p for p in case.model.layer_plans if p.attention == "gqa"]
    indexed = [p for p in case.model.layer_plans if p.attention == "mla" and p.index_topk]
    dense_mla = [p for p in case.model.layer_plans if p.attention == "mla" and not p.index_topk
                 and p.mla_variant == "latent_mla" and p.cache_kind == "dense"]
    recipes, programs = kernels.setdefault("recipes", {}), kernels.setdefault("programs", {})
    lowerings = kernels.setdefault("lowerings", {})
    for family, layers in (("gqa_decode", gqa), ("indexed_mla", indexed)):
        if not layers:
            continue
        explicit = ("attention" in kernels.get("families", {}) or
                    (family == "gqa_decode" and ("gqa_attention" in lowerings or
                     any(k in recipes for k in ("flash_attention", "flash_attention_decode")))) or
                    (family == "indexed_mla" and ("indexed_attention" in lowerings or
                     "indexed_attention" in programs)))
        reason = ("explicit_implementation_preserved" if explicit else
                  "paired_sfa_allocator_contract" if family == "indexed_mla"
                  and dict(case.model.metadata).get("cache_allocator") == "paired_sfa" else
                  "partitioned_attention_domain" if phase != "decode" and parallel.pcp != 1 else
                  "decode_profile_only" if phase != "decode" else
                  "independent_copy_pipes_not_declared" if not pipes else
                  "partitioned_attention_domain" if parallel.cp != 1 else "")
        if not reason and family == "gqa_decode":
            if case.model.activation_dtype not in floating:
                reason = "gqa_activation_precision_outside_fattention_domain"
            elif (kv_norm not in floating
                  and kv_norm not in _QUANTIZED_GQA_KV_DTYPES):
                reason = "gqa_kv_storage_outside_fattention_domain"
            elif any(p.window or p.index_topk or p.noncausal_attention for p in layers):
                # The declared staged decode source rejects any non-zero
                # window, as well as indexed and non-causal attention, so those
                # layers keep analytical execution with this explicit reason.
                reason = "windowed_noncausal_gqa_domain"
            else:
                tiles = _gqa_tiles(case, layers, tokens)
                if tiles is None:
                    reason = "gqa_resident_buffers_outside_declared_capacity"
                else:
                    recipes["flash_attention_decode"] = tiles
        elif not reason:
            max_heads = _INDEXED_MAX_HEADS.get(case.model.quant.kv_dtype, _INDEXED_MAX_HEADS["bf16"])
            if (case.model.activation_dtype != "bf16" or case.model.quant.kv_dtype not in {"bf16", "int8"}
                    or any(p.cache_kind != "dense" or p.window or p.noncausal_attention
                           or (p.kv_lora_rank, p.qk_rope_head_dim) not in _INDEXED_MLA_CACHE_GEOMETRIES
                           or not 1 <= p.num_heads // parallel.tp <= max_heads for p in layers)):
                reason = "indexed_source_geometry_outside_reviewed_domain"
            else:
                packed = case.model.quant.kv_dtype == "int8"
                if packed:
                    from mindie_agent.sim.prediction.operators.paged_mla.indexed_quant_attention import (
                        INDEXED_ROPE_DIM,
                        VECTOR_BUFFER_BYTES,
                    )
                    if _is_arch35_machine(case.machine) and any(
                        p.qk_rope_head_dim != INDEXED_ROPE_DIM for p in layers
                    ):
                        reason = "packed_int8_indexed_attention_arch35_requires_rope64"
                    elif any(d.pool_units("ub") != d.compute_units * 2
                             or dict(d.buffers).get("ub", 0) < VECTOR_BUFFER_BYTES
                             or any(d.units(role) != d.compute_units * ratio for role, ratio in (
                                 ("vector", 2), ("mte2_aiv", 2), ("mte3", 2),
                                 ("mte2_aic", 1), ("mte1", 1), ("fixpipe", 1)))
                             for d in case.machine.dies):
                        reason = "packed_indexed_scratch_or_paired_pipe_domain"
                if reason:
                    records.append({"family": family, "selection": "preserved", "reason": reason})
                    continue
                programs["indexed_attention"] = {
                    "kind": "indexed_attention_packed_int8" if packed else "indexed_attention_pipeline",
                    "scratch_policy": "offchip",
                    "operand_modes": directional,
                }
                if not packed and any(p.qk_rope_head_dim == 0 for p in layers):
                    programs["indexed_attention"]["rope0_analytic"] = True
        records.append({"family": family, "selection": "preserved" if reason else "default_installed",
                        "reason": reason or "supported_tensor_and_resource_geometry"})
    gqa_prefill = _gqa_prefill_default(
        case, phase, gqa, kernels=kernels, pipes=pipes, parallel=parallel,
    )
    if gqa_prefill is not None:
        records.append(gqa_prefill)
    if dense_mla:
        records.append(_dense_mla_default(
            case, phase, tokens, dense_mla, kernels=kernels, pipes=pipes, parallel=parallel,
        ))
    gdn = _gdn_default(case, phase, tokens, kernels)
    if gdn is not None:
        records.append(gdn)
    kda = _kda_default(case, phase, tokens, kernels)
    if kda is not None:
        records.append(kda)
    attnres = _attnres_default(case, phase, kernels)
    if attnres is not None:
        records.append(attnres)
    mixed_quant = mqsmla_default(case, kernels)
    if mixed_quant is not None:
        records.append(mixed_quant)
    lightning = lightning_indexer_default(case, kernels)
    if lightning is not None:
        records.append(lightning)
    model = case.model
    if programs.get("indexed_attention", {}).get("kind") == "indexed_attention_packed_int8":
        from mindie_agent.sim.catalog.cache_format import with_packed_mla_cache
        widths = {p.qk_rope_head_dim for p in indexed}
        if len(widths) == 1:
            model = with_packed_mla_cache(model, next(iter(widths)))
    from .implementation_selection import (
        record_binding_origin,
        records_summary,
        with_automatic_lowering,
    )
    metadata = dict(case.runtime.metadata)
    for section, existing_names in prior_keys.items():
        current_names = set((kernels.get(section) or {}).keys())
        for added in sorted(current_names - existing_names):
            metadata = record_binding_origin(metadata, section, added, "body_default")
    if mixed_quant is not None and mixed_quant.get("installed"):
        metadata = with_automatic_lowering(metadata, "mqsmla_attention")
    return replace(case, model=model, runtime=replace(
        case.runtime, kernels=kernels, metadata=tuple(metadata.items()))), {
        "profile": "decode_resource_pipelines", "selections": records,
        "basis": "analytic resource programs; no measured dispatch or latency fit",
        "gqa_kv_splits": "default 1; explicit flash_attention_decode recipe may override",
        "gqa_tiles": recipes.get("flash_attention_decode"),
        "selection_boundary": "family default; per-operator recipes retain priority",
        "indexed_scratch": "offchip; no inferred cache hit rate",
        "indexed_operand_service": "directional_mte1" if directional else "generic_mte1",
        "sharedkv": "SCFA source currently requires explicit prefill declarations",
        "operator_selection_summary": records_summary(
            arch_family=case.machine.arch_family, phase=phase, records=records),
    }


def serving_recipe_inventory(case):
    """Static recipe inventory covering every phase of one serving run.

    One ``Execution`` builds one recipe book for a whole serving run, so the
    book must already contain every recipe a later iteration may reference.
    Lowerings are not an inventory: only phase-scoped policies survive, because
    a policy is re-selected per call from the actual iteration geometry. A
    decode-only scalar binding is deliberately not installed globally over a
    prefill iteration.
    """
    from mindie_agent.sim.prediction.implementation_selection import is_policy

    decode_case, _ = effective_body_declaration(case, "decode", scope=DEFAULT_SCOPE)
    prefill_case, _ = effective_body_declaration(case, "prefill", scope=DEFAULT_SCOPE)
    kernels = dict(case.runtime.kernels)
    for key in ("recipes", "programs", "families"):
        merged = {**dict(prefill_case.runtime.kernels.get(key) or {}),
                  **dict(decode_case.runtime.kernels.get(key) or {})}
        if merged:
            kernels[key] = merged
    decode_low = dict(decode_case.runtime.kernels.get("lowerings") or {})
    prefill_low = dict(prefill_case.runtime.kernels.get("lowerings") or {})
    # Phase-scoped policies are re-selected per call, so they are safe in a
    # run-wide inventory. A scalar lowering enters only when both phases
    # declare it identically; that is the phase-independent part.
    policies = {selector: value for selector, value in decode_low.items()
                if is_policy(value)}
    shared = {selector: value for selector, value in decode_low.items()
              if selector in prefill_low and prefill_low[selector] == value}
    declared = dict(case.runtime.kernels.get("lowerings") or {})
    if policies or shared or declared:
        kernels["lowerings"] = {**policies, **shared, **declared}
    return replace(case, model=decode_case.model,
                   runtime=replace(case.runtime, kernels=kernels,
                                   metadata=decode_case.runtime.metadata))


def v41_cached_layers(case):
    """Layers of a window-compressed latent-MQA cache stack."""
    return [p for p in case.model.layer_plans
            if p.attention == "mla" and p.mla_variant == "latent_mqa"
            and p.cache_kind == "window_compressed"]


def mqsmla_default(case, kernels):
    """Install the A5 packed-cache mixed-quant decode policy when admissible.

    The installed policy self-selects per call, and it is recorded as an
    automatic default so a per-call geometry outside the source domain keeps
    analytical execution instead of raising from the planner.
    """
    from mindie_agent.sim.compose.operator_defaults import (
        MQSMLA_DEFAULT_PAGE_SIZE,
        MQSMLA_DSL_NATIVE,
        MQSMLA_NATIVE,
        MQSMLA_RECIPE,
        MQSMLA_SELECTOR,
        SELECTED_REASON,
        V41_HEAD_DIM,
        _effective_binding_name,
        installed_automatically,
        mqsmla_abi_admission_reason,
        mqsmla_decode_policy,
        mqsmla_quant_mode_of,
        static_mqsmla_reason,
    )

    layers = v41_cached_layers(case)
    if not layers or not any(p.compressor_kind == "gated_ring" for p in layers):
        return None
    from mindie_agent.sim.prediction.operators.mla.mla_epilogs import raw_eager_requested
    if raw_eager_requested(case.runtime):
        return {"family": MQSMLA_FAMILY, "selection": "preserved",
                "reason": "raw_eager_requested", "degraded": True, "installed": False}
    lowerings = kernels.setdefault("lowerings", {})
    automatic = installed_automatically(case.runtime.metadata, MQSMLA_SELECTOR)
    parallel = case.runtime.parallel
    quant_mode = mqsmla_quant_mode_of(case.model, V41_HEAD_DIM)
    native_kind = MQSMLA_DSL_NATIVE if quant_mode is None else MQSMLA_NATIVE
    reason = static_mqsmla_reason(
        arch=case.machine.arch_family, cp=parallel.cp, tp=parallel.tp,
        layer_plans=layers, model=case.model)
    if reason is None:
        reason = mqsmla_abi_admission_reason(
            arch=case.machine.arch_family, tp=parallel.tp, layer_plans=layers,
            runtime_metadata=case.runtime.metadata, quant_mode=quant_mode,
            page_size=int(case.runtime.kv_block_size or MQSMLA_DEFAULT_PAGE_SIZE),
            sku_id=case.machine.sku,
        )
    if MQSMLA_SELECTOR in lowerings:
        eff_mqsmla = _effective_binding_name(lowerings[MQSMLA_SELECTOR])
        if automatic and reason is not None:
            lowerings.pop(MQSMLA_SELECTOR, None)
            return {"family": MQSMLA_FAMILY, "selection": "preserved",
                    "reason": reason, "degraded": True, "installed": False}
        if eff_mqsmla is None or eff_mqsmla == "analytical":
            return {"family": MQSMLA_FAMILY, "selection": "preserved",
                    "binding": "analytical",
                    "reason": "explicit_analytical_preserved",
                    "degraded": True, "installed": automatic}
        if eff_mqsmla == MQSMLA_RECIPE:
            return {"family": MQSMLA_FAMILY,
                    "selection": "default_installed" if automatic else "preserved",
                    "binding": MQSMLA_RECIPE,
                    "reason": SELECTED_REASON if automatic
                              else "explicit_implementation_preserved",
                    "native_kind": native_kind, "degraded": False,
                    "installed": automatic}
        return {"family": MQSMLA_FAMILY, "selection": "preserved",
                "binding": eff_mqsmla,
                "reason": "explicit_implementation_preserved",
                "native_kind": eff_mqsmla, "degraded": False,
                "installed": automatic}
    if reason is not None:
        return {"family": MQSMLA_FAMILY, "selection": "preserved", "reason": reason,
                "degraded": True, "installed": False}
    lowerings[MQSMLA_SELECTOR] = mqsmla_decode_policy()
    return {"family": MQSMLA_FAMILY, "selection": "default_installed",
            "binding": MQSMLA_RECIPE, "reason": SELECTED_REASON,
            "native_kind": native_kind, "degraded": False, "installed": True}


def index_probe_rows(case):
    """Reachable per-call query row counts of one replica, smallest first."""
    rows = [INDEX_PROBE_ROWS, max(INDEX_PROBE_ROWS, int(case.runtime.max_num_seqs))]
    return tuple(dict.fromkeys(rows))


def _resolve_case_index_page_geometry(case, layers, *, require_v1_bounds: bool = True) -> tuple[int, int, int]:
    """Resolve ``(manager_block_size, kernel_block_size, pages_per_manager_block)`` for index probes."""
    from mindie_agent.sim.schema.stack import (
        DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
        validate_index_cache_page_geometry,
    )

    rt_meta = dict(case.runtime.metadata or ())
    geom = rt_meta.get("index_cache_page_geometry")
    geom_map = geom if isinstance(geom, Mapping) else {}
    layer_map = geom_map.get("layers") if isinstance(geom_map.get("layers"), Mapping) else {}
    mgr_blk = int(case.runtime.kv_block_size or geom_map.get("manager_block_size") or DEFAULT_INDEX_KERNEL_BLOCK_SIZE)
    kern_candidates: list[int] = []
    for plan in layers:
        scope = str(plan.scope or "target")
        native = int(plan.native_layer_id if plan.native_layer_id >= 0 else plan.index)
        entry = layer_map.get(f"{scope}:{native}")
        if isinstance(entry, Mapping) and entry.get("kernel_block_size"):
            kern_candidates.append(int(entry["kernel_block_size"]))
    if kern_candidates:
        kern_blk = kern_candidates[0]
    elif geom_map.get("default_kernel_block_size"):
        kern_blk = int(geom_map["default_kernel_block_size"])
    else:
        kern_blk = mgr_blk
    pages = validate_index_cache_page_geometry(mgr_blk, kern_blk, require_v1_bounds=require_v1_bounds)
    return mgr_blk, kern_blk, pages


def lightning_indexer_reason(case, layers):
    """Source-domain preflight for an automatic BF16 indexer binding.

    The declared geometry is planned by the caller's own program builder, so an
    installed default can never reach a resident-workspace failure. The worst
    declared layer is probed at the smallest and the largest reachable decode
    row count; both bounds are real iteration geometries.
    """
    from mindie_agent.sim.prediction.mechanism import Geometry
    from mindie_agent.sim.prediction.operators.mla.generic_latent_attention import (
        index_cache_format,
    )
    from mindie_agent.sim.prediction.operators.sparse_indexer import bf16_lightning as li
    fmt = index_cache_format(case.model)
    if fmt.dtype not in BF16_INDEX_CACHE_DTYPES or fmt.packed_elements != 1:
        return "lightning_indexer_requires_bf16_index_cache"
    if case.model.activation_dtype not in BF16_INDEX_CACHE_DTYPES:
        return "lightning_indexer_requires_bf16_query"
    if any(plan.index_heads < 1 or plan.index_dim < 1 for plan in layers):
        return "lightning_indexer_requires_declared_index_geometry"
    worst = max(layers, key=lambda plan: (plan.index_heads, plan.index_topk,
                                          plan.index_dim))
    geometry = Geometry.from_devices(
        case.machine.dies,
        links=case.machine.links,
        transfer_channels=case.machine.transfer_channels,
    )
    recipe = li.recipes()[li.RECIPE]
    try:
        _, page, _ = _resolve_case_index_page_geometry(case, layers, require_v1_bounds=False)
    except ModelingError as exc:
        return str(exc)
    topk = max(1, worst.index_topk)
    compression = max(1, worst.compress_ratio)
    for rows in index_probe_rows(case):
        # The exchange receive slot exists only once a row owns more than
        # ``topk`` visible compressed keys, so the probe declares that context.
        context = max(page, topk * compression + rows)
        try:
            op = li.make_op(
                query_rows=rows, context=context,
                heads=worst.index_heads, head_dim=worst.index_dim,
                topk=topk, compression=compression, page_size=page,
                kv_heads=1, query_dtype="bf16", cache_dtype=fmt.dtype,
                weight_dtype="fp32", phase="decode")
            recipe.build(op, geometry)
        except ModelingError as exc:
            return str(exc)
    return None


# Declared fusion or source roles that own the indexer boundary themselves.
INDEXER_BOUNDARY_SELECTORS = frozenset({
    "lightning_indexer", "quant_lightning_indexer", "indexed_attention",
    "sharedkv_attention",
})
INDEXER_FUSION_ROLES = frozenset({"lightning_indexer", "quant_lightning_indexer"})


def indexer_boundary_declared(lowerings):
    """True when the caller already declares the indexer fusion/source boundary."""
    if any(selector in lowerings for selector in INDEXER_BOUNDARY_SELECTORS):
        return True
    fusion = lowerings.get("native_fusion")
    roles = dict(fusion.get("options") or {}).get("roles") if isinstance(fusion, dict) else None
    return bool(INDEXER_FUSION_ROLES & set(roles or ()))


def _v1_lightning_indexer_probe_reason(case, layers, *, cache_dtype: str, weight_dtype: str) -> str | None:
    """Verify the worst declared V1 BF16 layer builds cleanly on the target machine."""
    from mindie_agent.sim.prediction.mechanism import Geometry
    from mindie_agent.sim.prediction.operators.sparse_indexer import build as build_sparse_indexer
    from mindie_agent.sim.prediction.operators.sparse_indexer.common import (
        ARCH22_TOPK_LIMIT,
        LIGHTNING_ABI,
        V1_INVALID_SENTINEL,
        V1_OUTPUT_DTYPE,
        V1_SPARSE_MODE_CAUSAL,
        V1_SPARSE_MODE_NONE,
        SparseIndexerContract,
    )
    from mindie_agent.sim.prediction.operators.sparse_indexer.common import (
        make_op as make_sparse_indexer_op,
    )
    worst = max(layers, key=lambda plan: (plan.index_heads, plan.index_topk, plan.index_dim))
    geometry = Geometry.from_devices(
        case.machine.dies,
        links=case.machine.links,
        transfer_channels=case.machine.transfer_channels,
    )
    try:
        mgr_block, page, _ = _resolve_case_index_page_geometry(case, layers, require_v1_bounds=True)
    except ModelingError as exc:
        return str(exc)
    topk = max(1, worst.index_topk)
    causal = not bool(worst.noncausal_attention)
    for rows in index_probe_rows(case):
        total_kv = max(page, topk + rows)
        try:
            contract = SparseIndexerContract(
                query_tokens=rows,
                scanned_rows=total_kv,
                index_heads=worst.index_heads,
                index_dim=worst.index_dim,
                block_size=1,
                topk_items=topk,
                fused_topk=True,
                query_dtype=case.model.activation_dtype,
                cache_dtype=cache_dtype,
                head_weight_dtype=weight_dtype,
                has_head_weights=True,
                abi=LIGHTNING_ABI,
                batch_size=1,
                causal=causal,
                is_sparse_count_over_2k=topk > ARCH22_TOPK_LIMIT,
                compress_ratio=1,
                residual_tokens=0,
                native_split_core=True,
                request_spans=((rows, total_kv),),
                page_size=page,
                manager_block_size=mgr_block,
                layout_query="TND",
                layout_key="PA_BSND",
                output_dtype=V1_OUTPUT_DTYPE,
                return_values=False,
                sparse_mode=V1_SPARSE_MODE_CAUSAL if causal else V1_SPARSE_MODE_NONE,
                invalid_sentinel=V1_INVALID_SENTINEL,
            )
            op = make_sparse_indexer_op(contract, op_id="lightning_indexer_v1_probe", phase="decode")
            build_sparse_indexer(op, geometry)
        except ModelingError as exc:
            return str(exc)
    return None


def lightning_indexer_default(case, kernels):
    """Install the unified BF16 LightningIndexer V1/V2 selection for a BF16 index cache."""
    layers = [p for p in case.model.layer_plans if p.indexer and p.index_kpool == 1]
    if not layers:
        return None
    from mindie_agent.sim.catalog.ops import compute_dtype_for
    from mindie_agent.sim.prediction.operators.mla.generic_latent_attention import (
        index_cache_format,
    )
    from mindie_agent.sim.prediction.operators.mla.mla_epilogs import raw_eager_requested
    from mindie_agent.sim.prediction.operators.sparse_indexer.common import (
        FAMILY as SPARSE_INDEXER_FAMILY,
    )
    from mindie_agent.sim.prediction.operators.sparse_indexer.common import (
        LIGHTNING_ABI,
        LIGHTNING_V2_ABI,
        select_bf16_lightning_indexer_policy,
    )
    if raw_eager_requested(case.runtime):
        return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "preserved",
                "reason": "raw_eager_requested", "degraded": True}
    lowerings = kernels.setdefault("lowerings", {})
    from mindie_agent.sim.compose.operator_defaults import _winning_indexer_binding

    if indexer_boundary_declared(lowerings):
        eff_idx = _winning_indexer_binding(lowerings)
        if eff_idx is None or eff_idx == "analytical":
            return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "preserved",
                    "binding": "analytical",
                    "reason": "explicit_analytical_preserved", "degraded": True}
        return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "preserved",
                "binding": eff_idx,
                "reason": "explicit_implementation_preserved", "degraded": False}
    fmt = index_cache_format(case.model)
    quant = case.model.quant
    weight_dtype = (
        compute_dtype_for(quant, "indexer.weights")[1]
        if quant is not None else case.model.activation_dtype
    )
    arch = case.machine.arch_family
    if not arch and case.machine.dies:
        arch = case.machine.dies[0].arch_family
    selection = select_bf16_lightning_indexer_policy(
        arch=arch,
        layers=layers,
        query_dtype=case.model.activation_dtype,
        cache_dtype=fmt.dtype,
        packed_elements=fmt.packed_elements,
        weight_dtype=weight_dtype,
        cp=int(case.runtime.parallel.cp or 1),
        raw_eager=False,
    )
    if selection.mode == "v1":
        reason = _v1_lightning_indexer_probe_reason(
            case, layers, cache_dtype=fmt.dtype, weight_dtype=weight_dtype,
        )
        if reason is not None:
            return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "preserved",
                    "reason": reason, "degraded": True}
        return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "default_installed",
                "binding": SPARSE_INDEXER_FAMILY,
                "reason": selection.reason,
                "native_kind": LIGHTNING_ABI, "degraded": False}
    if selection.mode == "v2":
        reason = lightning_indexer_reason(case, layers)
        if reason is not None:
            return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "preserved",
                    "reason": reason, "degraded": True}
        lowerings["lightning_indexer"] = LIGHTNING_INDEXER_IMPLEMENTATION
        return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "default_installed",
                "binding": LIGHTNING_INDEXER_IMPLEMENTATION,
                "reason": selection.reason,
                "native_kind": LIGHTNING_V2_ABI, "degraded": False}
    return {"family": LIGHTNING_INDEXER_FAMILY, "selection": "preserved",
            "reason": selection.reason, "degraded": True}
