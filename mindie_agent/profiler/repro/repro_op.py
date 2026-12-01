# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Generate one runnable single-op reproducer from a complete slot binding.

[Role]
  Gate on a complete binding, build exact allocations and a call plan (including
  optional ``None`` positions, tensor-list packing, output buffers and mutable
  aliases), synthesize metadata for the *allocated* tensor shapes, emit
  ``repro.py`` plus a provenance ``manifest.json`` and expose the CLI/MCP
  receipt.

[Invariants]
  * ``ready`` is emitted only for ``status="bound"`` bindings with a complete
    identity and exact slot conservation.  Missing required scalars/tensors or
    unverified signatures block emission.
  * Every metadata value is installed into a tensor with the exact allocated
    shape and numel; a mismatch is a hard error in the script, never a silent
    no-op.
  * Optional positional arguments keep their semantic positions as ``None``.
  * Stateful inputs are cloned from a pristine template outside the timed
    region each iteration; mutable in-place outputs alias their inputs.
  * Fidelity is labelled ``value_captured`` only when every input tensor has a
    captured value; partial/metadata-only captures use explicit narrower
    labels.  The manifest carries source/catalog/native digests.

[Timeouts & Locks]
  The CLI bounds its ``npu-smi info`` probe to 2 s. The emitted script bounds
  its telemetry calls to 2 s each and owns its warmup/iteration budget.

[Side-Effect Policy]
  Generation writes requested artifacts. Live CLI runs can query the device
  with ``npu-smi`` before execution. All torch access lives in generated code.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mindie_agent.contracts.ascend_smi import parse_npu_smi_info
from mindie_agent.contracts.digest import canonical_sha256
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.abi.op_abi_attributes import attr_issue as _attr_issue
from mindie_agent.profiler.abi.op_abi_attributes import validate_binding_attributes
from mindie_agent.profiler.abi.op_abi_binding import (
    BINDING_SCHEMA,
    captured_version,
    operator_name,
    row_attrs,
)
from mindie_agent.profiler.bench.profiles import profile_section as _bench_profile_section
from mindie_agent.profiler.capture.lease_receipt import (
    LEASE_USAGE_EXIT_CODE,
    LeaseReceiptError,
    add_lease_arguments,
    apply_lease_env,
    build_standalone_override_env,
    lease_receipt_metadata,
    parse_phy_id_list,
    resolve_lease_overlay,
)
from mindie_agent.profiler.sources._host_exec import which_native
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError
from mindie_agent.profiler.sources.values import (
    _INT_RANGES,
    _bounded_members,
    _container_nodes,
    _copy_container,
    binding_issues,
    bounded_container_len,
    bounded_count,
    bounded_mapping,
    bounded_sequence,
    bounded_shape,
    bounded_summary,
    decode_bounded_json,
    load_cli_json,
    repro_count_options,
    validate_binding_counts,
    validate_container_depth,
    validate_count_attributes,
    validate_json_integers,
)

from .repro_metadata import validate_metadata_counts

REPRO_SCHEMA = "mindie-single-op-repro/2"
MANIFEST_SCHEMA = "mindie-single-op-repro-manifest/1"
_DTYPE_MAP = {
    "bf16": "bfloat16", "fp16": "float16", "fp32": "float32", "fp64": "float64",
    "int8": "int8", "int32": "int32", "int64": "int64", "uint8": "uint8",
    "bool": "bool", "fp8_e4m3": "float8_e4m3fn", "fp8_e5m2": "float8_e5m2",
    "fp8_e8m0": "uint8",
}
_DTYPE_ALIASES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "float64": "fp64", "float8_e4m3fn": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2",
}

def _torch_dtype(dtype: Any) -> str | None:
    """Concrete ``torch.<dtype>`` attribute, or None when unallocatable."""
    name = str(dtype or "").lower().strip()
    if name.startswith("dt_"):
        name = name[3:]
    name = _DTYPE_ALIASES.get(name, name)
    return _DTYPE_MAP.get(name)

def _binding_dtype_slots(binding: dict[str, Any]) -> list[dict[str, Any]]:
    """Every present tensor item with the dtype it would allocate."""
    slots = []
    for field in ("inputs", "outputs"):
        for record in binding.get(field) or ():
            items = (record.get("items") if record.get("cat") == "tensor_list"
                     else [record])
            for item in items or ():
                if item.get("present") and item.get("dtype") is not None:
                    slots.append({"name": record.get("name"),
                                  "dtype": item.get("dtype")})
    return slots

_BLOCKING = {"descriptor_incomplete", "descriptor_invalid", "dtype_unknown",
             "dtype_not_declared", "layout_not_declared", "abi_signature_unpinned",
             "capture_abi_id_mismatch", "required_attrs_absent", "padding_invalid",
             "unexpected_input_slots", "unexpected_output_slots", "span_deficit",
             "surplus_slots", "tensor_list_item_invalid", "tensor_list_lengths_invalid",
             "required_slot_null", "required_slot_omitted",
             "undefined_policy_unspecified", "undefined_not_nullable",
             "invalid_attribute_type", "invalid_attribute_range",
             "invalid_attribute_value", "invalid_array_length",
             "invalid_array_range", "invalid_array_order",
             "descriptor_not_a_mapping",
             "descriptor_column_mismatch", "missing_descriptor_field"}

from .repro_preconditions import precondition_problems

from mindie_agent.profiler.sources.values import (
    jsonable as _jsonable,
    slot_allocations as _slot_allocations, storage_record as _storage_record, storage_mapping, literal_value,
)

from .repro_metadata import (
    _ceil_div, _cumulative, _diffs, _flatten_values, _metadata_fidelity,
    _monotonic, _spread, synthesize_metadata,
)
from .repro_storage import artifact_id, rebuild_repro_index, resolve_repro_artifact, stage_artifacts

def _required_attrs(binding: dict[str, Any], recipe: dict[str, Any]) -> list[str]:
    present = {record["name"] for record in binding.get("attr_slots") or ()
               if record.get("present")}
    known = {spec["attr"] for spec in (recipe.get("keyword") or {}).values()
             if isinstance(spec, dict) and spec.get("attr")}
    required_attrs = {spec["attr"] for spec in (recipe.get("keyword") or {}).values()
                      if isinstance(spec, dict) and spec.get("attr")
                      and not spec.get("optional")}
    required = [attr for attr in required_attrs if attr not in present]
    for record in binding.get("attr_slots") or ():
        if (record.get("required") and not record.get("present")
                and (not known or record["name"] in required_attrs)):
            required.append(record["name"])
    return sorted(set(required))

_TENSOR_PLAN_KINDS = {"tensor", "output", "meta"}
_SCALAR_ARGUMENT_KINDS = {"int", "float", "str", "bool", "boolean",
                          "int_array", "float_array", "array"}

def _argument_issue(name: str, declared_kind: str | None,
                    spec: dict[str, Any], value: Any) -> dict[str, Any] | None:
    """Validate one generated call argument against the callable schema kind."""
    if not declared_kind:
        return None
    if declared_kind == "tensor":
        if spec.get("kind") not in _TENSOR_PLAN_KINDS:
            return {"code": "argument_kind_mismatch", "name": name,
                    "declared": declared_kind, "generated": spec.get("kind")}
        return None
    if declared_kind == "tensor_list":
        if spec.get("kind") != "tensor_list":
            return {"code": "argument_kind_mismatch", "name": name,
                    "declared": declared_kind, "generated": spec.get("kind")}
        return None
    if declared_kind not in _SCALAR_ARGUMENT_KINDS:
        return {"code": "unknown_argument_kind", "name": name,
                "declared": declared_kind}
    if spec.get("kind") not in {"attr", "array", "const"}:
        return {"code": "argument_kind_mismatch", "name": name,
                "declared": declared_kind, "generated": spec.get("kind")}
    issue, _normalized = _attr_issue(name, declared_kind, value)
    return issue

def _call_plan(binding: dict[str, Any], recipe: dict[str, Any]
               ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_name = binding.get("by_name") or {}
    attrs = binding.get("attrs") or {}
    signature = recipe.get("signature") or {}
    params = signature.get("params") or {}
    problems: list[dict[str, Any]] = []
    if not signature.get("verified"):
        problems.append({"code": "callable_signature_unverified",
                         "call": recipe.get("call")})
    positional = []
    positional_names: list[str] = []
    for name in recipe.get("positional") or ():
        record = by_name.get(name)
        declared_kind = (params.get(name) or {}).get("kind")
        if record is not None and (record.get("present") or record.get("optional")):
            if record.get("cat") == "tensor_list":
                if declared_kind == "tensor_list":
                    spec = {"kind": "tensor_list", "name": name}
                    positional.append(spec)
                elif len(record.get("items") or ()) == 1:
                    spec = {"kind": "tensor", "name": name,
                            "list_index": 0}
                    positional.append(spec)
                else:
                    problems.append({"code": "tensor_argument_is_list", "name": name,
                                     "items": len(record.get("items") or ())})
                    spec = {}
            else:
                spec = {"kind": "output"
                        if record.get("direction") == "output"
                        else "tensor", "name": name}
                positional.append(spec)
            issue = _argument_issue(name, declared_kind, spec, None)
            if issue is not None:
                problems.append(issue)
        elif name in attrs:
            spec = {"kind": "attr", "name": name}
            positional.append(spec)
            issue = _argument_issue(name, declared_kind, spec, attrs.get(name))
            if issue is not None:
                problems.append(issue)
        else:
            problems.append({"code": "required_positional_absent", "name": name})
        positional_names.append(name)
    keyword = {}
    for name, spec in (recipe.get("keyword") or {}).items():
        if name not in params:
            problems.append({"code": "unknown_callable_keyword", "name": name,
                             "declared": sorted(params)})
            continue
        if not isinstance(spec, dict):
            spec = {"const": spec}
        if "const" in spec:
            keyword[name] = {"kind": "const", "value": spec["const"]}
        elif "attr" in spec or "array" in spec:
            attr_name = spec.get("attr") or spec.get("array")
            value = attrs.get(attr_name)
            optional = bool(spec.get("optional"))
            if value is None and not optional:
                problems.append({"code": "required_attr_absent", "name": attr_name})
            enum_map = spec.get("enum_map")
            if enum_map is not None and value is not None:
                key = str(value).strip()
                if key in enum_map:
                    value = enum_map[key]
                elif str(value) in enum_map.values():
                    value = str(value)
                else:
                    problems.append({"code": "unknown_enum_value", "name": name,
                                     "value": value, "declared": sorted(enum_map)})
            keyword[name] = {"kind": "array" if "array" in spec else "attr",
                             "name": attr_name, "value": value,
                             "optional": optional}
            if enum_map is not None:
                keyword[name]["capture_kind"] = next((item.get("kind") for item in
                    binding.get("attr_slots") or () if item.get("name") == attr_name), None)
        elif "list" in spec:
            record = by_name.get(spec["list"])
            if record is None or record.get("cat") != "tensor_list":
                problems.append({"code": "required_tensor_list_absent",
                                 "name": spec["list"]})
            keyword[name] = {"kind": "tensor_list", "name": spec["list"],
                             "optional": bool(spec.get("optional"))}
        elif "output" in spec:
            if by_name.get(spec["output"]) is None:
                problems.append({"code": "required_output_absent",
                                 "name": spec["output"]})
            keyword[name] = {"kind": "output", "name": spec["output"]}
        elif "meta" in spec:
            keyword[name] = {"kind": "meta", "name": spec["meta"]}
        elif "input" in spec:
            record = by_name.get(spec["input"])
            optional = bool(spec.get("optional"))
            if record is None and not optional:
                problems.append({"code": "required_input_absent",
                                 "name": spec["input"]})
            if record is not None and record.get("cat") == "tensor_list":
                if len(record.get("items") or ()) == 1:
                    keyword[name] = {"kind": "tensor", "name": spec["input"],
                                     "list_index": 0, "optional": optional}
                else:
                    problems.append({"code": "tensor_argument_is_list",
                                     "name": spec["input"],
                                     "items": len(record.get("items") or ())})
            else:
                keyword[name] = {"kind": "tensor", "name": spec["input"],
                                 "optional": optional}
        else:
            problems.append({"code": "unknown_recipe_reference", "name": name})
        generated = keyword.get(name)
        if generated is not None:
            declared_kind = (params.get(name) or {}).get("kind")
            if "value" in generated:
                value = generated.get("value")
            else:
                value = attrs.get(generated.get("name")) if generated.get(
                    "kind") in {"attr", "array"} else None
            if not (value is None and generated.get("optional")
                    and declared_kind not in {"tensor", "tensor_list"}):
                issue = _argument_issue(name, declared_kind, generated, value)
                if issue is not None:
                    problems.append(issue)
    supplied = set(positional_names) | set(keyword)
    for name, spec in params.items():
        if spec.get("required") and name not in supplied:
            problems.append({"code": "required_signature_argument_absent",
                             "name": name})
    plan = {"call": recipe.get("call"), "positional": positional,
            "positional_names": positional_names, "keyword": keyword,
            "tensor_lists": dict(recipe.get("tensor_lists") or {}),
            "outputs": list(recipe.get("output_buffers") or ()),
            "mutable_aliases": list(recipe.get("mutable_aliases") or ()),
            "returns": recipe.get("returns"),
            "return_indices": recipe.get("return_indices"),
            "signature_verified": bool(signature.get("verified"))}
    return plan, problems

def _abi_invocation_summary(binding: Mapping[str, Any]) -> dict[str, Any] | None:
    invocation = binding.get("abi_invocation")
    if not isinstance(invocation, Mapping):
        return None
    return {
        "call_signature": invocation.get("call_signature"),
        "status": invocation.get("status"),
        "missing_required_attrs": bounded_sequence(
            invocation.get("missing_required_attrs", ()), "missing_required_attrs"),
    }


def _compact_occurrence(binding: dict[str, Any]) -> dict[str, Any]:
    binding = bounded_mapping(binding, "binding")
    if not isinstance(binding, dict) or binding.get("schema") != BINDING_SCHEMA:
        raise ProfilerUsageError("repro-op requires a mindie-op-occurrence-binding/2")
    issues = binding_issues(binding)
    validate_binding_counts(binding)
    validate_binding_attributes(binding)
    if binding.get("status") != "bound" or binding.get("slot_status", "bound") != "bound":
        raise ProfilerUsageError(
            f"repro-op blocks status {bounded_summary(binding.get('status'))}: "
            f"{bounded_summary([i.get('code') if isinstance(i, dict) else i for i in issues[:8]])}")
    identity = binding.get("identity") or {}
    if (not identity.get("catalog_abi_id") or not identity.get("native_abi_sha256")
            or not identity.get("call_abi_sha256")):
        raise ProfilerUsageError("repro-op requires a complete ABI identity")
    blocking = [issue for issue in issues
                if not isinstance(issue, dict) or not isinstance(issue.get("code"), str) or issue.get("code") in _BLOCKING]
    if blocking:
        raise ProfilerUsageError(f"repro-op blocks incomplete binding: {bounded_summary(blocking)}")
    invocation = _abi_invocation_summary(binding)
    if invocation and invocation["missing_required_attrs"]:
        raise ProfilerUsageError(
            f"repro-op missing required attrs: {bounded_summary(invocation['missing_required_attrs'])}")
    if not (binding.get("conservation") or {}).get("exact"):
        raise ProfilerUsageError("repro-op blocks non-conserved slot binding")
    dtype_slots = _binding_dtype_slots(binding)
    dtype_problems = [
        {"code": "allocatable_torch_dtype", "tensor": slot.get("name"),
         "dtype": slot.get("dtype"),
         "detail": "no concrete allocatable torch dtype / packed lowering"}
        for slot in dtype_slots if _torch_dtype(slot.get("dtype")) is None]
    unallocatable = {item["tensor"] for item in dtype_problems}
    allocations, problems = _slot_allocations(binding)
    if problems:
        deferred = all(problem.get("name") in unallocatable
                       and str(problem.get("code", "")).startswith(
                           "captured_value_")
                       for problem in problems)
        if not deferred:
            raise ProfilerUsageError(f"repro-op allocation problems: {bounded_summary(problems)}")
    if not allocations:
        raise ProfilerUsageError("repro-op found no active tensor slots")
    recipe = dict(binding.get("repro") or {})
    if not recipe and identity.get("catalog_abi_id"):
        from mindie_agent.profiler.abi.op_api_registry import resolve_repro_recipe

        resolved_recipe = resolve_repro_recipe(str(identity["catalog_abi_id"]))
        if isinstance(resolved_recipe, Mapping):
            recipe = dict(resolved_recipe.get("repro_recipe") or {})
    if (not recipe.get("supported") or binding.get("repro_status") != "ready"
            or not binding.get("repro_supported")):
        reason = (recipe.get("unsupported_reason")
                  or binding.get("repro_block_reason"))
        raise ProfilerUsageError(f"repro-op blocked recipe: {bounded_summary(reason)}")
    plan, plan_problems = _call_plan(binding, recipe)
    if plan_problems:
        raise ProfilerUsageError(f"repro-op call plan incomplete: {bounded_summary(plan_problems)}")
    padding = dict(binding.get("padding") or {})
    attrs = {name: value for name, value in (binding.get("attrs") or {}).items()
             if _jsonable(value) is not None}
    attrs.setdefault("effective_tokens", padding.get("effective_tokens"))
    attrs.setdefault("bucket_tokens", padding.get("bucket_tokens"))
    validate_metadata_counts({"allocations": allocations, "attrs": attrs, "padding": padding})
    validate_json_integers(binding)
    binding = literal_value(binding)
    occurrence = {
        "schema": "mindie-single-op-repro-occurrence/1",
        "api": binding.get("canonical") or binding.get("operator"),
        "operator": binding.get("operator"), "pipe": binding.get("pipe"),
        "cann_version": binding.get("cann_version"), "padding": padding,
        "hardware": _capture_hardware(binding),
        "attrs": attrs, "allocations": allocations, "call_plan": plan,
        "signature": recipe.get("signature"),
        "preconditions": recipe.get("preconditions"),
        "required_attrs": _required_attrs(binding, recipe),
        "provenance": {
            "catalog_abi_id": identity.get("catalog_abi_id"),
            "native_abi_sha256": identity.get("native_abi_sha256"),
            "capture_shape_abi_sha256": identity.get("capture_shape_abi_sha256"),
            "call_abi_sha256": identity.get("call_abi_sha256"),
            "source_sha256": identity.get("source_sha256"),
            "binding_sha256": "sha256:" + canonical_sha256(binding),
        },
    }
    if invocation is not None:
        occurrence["abi_invocation"] = invocation
    problems = precondition_problems(occurrence)
    occurrence["precondition_problems"] = problems + dtype_problems
    if any(problem.get("rule") != "metadata" for problem in problems):
        raise ProfilerUsageError(
            "repro-op precondition failed: "
            + bounded_summary(problems))
    occurrence["fractal_nz_count"] = sum(
        1 for spec in allocations if spec["layout"] == "FRACTAL_NZ")
    occurrence["metadata"] = synthesize_metadata(occurrence)
    occurrence["checks"] = occurrence["metadata"]["checks"]
    occurrence["checks"]["preconditions_passed"] = not problems
    occurrence["checks"]["allocatable_torch_dtype"] = not dtype_problems
    failed = sorted(name for name, value in occurrence["checks"].items()
                    if value is False)
    occurrence["status"] = "ready" if not failed else "blocked"
    occurrence["block_reason"] = None if not failed else {
        "code": "prelaunch_checks_failed", "failed_checks": failed}
    occurrence["fidelity"] = (occurrence["metadata"]["fidelity"]
                              if not dtype_problems else "unsupported_dtype")
    return occurrence

from .repro_script_template import (  # noqa: E402
    RUNTIME_HELPERS,
    _preset_l2,
    _unknown_l2,
)
from .repro_script_template import SCRIPT_TEMPLATE as _SCRIPT_TEMPLATE  # noqa: E402

from mindie_agent.profiler.abi.op_abi_padding import (  # noqa: E402 - injected into the script
    _num, synthesize_group_list, validate_group_list,
)

_HELPERS = (*RUNTIME_HELPERS, _ceil_div, _spread, _monotonic, _diffs, _cumulative, _flatten_values,
            bounded_container_len, bounded_mapping, _bounded_members, _container_nodes, _copy_container,
            _metadata_fidelity, _num, synthesize_group_list, validate_group_list,
            bounded_count, bounded_sequence, bounded_shape, repro_count_options, validate_count_attributes,
            bounded_summary, validate_container_depth, validate_json_integers, literal_value, storage_mapping,
            validate_metadata_counts, synthesize_metadata)

_HELPER_SOURCE: str | None = None
_TEMPLATE_PARTS: dict[tuple[Any, ...], tuple[str, str]] = {}
_LAST_VERIFIED_SCRIPT: list[str] = [""]
_SYNTAX_CACHE_LIMIT = (1 << 2) << ((1 << 2) + 2)

def _render(occurrence: dict[str, Any], *, warmup: int, iters: int, flush_mb: int,
            max_cv_pct: float, l2_bytes: int | None = None, seed: int = 0,
            l2_gate: Mapping[str, Any] | None = None) -> str:
    global _HELPER_SOURCE
    seed_i = bounded_count(seed, "seed", 0, _INT_RANGES["int64"][1])
    if l2_gate is None:
        l2_gate = _resolve_repro_l2(l2_bytes, None)
    l2_literal = repr(literal_value(l2_gate))
    if _HELPER_SOURCE is None:
        _HELPER_SOURCE = "\n\n".join(inspect.getsource(function) for function in _HELPERS)
    import pprint
    occ_str = pprint.pformat(literal_value(occurrence), sort_dicts=True,
                             width=((1 << 2) + 1) * ((1 << 2) + 1) * (1 << 2))
    tkey = (int(warmup), int(iters), int(flush_mb), float(max_cv_pct), l2_literal, int(seed_i))
    parts = _TEMPLATE_PARTS.get(tkey)
    if parts is None:
        replacements = {
            "__SYNTH_SOURCE__": _HELPER_SOURCE, "__DTYPE_MAP__": repr(_DTYPE_MAP),
            "__WARMUP__": str(int(warmup)), "__ITERS__": str(int(iters)),
            "__FLUSH_MB__": str(int(flush_mb)), "__MAX_CV_PCT__": repr(float(max_cv_pct)),
            "__L2_GATE__": l2_literal,
            "__SEED__": str(int(seed_i)),
        }
        pre, post = _SCRIPT_TEMPLATE.split("__OCCURRENCE__")
        pat = "|".join(replacements)
        parts = (
            re.sub(pat, lambda match: replacements[match[0]], pre),
            re.sub(pat, lambda match: replacements[match[0]], post),
        )
        compile(parts[0] + "{}" + parts[1], "<repro>", "exec")
        if len(_TEMPLATE_PARTS) >= _SYNTAX_CACHE_LIMIT:
            _TEMPLATE_PARTS.clear()
        _TEMPLATE_PARTS[tkey] = parts
    compile(occ_str, "<repro>", "eval")
    rendered = parts[0] + occ_str + parts[1]
    _LAST_VERIFIED_SCRIPT[0] = rendered
    return rendered

def resolve_repro_entry_by_abi_id(
    abi_id: str,
    *,
    cann_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve one unified v3 registry entry and its ``repro_recipe`` by exact ``abi_id``."""
    from mindie_agent.profiler.abi.op_api_registry import lookup_by_abi_id, resolve_repro_recipe

    found = lookup_by_abi_id(abi_id, path=path)
    if found is None:
        raise ProfilerUsageError(
            f"unknown_abi_id: {abi_id!r} not found in ascend_op_abi_registry.json"
        )
    resolved = resolve_repro_recipe(abi_id, cann_version=cann_version, path=path)
    if resolved is None:
        raise ProfilerUsageError(
            f"unknown_abi_id: {abi_id!r} has no resolvable repro_recipe"
        )
    return resolved


def _bind_raw_row(
    row: Mapping[str, Any],
    *,
    cann_version: str | None = None,
) -> dict[str, Any]:
    from mindie_agent.profiler.abi.op_api_registry import bind_captured_occurrence, lookup_by_abi_id

    candidate: Mapping[str, Any] = row
    raw_abi_id = str(row.get("abi_id") or "").strip()
    if not operator_name(row) and raw_abi_id:
        found = lookup_by_abi_id(raw_abi_id)
        if found is not None and found.get("linked_operator"):
            patched = dict(row)
            patched["op_type"] = found["linked_operator"]
            linked_entry = found.get("linked_entry")
            if isinstance(linked_entry, Mapping) and linked_entry.get("abi_id"):
                patched["abi_id"] = linked_entry["abi_id"]
            candidate = patched
    binding = bind_captured_occurrence(candidate, cann_version=cann_version)
    hardware = _capture_hardware(candidate)
    if hardware is not None:
        binding["hardware"] = hardware
    return binding


def _capture_hardware(occurrence: Mapping[str, Any]) -> str | None:
    for fields in (occurrence, occurrence.get("attrs")):
        if isinstance(fields, Mapping):
            for key in ("hardware", "chip", "sku", "hardware_sku", "soc_name"):
                value = fields.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return None


def _probe_host_l2(env: Mapping[str, str]) -> dict[str, Any]:
    npu_smi = which_native("npu-smi", path=env.get("PATH"))
    if npu_smi is None:
        return _unknown_l2("npu-smi is unavailable")
    try:
        proc = run_owned(ProcessSpec(
            argv=(npu_smi, "info"), env_overrides=tuple(env.items()),
            deadline=Deadline.from_timeout(2.0, cleanup_grace_s=0.0),
            max_capture_bytes=64 * 1024,
        ))
    except TimeoutError:
        raise
    except OSError as exc:
        return _unknown_l2(f"npu-smi info could not start: {exc}")
    if proc.timed_out:
        return _unknown_l2("npu-smi info timed out")
    if proc.exit_code != 0:
        return _unknown_l2(f"npu-smi info exited with code {proc.exit_code}")
    if proc.stdout_truncated:
        return _unknown_l2("npu-smi info output was truncated")
    devices = parse_npu_smi_info(proc.stdout.decode("utf-8", errors="replace")).devices
    visible = env.get("ASCEND_RT_VISIBLE_DEVICES", env.get("MINDIE_ALLOWED_PHY_IDS"))
    if visible is not None:
        first = visible.split(",", 1)[0].strip()
        devices = tuple(device for device in devices if str(device.phy_id) == first)
    names = {device.soc_name for device in devices}
    if len(names) != 1:
        return _unknown_l2("npu-smi could not identify a unique SKU for NPU ordinal 0")
    return _preset_l2(names.pop(), "device_probe")


def _resolve_repro_l2(l2_bytes: int | None, hardware: str | None, *,
                      probe_env: Mapping[str, str] | None = None) -> dict[str, Any]:
    if hardware is not None and type(hardware) is not str:
        raise ProfilerUsageError("repro-op hardware must be a SKU string")
    if l2_bytes is not None:
        l2 = {"l2_bytes": int(l2_bytes), "l2_source": "explicit_arg", "l2_reason": None}
    elif hardware is not None:
        l2 = _preset_l2(hardware, "hardware_preset")
    elif probe_env is not None:
        l2 = _probe_host_l2(probe_env)
    else:
        l2 = _unknown_l2("No hardware SKU or device probe result was supplied")
    return {"hardware": hardware, **l2}


def _validate_repro_gate(warmup: int, iters: int, flush_mb: int, max_cv_pct: float,
                         l2_bytes: int | None, seed: int) -> tuple[float, int]:
    repro_count_options(warmup, iters, flush_mb, l2_bytes)
    seed_i = bounded_count(seed, "seed", 0, _INT_RANGES["int64"][1])
    try:
        max_cv_pct = float(max_cv_pct)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProfilerUsageError("repro-op requires finite max_cv_pct") from exc
    if not 0 < max_cv_pct <= 100:
        raise ProfilerUsageError("repro-op requires 0 < max_cv_pct <= 100")
    return max_cv_pct, seed_i


def generate_single_op_reproducer(
    bound_occurrence: dict[str, Any], *, output_path: str | Path | None = None,
    output_dir: str | Path | None = None, warmup: int = 10, iters: int = 50,
    flush_mb: int = 256, max_cv_pct: float = 5.0, l2_bytes: int | None = None,
    seed: int = 0, cann_version: str | None = None, stage: bool = False,
    hardware: str | None = None, probe_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Emit a syntax-checked, metadata-verified reproducer for one binding."""
    max_cv_pct, seed_i = _validate_repro_gate(warmup, iters, flush_mb, max_cv_pct, l2_bytes, seed)
    if cann_version is not None:
        if not isinstance(cann_version, str) or not cann_version.strip():
            raise ProfilerUsageError("repro-op requires non-empty cann_version string")
        cann_version = cann_version.strip()
    if (isinstance(bound_occurrence, Mapping) and bound_occurrence.get("schema") != BINDING_SCHEMA
            and any(k in bound_occurrence for k in ("abi_id", "op_type", "operator", "name", "kind", "input_shapes", "output_shapes"))):
        eff_ver = cann_version or str(bound_occurrence.get("cann_version") or bound_occurrence.get("cann_release") or "").strip() or None
        bound_occurrence = _bind_raw_row(bound_occurrence, cann_version=eff_ver)
    occurrence = _compact_occurrence(bound_occurrence)
    if cann_version and occurrence.get("cann_version") and occurrence["cann_version"] != cann_version:
        raise ProfilerUsageError(f"cann_version mismatch: {occurrence['cann_version']} != {cann_version}")
    failed = {name: value for name, value in occurrence["checks"].items() if value is False}
    if failed:
        raise ProfilerUsageError(f"repro-op prelaunch checks failed: {failed}")
    sku = occurrence["hardware"] if hardware is None else hardware
    l2_gate = _resolve_repro_l2(l2_bytes, sku, probe_env=probe_env)
    script = _render(occurrence, warmup=warmup, iters=iters, flush_mb=flush_mb,
                     max_cv_pct=max_cv_pct, seed=seed_i, l2_gate=l2_gate)
    identifier = artifact_id(script)
    if script is not _LAST_VERIFIED_SCRIPT[0]:
        try:
            compile(script, "<repro>", "exec")
        except SyntaxError as exc:
            raise ProfilerUsageError(f"generated reproducer failed syntax validation: {exc}") from exc
    limitations = []
    if any(spec["layout"] == "FRACTAL_NZ" for spec in occurrence["allocations"]):
        limitations.append("FRACTAL_NZ is requested with npu_format_cast(29); the physical NZ storage layout is not byte-verified against the capture.")
    if any(spec["dtype"] == "fp8_e8m0" for spec in occurrence["allocations"]):
        limitations.append("FP8 E8M0 is stored in a uint8 container; the packing contract is declared, not verified.")
    if any((spec.get("storage") or {}).get("storage_offset") for spec in occurrence["allocations"]):
        limitations.append("A captured storage_offset cannot be reproduced on a fresh allocation; the tensor is contiguous at offset zero.")
    if not any((spec.get("storage") or {}).get("strides") or (spec.get("storage") or {}).get("stride") for spec in occurrence["allocations"]):
        limitations.append("No captured strides were supplied; allocations are contiguous.")
    manifest = {
        "schema": MANIFEST_SCHEMA, "api": occurrence["api"],
        "operator": occurrence["operator"], "cann_version": occurrence["cann_version"],
        "catalog_abi_id": occurrence["provenance"]["catalog_abi_id"],
        "native_abi_sha256": occurrence["provenance"]["native_abi_sha256"],
        "source_sha256": occurrence["provenance"]["source_sha256"],
        "binding_sha256": occurrence["provenance"]["binding_sha256"],
        "repro_sha256": identifier,
        "script_sha256": identifier,
        "line_count": len(script.splitlines()),
        "allocation_count": len(occurrence["allocations"]),
        "fractal_nz_count": occurrence["fractal_nz_count"],
        "fidelity": occurrence["fidelity"],
        "checks": occurrence["checks"], "metadata": occurrence["metadata"],
        "limitations": limitations,
        "initialization": {"policy": "deterministic_legal", "seed": seed_i,
                           "weights_and_gamma": "ones",
                           "activations_and_outputs": "zeros",
                           "stateful_inputs": "zeros_with_pristine_reset"},
        "gate": {"warmup": warmup, "iters": iters, "flush_mb": flush_mb,
                 "max_cv_pct": max_cv_pct, "seed": seed_i, **l2_gate},
    }
    if "abi_invocation" in occurrence:
        manifest["abi_invocation"] = occurrence["abi_invocation"]
    return _repro_artifact_result(
        script, manifest, output_dir=output_dir, output_path=output_path, stage=stage,
    )


def _repro_artifact_result(
    script: str, manifest: dict[str, Any], *,
    output_dir: str | Path | None, output_path: str | Path | None, stage: bool = False,
) -> dict[str, Any]:
    storage = None
    if stage or output_dir is not None or output_path is not None:
        storage = stage_artifacts(script, manifest, output_dir=output_dir,
                                  output_path=output_path)
    storage_status = storage.get("status") if storage else None
    delivery_failed = storage_status in {"delivery_blocked", "delivery_failed"}
    return {
        "schema": REPRO_SCHEMA, "api": manifest["api"],
        "status": storage_status if delivery_failed else "ready",
        "error": storage.get("error") if delivery_failed else None,
        "syntax_ok": True, "sha256": manifest["script_sha256"],
        "line_count": manifest["line_count"],
        **{key: manifest[key] for key in
           ("metadata", "checks", "fidelity", "allocation_count", "fractal_nz_count", "abi_invocation")
           if key in manifest},
        "output_path": storage["artifact_path"] if storage else None,
        "manifest_path": storage["manifest_path"] if storage else None,
        "artifact_id": storage["artifact_id"] if storage else None,
        "index_persisted": storage.get("index_persisted") if storage else None,
        "index_warning": storage.get("index_warning") if storage else None,
        "storage": storage,
        "manifest": manifest, "script": script,
    }


_BUILDER_SCRIPT = '''
import json
import statistics
import sys


def main():
    if sys.argv[1:] == ["--dry-run"]:
        print(json.dumps({"status": "dry_run", "case": CASE, "gate": GATE}))
        return 0

    from mindie_agent.profiler.bench.operators_common import bootstrap_vllm_ascend_custom_op_env

    bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)
    import torch
    import torch_npu
    from mindie_agent.profiler.bench.operators import build_operator_enqueue

    if not torch.npu.is_available():
        raise RuntimeError("repro-op requires an available NPU")
    torch.npu.set_device(0)
    l2 = _runtime_l2(GATE, None, getattr(torch_npu, "npu", torch.npu))
    torch.manual_seed(GATE["seed"])
    torch.npu.manual_seed_all(GATE["seed"])
    enqueue = build_operator_enqueue(torch, CASE, {
        "device": {"ordinal": 0}, "torch_npu": torch_npu,
    })
    flush_bytes = GATE["flush_mb"] * 1024 * 1024
    flush = torch.zeros(flush_bytes, dtype=torch.int8, device="npu:0") if flush_bytes else None
    for _ in range(GATE["warmup"]):
        enqueue()
    torch.npu.synchronize()

    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    samples = []
    for _ in range(GATE["iters"]):
        if flush is not None:
            flush.zero_()
            flush.sum()
            torch.npu.synchronize()
        start.record()
        enqueue()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)) * 1000)

    stats = _sample_stats(samples)
    cv_pct = stats["cv_pct"]
    qualified = cv_pct is not None and cv_pct <= GATE["max_cv_pct"]
    receipt = {
        "status": "ok" if qualified else "unstable",
        "case": CASE, "gate": {**GATE, **l2},
        "samples": len(samples),
        **stats,
        "cache": {
            "flush_bytes": flush_bytes,
            "flush_invocations": len(samples) if flush is not None else 0,
            **l2,
            "cold_verified": bool(samples and l2["l2_bytes"] and flush_bytes >= l2["l2_bytes"]),
        },
    }
    if not qualified:
        receipt["unstable_reason"] = (
            "insufficient_samples" if len(samples) < 2
            else "cv_unavailable" if cv_pct is None
            else "cv_exceeded_threshold"
        )
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _generate_abi_reproducer(resolved: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from mindie_agent.profiler.bench.operators import BUILDER_SPECS, resolve_builder

    candidates = ([resolved["builder_id"]] if resolved["kind"] == "builder"
                  else resolved["builder_ids"])
    spec = None
    builder_warnings = []
    for candidate in candidates:
        try:
            builder = resolve_builder({"builder": candidate})
        except ProfilerUsageError as exc:
            builder_warnings.append(f"{candidate!r}: {exc}")
            continue
        spec = BUILDER_SPECS.get(builder)
        if spec is not None and spec.fn is not None:
            break
    else:
        recipe = resolved.get("catalog_repro_recipe") or resolved["repro_recipe"]
        detail = f" ({', '.join(builder_warnings)})" if builder_warnings else ""
        if recipe.get("supported") and recipe.get("call"):
            raise ProfilerUsageError(f"callable ABI recipe requires a bound occurrence via --row or --capture{detail}")
        raise ProfilerUsageError(f"{resolved['abi_id']} has no runnable builder or executable recipe{detail}")

    max_cv_pct, seed = _validate_repro_gate(
        args.warmup, args.iters, args.flush_mb, args.max_cv_pct, args.l2_bytes, args.seed,
    )
    gate = {
        "warmup": args.warmup, "iters": args.iters, "flush_mb": args.flush_mb,
        "max_cv_pct": max_cv_pct, "seed": seed,
        **_resolve_repro_l2(
            args.l2_bytes, getattr(args, "hardware", None),
            probe_env=getattr(args, "l2_probe_env", None),
        ),
    }
    if spec.builder_id == "fused_recurrent_kda":
        shape: dict[str, Any] = {"tokens": 4, "heads": 2, "head_dim": 64}
    else:
        shape = {
            "tokens": 64, "width": 128, "m": 8, "n": 128, "k": 128,
            "heads": 4, "kv_heads": 4, "head_dim": 32,
            "sequences": 8, "q_len": 8, "kv_len": 64, "seq_len": 64,
            "block_size": 16, "length": 64, "state_len": 128,
            "vocab_size": 128, "num_experts": 4, "top_k": 2,
            "hidden_size": 128, "intermediate_size": 256,
            "bytes": 1024, "count": 4, "hc_mult": 4, "dim": 128, "streams": 4,
        }
    case: dict[str, Any] = {"builder": spec.builder_id, "op": spec.builder_id, "dtype": "bf16", "shape": shape, "group_size": 2}
    helper_source = "\n\n".join(inspect.getsource(function) for function in RUNTIME_HELPERS)
    script = (
        "#!/usr/bin/env python3\n"
        "# Synthetic single-op reproducer generated by mindie-profiler.\n"
        f"# ABI {resolved['abi_id']!r}, CANN {args.version!r}\n"
        f"CASE = {case!r}\nGATE = {gate!r}\n\n{helper_source}\n{_BUILDER_SCRIPT}"
    )
    compile(script, "<builder repro>", "exec")
    identifier = artifact_id(script)
    manifest = {
        "schema": MANIFEST_SCHEMA, "api": resolved["name"],
        "abi_id": resolved["abi_id"], "cann_version": args.version,
        "builder_id": spec.builder_id, "catalog_abi_id": resolved.get("catalog_abi_id"),
        "fidelity": "synthetic_builder_case", "case": case, "gate": gate,
        "script_sha256": identifier, "repro_sha256": identifier,
        "line_count": len(script.splitlines()),
    }
    if builder_warnings:
        manifest["builder_warnings"] = builder_warnings
    return _repro_artifact_result(
        script, manifest,
        output_dir=args.output_dir if not args.dry_run else None,
        output_path=args.output if not args.dry_run else None,
    )


def extract_raw_rows(payload: Any) -> list[dict[str, Any]]:
    """Read occurrence rows in source order, preserving slots without descriptors.

    A descriptor view should filter enumerated rows so each result retains its
    original occurrence index.
    """
    if isinstance(payload, (Mapping, list, tuple)):
        payload = bounded_mapping(payload) if isinstance(payload, Mapping) else bounded_sequence(payload, "capture")
    return _raw_rows_from_snapshot(payload)

def _raw_rows_from_snapshot(payload: Any) -> list[dict[str, Any]]:
    """Read a bounded capture snapshot without traversing caller mappings again."""
    if isinstance(payload, dict):
        for field in ("ops", "kernels", "occurrences", "operator_rows",
                      "operators", "rows"):
            value = payload.get(field)
            if isinstance(value, list):
                # Keep one slot per raw document position.  Non-dict rows become
                # empty placeholders so a raw index selected by diff-trace is
                # the exact same index here.
                return [dict(row) if isinstance(row, dict) else {}
                        for row in value]
    if isinstance(payload, list):
        return [dict(row) if isinstance(row, dict) else {} for row in payload]
    rows: list[dict[str, Any]] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if any(key in node for key in ("input_shapes", "output_shapes")) and any(
                    key in node for key in ("op_type", "kind", "operator", "name")):
                rows.append(node)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(payload)
    return rows

_SELECTOR = re.compile(r"[^a-z0-9]")

def _name_of(row: dict[str, Any]) -> str:
    return operator_name(row)

def _identity_coordinate(row: Mapping[str, Any], *fields: str) -> int | None:
    coordinates = set()
    for field in fields:
        if field not in row:
            continue
        value = row[field]
        if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value.strip()):
            try:
                value = int(value)
            except ValueError as exc:
                raise ProfilerUsageError(f"{field} must be an exact integer") from exc
        if value is not None and type(value) is not int:
            raise ProfilerUsageError(f"{field} must be an exact integer")
        coordinates.add(value)
    if len(coordinates) > 1:
        raise ProfilerUsageError(f"conflicting occurrence coordinates: {', '.join(fields)}")
    return next(iter(coordinates), None)


def _row_uid(run_id: str, row: dict[str, Any], raw_index: int) -> str:
    if type(raw_index) is not int or raw_index < 0:
        raise ProfilerUsageError("occurrence_index must be a non-negative integer")
    payload = [str(run_id), _identity_coordinate(row, "rank", "device_id"),
               _identity_coordinate(row, "step", "step_id"),
               _identity_coordinate(row, "stream", "stream_id"),
               raw_index,
               str(row.get("abi_sha256") or row.get("abi_digest")
                   or row.get("abi_id") or "")]
    return "sha256:" + canonical_sha256(payload)

def _row_from_args(args: argparse.Namespace) -> tuple[dict[str, Any], int | None, str | None]:
    version = getattr(args, "version", None)
    if args.row:
        payload = bounded_mapping(load_cli_json(args.row), "row")
        validate_container_depth(payload)
        if isinstance(payload, dict) and payload.get("schema") == BINDING_SCHEMA:
            validate_binding_counts(payload)
            return payload, None, str(Path(args.row))
        if version is None and isinstance(payload, dict):
            version = str(payload.get("cann_version") or payload.get("cann_release") or "").strip() or None
        return (_bind_raw_row(payload, cann_version=version),
                None, str(Path(args.row)))
    payload = load_cli_json(args.capture)
    if isinstance(payload, Mapping):
        payload = bounded_mapping(payload, "capture")
    rows = _raw_rows_from_snapshot(payload) if isinstance(payload, dict) else extract_raw_rows(payload)
    if not rows:
        raise ProfilerUsageError("capture contains no occurrence rows")
    if version is None and isinstance(payload, dict):
        version = str(payload.get("cann_version") or payload.get("cann_release") or "").strip() or None
    run_id = str(payload.get("run_id") or payload.get("capture_id") or "run") \
        if isinstance(payload, dict) else "run"
    selected, index = _select_raw_row(args, rows, run_id)
    return (_bind_raw_row(selected, cann_version=version), index, str(Path(args.capture)))


def _select_raw_row(
    args: argparse.Namespace, rows: list[dict[str, Any]], run_id: str, *,
    include_kernel_name: bool = False,
) -> tuple[dict[str, Any], int]:
    wanted = _SELECTOR.sub("", args.op_name.lower()) if args.op_name else None

    def matches_name(row: dict[str, Any]) -> bool:
        names = [_name_of(row)]
        if include_kernel_name:
            names.append(str(row.get("name") or ""))
        return any(_SELECTOR.sub("", name.lower()) == wanted for name in names)

    op_uid = getattr(args, "op_uid", None)
    index = args.occurrence_index
    if op_uid:
        matches = []
        for position, row in enumerate(rows):
            if row and op_uid in {row.get("op_uid"), _row_uid(run_id, row, position)}:
                matches.append(position)
        if index is not None:
            if not 0 <= index < len(rows):
                raise ProfilerUsageError(
                    f"--occurrence-index {index} out of range ({len(rows)})")
            if not rows[index]:
                raise ProfilerUsageError(
                    f"--occurrence-index {index} selects a non-object raw row")
            if index not in matches:
                raise ProfilerUsageError(
                    "selector_mismatch: --op-uid and --occurrence-index select "
                    f"different raw rows ({matches} != {index})")
            selected = rows[index]
        else:
            if not matches:
                raise ProfilerUsageError(f"--op-uid {op_uid} does not select any raw row")
            if len(matches) > 1:
                raise ProfilerUsageError(
                    f"ambiguous_op_uid: {len(matches)} raw rows match {op_uid!r}; "
                    "use --occurrence-index")
            index, selected = matches[0], rows[matches[0]]
    elif index is not None:
        if not 0 <= index < len(rows):
            raise ProfilerUsageError(f"--occurrence-index {index} out of range ({len(rows)})")
        selected = rows[index]
        if not selected:
            raise ProfilerUsageError(
                f"--occurrence-index {index} selects a non-object raw row")
    elif args.op_name:
        matches = [(position, row) for position, row in enumerate(rows)
                   if row and matches_name(row)]
        if not matches:
            raise ProfilerUsageError(f"capture has no exact occurrence {args.op_name!r}")
        if len(matches) > 1:
            raise ProfilerUsageError(
                f"capture has {len(matches)} occurrences of {args.op_name!r}; " "use --occurrence-index")
        index, selected = matches[0]
    elif len(rows) == 1 and rows[0]:
        index, selected = 0, rows[0]
    else:
        raise ProfilerUsageError("capture has multiple rows; use --occurrence-index")
    if args.op_name and not matches_name(selected):
        raise ProfilerUsageError(
            f"occurrence {index} is {_name_of(selected)!r}, not {args.op_name!r}; "
            "occurrence indices are applied before name filtering")
    _row_uid(run_id, selected, index)
    return selected, index


_TRACE_ROW_LIMIT = 1_000_000
_TRACE_DESCRIPTOR_COLUMNS = (
    "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
)
_TRACE_JSON_COLUMNS = (
    "input_names", "output_names", "input_tensor_list_lengths", "output_tensor_list_lengths",
)
_REPRO_ATTR_PROVENANCE = {"observed", "derived_from_shapes", "derived_from_context"}


def _trace_source_path(path: Path) -> Path:
    if not path.is_dir():
        return path

    from mindie_agent.profiler.analyze.segment import _rank_listing_error, is_analysis_db_name

    csv_paths, db_paths = [], []
    for count, (directory, _, filenames) in enumerate(
        os.walk(path, onerror=_rank_listing_error), start=1,
    ):
        if count > 4096:
            raise ProfilerUsageError(f"trace discovery exceeded 4096 directories under {path}")
        for filename in filenames:
            if filename in {"kernel_details.csv", "kernel_details.csv.gz"} or (
                filename.startswith("op_summary_") and filename.endswith(".csv")
            ):
                csv_paths.append(Path(directory) / filename)
            elif is_analysis_db_name(filename):
                db_paths.append(Path(directory) / filename)
    candidates = sorted(csv_paths or db_paths)
    if not candidates:
        raise ProfilerUsageError(f"no kernel_details.csv, op_summary_*.csv or analysis.db under {path}")
    if len(candidates) != 1:
        raise ProfilerUsageError(
            f"{len(candidates)} trace files under {path}; pass an explicit file to --from-trace")
    return candidates[0]


def _trace_csv_rows(path: Path) -> list[dict[str, Any]]:
    from mindie_agent.profiler.sources.sources_csv import _open_csv_text, load_mapping

    aliases = load_mapping()["csv"]["aliases"]
    fields = {"name": "name", "core": "task_type", "type": "op_type",
              "device_id": "device_id", "stream_id": "stream_id",
              **{column: column for column in _TRACE_DESCRIPTOR_COLUMNS}}
    columns = {
        "_".join(alias.casefold().split()): key
        for field, key in fields.items()
        for alias in aliases[field]
        if field != "type" or alias not in {"Task Type", "Kernel Type"}
    }
    rows = []
    with _open_csv_text(path) as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, [])
        normalized = ["_".join(name.casefold().split()) for name in header]
        header = [columns.get(name, name) for name in normalized]
        if len(set(header)) != len(header) or not {"name", "op_type", "operator"} & set(header):
            raise ProfilerUsageError(f"{path.name}: expected unique CSV columns and an operator name or type")
        for index, values in enumerate(reader):
            if index >= _TRACE_ROW_LIMIT:
                raise ProfilerUsageError(f"{path.name}: trace exceeds {_TRACE_ROW_LIMIT} rows")
            if not values:
                continue
            if len(values) != len(header):
                raise ProfilerUsageError(f"{path.name}: column count mismatch at occurrence {index}")
            rows.append({key: value.strip() for key, value in zip(header, values, strict=True)
                         if value.strip() or key in _TRACE_DESCRIPTOR_COLUMNS})
    return rows


def _trace_db_rows(path: Path) -> list[dict[str, Any]]:
    from contextlib import closing

    from mindie_agent.core.sqlite import SqlitePolicy, open_database
    from mindie_agent.profiler.sources.sources_db import _StringResolver
    from mindie_agent.profiler.sources.sources_db_schema import _text

    con = open_database(path, policy=SqlitePolicy(create=False, readonly=True),
                        deadline=Deadline.from_timeout(20))
    if con is None:
        raise ProfilerUsageError(f"trace database not found: {path}")
    columns = {
        "name": "name", "optype": "op_type", "tasktype": "task_type",
        "inputshapes": "input_shapes", "inputdatatypes": "input_dtypes", "inputformats": "input_formats",
        "outputshapes": "output_shapes", "outputdatatypes": "output_dtypes", "outputformats": "output_formats",
    }
    coordinates = {"deviceid": "device_id", "streamid": "stream_id", "stepid": "step_id",
                   "opuid": "op_uid", "cannversion": "cann_version"}
    rows = []
    with closing(con):
        has_strings = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'STRING_IDS' LIMIT 1"
        ).fetchone()
        strings = _StringResolver(con, "STRING_IDS", {}) if has_strings else None
        cursor = con.execute("SELECT * FROM COMPUTE_TASK_INFO ORDER BY rowid LIMIT ?", (_TRACE_ROW_LIMIT + 1,))
        header = [entry[0].casefold() for entry in cursor.description]
        if not {"name", "optype"} <= set(header):
            raise ProfilerUsageError(f"{path.name}: COMPUTE_TASK_INFO lacks name or opType")
        for index, values in enumerate(cursor):
            if index >= _TRACE_ROW_LIMIT:
                raise ProfilerUsageError(f"{path.name}: trace exceeds {_TRACE_ROW_LIMIT} rows")
            row = {}
            for key, value in zip(header, values, strict=True):
                if value is not None:
                    if strings is not None and key in columns and type(value) in {int, str}:
                        value = _text(strings, value, [])
                    row[columns.get(key, coordinates.get(key, key))] = value
            rows.append(row)
    return rows


def _trace_sidecar(source: Path, root: Path, filename: str) -> Path | None:
    for directory in (source.parent, *source.parent.parents):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
        if directory == root:
            break
    return None


def _trace_attr_overrides(values: list[str]) -> dict[str, str | bool | int | float]:
    attrs: dict[str, str | bool | int | float] = {}
    for argument in values:
        key, separator, value = argument.partition("=")
        key, value = key.strip(), value.strip()
        if not separator or not key or not value:
            raise ProfilerUsageError("--attr expects KEY=VALUE with a scalar value")
        if value.casefold() in {"true", "false"}:
            attrs[key] = value.casefold() == "true"
        elif re.fullmatch(r"[+-]?[0-9]+", value):
            attrs[key] = int(value)
        elif re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
            attrs[key] = float(value)
        elif value.startswith('"'):
            attrs[key] = decode_bounded_json(value)
        elif value.startswith(("[", "{")) or value == "null":
            raise ProfilerUsageError("--attr expects a string, boolean, integer or float")
        else:
            attrs[key] = value
    return literal_value(attrs)


def _row_from_trace(args: argparse.Namespace) -> tuple[dict[str, Any], int, str]:
    from mindie_agent.profiler.abi.abi_enrichment import (
        capture_context_from_mapping,
        enrich_trace_row_for_repro,
    )

    path = Path(args.from_trace).expanduser()
    try:
        source = _trace_source_path(path)
        if source.name.lower().endswith((".csv", ".csv.gz")):
            rows, origin = _trace_csv_rows(source), "captured_csv"
        elif source.suffix.lower() in {".db", ".sqlite"}:
            rows, origin = _trace_db_rows(source), "captured_db"
        else:
            raise ProfilerUsageError("--from-trace expects a CSV, SQLite DB or capture directory")
        if not rows:
            raise ProfilerUsageError(f"{source.name}: trace contains no occurrence rows")
        root = path if path.is_dir() else path.parent
        if root.name in {"ASCEND_PROFILER_OUTPUT", "mindstudio_profiler_output"}:
            root = root.parent
        config_path = (Path(args.model_config).expanduser() if args.model_config else
                       _trace_sidecar(source, root, "model_config.json"))
        metadata_path = _trace_sidecar(source, root, "profiler_metadata.json")
        config = bounded_mapping(load_cli_json(config_path), "model config") if config_path else None
        metadata = bounded_mapping(load_cli_json(metadata_path), "profiler metadata") if metadata_path else {}
        run_id = str(metadata.get("run_id") or metadata.get("capture_id") or "run")
        row, index = _select_raw_row(args, rows, run_id, include_kernel_name=True)
        row = dict(row)
        for key in _TRACE_DESCRIPTOR_COLUMNS:
            value = row.get(key)
            if isinstance(value, str):
                text = value.strip()
                row[key] = text[1:-1] if len(text) >= 2 and text[0] == text[-1] == '"' else text
        for key in _TRACE_JSON_COLUMNS:
            if isinstance(row.get(key), str):
                row[key] = decode_bounded_json(row[key])
        attrs = {**row_attrs(row), **_trace_attr_overrides(args.attr)}
        row["attrs"] = attrs
        version = args.version or captured_version(row)
        context = capture_context_from_mapping(model_config=config, metadata=metadata, cann_version=version)
        spec, enriched = enrich_trace_row_for_repro(row, context=context, source_origin=origin)
        enriched["attrs"] = {
            **{attr.name: attr.value for attr in spec.attrs if attr.provenance in _REPRO_ATTR_PROVENANCE},
            **{key: value for key, value in attrs.items() if value is not None},
        }
        enriched["abi_invocation"] = spec
        enriched.setdefault("abi_attr_provenance", {attr.name: attr.provenance for attr in spec.attrs})
        binding = _bind_raw_row(enriched, cann_version=version or context.cann_version)
    except TimeoutError:
        raise
    except (OSError, ValueError, csv.Error, sqlite3.Error, ProfilerSchemaError) as exc:
        raise ProfilerUsageError(f"cannot prepare trace {path}: {exc}") from exc
    return binding, index, str(source)


def _trace_repro_block(binding: dict[str, Any], index: int, source: str) -> dict[str, Any] | None:
    invocation = _abi_invocation_summary(binding)
    missing = set(invocation["missing_required_attrs"] if invocation else ())
    missing.update(
        attr["name"] for attr in (binding.get("abi_invocation") or {}).get("attrs", ())
        if attr["required"] and attr["provenance"] not in _REPRO_ATTR_PROVENANCE
    )
    issues = binding_issues(binding)
    required_issues = [issue for issue in issues if issue["code"] == "required_attrs_absent"]
    for issue in required_issues:
        missing.update(issue["names"])
    if not missing and binding.get("status") == "bound" and not required_issues:
        return None
    codes = sorted({issue["code"] for issue in issues})
    block_reason = binding.get("repro_block_reason")
    if block_reason and block_reason not in codes:
        codes.append(block_reason)
    reason = (f"missing required attrs: {', '.join(sorted(missing))}" if missing
              else f"trace binding {binding.get('status')}")
    if codes:
        reason += f" ({', '.join(codes)})"
    result = {
        "schema": REPRO_SCHEMA, "status": "blocked", "reason": reason,
        "occurrence_index": index, "source": source,
        "missing_required_attrs": sorted(missing), "abi_invocation": invocation,
    }
    if missing:
        flags = " ".join(f"--attr {key}=value" for key in sorted(missing))
        result["remediation"] = f"Supply the captured values using {flags}"
    return result

def _build_repro_run_env(
    args: argparse.Namespace,
    lease_overlay: Mapping[str, Any] | None,
) -> dict[str, str]:
    env_overlay = (
        lease_overlay if lease_overlay is not None else build_standalone_override_env(args)
    )
    return apply_lease_env(os.environ, env_overlay)


_TORCH_NPU_PROBE_CODE = (
    "import importlib.util, sys; "
    "sys.exit(0 if importlib.util.find_spec('torch') is not None "
    "and importlib.util.find_spec('torch_npu') is not None else 1)"
)


def _python_has_torch_npu(python_exe: str, *, env: Mapping[str, str]) -> bool:
    proc = run_owned(ProcessSpec(
        argv=(python_exe, "-c", _TORCH_NPU_PROBE_CODE),
        env_overrides=tuple(env.items()),
        deadline=Deadline.from_timeout(5.0, cleanup_grace_s=0.0),
        max_capture_bytes=4096,
    ))
    return (not proc.timed_out) and proc.exit_code == 0


def _candidate_pythons(*, env: Mapping[str, str]) -> list[str]:
    names = ("python3.exe", "python.exe") if sys.platform == "win32" else ("python3", "python")
    search_dirs: list[Path] = []
    for prefix_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        prefix = str(env.get(prefix_key) or "").strip()
        if prefix:
            base = Path(prefix).expanduser()
            search_dirs.append(base / ("Scripts" if sys.platform == "win32" else "bin"))
            if sys.platform == "win32":
                search_dirs.append(base)
    raw_path = str(env["PATH"]) if "PATH" in env else str(os.environ.get("PATH") or "")
    for entry in raw_path.split(os.pathsep):
        if entry:
            search_dirs.append(Path(entry).expanduser())
    current_abs = os.path.normcase(os.path.abspath(sys.executable))
    seen: set[str] = {current_abs}
    candidates: list[str] = []
    for directory in search_dirs:
        for name in names:
            candidate = directory / name
            cand_abs = os.path.normcase(os.path.abspath(str(candidate)))
            if cand_abs in seen:
                continue
            if candidate.is_file() and os.access(candidate, os.X_OK):
                seen.add(cand_abs)
                candidates.append(str(candidate))
    return candidates


def _resolve_repro_python(
    explicit_python: str | None = None,
    *,
    env: Mapping[str, str],
    dry_run: bool = False,
) -> str:
    if explicit_python is not None:
        raw = str(explicit_python).strip()
        if not raw:
            raise ProfilerUsageError("--python must not be empty")
        if "/" in raw or os.sep in raw or (os.altsep and os.altsep in raw):
            candidate = Path(raw).expanduser()
        else:
            found = which_native(raw, path=env["PATH"] if "PATH" in env else None)
            if not found:
                raise ProfilerUsageError(f"--python interpreter not found on PATH: {explicit_python!r}")
            candidate = Path(found)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise ProfilerUsageError(f"--python interpreter is not an executable file: {candidate}")
        resolved = str(candidate)
        if not dry_run and not _python_has_torch_npu(resolved, env=env):
            raise ProfilerUsageError(
                f"--python interpreter {resolved} cannot import torch and torch_npu; "
                "pass --python /path/to/torch_npu/python3"
            )
        return resolved
    if dry_run or _python_has_torch_npu(sys.executable, env=env):
        return sys.executable
    for candidate in _candidate_pythons(env=env):
        if _python_has_torch_npu(candidate, env=env):
            return candidate
    raise ProfilerUsageError(
        f"cannot run reproducer with {sys.executable} (missing torch/torch_npu); "
        "pass --python /path/to/torch_npu/python3"
    )


def _execute_repro_script(
    script_path: Path,
    *,
    env: Mapping[str, str],
    dry_run: bool = False,
    timeout_s: float | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    limit = (
        float(timeout_s)
        if timeout_s is not None
        else float(_bench_profile_section("campaign")["rendezvous_timeout_s"])
    )
    if not math.isfinite(limit) or limit <= 0:
        raise ProfilerUsageError(f"--run-timeout-s must be a positive finite number, got {timeout_s!r}")
    python_exe = _resolve_repro_python(python_executable, env=env, dry_run=dry_run)
    cmd = [python_exe, str(script_path)]
    if dry_run:
        cmd.append("--dry-run")
    proc = run_owned(ProcessSpec(
        argv=tuple(cmd), env_overrides=tuple(env.items()),
        deadline=Deadline.from_timeout(limit, cleanup_grace_s=0.0), max_capture_bytes=1024 * 1024,
    ))
    if proc.timed_out:
        return {
            "returncode": 124, "script_path": str(script_path),
            "result": {"status": "timeout", "timeout_s": limit},
            "stderr": proc.stderr.decode(errors="replace").strip(),
        }
    parsed: Any = None
    stdout_text = proc.stdout.decode(errors="replace").strip()
    if stdout_text:
        try:
            parsed = json.loads(stdout_text)
        except ValueError:
            last_line = stdout_text.splitlines()[-1].strip()
            try:
                parsed = json.loads(last_line)
            except ValueError:
                parsed = None
    return {
        "returncode": proc.exit_code if proc.exit_code is not None else 1,
        "script_path": str(script_path),
        "result": parsed,
        "stderr": proc.stderr.decode(errors="replace").strip(),
    }


def _run_generated_reproducer(
    result: Mapping[str, Any],
    *,
    args: argparse.Namespace,
    lease_overlay: Mapping[str, Any] | None,
) -> tuple[int, dict[str, Any]]:
    run_env = _build_repro_run_env(args, lease_overlay)
    # Support a CLI launched directly from a source checkout.
    package_root = str(Path(__file__).resolve().parents[3])
    paths = run_env.get("PYTHONPATH")
    run_env["PYTHONPATH"] = os.pathsep.join((paths, package_root)) if paths else package_root
    explicit_python = getattr(args, "python", None)
    extra_exec_kwargs = {"python_executable": explicit_python} if explicit_python is not None else {}
    staged_path = result.get("output_path")
    if staged_path:
        execution = _execute_repro_script(
            Path(str(staged_path)),
            env=run_env,
            dry_run=bool(args.dry_run),
            timeout_s=args.run_timeout_s,
            **extra_exec_kwargs,
        )
        return int(execution["returncode"]), execution
    with tempfile.TemporaryDirectory(prefix="mindie_repro_run_") as tmp_dir:
        temp_script = Path(tmp_dir) / "repro.py"
        atomic_write_text(temp_script, str(result["script"]))
        execution = _execute_repro_script(
            temp_script,
            env=run_env,
            dry_run=bool(args.dry_run),
            timeout_s=args.run_timeout_s,
            **extra_exec_kwargs,
        )
        return int(execution["returncode"]), execution


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mindie-profiler repro-op", description="Generate a standalone NPU single-operator reproducer script from a captured row.", allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--row", help="bound occurrence JSON or one raw capture row")
    source.add_argument("--capture", help="capture.json / op_summary export")
    source.add_argument("--from-trace", help="kernel_details.csv, op_summary_*.csv, analysis.db or capture directory")
    source.add_argument("--rebuild-index", action="store_true", help="rebuild the artifact index from verified stored pairs")
    source.add_argument("--abi-id", default=None, help="exact registry abi_id (sha256:... or builder.<id>) to resolve repro_recipe from ascend_op_abi_registry.json")
    parser.add_argument("--model-config", help="JSON model config for --from-trace")
    parser.add_argument("--attr", action="append", default=[], metavar="KEY=VALUE",
                        help="explicit scalar ABI attribute override for --from-trace (repeatable)")
    parser.add_argument("--op-name", default=None, help="exact operator API or kernel name filter")
    parser.add_argument("--occurrence-index", type=int, default=None, help="zero-based row index inside --capture or --from-trace")
    parser.add_argument("--op-uid", default=None, help="immutable (run,rank,step,stream,raw_index,abi) selector")
    parser.add_argument("--version", default=None, help="CANN release version override when absent from capture")
    parser.add_argument("--output", "-o", default=None, help="explicit destination path for generated repro.py")
    parser.add_argument("--output-dir", default=None, help="directory to stage content-addressed repro.py and manifest")
    parser.add_argument("--warmup", type=int, default=10, help="untimed warmup launches before measurement (default: 10)")
    parser.add_argument("--iters", type=int, default=50, help="timed launches per measurement pass (default: 50)")
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 cache flush buffer size in MiB (0 disables; default: 256)")
    parser.add_argument("--max-cv-pct", type=float, default=5.0, help="steady-state window CV threshold in percent (default: 5.0)")
    parser.add_argument("--l2-bytes", type=int, default=None, help="override target NPU L2 size in bytes for cold-flush validation")
    parser.add_argument("--hardware", "--chip", help="Ascend SKU or alias for the target NPU L2 preset")
    parser.add_argument("--seed", type=int, default=0, help="deterministic RNG seed for tensor setup (default: 0)")
    parser.add_argument("--dry-run", action="store_true", help="print metadata/checks without writing a script")
    parser.add_argument("--run", action="store_true", help="execute generated repro.py in a subprocess under resolved lease env")
    parser.add_argument("--run-timeout-s", type=float, default=None, help="wall-clock timeout in seconds when --run is enabled")
    parser.add_argument("--python", default=None, help="Python interpreter with torch and torch_npu for --run execution")
    add_lease_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(list(argv or ()))
    if args.rebuild_index:
        if len(argv or ()) != 1:
            parser.error("--rebuild-index must be used alone")
        result = rebuild_repro_index()
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "rebuilt" else 4
    if args.capture is None and args.from_trace is None and (
        args.occurrence_index is not None or args.op_uid is not None
    ):
        parser.error("--occurrence-index and --op-uid require --capture or --from-trace")
    if args.from_trace is None and (args.model_config is not None or args.attr):
        parser.error("--model-config and --attr require --from-trace")
    try:
        lease_overlay = resolve_lease_overlay(args)
        if lease_overlay is None and args.allowed_phy_ids is not None:
            parse_phy_id_list(args.allowed_phy_ids)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler repro-op: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    if args.abi_id is not None:
        try:
            resolved = resolve_repro_entry_by_abi_id(args.abi_id, cann_version=args.version)
        except ProfilerUsageError as exc:
            print(f"mindie-profiler repro-op: {exc}", file=sys.stderr)
            return LEASE_USAGE_EXIT_CODE
        if not args.run:
            abi_payload: dict[str, Any] = dict(resolved)
            if lease_overlay is not None:
                abi_payload["lease"] = lease_receipt_metadata(lease_overlay)
            if args.output:
                from mindie_agent.profiler.analyze.report import write_report

                write_report(abi_payload, args.output)
            else:
                print(json.dumps(abi_payload, ensure_ascii=False, sort_keys=True))
            return 0
    elif args.from_trace is None:
        binding, index, source_path = _row_from_args(args)
    try:
        if args.from_trace is not None:
            binding, index, source_path = _row_from_trace(args)
            blocked = _trace_repro_block(binding, index, source_path)
            if blocked is not None:
                print(json.dumps(blocked, ensure_ascii=False, sort_keys=True))
                return 4
        if args.run and args.run_timeout_s is not None and (
            not math.isfinite(args.run_timeout_s) or args.run_timeout_s <= 0
        ):
            raise ProfilerUsageError(
                f"--run-timeout-s must be a positive finite number, got {args.run_timeout_s!r}"
            )
        args.l2_probe_env = (
            _build_repro_run_env(args, lease_overlay) if args.run and not args.dry_run else None
        )
        if args.abi_id is not None:
            result = _generate_abi_reproducer(resolved, args)
        else:
            if args.dry_run and not args.run:
                occurrence = _compact_occurrence(binding)
                failed = [name for name, value in occurrence["checks"].items() if value is False]
                _validate_repro_gate(
                    args.warmup, args.iters, args.flush_mb, args.max_cv_pct, args.l2_bytes, args.seed,
                )
                sku = occurrence["hardware"] if args.hardware is None else args.hardware
                dry_payload: dict[str, Any] = {
                    "schema": "mindie-single-op-repro-dry-run/2", "api": occurrence["api"], "occurrence_index": index,
                    "source": source_path, "metadata": occurrence["metadata"],
                    "checks": occurrence["checks"], "failed_checks": failed,
                    "install": occurrence["metadata"]["install"], "fidelity": occurrence["fidelity"],
                    "repro_status": binding.get("repro_status"),
                    "cache": _resolve_repro_l2(args.l2_bytes, sku),
                }
                if "abi_invocation" in occurrence:
                    dry_payload["abi_invocation"] = occurrence["abi_invocation"]
                if args.from_trace is not None:
                    dry_payload["status"] = occurrence["status"]
                if lease_overlay is not None:
                    dry_payload["lease"] = lease_receipt_metadata(lease_overlay)
                print(json.dumps(dry_payload, ensure_ascii=False, indent=2, sort_keys=True))
                return 0 if not failed else 2
            result = generate_single_op_reproducer(binding, output_path=args.output, output_dir=args.output_dir,
                warmup=args.warmup, iters=args.iters, flush_mb=args.flush_mb,
                max_cv_pct=args.max_cv_pct, l2_bytes=args.l2_bytes, seed=args.seed, cann_version=args.version,
                hardware=args.hardware, probe_env=args.l2_probe_env)
    except ProfilerUsageError as exc:
        print(json.dumps({"schema": REPRO_SCHEMA, "status": "blocked", "reason": str(exc)}, sort_keys=True))
        return 4
    summary = {key: value for key, value in result.items() if key != "script"}
    if args.from_trace is not None:
        summary.update(source=source_path, occurrence_index=index)
    if lease_overlay is not None:
        summary["lease"] = lease_receipt_metadata(lease_overlay)
    if args.run and result["status"] == "ready":
        try:
            run_rc, execution = _run_generated_reproducer(result, args=args, lease_overlay=lease_overlay)
        except ProfilerUsageError as exc:
            print(json.dumps({"schema": REPRO_SCHEMA, "status": "blocked", "reason": str(exc)}, sort_keys=True))
            return 4
        summary["execution"] = execution
        summary["generation_status"] = result["status"]
        nested = execution.get("result")
        execution_status = nested.get("status") if isinstance(nested, Mapping) else None
        if run_rc != 0 and execution_status != "dry_run":
            summary["status"] = "timeout" if execution_status == "timeout" else "failed"
        elif execution_status is not None:
            summary["status"] = execution_status
        else:
            summary["status"] = "failed"
            run_rc = 1
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return run_rc
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if result["status"] == "ready" else 4

if __name__ == "__main__":
    raise SystemExit(main())
