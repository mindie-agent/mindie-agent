# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One normalized actual-invocation identity for declared native call boundaries.

[Role] Join an existing ``OpSpec``/``OperatorPlan`` boundary to the real ACLNN,
  Triton, CANN-kernel or HCCL entry that performs it, and carry the typed call
  arguments and physical work into the structure/profiler consumer.
[Invariants] The record is metadata only: it never prices, selects a core,
  admits/rejects an operator or fabricates a symbol.  A source call may expand
  into several declared kernels; those children keep one ``call_id`` and are
  charged once at their timing owner.  Unknown evidence stays in ``unresolved``.
[Timeouts & Locks] Pure finite metadata arithmetic; no I/O, device or locks.
[Side-Effect Policy] Returns immutable bindings; never imports a hardware
  runtime, weights, the profiler or a model catalogue.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any

from mindie_agent.sim.schema.common import ModelingError

SCHEMA = "mindie-sim/native-call-binding/1"
NATIVE_CALL_METADATA_KEY = "native_call_binding"

#: Execution classes a producer may prove.  These are declarations, not a
#: name->core rule; anything else remains unresolved.
PROVED_CORES = frozenset(("aic", "aiv", "mix", "aicpu", "hccl", "host"))
_NAMESPACES = frozenset((
    "aclnn",
    "torch",
    "torch_npu",
    "hccl",
    "cann_kernel",
    "triton",
    "vllm_ascend_csrc",
    "catlass",
    "third_party_wheel",
))
_NAMESPACE_TO_ABI_BACKEND: dict[str, str] = {
    "aclnn": "cann_aclnn",
    "hccl": "hccl_mc2",
    "torch": "torch_npu",
    "torch_npu": "torch_npu",
    "triton": "triton",
    "vllm_ascend_csrc": "vllm_ascend_csrc",
    "catlass": "catlass",
    "third_party_wheel": "third_party_wheel",
}
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
#: Evidence values that positively resolve a callable or kernel identity.
_POSITIVE_EVIDENCE = frozenset(("established", "source_declared"))


def _is_sha256_hex(value) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def _positive_callable(evidence):
    return (evidence.get("entry") in _POSITIVE_EVIDENCE
            or evidence.get("aclnn_symbol") in _POSITIVE_EVIDENCE)


def _bound_state(evidence, source_sha256, typed, kernels=None):
    """True bound = callable/entry OR resolved kernel, plus source and typed ABI."""
    has_callable = _positive_callable(evidence)
    has_resolved_kernel = (
        any(
            isinstance(kernel, dict)
            and isinstance(kernel.get("name"), str)
            and bool(kernel["name"].strip())
            and kernel.get("evidence") in _POSITIVE_EVIDENCE
            for kernel in kernels
        ) if kernels is not None
        else evidence.get("kernels") in _POSITIVE_EVIDENCE)
    has_kernels = (evidence.get("kernels") in (_POSITIVE_EVIDENCE | {"partial"})
                   and has_resolved_kernel)
    has_call = has_callable or has_kernels
    reasons = []
    if not has_call:
        reasons.append("no_bound_entry_or_kernel")
    if not _is_sha256_hex(source_sha256):
        reasons.append("source_sha256_unresolved")
    if not isinstance(typed, dict) or not _is_sha256_hex(typed.get("signature_hash")):
        reasons.append("typed_abi_unresolved")
    return has_call and not reasons, reasons


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return ({str(key): _jsonable(item) for key, item in value.items()}
            if isinstance(value, dict) else str(value))


def _digest(value):
    payload = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _text(value):
    return value if isinstance(value, str) and value else None


def _source_record(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        if hasattr(raw, "relative_path") or hasattr(raw, "source_sha256"):
            raw = {
                "repository": getattr(raw, "repository", None),
                "relative_path": getattr(raw, "relative_path", None),
                "source_sha256": getattr(raw, "source_sha256", None),
                "revision": getattr(raw, "revision", None),
                "symbol": getattr(raw, "symbol", None),
                "state": getattr(raw, "state", None),
            }
        else:
            return None
    if not raw:
        return None
    record = {"repository": _text(raw.get("repository")),
              "path": _text(raw.get("path") or raw.get("relative_path")),
              "sha256": _text(raw.get("sha256") or raw.get("source_sha256")),
              "symbol": _text(raw.get("symbol")),
              "revision": _text(raw.get("revision") or raw.get("base_revision")),
              "state": _text(raw.get("source_state") or raw.get("state")) or "unknown"}
    return record if record["path"] or record["sha256"] else None


def _first_source(meta):
    for key in ("source", "source_reference", "native_source"):
        if (record := _source_record(meta.get(key))) is not None:
            return record
    binding = meta.get("implementation_binding")
    if isinstance(binding, dict) and (record := _source_record(binding.get("source"))):
        return record
    records = (_source_record(declaration.get("source")) for declaration in
               meta.get("structure_subgraphs", ()) if isinstance(declaration, dict))
    return next((record for record in records if record is not None), None)


def _typed_payload(op, meta, *, include_launch=True):
    """Declared call fields; a fused grid belongs to each selected kernel."""
    keys = ("local_shape", "padded_shape") + (("launch_shape",) if include_launch else ())
    shapes = {key.replace("_shape", ""): list(value) for key in keys
              if (value := getattr(op, key, ()))}
    attrs = {}
    view = meta.get("native_tensor_view") or meta.get("attention_tensor_view")
    if isinstance(view, dict):
        for key, value in view.items():
            if key.endswith("_shape"):
                shapes[key[:-6]] = list(value) if isinstance(value, (list, tuple)) else value
            elif key not in {"kind"}:
                attrs[key] = _jsonable(value)
    for key in ("sharedkv_attention_geometry", "indexed_attention_geometry",
                "paged_mla_geometry"):
        if isinstance(geometry := meta.get(key), dict):
            attrs[key] = _jsonable(geometry)
    wrapper = meta.get("matrix_wrapper")
    if isinstance(wrapper, dict):
        attrs.update({key: _jsonable(wrapper[key]) for key in
                      ("input_rank", "group_list_shape", "group_list_dtype",
                       "group_type", "split_item", "graph_mode") if key in wrapper})
        shapes.setdefault("group_list", list(wrapper.get("group_list_shape", ())))
    selection = meta.get("hccl_selection")
    if isinstance(selection, dict):
        attrs.update({"hccl_" + key: _jsonable(selection[key]) for key in
                      ("expansion", "collective", "template", "ranks",
                       "payload_bytes", "dtype_bytes", "topology")
                      if key in selection})
        shapes.setdefault("payload", [selection.get("payload_bytes", 0)])
    typed = {"dtype": _text(getattr(op, "dtype", "")),
             "layout": _text(getattr(op, "layout", "")) or "contiguous",
             "shapes": {key: shapes[key] for key in sorted(shapes) if shapes[key]},
             "attrs": {key: attrs[key] for key in sorted(attrs)},
             "rank_width": max((len(value) for value in shapes.values()
                                if isinstance(value, (list, tuple))), default=0)}
    payload = (
        {**typed, "matrix_flops": _jsonable(getattr(op, "matrix_flops", ()))}
        if include_launch
        else dict(typed)
    )
    typed["signature_hash"] = _digest(payload)
    return typed


def _api_payload(op, meta, explicit):
    api = dict(explicit.get("api") or {}) if isinstance(explicit, dict) else {}
    namespace, entry = _text(api.get("namespace")), _text(api.get("entry"))
    symbol, version = _text(api.get("aclnn_symbol")), _text(api.get("version"))
    candidates = []
    if entry is None and symbol is not None:
        entry, namespace = symbol, namespace or "aclnn"
    if entry is None and meta.get("aclnn_symbol"):
        entry = symbol = _text(meta["aclnn_symbol"])
        namespace = namespace or "aclnn"
    implementation = meta.get("native_implementation")
    implementation = implementation if isinstance(implementation, dict) else {}
    kinds = implementation.get("native_kinds") or ()
    if meta.get("native_kind"):
        kinds = (*kinds, meta["native_kind"])
    if entry is None:
        declared = meta.get("native_api")
        if isinstance(declared, dict):
            namespace = namespace or _text(declared.get("namespace"))
            entry = _text(declared.get("entry"))
            symbol = symbol or _text(declared.get("aclnn_symbol"))
    if family_is_hccl(op, meta):
        namespace = namespace or "hccl"
        entry = entry or _text(meta.get("hccl_entry"))
        if symbol is not None:
            # An ACLNN symbol cannot name a genuine collective.
            raise ModelingError("hccl_call_cannot_carry_aclnn_symbol")
    if entry is None:
        candidates = sorted({str(kind) for kind in kinds if isinstance(kind, str)})
    if namespace is not None and namespace not in _NAMESPACES:
        raise ModelingError(f"native_call_namespace_unknown:{namespace}")
    return {"namespace": namespace, "entry": entry, "aclnn_symbol": symbol,
            "version": version, "candidates": candidates}


def family_is_hccl(op, meta=None):
    """Genuine collective boundary by declared family/selection, never by name text."""
    meta = meta or {}
    return (op.family in {"collective", "hccl_boundary", "hccl_local", "allreduce",
                          "allgather", "reduce_scatter", "alltoall", "alltoallv"}
            or "hccl_selection" in meta or "hccl_phase" in meta)


def _normalize_kernels(items):
    """Normalize declared kernel rows, keeping the first row for each name."""
    unique = {}
    for raw in items or ():
        if isinstance(raw, dict) and raw.get("name"):
            record = {"name": str(raw["name"]), "role": _text(raw.get("role")) or "unknown",
                      "source_path": _text(raw.get("source_path")),
                      "source_sha256": _text(raw.get("source_sha256")),
                      "evidence": _text(raw.get("evidence")) or "source_declared"}
            for key in ("launch_shape", "source_stages", "variant", "count"):
                if raw.get(key) is not None:
                    record[key] = _jsonable(raw[key])
            unique.setdefault(record["name"], record)
    return tuple(unique.values())


def _kernel_records(op, meta, children):
    records = []
    explicit = meta.get("native_call") or meta.get("native_call_binding")
    if isinstance(explicit, dict):
        records.extend(_normalize_kernels(explicit.get("kernels", ())))
    for child in children:
        if child is op or (child.op_id == op.op_id and child.family == "barrier"):
            # The expansion join is a logical barrier, never a child kernel.
            continue
        child_meta = dict(child.metadata)
        child_call = child_meta.get("native_call") or child_meta.get("native_call_binding")
        if isinstance(child_call, dict) and child_call.get("kernels"):
            records.extend(_normalize_kernels(child_call.get("kernels", ())))
            continue
        implementation = child_meta.get("native_implementation") or {}
        name = (_text(child_meta.get("native_kind"))
                or _text((implementation.get("native_kinds") or [None])[0]))
        if not name:
            # Never promote internal simulator recipe or family identifiers.
            continue
        source = _first_source(child_meta) or {}
        records.append({
            "name": str(name), "role": _text(child_meta.get("kernel_role")) or "unknown",
            "source_path": source.get("path"), "source_sha256": source.get("sha256"),
            "launch_shape": list(child.launch_shape) if child.launch_shape else None,
            "evidence": "source_declared"})
    unique = {}
    for record in records:
        unique.setdefault(record["name"], record)
    return tuple(unique.values())


def _explicit_core(meta):
    execution = meta.get("program_execution")
    candidates = (meta.get("execution_core"), meta.get("invocation_class"),
                  execution.get("execution_class") if isinstance(execution, dict) else None)
    return next((value for value in candidates
                 if isinstance(value, str) and value in PROVED_CORES), None)


def _merges(explicit, derived):
    """Explicit producer fields win; missing keys still derive from the op."""
    if not isinstance(explicit, dict):
        return derived
    result = dict(derived)
    api = dict(derived.get("api") or {})
    api.update({key: value for key, value in (explicit.get("api") or {}).items()
                if value is not None})
    result["api"] = api
    typed = dict(derived.get("typed") or {})
    declared_typed = explicit.get("typed")
    if isinstance(declared_typed, dict):
        typed.update({key: value for key, value in declared_typed.items()
                      if key not in {"shapes", "attrs"}})
        for key in ("shapes", "attrs"):
            if isinstance(declared_typed.get(key), dict):
                typed[key] = {**(typed.get(key) or {}), **declared_typed[key]}
        typed["signature_hash"] = _digest({
            key: typed[key] for key in
            ("dtype", "layout", "shapes", "attrs", "occurrence_attrs", "rank_width")
            if key in typed})
    result["typed"] = typed
    for key in ("source", "execution_core", "unresolved", "non_claims"):
        if explicit.get(key) not in (None, (), [], {}):
            result[key] = explicit[key]
    if normalized := _normalize_kernels(explicit.get("kernels")):
        result["kernels"] = normalized
    if explicit.get("members"):
        result["members"] = explicit["members"]
    if explicit.get("occurrence"):
        result["occurrence"] = _jsonable(explicit["occurrence"])
    if explicit.get("observed_aliases"):
        result["observed_aliases"] = _jsonable(explicit["observed_aliases"])
    return result


@dataclass(frozen=True)
class NativeCallBinding:
    """Immutable typed description of one actual native invocation."""

    call_id: str
    op_id: str
    family: str
    recipe: str
    source_boundary: str
    api: dict
    source: dict | None
    typed: dict
    occurrence: dict = field(default_factory=dict)
    observed_aliases: tuple[dict, ...] = ()
    kernels: tuple[dict, ...] = ()
    member_op_ids: tuple[str, ...] = ()
    execution_core: str | None = None
    timing_owner: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    unresolved: tuple[str, ...] = ()
    physical: dict | None = None
    non_claims: tuple[str, ...] = (
        "static", "no_hardware_dispatch_claim", "no_measured_duration_claim")

    def to_dict(self):
        return {"schema": SCHEMA, "call_id": self.call_id, "op_id": self.op_id,
                "family": self.family, "recipe": self.recipe,
                "source_boundary": self.source_boundary, "api": self.api, "source": self.source,
                "typed": self.typed, "occurrence": dict(self.occurrence),
                "observed_aliases": [dict(row) for row in self.observed_aliases],
                "kernels": [dict(row) for row in self.kernels],
                "members": {"op_ids": list(self.member_op_ids), "charge": "call",
                            "charge_note": "priced once at timing_owner.op_id"},
                "execution_core": self.execution_core, "timing_owner": dict(self.timing_owner),
                "evidence": dict(self.evidence), "unresolved": list(self.unresolved),
                "physical": self.physical, "non_claims": list(self.non_claims)}

    def prepare_args(self):
        """Complete typed invocation arguments for a prepare-only caller."""
        return {"dtype": self.typed.get("dtype"), "layout": self.typed.get("layout"),
                "shapes": _jsonable(self.typed.get("shapes") or {}),
                "attrs": _jsonable({**(self.typed.get("attrs") or {}),
                                    **(self.occurrence or {})})}

    def forward(self):
        """Consumer view: typed args + physical work, not a serialized ledger."""
        return {"call_id": self.call_id, "typed": self.typed, "api": self.api,
                "source": self.source, "physical": self.physical,
                "timing_owner": self.timing_owner}

    @property
    def bound(self) -> bool:
        return _bound_state(
            self.evidence, (self.source or {}).get("sha256"), self.typed, self.kernels)[0]

    @property
    def symbol(self) -> str:
        return str(self.api.get("aclnn_symbol") or self.api.get("entry") or "")

    @property
    def backend_kind(self) -> str:
        ns = str(self.api.get("namespace") or "")
        if ns == "cann_kernel":
            return "cann_aclnn" if self.api.get("aclnn_symbol") else "cann_kernel"
        return _NAMESPACE_TO_ABI_BACKEND.get(ns, ns)

    @property
    def owner_repo(self) -> str:
        return str((self.source or {}).get("repository") or "")

    @property
    def device_kernels(self) -> tuple[str, ...]:
        return tuple(str(row["name"]) for row in self.kernels if isinstance(row, dict) and row.get("name"))

    def to_metadata(self) -> tuple[tuple[str, Any], ...]:
        """Serialize this binding into canonical ``OpSpec.metadata`` key-value pairs."""
        return ((NATIVE_CALL_METADATA_KEY, self.to_dict()),)

    @classmethod
    def from_metadata(
        cls, metadata: Mapping[str, Any] | Sequence[tuple[str, Any]],
    ) -> NativeCallBinding:
        """Decode a canonical ``NativeCallBinding`` from ``OpSpec.metadata``."""
        meta = dict(metadata) if not isinstance(metadata, Mapping) else metadata
        raw = meta.get(NATIVE_CALL_METADATA_KEY)
        if isinstance(raw, cls):
            raw = raw.to_dict()
        if not isinstance(raw, Mapping):
            raise ModelingError("native_call_binding_metadata_missing")
        schema = raw.get("schema")
        if schema is not None and schema != SCHEMA:
            raise ModelingError(f"native_call_metadata_schema_invalid:{schema!r}")
        for required in ("call_id", "op_id", "family", "recipe", "source_boundary", "api", "typed"):
            if raw.get(required) is None:
                raise ModelingError(f"native_call_metadata_missing_field:{required}")
        if not isinstance(raw["api"], Mapping) or not isinstance(raw["typed"], Mapping):
            raise ModelingError("native_call_metadata_api_or_typed_invalid")
        api_dict = dict(raw["api"])
        typed_dict = dict(raw["typed"])
        namespace = api_dict.get("namespace")
        if namespace is not None and namespace not in _NAMESPACES:
            raise ModelingError(f"native_call_namespace_unknown:{namespace}")
        kernels_tuple = tuple(dict(row) for row in (raw.get("kernels") or ()) if isinstance(row, Mapping))
        has_api_call = bool(
            namespace
            and (
                (isinstance(api_dict.get("entry"), str) and api_dict["entry"].strip())
                or (isinstance(api_dict.get("aclnn_symbol"), str) and api_dict["aclnn_symbol"].strip())
            )
        )
        has_named_kernel = any(isinstance(row.get("name"), str) and row["name"].strip() for row in kernels_tuple)
        if not has_api_call and not has_named_kernel:
            raise ModelingError("native_call_metadata_missing_callable_or_kernel")
        source_dict = dict(raw["source"]) if isinstance(raw.get("source"), Mapping) else None
        if source_dict is not None and "sha256" in source_dict and source_dict["sha256"] is not None:
            src_sha = source_dict["sha256"]
            if not isinstance(src_sha, str) or not _SHA256_HEX_RE.fullmatch(src_sha):
                raise ModelingError("native_call_metadata_source_sha256_invalid")
        if "signature_hash" in typed_dict and typed_dict["signature_hash"] is not None:
            sig_sha = typed_dict["signature_hash"]
            if not isinstance(sig_sha, str) or not _SHA256_HEX_RE.fullmatch(sig_sha):
                raise ModelingError("native_call_metadata_signature_hash_invalid")
        exec_core = str(raw["execution_core"]) if raw.get("execution_core") is not None else None
        raw_ev = dict(raw["evidence"]) if isinstance(raw.get("evidence"), Mapping) else {}
        if raw_ev:
            derived_ev = _evidence(api_dict, source_dict, kernels_tuple, exec_core)
            if raw_ev.get("entry") in _POSITIVE_EVIDENCE and derived_ev["entry"] not in _POSITIVE_EVIDENCE:
                raise ModelingError("native_call_metadata_evidence_contradicts_api_entry")
            if raw_ev.get("entry") == "established" and derived_ev["entry"] != "established":
                raise ModelingError("native_call_metadata_evidence_unverified_established")
            if raw_ev.get("aclnn_symbol") in _POSITIVE_EVIDENCE and derived_ev["aclnn_symbol"] not in _POSITIVE_EVIDENCE:
                raise ModelingError("native_call_metadata_evidence_contradicts_aclnn_symbol")
            if raw_ev.get("aclnn_symbol") == "established" and derived_ev["aclnn_symbol"] != "established":
                raise ModelingError("native_call_metadata_evidence_unverified_established")
            if raw_ev.get("kernels") in _POSITIVE_EVIDENCE and derived_ev["kernels"] not in _POSITIVE_EVIDENCE:
                raise ModelingError("native_call_metadata_evidence_contradicts_kernels")
        raw_members = raw.get("members")
        member_ids = (
            tuple(str(x) for x in raw_members.get("op_ids", ()))
            if isinstance(raw_members, Mapping)
            else tuple(str(x) for x in (raw.get("member_op_ids") or ()))
        )
        return cls(
            call_id=str(raw["call_id"]),
            op_id=str(raw["op_id"]),
            family=str(raw["family"]),
            recipe=str(raw["recipe"]),
            source_boundary=str(raw["source_boundary"]),
            api=api_dict,
            source=source_dict,
            typed=typed_dict,
            occurrence=dict(raw["occurrence"]) if isinstance(raw.get("occurrence"), Mapping) else {},
            observed_aliases=tuple(dict(row) for row in (raw.get("observed_aliases") or ()) if isinstance(row, Mapping)),
            kernels=kernels_tuple,
            member_op_ids=member_ids,
            execution_core=exec_core,
            timing_owner=dict(raw["timing_owner"]) if isinstance(raw.get("timing_owner"), Mapping) else {},
            evidence=raw_ev,
            unresolved=tuple(str(x) for x in (raw.get("unresolved") or ())),
            physical=dict(raw["physical"]) if isinstance(raw.get("physical"), Mapping) else None,
            non_claims=tuple(str(x) for x in (raw.get("non_claims") or self_non_claims())),
        )


def _kernel_evidence(kernels):
    """Zero evidenced kernels stay unresolved; mixed or binary-only is partial."""
    if not kernels:
        return "unresolved"
    evidences = [row.get("evidence") for row in kernels]
    if all(ev in (None, "", "unresolved") for ev in evidences):
        return "unresolved"
    if all(ev in _POSITIVE_EVIDENCE for ev in evidences):
        return "established" if all(ev == "established" for ev in evidences) else "source_declared"
    return "partial"


def _evidence(api, source, kernels, core):
    # "established" stays reserved for a verified symbol/entry; a declared
    # source identity is source_declared even when the entry string is exact.
    verified = api.get("verified") is True
    entry = ("established" if api.get("entry") and verified else
             "source_declared" if api.get("entry") else "unresolved")
    symbol = ("not_applicable" if api.get("namespace") == "hccl" else
              "established" if api.get("aclnn_symbol") and verified else
              "source_declared" if api.get("aclnn_symbol") else "unresolved")
    return {"entry": entry, "aclnn_symbol": symbol,
            "source": "source_declared" if source else "unresolved",
            "typed_args": "source_declared", "kernels": _kernel_evidence(kernels),
            "core": "proved" if core else "not_declared"}


def declare_native_call(op, *, api=None, source=None, typed=None, kernels=None,
                        execution_core=None, unresolved=(), members=None,
                        occurrence=None, observed_aliases=None):
    """Attach a producer's provable fields; an empty declaration is rejected."""
    payload = {}
    for key, value in (("api", api), ("source", source), ("typed", typed),
                       ("kernels", kernels), ("execution_core", execution_core),
                       ("unresolved", unresolved), ("members", members),
                       ("occurrence", occurrence), ("observed_aliases", observed_aliases)):
        if value not in (None, (), [], {}):
            payload[key] = _jsonable(value)
    if not payload:
        raise ModelingError("native_call_declaration_empty")
    meta = dict(op.metadata)
    meta["native_call"] = payload
    return replace(op, metadata=tuple(meta.items()))


def bind_native_call(op, *, contract=None, implementation=None, children=(),
                     plan=None, prepared=None):
    """Bind one existing operator/plan boundary to its normalized native call.

    ``children`` are declared kernels of an expanded source call; existing plan
    work is forwarded unchanged as a physical view, never re-charged.
    """
    meta = dict(op.metadata)
    explicit = meta.get("native_call") or meta.get("native_call_binding")
    if not isinstance(explicit, dict):
        explicit = {}
    if not explicit:
        # HCCL phase/exit atoms are members of the enclosing collective call,
        # not independent invocations.  The entry (or an explicit declaration)
        # owns the call identity; phases must not mint a second one.
        if op.family in {"hccl_local", "barrier"}:
            return None
        if op.family == "hccl_boundary":
            group = meta.get("device_kernel_group")
            if not (isinstance(group, dict) and group.get("entry")):
                return None
    declared = tuple(child for child in children if child is not op
                     and not (child.op_id == op.op_id and child.family == "barrier"))
    declared_fused = len(declared) > 1 or len(explicit.get("kernels") or ()) > 1
    derived = {
        "api": _api_payload(op, meta, explicit),
        "source": _first_source(meta) or _source_record(explicit.get("source")),
        # A fused call identity excludes any single member's launch grid.
        "typed": _typed_payload(op, meta, include_launch=not declared_fused),
        "kernels": _kernel_records(op, meta, tuple(children)),
        "execution_core": _explicit_core(meta)}
    merged = _merges(explicit, derived)
    api, source = merged.get("api") or {}, merged.get("source")
    typed, occurrence = merged.get("typed") or {}, merged.get("occurrence") or {}
    observed_aliases = tuple(merged.get("observed_aliases") or ())
    kernels, core = tuple(merged.get("kernels") or ()), merged.get("execution_core")
    if core is not None and core not in PROVED_CORES:
        raise ModelingError(f"native_call_core_not_proved:{core}")
    if api.get("namespace") == "hccl" and api.get("aclnn_symbol"):
        raise ModelingError("hccl_call_cannot_carry_aclnn_symbol")
    raw_members = merged.get("members")
    raw_ids = (raw_members.get("op_ids", ()) if isinstance(raw_members, dict) else
               raw_members if isinstance(raw_members, (list, tuple)) else ())
    member_ids = tuple(str(value) for value in raw_ids)
    if not member_ids:
        member_ids = tuple(child.op_id for child in declared) or (op.op_id,)
    identity = {
        "namespace": api.get("namespace"), "entry": api.get("entry"),
        "aclnn_symbol": api.get("aclnn_symbol"), "source_path": (source or {}).get("path"),
        "source_sha256": (source or {}).get("sha256"),
        "source_symbol": (source or {}).get("symbol"),
        "typed": typed, "kernels": [row["name"] for row in kernels]}
    call_id = _digest(identity)
    physical = None
    work = getattr(plan, "work", None)
    if work is not None:
        physical = {"basis": "existing_operator_plan_work",
                    "matrix": _jsonable(getattr(work, "matrix", {})),
                    "resources": _jsonable(getattr(work, "resources", {})),
                    "charged": "once_at_timing_owner"}
        prepared_physical = getattr(prepared, "flops", None)
        if prepared_physical is not None:
            physical["prepared_flops"] = prepared_physical
    unresolved = [str(value) for value in (merged.get("unresolved") or ())]
    if not api.get("entry"):
        unresolved.append("exact_native_entry_not_selected"
                          if api.get("candidates") else "exact_native_entry_unresolved")
    if api.get("namespace") != "hccl" and not api.get("aclnn_symbol"):
        unresolved.append("aclnn_symbol_unresolved")
    if api.get("namespace") == "hccl":
        unresolved.append("hccl_native_c_symbol_unresolved" if not api.get("entry")
                          else "hccl_native_c_symbol_not_claimed")
    if source is None:
        unresolved.append("attributable_source_reference_unresolved")
    elif not source.get("sha256"):
        unresolved.append("source_sha256_unresolved")
    if not kernels:
        unresolved.append("declared_child_kernels_unresolved")
    if core is None:
        unresolved.append("execution_core_not_declared")
    unresolved = tuple(dict.fromkeys(unresolved))
    owner = explicit.get("timing_owner")
    if not (isinstance(owner, dict) and owner.get("op_id")):
        owner = {"op_id": op.op_id, "scope": "call"}
    binding = NativeCallBinding(
        call_id=call_id, op_id=op.op_id, family=op.family, recipe=op.recipe,
        source_boundary=op.source_boundary, api=api, source=source, typed=typed,
        occurrence=occurrence, observed_aliases=observed_aliases, kernels=kernels,
        member_op_ids=member_ids, execution_core=core, timing_owner=owner,
        evidence=_evidence(api, source, kernels, core), unresolved=unresolved,
        physical=physical,
        non_claims=tuple(_jsonable(merged.get("non_claims") or self_non_claims())))
    selection = selection_delivery_for_op(op)
    return _attach_selection(binding, selection) if selection else binding


def self_non_claims():
    return ("static", "no_hardware_dispatch_claim", "no_measured_duration_claim")


def validate_invocation(binding, args):
    """Prepare-only typed invocation check against the declared signature.

    Missing fields and dynamic ``occurrence_attrs`` are rejected before they
    can silently validate as the same call; no kernel is replayed.
    """
    if not isinstance(args, dict) or not args:
        raise ModelingError("native_call_invocation_requires_complete_typed_arguments")
    typed = binding.typed
    if args.get("shapes") is not None and not isinstance(args.get("shapes"), dict):
        raise ModelingError("native_call_invocation_shapes_not_mapping")
    if args.get("attrs") is not None and not isinstance(args.get("attrs"), dict):
        raise ModelingError("native_call_invocation_attrs_not_mapping")
    shapes, attrs = args.get("shapes") or {}, args.get("attrs") or {}
    # Preserve mismatch-first diagnostics for an explicitly wrong value.
    for key in ("dtype", "layout"):
        declared, actual = typed.get(key), args.get(key)
        if declared is not None and actual is not None and declared != actual:
            raise ModelingError(f"native_call_signature_{key}_mismatch")
    for name, shape in (typed.get("shapes") or {}).items():
        if name not in shapes:
            continue
        actual = shapes[name]
        if (shape is not None and (actual is None
                                   or not isinstance(actual, (list, tuple))
                                   or tuple(actual) != tuple(shape))):
            raise ModelingError(f"native_call_signature_shape_mismatch:{name}")
    for name, value in (typed.get("attrs") or {}).items():
        if name not in attrs:
            continue
        actual = attrs[name]
        if (value is not None and actual is None) or _jsonable(actual) != _jsonable(value):
            raise ModelingError(f"native_call_signature_attr_mismatch:{name}")
    missing = [key for key in ("dtype", "layout")
               if typed.get(key) is not None and args.get(key) is None]
    missing.extend(name for name in (typed.get("shapes") or {}) if name not in shapes)
    missing.extend(name for name in (typed.get("attrs") or {}) if name not in attrs)
    for name, kind in (typed.get("occurrence_attrs") or {}).items():
        if name not in attrs:
            missing.append(name)
            continue
        value = attrs[name]
        if isinstance(kind, dict) and "const" in kind:
            if _jsonable(value) != _jsonable(kind["const"]):
                raise ModelingError(f"native_call_occurrence_attr_const_mismatch:{name}")
        elif kind in {"int", "positive_int"}:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ModelingError(f"native_call_occurrence_attr_not_int:{name}")
            if kind == "positive_int" and value < 1:
                raise ModelingError(f"native_call_occurrence_attr_not_positive:{name}")
        elif kind in {"int_list", "positive_int_list"}:
            if (not isinstance(value, (list, tuple)) or not value
                    or any(not isinstance(item, int) or isinstance(item, bool)
                           for item in value)):
                raise ModelingError(f"native_call_occurrence_attr_not_int_list:{name}")
            if kind == "positive_int_list" and any(item < 1 for item in value):
                raise ModelingError(f"native_call_occurrence_attr_not_positive:{name}")
        elif kind == "int_matrix":
            if (not isinstance(value, (list, tuple)) or not value
                    or any(not isinstance(row, (list, tuple)) or not row
                           or any(not isinstance(item, int) or isinstance(item, bool)
                                  for item in row) for row in value)):
                raise ModelingError(f"native_call_occurrence_attr_not_int_matrix:{name}")
            if any(item < 0 for row in value for item in row):
                raise ModelingError(f"native_call_occurrence_attr_not_nonnegative:{name}")
        elif kind == "string":
            if not isinstance(value, str) or not value:
                raise ModelingError(f"native_call_occurrence_attr_not_string:{name}")
        elif kind == "typed_ref":
            if (not isinstance(value, dict) or not value.get("ref")
                    or not isinstance(value.get("dtype"), str)
                    or not isinstance(value.get("rank"), int)
                    or isinstance(value.get("rank"), bool) or value["rank"] < 1):
                raise ModelingError(f"native_call_occurrence_attr_not_typed_ref:{name}")
        elif kind == "declared":
            if value is None:
                raise ModelingError(f"native_call_occurrence_attr_missing:{name}")
    if missing:
        raise ModelingError(
            "native_call_invocation_missing_fields:" + ",".join(sorted(set(missing))))
    return {
        "call_id": binding.call_id, "dtype": args.get("dtype"),
        "layout": args.get("layout"), "shapes": _jsonable(shapes),
        "attrs": _jsonable(attrs)}


def bind_expanded_call(op, book):
    """Normal-path binding for a source call: children come from the real book."""
    if op.source_boundary == "call":
        children = tuple(book.expand((op,)))
    elif op.source_boundary == "kernel":
        recipe = book.select(op)
        children = (op,) if getattr(recipe, "kernels", None) is None else tuple(
            book.expand((op,)))
    else:
        children = (op,)
    return bind_native_call(op, children=children)


def member_physical_view(binding, plan, prepared=None):
    """Same call identity carrying one member's existing plan work as a view."""
    work = getattr(plan, "work", None)
    if work is None:
        return binding
    physical = {"basis": "member_view_of_shared_call_work",
                "matrix": _jsonable(getattr(work, "matrix", {})),
                "resources": _jsonable(getattr(work, "resources", {})),
                "charged": "never_separately; shared call owner"}
    if prepared is not None and getattr(prepared, "flops", None) is not None:
        physical["prepared_flops"] = prepared.flops
    return replace(binding, physical=physical)







def selection_delivery_for_op(op, selections=None):
    """Return T11's actual selection delivery for this operator, if any."""
    records = selections
    if records is None:
        records = dict(op.metadata).get("implementation_selections")
    for record in records or ():
        if not isinstance(record, dict):
            continue
        delivery = record.get("delivery")
        if not isinstance(delivery, dict):
            continue
        executions = delivery.get("executions") or ()
        producers = {str(item.get("producer")) for item in executions
                     if isinstance(item, dict)}
        outputs = delivery.get("producer_outputs") or ()
        producers.update(str(item.get("producer")) for item in outputs
                         if isinstance(item, dict))
        if op.op_id in producers or not producers:
            return {**record, "delivery": delivery}
    return None




def _attach_selection(binding, selection):
    if not isinstance(selection, dict):
        return binding
    delivery = selection.get("delivery") if isinstance(
        selection.get("delivery"), dict) else {}
    payload = {**selection, **delivery}
    for key in ("selector", "selected", "program"):
        if selection.get(key) is not None and key not in payload:
            payload[key] = selection[key]
    if selection.get("plan") is not None and "program" not in payload:
        payload["program"] = selection["plan"]
    typed = {**binding.typed, "selection": payload}
    occurrence = {**binding.occurrence, "selection": payload}
    physical = dict(binding.physical or {})
    physical["selection_program"] = payload.get("program")
    physical["selection_public_roots"] = list(
        payload.get("public_roots") or ())
    physical["input_handles"] = payload.get("input_handles")
    physical["output_handles"] = payload.get("output_handles")
    return replace(
        binding, typed=typed, occurrence=occurrence, physical=physical)




__all__ = ("SCHEMA", "NATIVE_CALL_METADATA_KEY", "PROVED_CORES", "NativeCallBinding",
           "declare_native_call",
           "selection_delivery_for_op",
           "bind_native_call", "bind_expanded_call", "validate_invocation",
           "member_physical_view", "family_is_hccl", "self_non_claims")
