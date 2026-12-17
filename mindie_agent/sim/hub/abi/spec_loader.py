# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sealed declarative ABI resolver specification loader and immutable table bundle.

[Role]
  Load and fail-closed validate the ``resolver_spec`` section of
  ``mindie_agent/sim/_data/abi/abi_schema_manifest.json`` into strongly typed
  frozen ``AbiDescriptor`` tables, rule ASTs, and port-role specifications.
[Invariants]
  Strictly Layer 3; zero ``Any``/``cast``/``object``; validates every descriptor
  reference, launch path, phase target, and predicate operator on load.
[Timeouts & Locks]
  Single bounded local JSON read bound once into immutable module ``SPEC``; no subprocesses or locks.
[Side-Effect Policy]
  Strictly read-only packaged JSON read; zero global mutation.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.backends.abi_registry import default_abi_dir
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonValue,
    parse_json,
    wire_array,
    wire_integer,
    wire_mapping,
)

from .types import ABI_BACKEND_BY_LAUNCH, AbiDescriptor, LaunchPath

RESOLVER_SPEC_SCHEMA = "mindie-sim.abi-resolver-spec/1"
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
PredOp: TypeAlias = Literal[
    "eq", "ne", "in", "not_in", "gt", "ge", "lt", "le", "startswith", "endswith", "truthy", "falsy",
]
FactValue: TypeAlias = str | int | float | bool | tuple[str, ...]
PredValue: TypeAlias = str | int | float | bool | tuple[str, ...] | frozenset[str] | frozenset[int]
_PRED_OP_MAP: Mapping[str, PredOp] = MappingProxyType({
    "eq": "eq", "ne": "ne", "in": "in", "not_in": "not_in", "gt": "gt", "ge": "ge",
    "lt": "lt", "le": "le", "startswith": "startswith", "endswith": "endswith",
    "truthy": "truthy", "falsy": "falsy",
})
_LAUNCH_MAP: Mapping[str, LaunchPath] = MappingProxyType({
    CANN_CALL_NAMESPACE: CANN_CALL_NAMESPACE, "catlass": "catlass", "triton": "triton",
    "fla_npu": "fla_npu", "hccl": "hccl", "shmem": "shmem", "megamoe": "megamoe",
    "ascendc": "ascendc", "tilelang": "tilelang", "pto": "pto",
    "third_party_wheel": "third_party_wheel", "ascend_custom_ops": "ascend_custom_ops",
    "torch_npu": "torch_npu",
})
_DESC_TABLES = (
    "static_kinds", "observed", "router_native", "tp_qk_norm_native", "declared_triton",
    "early_native_kinds", "native_kinds", "kernel_symbols",
    "ep_collectives", "ideal_primitives", "region_summary", "hc_roles",
    "moe_allgather_keyed", "mc2_keyed", "gdn_prefill_keyed", "grouped_swiglu_keyed",
)
_RULE_PHASES = (
    "pre_observed", "post_observed", "families",
    "moe", "grouped_moe", "qfa", "mla", "gdn_prefill",
)
_RULE_PHASE_SET = frozenset(_RULE_PHASES)
_NEG_SIG = lookup_abi_signature("Neg")
NEG_ABI_ID: str = _NEG_SIG.abi_id if _NEG_SIG is not None else "Neg"

# Declarative implementation->feature mapping consumed by check_sim_feature_truth.py (F1).
FEATURE_BY_IMPLEMENTATION: Mapping[str, str] = MappingProxyType({
    "ascend_mla_prolog_v3": "mla_prolog_fusion",
    "cann_megamoe_fusion": "cann_megamoe_fusion",
    "grouped_matmul_swiglu_quant_v2": "gmm_swiglu_quant_fusion",
    "gdn_prefill_arch35": "gdn_chunk32_prefill",
    "gdn_prefill_fla_chunk64_external_qk_kv": "gdn_chunk64_prefill",
    "kda_recurrent_raw_beta": "recurrent_decode_native_kernels",
    "kda_recurrent_fp32_preprocessed_beta": "recurrent_decode_native_kernels",
})


@dataclass(frozen=True, slots=True)
class PredNode:
    kind: Literal["all", "any", "not", "cmp"]
    children: tuple["PredNode", ...] = ()
    fact: str = ""
    op: PredOp = "eq"
    val: PredValue = ""


@dataclass(frozen=True, slots=True)
class TableLookup:
    fact: str
    table: str
    prefix: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AbiRule:
    when: PredNode | None
    guard_not: PredNode | None
    raise_error: str
    run_phase: str
    emit: tuple[str, ...]
    reject: str
    reject_note: str
    lookup: TableLookup | None
    delegate: str
    emit_with_lookup: bool


@dataclass(frozen=True, slots=True)
class KernelExpansionRule:
    when: PredNode
    expansion: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PortCtrlSpec:
    role: str
    dtype: str
    shape: str
    quant: str = "none"


@dataclass(frozen=True, slots=True)
class PortRoleSpec:
    symbol: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    arity_in: Mapping[int, tuple[str, ...]]
    arity_out: Mapping[int, tuple[tuple[str, ...] | None, tuple[str, ...]]]
    act_map: Mapping[str, str]
    force_nd: bool
    motif: str
    self_from_out0: bool = False
    if_semantic_kind: str = ""
    if_arity: tuple[int, int] | None = None
    if_in0_layout: frozenset[str] = frozenset()
    dup_out0_if_1: bool = False
    append_out_if_1: tuple[str, str] | None = None
    quant_none_roles: frozenset[str] = frozenset()
    append_in_ctrls: tuple[PortCtrlSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class AbiSpecBundle:
    descriptors: Mapping[str, AbiDescriptor]
    known_abis: tuple[AbiDescriptor, ...]
    offload_abis: frozenset[AbiDescriptor]
    catalog_implementations: frozenset[str]
    tables: Mapping[str, Mapping[str, AbiDescriptor]]
    kind_aliases: Mapping[str, str]
    recurrent_stages: Mapping[str, tuple[str, ...]]
    catalog_aliases: Mapping[str, str]
    mc2: Mapping[tuple[str, str], AbiDescriptor]
    gdn_prefill: Mapping[str, AbiDescriptor]
    grouped_swiglu: Mapping[tuple[str, str], AbiDescriptor]
    candidate_rules: Mapping[str, tuple[AbiRule, ...]]
    indexed_rules: Mapping[str, tuple[Mapping[str, tuple[AbiRule, ...]], tuple[AbiRule, ...]]]
    ideal_rules: tuple[AbiRule, ...]
    ideal_indexed: tuple[Mapping[str, tuple[AbiRule, ...]], tuple[AbiRule, ...]]
    kernel_expansion_rules: tuple[KernelExpansionRule, ...]
    norm_input_roles: Mapping[str, tuple[str, ...]]
    norm_stat_symbols: frozenset[str]
    port_roles: Mapping[str, PortRoleSpec]
    router_native_set: frozenset[AbiDescriptor]
    tp_qk_norm_set: frozenset[AbiDescriptor]
    declared_triton_set: frozenset[AbiDescriptor]

    def desc(self, desc_id: str) -> AbiDescriptor:
        return self.descriptors[desc_id]


def _req_str(row: JsonObject, key: str) -> str:
    val = row.get(key)
    if not isinstance(val, str):
        raise ModelingError(f"abi_spec_expected_str:{key}")
    return val


def _opt_str(row: JsonObject, key: str, default: str = "") -> str:
    if key not in row:
        return default
    val = row[key]
    if not isinstance(val, str):
        raise ModelingError(f"abi_spec_expected_str:{key}")
    return val


def _opt_bool(row: JsonObject, key: str) -> bool:
    if key not in row:
        return False
    val = row[key]
    if not isinstance(val, bool):
        raise ModelingError(f"abi_spec_expected_bool:{key}")
    return val


def _str_tuple(raw: JsonValue, label: str) -> tuple[str, ...]:
    items = wire_array(raw, label)
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ModelingError(f"abi_spec_expected_str_item:{label}")
        out.append(item)
    return tuple(out)


def _opt_str_tuple(row: JsonObject, key: str) -> tuple[str, ...]:
    return _str_tuple(row[key], key) if key in row else ()


def _obj_seq(raw: JsonValue, label: str) -> tuple[JsonObject, ...]:
    return tuple(wire_mapping(item, label) for item in wire_array(raw, label))


def _opt_obj_seq(row: JsonObject, key: str) -> tuple[JsonObject, ...]:
    return _obj_seq(row[key], key) if key in row else ()


def _parse_pred_val(raw: JsonValue, op: PredOp) -> PredValue:
    if op in {"in", "not_in"}:
        items = wire_array(raw, "abi_spec_pred_value")
        if items and type(items[0]) is int:
            return frozenset(wire_integer(x, "abi_spec_pred_value") for x in items)
        return frozenset(_str_tuple(raw, "abi_spec_pred_value"))
    match (op, raw):
        case ("startswith" | "endswith", str()):
            return raw
        case ("gt" | "ge" | "lt" | "le", int() | float()) if type(raw) is not bool:
            return raw
        case ("eq" | "ne" | "truthy" | "falsy", str() | bool() | int() | float()):
            return raw
        case ("eq" | "ne", list()):
            return _str_tuple(raw, "abi_spec_pred_value")
        case _:
            raise ModelingError(f"abi_spec_invalid_pred_value:{raw!r}")


def _pred_fact_values(pred: PredNode | None, fact: str) -> frozenset[str] | None:
    if pred is None:
        return None
    match (pred.kind, pred.fact == fact, pred.op, pred.val):
        case ("cmp", True, "eq", str() as val):
            return frozenset({val})
        case ("cmp", True, "in", _):
            return frozenset(str(v) for v in pred.val) if isinstance(pred.val, frozenset) else None
        case ("all", _, _, _):
            found = [s for ch in pred.children if (s := _pred_fact_values(ch, fact)) is not None]
            return frozenset.intersection(*found) if found else None
        case ("any", _, _, _):
            parts = [_pred_fact_values(ch, fact) for ch in pred.children]
            return frozenset(k for p in parts if p is not None for k in p) if parts and all(p is not None for p in parts) else None
        case _:
            return None


def _index_rules(
    rules: tuple[AbiRule, ...], fact: str,
) -> tuple[Mapping[str, tuple[AbiRule, ...]], tuple[AbiRule, ...]]:
    pairs = tuple((r, _pred_fact_values(r.when, fact)) for r in rules)
    keys = {k for _, ks in pairs if ks is not None for k in ks}
    wild = tuple(r for r, ks in pairs if ks is None)
    return MappingProxyType({k: tuple(r for r, ks in pairs if ks is None or k in ks) for k in keys}), wild


def _parse_pred(raw: JsonValue) -> PredNode:
    if not isinstance(raw, dict):
        raise ModelingError(f"abi_spec_invalid_predicate:{raw!r}")
    if "all" in raw:
        return PredNode("all", tuple(_parse_pred(s) for s in wire_array(raw["all"], "all")))
    if "any" in raw:
        return PredNode("any", tuple(_parse_pred(s) for s in wire_array(raw["any"], "any")))
    if "not" in raw:
        return PredNode("not", (_parse_pred(raw["not"]),))
    op_key = _opt_str(raw, "op", "eq")
    op = _PRED_OP_MAP.get(op_key)
    if "f" not in raw or op is None:
        raise ModelingError(f"abi_spec_invalid_predicate_op:{raw!r}")
    val: PredValue = _parse_pred_val(raw["v"], op) if "v" in raw else ""
    return PredNode("cmp", (), _req_str(raw, "f"), op, val)


def _parse_lookup(raw: JsonValue, valid_descs: frozenset[str], valid_tables: frozenset[str]) -> TableLookup:
    lk = wire_mapping(raw, "abi_spec_lookup")
    table = _req_str(lk, "table")
    if table not in valid_tables:
        raise ModelingError(f"abi_spec_unknown_lookup_table:{lk!r}")
    prefix = _opt_str_tuple(lk, "prefix")
    if any(did not in valid_descs for did in prefix):
        raise ModelingError(f"abi_spec_unknown_emit:{prefix!r}")
    return TableLookup(_req_str(lk, "fact"), table, prefix)


def _parse_rules(
    raw: JsonValue, valid_descs: frozenset[str], valid_tables: frozenset[str],
) -> tuple[AbiRule, ...]:
    out: list[AbiRule] = []
    for item in wire_array(raw, "abi_spec_rules"):
        row = wire_mapping(item, "abi_spec_rule_mapping_required")
        emit = _opt_str_tuple(row, "emit")
        if any(did not in valid_descs for did in emit):
            raise ModelingError(f"abi_spec_unknown_emit:{emit!r}")
        run_phase = _opt_str(row, "run_phase")
        if run_phase and run_phase not in _RULE_PHASE_SET:
            raise ModelingError(f"abi_spec_unknown_phase:{run_phase!r}")
        ewl = "emit_with_lookup" in row
        lk = _parse_lookup(row["emit_with_lookup"] if ewl else row["lookup"], valid_descs, valid_tables) if (ewl or "lookup" in row) else None
        out.append(AbiRule(
            when=_parse_pred(row["when"]) if "when" in row else None,
            guard_not=_parse_pred(row["guard_not"]) if "guard_not" in row else None,
            raise_error=_opt_str(row, "raise_error"),
            run_phase=run_phase,
            emit=emit,
            reject=_opt_str(row, "reject"),
            reject_note=_opt_str(row, "reject_note"),
            lookup=lk,
            delegate=_opt_str(row, "delegate"),
            emit_with_lookup=ewl,
        ))
    return tuple(out)


def _parse_kernel_expansions(raw: JsonValue) -> tuple[KernelExpansionRule, ...]:
    return tuple(
        KernelExpansionRule(_parse_pred(row["when"]), _str_tuple(row["expansion"], "expansion"))
        for row in _obj_seq(raw, "kernel_expansion_rules")
    )


def _load_port_roles(raw_rows: Sequence[JsonObject]) -> Mapping[str, PortRoleSpec]:
    symbols = {_req_str(row, "symbol") for row in raw_rows}
    if len(symbols) != len(raw_rows):
        raise ModelingError("abi_spec_duplicate_caller_symbol:use_arity_in_or_arity_out")
    return MappingProxyType({
        _req_str(row, "symbol"): PortRoleSpec(
            _req_str(row, "symbol"), _opt_str_tuple(row, "in"), _opt_str_tuple(row, "out"),
            MappingProxyType({wire_integer(it["n"], "arity_in.n"): _str_tuple(it["in"], "arity_in.in") for it in _opt_obj_seq(row, "arity_in")}),
            MappingProxyType({
                wire_integer(it["n"], "arity_out.n"): (_str_tuple(it["in"], "arity_out.in") if "in" in it else None, _str_tuple(it["out"], "arity_out.out"))
                for it in _opt_obj_seq(row, "arity_out")
            }),
            MappingProxyType({src: _req_str(it, "dst") for it in _opt_obj_seq(row, "act_map") for src in _str_tuple(it["src"], "act_map.src")}),
            _opt_bool(row, "force_nd"), _opt_str(row, "motif"), _opt_bool(row, "self_from_out0"), _opt_str(row, "if_semantic_kind"),
            (wire_integer(ar[0], "if_arity[0]"), wire_integer(ar[1], "if_arity[1]")) if (ar := wire_array(row["if_arity"], "if_arity") if "if_arity" in row else None) is not None else None,
            frozenset(_opt_str_tuple(row, "if_in0_layout")), _opt_bool(row, "dup_out0_if_1"),
            (_req_str(ao1, "if_dtype"), _req_str(ao1, "dtype")) if (ao1 := wire_mapping(row["append_out_if_1"], "append_out_if_1") if "append_out_if_1" in row else None) is not None else None,
            frozenset(_opt_str_tuple(row, "quant_none_roles")),
            tuple(PortCtrlSpec(_req_str(c, "role"), _req_str(c, "dtype"), _req_str(c, "shape"), _opt_str(c, "quant", "none")) for c in _opt_obj_seq(row, "append_in_ctrls")),
        )
        for row in raw_rows
    })


def _load_abi_spec_from_path(path: Path) -> AbiSpecBundle:
    try:
        with path.open("rb") as stream:
            raw_bytes = stream.read(_MAX_MANIFEST_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"abi_resolver_spec_read_failed:{path.name}") from exc
    if len(raw_bytes) > _MAX_MANIFEST_BYTES:
        raise ModelingError(f"abi_resolver_spec_too_large:{path.name}")
    doc = wire_mapping(parse_json(raw_bytes), "abi_resolver_spec_missing")
    if "resolver_spec" not in doc:
        raise ModelingError("abi_resolver_spec_missing")
    spec = wire_mapping(doc["resolver_spec"], "abi_resolver_spec_missing")
    if _opt_str(spec, "schema_rev") != RESOLVER_SPEC_SCHEMA:
        raise ModelingError(f"abi_resolver_spec_schema_mismatch:{spec.get('schema_rev')!r}")

    descriptors: dict[str, AbiDescriptor] = {}
    for row in _obj_seq(spec["descriptors"], "descriptors"):
        did, launch_key = _req_str(row, "id"), _opt_str(row, "launch", CANN_CALL_NAMESPACE)
        launch = _LAUNCH_MAP.get(launch_key)
        if did in descriptors or launch is None or launch not in ABI_BACKEND_BY_LAUNCH:
            raise ModelingError(f"abi_spec_invalid_descriptor:{did}:{launch_key}")
        descriptors[did] = AbiDescriptor(
            _req_str(row, "impl"), _req_str(row, "symbol"), launch,
            _opt_str(row, "source"), _opt_str(row, "cann_entry"),
        )
    valid_descs = frozenset(descriptors)
    raw_tables = wire_mapping(spec["tables"], "tables")
    tables_dict: dict[str, Mapping[str, AbiDescriptor]] = {
        name: MappingProxyType({_req_str(r, "key"): descriptors[_req_str(r, "val")] for r in _obj_seq(raw_tables[name], name)})
        for name in _DESC_TABLES
    }
    tables_dict["declared_triton_native"] = MappingProxyType({
        abi.symbol: abi for key, abi in tables_dict["declared_triton"].items() if not key.startswith("pcp_gdn_")
    })
    valid_tables = frozenset(tables_dict)
    known_abis = tuple(descriptors[did] for did in _str_tuple(spec["known_ids"], "known_ids"))
    direct_impls = frozenset(_str_tuple(spec["catalog_direct_impls"], "catalog_direct_impls"))
    raw_cand = wire_mapping(spec["candidate_rules"], "candidate_rules")
    port_raw = wire_mapping(spec["port_specs"], "port_specs")
    cand_rules = MappingProxyType({p: _parse_rules(raw_cand[p], valid_descs, valid_tables) for p in _RULE_PHASES})
    ideal_rules = _parse_rules(spec["ideal_rules"], valid_descs, valid_tables)
    return AbiSpecBundle(
        descriptors=MappingProxyType(descriptors),
        known_abis=known_abis,
        offload_abis=frozenset(descriptors[did] for did in _str_tuple(spec["offload_ids"], "offload_ids")),
        catalog_implementations=frozenset(a.implementation for a in (*known_abis, *tables_dict["observed"].values())) | direct_impls,
        tables=MappingProxyType(tables_dict),
        kind_aliases=MappingProxyType({_req_str(r, "key"): _req_str(r, "val") for r in _obj_seq(raw_tables["kind_aliases"], "kind_aliases")}),
        recurrent_stages=MappingProxyType({_req_str(r, "key"): _str_tuple(r["vals"], "recurrent_stages.vals") for r in _obj_seq(raw_tables["recurrent_stages"], "recurrent_stages")}),
        catalog_aliases=MappingProxyType({_req_str(r, "key"): _req_str(r, "val") for r in _obj_seq(raw_tables["catalog_aliases"], "catalog_aliases")}),
        mc2=MappingProxyType({(_req_str(r, "arch"), _req_str(r, "stage")): descriptors[_req_str(r, "val")] for r in _obj_seq(raw_tables["mc2"], "mc2")}),
        gdn_prefill=MappingProxyType({_req_str(r, "arch"): descriptors[_req_str(r, "val")] for r in _obj_seq(raw_tables["gdn_prefill"], "gdn_prefill")}),
        grouped_swiglu=MappingProxyType({(_req_str(r, "arch"), _req_str(r, "weight")): descriptors[_req_str(r, "val")] for r in _obj_seq(raw_tables["grouped_swiglu"], "grouped_swiglu")}),
        candidate_rules=cand_rules,
        indexed_rules=MappingProxyType({p: _index_rules(cand_rules[p], "kind") for p in _RULE_PHASES}),
        ideal_rules=ideal_rules,
        ideal_indexed=_index_rules(ideal_rules, "kind_raw_alias"),
        kernel_expansion_rules=_parse_kernel_expansions(spec["kernel_expansion_rules"]),
        norm_input_roles=MappingProxyType({_req_str(r, "symbol"): _str_tuple(r["roles"], "norm_input_roles.roles") for r in _obj_seq(port_raw["norm_input_roles"], "norm_input_roles")}),
        norm_stat_symbols=frozenset(_str_tuple(port_raw["norm_stat_symbols"], "norm_stat_symbols")),
        port_roles=_load_port_roles(_obj_seq(port_raw["caller_port_roles"], "caller_port_roles")),
        router_native_set=frozenset(tables_dict["router_native"].values()),
        tp_qk_norm_set=frozenset(tables_dict["tp_qk_norm_native"].values()),
        declared_triton_set=frozenset(tables_dict["declared_triton"].values()),
    )


_DEFAULT_MANIFEST_PATH: Path = default_abi_dir() / "abi_schema_manifest.json"
SPEC: AbiSpecBundle = _load_abi_spec_from_path(_DEFAULT_MANIFEST_PATH)


def load_abi_spec(manifest_path: Path | None = None) -> AbiSpecBundle:
    """Return the sealed declarative resolver spec (or load a custom manifest path)."""
    return SPEC if manifest_path is None or manifest_path == _DEFAULT_MANIFEST_PATH else _load_abi_spec_from_path(manifest_path)
KNOWN_ABIS: tuple[AbiDescriptor, ...] = SPEC.known_abis
OBSERVED_ABIS: Mapping[str, AbiDescriptor] = SPEC.tables["observed"]
DECLARED_TRITON_ABIS: Mapping[str, AbiDescriptor] = SPEC.tables["declared_triton"]
RECURRENT_ABIS: Mapping[str, tuple[str, ...]] = SPEC.recurrent_stages
CATALOG_IMPLEMENTATIONS: frozenset[str] = SPEC.catalog_implementations
OFFLOAD_EXCHANGE: AbiDescriptor = SPEC.desc("offload_exchange")
OFFLOAD_GATHER: AbiDescriptor = SPEC.desc("offload_gather")
OFFLOAD_SPARSE_KV: AbiDescriptor = SPEC.desc("offload_sparse_kv")
OFFLOAD_SPARSE_MOE: AbiDescriptor = SPEC.desc("offload_sparse_moe")
SWAP_BLOCKS: AbiDescriptor = SPEC.desc("swap_blocks")


def grouped_swiglu_abi(arch: str, *, weight_dtype: str = "") -> AbiDescriptor | None:
    """Return the architecture-specific grouped SwiGLU quant ABI descriptor."""
    return SPEC.grouped_swiglu.get((arch, weight_dtype)) or SPEC.grouped_swiglu.get((arch, "*"))
