# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Mathematical activation rules and projections onto pinned launch surfaces.

Only the structural predicates in rules participate in the solver. Source
declarations, implementation guards and model hints inform engineering work.
A command-line alias shares its primary declaration's effect.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from collections.abc import Mapping, Set
from dataclasses import dataclass
from functools import cache
from math import gcd
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

from .graph import Graph, Record
from .hardware import Hardware
from .quantization import Recipe

if TYPE_CHECKING:
    from .domain import Work

Atom = int | str | bool
Pool = Literal["both", "prefill", "decode"]
Surface = Literal["cli", "env", "additional_config", "config", "extension"]
Status = Literal["declared", "schema", "derived", "read", "documented", "dynamic"]
Scope = Literal[
    "config",
    "environment",
    "documented",
    "extension",
    "benchmark",
    "engine",
    "additional_config",
    "native_command",
    "dynamic",
    "frontend",
    "other_command",
    "retired",
]
Role = Literal[
    "workload",
    "variable",
    "operational",
    "implementation",
    "separate_scope",
    "diagnostic",
    "container",
    "setup",
    "alias_bound",
    "alias_unresolved",
    "retired",
    "reference",
]
Law = Literal[
    "gate",
    "state",
    "transfer",
    "selection",
    "reuse",
    "kernel",
    "placement",
    "partition",
    "packing",
    "verification",
    "alignment",
    "queue",
    "replication",
    "balance",
    "pipeline",
    "batch",
    "overlap",
    "elimination",
    "layer_cache",
]
Adaptation = Literal["generic", "needs_adapter", "reference"]
Domain = Literal["open", "sensitive", "conditional", "record", "finite", "undeclared"]
Template = Atom | list["Template"] | dict[str, "Template"]


@dataclass(frozen=True, slots=True)
class Control:
    """A source site. Several commands may use the same spelling in distinct scopes."""

    surface: Surface
    path: str
    source: str
    owner: str
    scope: Scope
    status: Status
    primitive: str
    law: Law
    effect: str
    condition: str
    parameters: tuple[str, ...]
    resources: tuple[str, ...]
    obligations: tuple[str, ...]
    role: Role
    adaptation: Adaptation
    domain: Domain = "undeclared"
    value_type: str = ""
    bounds: str = ""
    values: tuple[Atom, ...] = ()
    aliases: tuple[str, ...] = ()
    inverse: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    reference_guards: tuple[str, ...] = ()
    model_hint: str = ""
    related: tuple[str, ...] = ()


class _Binding(TypedDict):
    path: str
    adaptation: Adaptation
    only: NotRequired[list[str]]
    unless: NotRequired[list[str]]
    pool: NotRequired[Pool]
    value: NotRequired[Template]
    bind: NotRequired[str]
    note: NotRequired[str]
    alternative: NotRequired[bool]


class _Rule(TypedDict):
    action: str
    bindings: list[_Binding]
    minimum: NotRequired[int]
    requires: NotRequired[list[str]]
    conflicts: NotRequired[list[str]]
    needs: NotRequired[list[str]]


class _Index(TypedDict):
    schema: str
    site_columns: list[str]
    source_files: list[str]
    owners: list[str]
    mechanisms: dict[str, dict[str, str]]
    conditions: dict[str, dict[str, list[str]]]
    rules: dict[str, _Rule]
    automatic: dict[str, tuple[list[Atom], list[str]]]
    bindings: dict[str, str]


class _Sites(TypedDict):
    details: list[dict[str, Template]]
    controls: list[list[object]]


class _Catalog(_Index, _Sites):
    templates: list[dict[str, str]]


class _Packed(_Index):
    template_columns: list[tuple[str, list[str]]]
    templates: list[list[int]]
    sites_zlib_base64: list[str]
    sites_sha256: str


@cache
def _read() -> _Catalog:
    data: _Packed = json.loads(
        (Path(__file__).parent / "_data" / "controls.json").read_text(encoding="utf-8")
    )
    if data["schema"] != "mindie.feature-design.controls/3" or data["site_columns"] != [
        "path",
        "file",
        "line",
        "owner",
        "template",
        "details",
    ]:
        raise ValueError("unknown feature control catalog schema")
    # Keep rules, provenance and each column dictionary readable. The two large
    # indexed site tables share a single DEFLATE dictionary for repeated paths.
    raw = zlib.decompress(base64.b64decode("".join(data["sites_zlib_base64"]), validate=True))
    if hashlib.sha256(raw).hexdigest() != data["sites_sha256"]:
        raise ValueError("control site digest mismatch")
    sites: _Sites = json.loads(raw)
    templates = []
    for indices in data["templates"]:
        row = {}
        for (key, terms), i in zip(data["template_columns"], indices, strict=True):
            if key in row or type(i) is not int or not 0 <= i < len(terms):
                raise ValueError("invalid control template reference")
            row[key] = terms[i]
        templates.append(row)
    return _Catalog(
        schema=data["schema"],
        site_columns=data["site_columns"],
        source_files=data["source_files"],
        owners=data["owners"],
        mechanisms=data["mechanisms"],
        conditions=data["conditions"],
        rules=data["rules"],
        automatic=data["automatic"],
        bindings=data["bindings"],
        templates=templates,
        controls=sites["controls"],
        details=sites["details"],
    )


@cache
def catalog() -> tuple[Control, ...]:
    """Return every control record, including non-launch references and diagnostics."""
    data = _read()
    rows = []
    for path, file, line, owner_id, template, detail_id in data["controls"]:
        if (
            not isinstance(path, str)
            or type(owner_id) is not int
            or not 0 <= owner_id < len(data["owners"])
            or type(detail_id) is not int
            or not 0 <= detail_id < len(data["details"])
            or type(file) is not int
            or not 0 <= file < len(data["source_files"])
            or type(template) is not int
            or not 0 <= template < len(data["templates"])
            or type(line) is not int
            or line < 1
        ):
            raise ValueError(f"invalid source site for {path}")
        owner = data["owners"][owner_id]
        details = data["details"][detail_id]
        term = data["templates"][template]
        condition = data["conditions"][term["condition"]]
        source = f"{data['source_files'][file]}:{line}"
        item = {"path": path, "owner": owner, "source": source, **term, **details, **condition}
        row = {
            key: tuple(value) if isinstance(value, list) else value for key, value in item.items()
        }
        effect = data["mechanisms"][term["primitive"]]["effect"]
        rows.append(Control(effect=effect, **cast(_Fields, row)))
    return tuple(rows)


class _Fields(TypedDict):
    """Wire columns after resolving condition references and freezing array fields."""

    path: str
    surface: Surface
    source: str
    owner: str
    scope: Scope
    status: Status
    primitive: str
    law: Law
    condition: str
    role: Role
    adaptation: Adaptation
    parameters: tuple[str, ...]
    resources: tuple[str, ...]
    obligations: tuple[str, ...]


@cache
def _launch() -> dict[str, Control]:
    controls: dict[str, Control] = {}
    for entry in catalog():
        if entry.actions:
            if entry.path in controls or entry.status != "declared":
                raise ValueError(f"ambiguous launch binding {entry.path}")
            controls[entry.path] = entry
    return controls


def _active(features: Mapping[str, Atom]) -> dict[str, _Rule]:
    rules = _read()["rules"]
    active = {}
    for name, value in features.items():
        # A singleton projection can explicitly override a wider global TP.
        if isinstance(value, str):
            key = f"{name}={value}"
        elif type(value) is int and value == 1 and f"{name}=1" in rules:
            key = f"{name}=1"
        else:
            key = name
        if key in rules and (isinstance(value, str) or value >= rules[key].get("minimum", 1)):
            active[key] = rules[key]
    return active


def conflict(features: Mapping[str, Atom], traits: Set[str]) -> str:
    """Check graph and single-owner constraints independently of backend availability."""
    active = _active(features)
    for key, rule in active.items():
        for trait in rule.get("requires", ()):
            if trait not in traits:
                return f"{key} requires {trait}"
        for other in rule.get("needs", ()):
            if other not in active:
                return f"{key} requires {other}"
        for other in rule.get("conflicts", ()):
            if other in active:
                return f"{key} conflicts with {other}"
    return ""


def _bind(value: Template, parameter: Atom) -> Template:
    if isinstance(value, list):
        return [_bind(item, parameter) for item in value]
    if isinstance(value, dict):
        return {key: _bind(item, parameter) for key, item in value.items()}
    if value == "$extra":
        return int(parameter) - 1
    return parameter if value == "$value" else value


def recommend(
    features: Mapping[str, Atom],
    traits: Set[str],
    *,
    stage_sizes: tuple[int, ...] = (),
    pool: Pool = "both",
) -> list[dict[str, object]]:
    """Project active rules. `bind` identifies values still needed before launch."""
    problem = conflict(features, traits)
    if problem:
        raise ValueError(problem)
    if stage_sizes and (min(stage_sizes) < 1 or len(stage_sizes) != features.get("pp", 1)):
        raise ValueError("stage_sizes must give one positive layer count per stage")
    active = _active(features)
    keys = set(active) | {"@" + t for t in traits}
    tp = features.get("tp", 1)
    if isinstance(tp, int) and tp > 1:
        keys.add("@global_tp")
    out: list[dict[str, object]] = []
    for key, rule in sorted(active.items()):
        feature = key.partition("=")[0]
        parameter = features[feature]
        for binding in rule["bindings"]:
            endpoint = binding.get("pool", "both")
            if pool != "both" and endpoint not in {"both", pool}:
                continue
            if not keys.issuperset(binding.get("only", ())) or not keys.isdisjoint(
                binding.get("unless", ())
            ):
                continue
            path = binding["path"]
            item: dict[str, object] = {
                "feature": feature,
                "parameter": parameter,
                "action": rule["action"],
                "path": path,
                "pool": endpoint,
                "adaptation": binding["adaptation"],
                "requires": [*rule.get("requires", ()), *rule.get("needs", ())],
                "conflicts": list(rule.get("conflicts", ())),
                "note": binding.get("note", ""),
            }
            if path.startswith("implementation."):
                item.update(surface="implementation", source="mathematical")
            else:
                control = _launch()[path]
                if key not in control.actions:
                    raise ValueError(f"unbound control {path} for {key}")
                item.update(surface=control.surface, source=control.source)
                item["conflicts"] = sorted(set(control.conflicts).union(rule.get("conflicts", ())))
            if binding.get("alternative"):
                item["alternative"] = True
            if "bind" in binding:
                item["bind"] = binding["bind"]
            if binding.get("value") == "$partition":
                if stage_sizes:
                    item["value"] = ",".join(map(str, stage_sizes))
                else:
                    item["bind"] = "comma-separated layer counts in pipeline order"
            elif "value" in binding:
                item["value"] = _bind(binding["value"], parameter)
            out.append(item)
    return out


def automatic_axes(
    graph: Graph,
    hw: Hardware,
    work: Work,
    recipes: tuple[Recipe, ...],
    fixed: dict[str, tuple[Atom, ...]],
) -> tuple[dict[str, tuple[Atom, ...]], dict[str, tuple[Atom, ...]]]:
    """Resolve the finite switch catalogue once. User-specified axes are never collapsed."""
    traits = set(graph.traits)
    if hw.devices > 1:
        traits.add("distributed")
    if hw.host_bytes and hw.ingress_bytes_per_s:
        traits.add("host")
    if work.hot_jobs or work.hot_per_mille:
        traits.add("hot")
    if work.batch > 1:
        traits.add("multi_request")
    if work.reusable_prefix:
        traits.add("prefix")
    if work.output_tokens > 1:
        traits.add("decode")
    if graph.draft or work.draft_step_ns or work.draft_mac_per_token:
        traits.add("prediction")
    if work.input_tokens > work.query_tile and not graph.iteration:
        traits.add("long_prompt")
    if len(recipes) == 1 and recipes[0].name == "explicit":
        traits.add("repack")
    # One position is reserved for the target. A DSpark block is one parallel
    # launch; one recurrent next-token head may be invoked multiple times.
    draft = graph.draft
    maximum = (
        draft.block_size
        if draft and draft.prediction == "dspark"
        else max(1, len(draft.layers))
        if draft
        else 1
    )
    raw: dict[str, tuple[Atom, ...]] = {}
    active: dict[str, tuple[Atom, ...]] = {}
    roles = {
        "shared_tp": "shared",
        "output_tp": "output",
        "local_tp": "attention",
        "vocab_tp": "head",
    }
    for key, (values, required) in _read()["automatic"].items():
        if key in fixed:
            active[key] = raw[key] = fixed[key]
            continue
        rows = (
            [x.rows for layer in graph.layers for x in layer.matrices if x.role == roles.get(key)]
            if key in roles
            else []
        )
        width = gcd(hw.devices, graph.hidden, *rows)
        special = {
            "$width": max(2, width),
            "$subgroup": next((k for k in range(2, hw.devices) if not hw.devices % k), 2),
            "$chunk": work.query_tile,
            "$drafts": min(max(1, work.output_tokens - 2), maximum),
        }
        options = tuple(special.get(str(v), v) for v in values)
        raw[key] = options
        if not traits.issuperset(required) or key in roles and width < 2:
            continue
        if key == "drafts" and work.output_tokens < 3:
            continue
        if key == "lookup_tp" and (
            hw.devices <= special["$subgroup"] or "shard" not in active.get("lookup", ())
        ):
            continue
        choices = tuple(
            v
            for v in options
            if not (
                (v == "host" and "host" not in traits)
                or (v == "shard" and hw.devices == 1)
                or (v == "hisparse" and "selector" not in traits)
                or (v == "decode" and "decode" not in traits)
            )
        )
        if len(choices) > 1:
            active[key] = choices
    return raw, active


@cache
def _projection_paths() -> dict[str, Control]:
    return {
        c.path: c
        for c in catalog()
        if c.status == "declared" and c.scope in ("engine", "additional_config")
    }


def launch_extensions(
    options: list[Record],
    graph: Graph,
    hw: Hardware,
    fmt: Recipe,
    flags: Mapping[str, Atom],
    pool: Pool,
    *,
    derive_draft: bool,
) -> list[Record]:
    """Map format and graph choices separately from the source-site inventory."""
    paths = _read()["bindings"]

    def add(key: str, value: object, action: str, *, generic: bool = False) -> None:
        path = paths[key]
        item = next((x for x in options if x["path"] == path), None)
        if item is None:
            source = _projection_paths().get(path)
            if not source and not path.startswith("implementation."):
                raise ValueError(f"no launch site for {path}")
            item = {
                "feature": key,
                "path": path,
                "pool": pool,
                "action": action,
                "surface": source.surface if source else "implementation",
                "source": source.source if source else "mathematical",
                "adaptation": "generic" if generic else "needs_adapter",
                "requires": [],
                "conflicts": [],
                "note": action,
            }
            options.append(item)
        old = item.get("value")
        if isinstance(old, dict) and isinstance(value, dict):
            value = old | value
        item.update(value=value, parameter=key)
        item.pop("bind", None)

    modes = set(fmt.modes)
    if flags.get("drafts") and derive_draft:
        modes.update(fmt.draft_modes)
    if hw.sku:
        add(
            "sku",
            {
                "sku": hw.sku,
                "cube_modes": sorted(modes),
                "supported_modes": list(hw.supported_modes),
                "unsupported_modes": list(hw.unsupported_modes),
            },
            "Check the native issue modes on every die.",
        )
    if fmt.checkpoint:
        add(
            "checkpoint",
            fmt.checkpoint,
            "Load the exact checkpoint and its descriptor.",
            generic=True,
        )
    eb, kb = int(flags.get("expert_bits", 0)), int(flags.get("kv_bits", 0))
    quantized, cache = fmt.projection(eb, kb)
    if quantized:
        add("quantization", "ascend", "Validate the Ascend loader and precision before launch.")
        add(
            "weight_format",
            {
                "format": fmt.name,
                "execution": fmt.fmt.execution,
                "weight_tags": sorted(
                    {x.tag for layer in fmt.target for x in layer.weights if x.pack.bits < 16}
                ),
                "expert_bits_override": eb,
            },
            "Bind the selected weight groups and layer exceptions.",
        )
    kv_layers: dict[str, str] = {}
    index_layers: dict[str, str] = {}
    owners = 0
    for i, (layer, layout) in enumerate(zip(graph.layers, fmt.target, strict=True)):
        if any(e.owner == i and e.kind in ("kv", "window") for e in layer.edges):
            owners += 1
            if kb and kb < 16:
                kv_layers[str(i)] = f"{kb}bit"
            elif not kb and layout.kv.pack.bits < 16:
                kv_layers[str(i)] = layout.kv.tag
            elif (
                not kb
                and layout.kv.tag == "default"
                and any(
                    (e.format == "c1" and fmt.fmt.c1.bits < 16)
                    or (e.format == "c2" and fmt.fmt.c2.bits < 16)
                    for e in layer.edges
                )
            ):
                kv_layers[str(i)] = "compressed"
        if layout.index.pack.bits < 16 and any(
            e.owner == i and e.kind == "index" for e in layer.edges
        ):
            index_layers[str(i)] = layout.index.tag
    if cache or index_layers:
        uniform = (
            owners and len(kv_layers) == owners and set(kv_layers.values()) <= {"FAQuant", "C8"}
        )
        add(
            "cache_quantization",
            "int8" if uniform else "auto",
            "Preserve layer-scoped cache formats in the adapter.",
        )
        add(
            "weight_format",
            {"cache_quantization": kv_layers, "index_quantization": index_layers},
            "Bind quantized KV and index owners independently. All omitted owners retain their original precision.",
        )
    if fmt.fmt.execution == "weight_only" or any(
        x.pack.bits < 16 and x.pack.mode == "bf16" for layer in fmt.target for x in layer.weights
    ):
        add("weight_only", "bf16", "Unpack weights on Vector before Cube issue.")
    if fmt.fmt.layout == "NZ":
        add("nz", True, "Pack the two storage dimensions on the selected die.")
    if hw.sku and modes.intersection(("fp8_e4m3", "fp8_e5m2", "mxfp8", "mxfp4")):
        add(
            "fp8_mode",
            "mxfp8" if "mxfp8" in modes else "native",
            "Check the SKU-specific low-precision kernel path.",
        )
    if "block_sparse" in graph.traits:
        edges = {
            i: x
            for i, layer in enumerate(graph.layers)
            for x in layer.edges
            if x.kind == "kv" and (x.block > 1 or x.lag)
        }
        families = sorted(
            {
                (
                    max(e.block, e.pool),
                    e.limit // max(e.block, e.pool),
                    e.groups,
                    e.initial,
                    e.local,
                    e.retention,
                )
                for e in edges.values()
            }
        )
        add(
            "block_sparse",
            {
                "sparse_attention": [
                    {
                        "block_size": size,
                        "topk_blocks": k,
                        "num_provider_groups": groups,
                        "initial": init,
                        "local": local,
                        "sliding_window": history,
                        "layers": [
                            i
                            for i, e in edges.items()
                            if (
                                max(e.block, e.pool),
                                e.limit // max(e.block, e.pool),
                                e.groups,
                                e.initial,
                                e.local,
                                e.retention,
                            )
                            == (size, k, groups, init, local, history)
                        ],
                    }
                    for size, k, groups, init, local, history in families
                ]
            },
            "Bind the graph's region selection and causal mask.",
        )
    if graph.iteration:
        add(
            "context",
            {
                "method": flags.get("context", "ring"),
                "degree": flags.get("pcp", 1),
                "ulysses_degree": flags.get("dcp", 1) if flags.get("context") == "ulysses" else 1,
            },
            "Partition joint bidirectional attention into whole heads and rings.",
        )
    if derive_draft and fmt.predictor and flags.get("drafts"):
        d = fmt.predictor
        spec: Record = {
            "method": "dspark" if d.prediction == "dspark" else "mtp",
            "num_speculative_tokens": flags["drafts"],
            "target_layer_ids": list(d.target_layer_ids),
        }
        if d.prediction == "dspark":
            spec["block_size"] = d.block_size
        if d.identifier:
            spec["model"] = d.identifier
        add("prediction", spec, "Bind the prediction stack to its target features.")
        for item in options:
            if item["path"] == paths["prediction"]:
                item["adaptation"] = "needs_adapter"
    return options
