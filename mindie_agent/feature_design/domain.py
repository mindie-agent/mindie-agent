# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed JSON input vocabulary. All sizes are bytes, rates are per die, times are ns."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from itertools import product
from math import gcd
from typing import Literal, TypeVar, cast, get_args, get_origin, get_type_hints

from .graph import Graph, Matrix, Record, read_graph
from .hardware import Hardware as Hardware
from .hardware import envelope
from .quantization import (
    STANDARD,
    Recipe,
    checkpoint_names,
    checkpoints_for,
    default_checkpoint,
    recipe,
)
from .quantization import Packing as Packing
from .quantization import Precision as Precision
from .quantization import ceil as ceil

NS = 1_000_000_000
Choice = dict[str, int | str | bool]
PhaseName = Literal["prefill", "decode"]
Mode = Literal["colocated", "disaggregated"]


@dataclass(frozen=True, slots=True)
class Work:
    batch: int
    input_tokens: int
    output_tokens: int
    reusable_prefix: int = 0
    hot_per_mille: int = 0
    hot_jobs: int = 0
    accepted_per_mille: int | None = None
    draft_step_ns: int | None = None
    draft_weight_bytes: int | None = None
    draft_mac_per_token: int = 0
    sparse_union_per_mille: int = 1000
    query_tile: int = 128
    steps: int = 1
    text_tokens: int = 0
    cfg_branches: int = 1

    def __post_init__(self) -> None:
        if (
            min(
                self.batch,
                self.input_tokens,
                self.output_tokens,
                self.query_tile,
                self.steps,
                self.cfg_branches,
            )
            < 1
            or not 0 <= self.text_tokens < self.input_tokens
            or not 0 <= self.reusable_prefix < self.input_tokens
        ):
            raise ValueError("workload requires a nonempty batch, suffix and output")
        if self.hot_jobs > self.batch or (self.hot_jobs and self.hot_per_mille):
            raise ValueError("choose hot_jobs per batch or hot_per_mille")
        for v in (self.accepted_per_mille, self.hot_per_mille, self.sparse_union_per_mille):
            if v is not None and not 0 <= v <= 1000:
                raise ValueError("per_mille fields are in [0,1000]")
        if (
            min(
                self.hot_jobs,
                self.draft_weight_bytes or 0,
                self.draft_mac_per_token,
                self.draft_step_ns or 0,
            )
            < 0
        ):
            raise ValueError("negative routing or draft cost")

    @property
    def last(self) -> int:
        return self.input_tokens + self.output_tokens - 1


@dataclass(frozen=True, slots=True)
class Slo:
    ttft_ns: int
    tpot_ns: int
    prefill_tps: int = 0
    decode_tps: int = 0
    simultaneous: bool = True

    def __post_init__(self) -> None:
        if min(self.ttft_ns, self.tpot_ns) <= 0 or min(self.prefill_tps, self.decode_tps) < 0:
            raise ValueError("expected positive SLO times and nonnegative target rates")


@dataclass(frozen=True, slots=True)
class Mesh:
    tp: int = 1
    dp: int = 1
    pcp: int = 1
    dcp: int = 1
    ep: int = 1
    etp: int = 1
    pp: int = 1
    cuts: tuple[int, ...] = ()

    @property
    def width(self) -> int:
        return self.tp * self.dp * self.pcp

    @property
    def devices(self) -> int:
        return self.width * self.pp

    @property
    def head_shards(self) -> int:
        return self.tp // gcd(self.tp, self.dcp)


@dataclass(frozen=True, slots=True)
class Grid:
    tp: tuple[int, ...] = ()
    dp: tuple[int, ...] = ()
    pcp: tuple[int, ...] = ()
    dcp: tuple[int, ...] = ()
    ep: tuple[int, ...] = ()
    etp: tuple[int, ...] = ()
    pp: tuple[int, ...] = ()
    cuts: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Search:
    deployments: tuple[Mode, ...] = ("colocated",)
    prefill_devices: tuple[int, ...] = ()
    mesh: Grid = Grid()
    prefill: Grid = Grid()
    decode: Grid = Grid()
    bandwidths: tuple[Literal["fabric", "ingress", "hbm"], ...] = ()


@dataclass(frozen=True, slots=True)
class Policy:
    kv: Literal["resident", "offload", "hisparse"] = "resident"
    lookup: Literal["hbm", "host", "shard"] = "hbm"
    weight_offload: bool = False
    shared_tp: int = 1
    output_tp: int = 0
    local_tp: int = 0
    vocab_tp: int = 0
    lookup_tp: int = 1
    hot_copies: int = 1
    eplb: bool = False
    reuse: bool = False
    overlap: bool = False
    comm_overlap: bool = False
    dual_batch: bool = False
    mega_moe: bool = False
    mla: Literal["expand", "absorb", "decode"] = "expand"
    prepare: Literal["resident", "online"] = "resident"
    chunk: int = 0
    drafts: int = 0
    expert_bits: int = 0
    kv_bits: int = 0
    quantization: str = ""
    context: Literal["ring", "ulysses"] = "ring"

    def __post_init__(self) -> None:
        if (
            min(self.shared_tp, self.lookup_tp, self.hot_copies) < 1
            or min(self.chunk, self.drafts, self.output_tp, self.local_tp, self.vocab_tp) < 0
        ):
            raise ValueError("invalid feature width")
        if self.expert_bits not in (0, 4, 8, 16) or self.kv_bits not in (0, 4, 8, 16):
            raise ValueError("use 4, 8 or 16 bits, or zero to inherit the precision")

    @classmethod
    def from_validated_axes(cls, values: Choice) -> Policy:
        """Each coordinate was type-checked by Problem.parse before enumeration."""
        return _construct(cls, values)

    def shards(self, m: Mesh, w: Matrix) -> int:
        match w.role:
            case "expert":
                return m.etp
            case "shared":
                return self.shared_tp
            case "output":
                return self.output_tp or m.tp
            case "expand":
                return m.head_shards
            case "value":
                return m.tp
            case "attention":
                return self.local_tp or m.tp
            case "embedding" | "head" | "markov":
                return self.vocab_tp or m.tp
            case "linear" | "compress" | "restore":
                return m.tp
            case _:
                return 1


T = TypeVar("T")


def mapping(value: object, name: str) -> Record:
    if not isinstance(value, dict) or any(type(k) is not str for k in value):
        raise ValueError(f"{name} must be a JSON object")
    return cast(Record, value)


def _field(v: object, annotation: object, name: str) -> object:
    if annotation is Packing and isinstance(v, str):
        return Packing.named(v)
    if annotation in (Packing, Grid):
        return _record(cast(type[Packing], annotation), v)
    if name == "cube_ops_per_s":
        obj = mapping(v, name)
        if not all(type(rate) is int and rate > 0 for rate in obj.values()):
            raise ValueError("expected positive Cube rates")
        return obj
    choices = get_args(annotation)
    if name == "compute_mode":
        if type(v) is str and any(v in get_args(part) for part in choices):
            return v
        raise ValueError("invalid compute mode")
    if get_origin(annotation) is tuple:
        if not isinstance(v, list) or not v:
            raise ValueError(f"{name} requires a nonempty array")
        seq = tuple(_field(x, choices[0], name) for x in v)
        if len(set(seq)) != len(seq) or any(type(x) is int and x <= 0 for x in seq):
            raise ValueError(f"repeated or nonpositive value in {name}")
        return seq
    if get_origin(annotation) is Literal:
        if type(v) is str and v in choices:
            return v
    elif type(v) is annotation or type(v) in choices:
        return v
    raise ValueError(f"invalid value for {name}: {v!r}")


def _hints(cls: type[object]) -> dict[str, object]:
    hints = get_type_hints(cls)
    if cls is Hardware:
        for key in ("lanes", "tick_rate", "unsupported_modes"):
            del hints[key]
    return hints


_INPUTS: dict[type[object], dict[str, object]] = {
    cls: _hints(cls) for cls in (Packing, Grid, Work, Hardware, Precision, Search, Policy, Slo)
}


def _construct(cls: type[T], values: Mapping[str, object]) -> T:
    try:
        return cls(**values)
    except TypeError as error:
        raise ValueError(f"incomplete {cls.__name__}: {error}") from error


def _record(cls: type[T], value: object) -> T:
    raw = mapping(value, cls.__name__)
    hints = _INPUTS[cls]
    if cls is Hardware and any(
        raw.get(k) == 0
        for k in (
            "hbm_bytes",
            "hbm_bytes_per_s",
            "mac_per_s",
            "vector_cast_bytes_per_s",
            "egress_bytes_per_s",
            "mte1_bytes_per_s",
            "mte2_bytes_per_s",
            "mte3_bytes_per_s",
            "fixpipe_bytes_per_s",
        )
    ):
        raise ValueError("specified capacities and rates must be positive")
    if extra := raw.keys() - hints.keys():
        raise ValueError(f"unknown {cls.__name__} fields {sorted(extra)}")
    return _construct(cls, {k: _field(v, hints[k], k) for k, v in raw.items()})


def mechanisms(flags: Choice) -> Choice:
    """Capability projections preserve disjunctive necessities."""
    return {
        "lookup_distributed": flags.get("lookup") in ("host", "shard"),
        "decode_absorption": flags.get("mla") in ("decode", "absorb"),
        "host_kv": flags.get("kv") in ("hisparse", "offload"),
        "speculative": bool(flags.get("drafts")),
    }


@dataclass(frozen=True, slots=True)
class Problem:
    graph: Graph
    hw: Hardware
    work: Work
    precision: Precision
    slo: Slo
    search: Search
    axes: dict[str, tuple[int | bool | str, ...]]
    assume: frozenset[str]
    recipes: tuple[Recipe, ...]
    auto: bool
    prune: bool
    raw_axes: dict[str, tuple[int | bool | str, ...]]
    selection: Literal["requested", "directory_default", "standard_bf16"]

    @property
    def proposed(self) -> int:
        if self.graph.prediction == "dspark" and self.work.output_tokens > 1:
            return min(self.graph.block_size, self.work.output_tokens - 1)
        return 1

    @property
    def derive_draft(self) -> bool:
        return (
            self.graph.draft is not None
            and self.work.draft_step_ns is None
            and not self.work.draft_mac_per_token
        )

    def binding(self, p: Policy) -> Recipe:
        if not p.quantization:
            return self.recipes[0]
        return next(x for x in self.recipes if x.name == p.quantization)

    def policies(self) -> Iterator[tuple[Choice, Policy]]:
        for values in product(*self.axes.values()):
            row = dict(zip(self.axes, values, strict=True))
            yield row, _record(Policy, row)

    @classmethod
    def parse(cls, request: Record) -> Problem:
        required = {"model", "workload", "hardware", "slo"}
        diff = (required - request.keys()) | (
            request.keys()
            - required
            - {
                "schema",
                "features",
                "search",
                "assume",
                "space",
                "precision",
                "checkpoint",
                "checkpoints",
                "quant_recipes",
                "execution",
                "layout",
            }
        )
        if diff or request.get("schema", "feature-design/2") != "feature-design/2":
            raise ValueError(f"expected feature-design/2, unknown or missing keys {sorted(diff)}")
        model = request["model"]
        graph = read_graph(model if isinstance(model, (str, Graph)) else mapping(model, "model"))
        hw = _record(Hardware, request["hardware"])
        spec = mapping(request["workload"], "workload").copy()
        if graph.iteration:
            loop = graph.iteration
            if "video_tokens" in spec or "image_tokens" in spec:
                if "input_tokens" in spec or ("image_tokens" in spec and "video_tokens" in spec):
                    raise ValueError("choose total input_tokens or video/image tokens")
                key = "video_tokens" if "video_tokens" in spec else "image_tokens"
                video = _field(spec.pop(key), int, key)
                text = _field(spec.setdefault("text_tokens", loop.text_tokens), int, "text_tokens")
                spec["input_tokens"] = cast(int, video) + cast(int, text)
            if "input_tokens" not in spec:
                spec.setdefault("text_tokens", loop.text_tokens)
                spec["input_tokens"] = loop.image_tokens + cast(
                    int, _field(spec["text_tokens"], int, "text_tokens")
                )
            spec.setdefault("steps", loop.steps)
            spec.setdefault("cfg_branches", loop.branches)
            spec.setdefault("output_tokens", 1)
            if spec["output_tokens"] != 1 or spec.get("reusable_prefix"):
                raise ValueError("DiT has no autoregressive history or decode")
        elif graph.prediction == "dspark":
            spec.setdefault("output_tokens", graph.block_size + 1)
            if (
                spec.get("steps", 1) != 1
                or spec.get("cfg_branches", 1) != 1
                or spec.get("text_tokens", 0)
            ):
                raise ValueError("a standalone predictor has no diffusion loop")
        elif (
            spec.get("steps", 1) != 1
            or spec.get("cfg_branches", 1) != 1
            or spec.get("text_tokens", 0)
        ):
            raise ValueError("iteration parameters require a bidirectional workload")
        work = _record(Work, spec)
        limits = mapping(request["slo"], "slo")
        if graph.iteration:
            limits = {"tpot_ns": 1, **limits}
        slo = _record(Slo, limits)
        recipes = _recipes(request, graph, hw)
        fmt = recipes[0].fmt
        search = _record(Search, request.get("search", {}))
        if "disaggregated" not in search.deployments and (
            search.prefill_devices or search.prefill != Grid() or search.decode != Grid()
        ):
            raise ValueError("independent grids require a disaggregated deployment")
        if "colocated" not in search.deployments and search.mesh != Grid():
            raise ValueError("use prefill and decode for disaggregated grids")
        if any(n >= hw.devices for n in search.prefill_devices):
            raise ValueError("prefill pool must leave at least one decode die")
        if work.output_tokens == 1 and (slo.decode_tps or "disaggregated" in search.deployments):
            raise ValueError("decode targets and separate pools require at least two output tokens")
        for grid in (search.mesh, search.prefill, search.decode):
            if grid.cuts and (
                tuple(sorted(grid.cuts)) != grid.cuts or grid.cuts[-1] >= len(graph.layers)
            ):
                raise ValueError("cuts must be increasing internal layer boundaries")
        assume = request.get("assume", [])
        if not isinstance(assume, list) or not all(type(x) is str for x in assume):
            raise ValueError("assume must be a list of premise names")
        axes = {}
        valid = {f.name for f in fields(Policy)}
        space = mapping(request.get("space", {}), "space")
        if space.keys() - {"axes", "auto", "prune"} or ("features" in request and "axes" in space):
            raise ValueError("use features or space.axes and optional auto/prune")
        auto = space.get("auto", "features" not in request and "axes" not in space)
        prune = space.get("prune", auto)
        if type(auto) is not bool or type(prune) is not bool:
            raise ValueError("space.auto and space.prune must be Boolean")
        valid.discard("quantization")
        for key, options in mapping(
            request.get("features", space.get("axes", {})), "features"
        ).items():
            if key not in valid or not isinstance(options, list) or not options:
                raise ValueError(f"unknown or empty feature axis {key}")
            for opt in options:
                _record(Policy, {key: opt})
            if len(set(options)) != len(options):
                raise ValueError(f"duplicate choice for {key}")
            axes[key] = tuple(options)
        if any(r.checkpoint for r in recipes) and any(
            any(axes.get(k, ())) for k in ("expert_bits", "kv_bits")
        ):
            raise ValueError("bit overrides cannot mutate a curated checkpoint")
        raw_axes = axes.copy()
        if auto:
            from .catalog import automatic_axes

            raw_axes, axes = automatic_axes(graph, hw, work, recipes, axes)
            for key, values in axes.items():
                for item in values:
                    _record(Policy, {key: item})
        if len(recipes) > 1 or recipes[0].name != "explicit":
            names = tuple(r.name for r in recipes)
            raw_axes = {"quantization": names, **raw_axes}
            axes = {"quantization": names, **axes}
        selection: Literal["requested", "directory_default", "standard_bf16"] = "requested"
        if (
            not set(request).intersection(
                ("precision", "checkpoint", "checkpoints", "quant_recipes")
            )
            or request.get("checkpoint") == "default"
        ):
            selection = "directory_default" if recipes[0].checkpoint else "standard_bf16"
        if graph.prediction != "none" and any(axes.get("drafts", ())):
            raise ValueError("a standalone predictor cannot launch a nested predictor")
        return cls(
            graph,
            hw,
            work,
            fmt,
            slo,
            search,
            axes,
            frozenset(assume),
            recipes,
            auto,
            prune,
            raw_axes,
            selection,
        )


def _recipes(request: Record, g: Graph, hw: Hardware) -> tuple[Recipe, ...]:
    singular = set(request) & {"precision", "checkpoint"}
    if len(singular) > 1 or singular and set(request) & {"checkpoints", "quant_recipes"}:
        raise ValueError("choose a single precision/checkpoint or candidate sets")
    family = envelope(hw.sku).family if hw.sku else ""
    fmt = (
        mapping(request.get("precision", {}), "precision")
        if not isinstance(request.get("precision"), str)
        else {}
    )
    fmt = fmt | {k: request[k] for k in ("execution", "layout") if k in request}
    precision = _record(Precision, fmt)
    names = []
    if "precision" in request:
        value = request["precision"]
        names.append(value if isinstance(value, str) else "explicit")
    if "checkpoint" in request:
        key = request["checkpoint"]
        if key == "default":
            key = default_checkpoint(g.identifier, family)
        elif not isinstance(key, str) or key not in checkpoint_names():
            raise ValueError(f"unknown checkpoint {key}")
        names.append(str(key))
    for key in ("checkpoints", "quant_recipes"):
        if key not in request:
            continue
        candidates = request[key]
        if candidates in ("all", "auto"):
            names.extend(
                checkpoints_for(g.identifier, family) if key == "checkpoints" else STANDARD
            )
            if key == "checkpoints" and "quant_recipes" not in request:
                names.extend(STANDARD)
        elif isinstance(candidates, list) and candidates:
            for name in candidates:
                if not isinstance(name, str) or (
                    key == "checkpoints"
                    and name.removesuffix(":weight_only") not in checkpoint_names()
                ):
                    raise ValueError(f"invalid {key} entry {name}")
                names.append(name)
        else:
            raise ValueError(f"expected a nonempty {key} array or all")
    if not names:
        names.append(default_checkpoint(g.identifier, family))
    if len(names) != len(set(names)):
        raise ValueError("repeated quantization candidate")
    return tuple(recipe(g, name, precision) for name in names)
