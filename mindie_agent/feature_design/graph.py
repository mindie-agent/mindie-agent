# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable text-body graph. Only the input adapter knows about catalog JSON.

Matrix rows are output channels. An expert matrix describes one nonzero slot.
An edge describes a consumer and names its storage by (owner, kind). The tag
is descriptive. Mechanism eligibility follows from the tensors themselves.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil, isqrt
from pathlib import Path
from typing import Literal, TypeVar, cast, get_args

Role = Literal[
    "linear",
    "attention",
    "expand",
    "value",
    "prepare",
    "output",
    "shared",
    "expert",
    "router",
    "compress",
    "restore",
    "aux",
    "constant",
    "embedding",
    "head",
    "head_aux",
    "markov",
]
Kind = Literal[
    "kv",
    "window",
    "index",
    "selection",
    "candidates",
    "lookup",
    "state",
    "conv",
    "tail",
    "hash",
    "feature",
    "full",
]
Format = Literal[
    "default", "c1", "c2", "index", "engram", "ple", "fp32", "activation", "compressed", "per_layer"
]
Record = dict[str, object]
T = TypeVar("T")


def _dimensions(*values: int, minimum: int = 1) -> None:
    if not all(type(v) is int and v >= minimum for v in values):
        raise ValueError(f"expected integer dimensions >= {minimum}, got {values}")


def _typed(values: tuple[object, ...], cls: type[object]) -> None:
    if type(values) is not tuple or not all(type(x) is cls for x in values):
        raise ValueError(f"expected an immutable tuple of {cls.__name__}")


@dataclass(frozen=True, slots=True)
class Matrix:
    role: Role
    rows: int
    cols: int
    copies: int = 1
    module: str = ""
    stream: Literal["all", "image", "text", "condition"] = "all"
    groups: int = 1
    native: Literal["inherit", "fp32"] = "inherit"

    def __post_init__(self) -> None:
        if self.role not in get_args(Role):
            raise ValueError(f"unknown matrix role {self.role}")
        _dimensions(self.rows, self.cols, self.copies, self.groups)
        if self.rows % self.groups or self.native not in ("inherit", "fp32"):
            raise ValueError("invalid projection groups or precision")
        if type(self.module) is not str or self.stream not in ("all", "image", "text", "condition"):
            raise ValueError("invalid projection module or stream")


@dataclass(frozen=True, slots=True)
class MLA:
    """The query up-map, KV expansion and output map vary with reassociation.

    The input graph retains Q_A, KV_A and any data-dependent gate projection.
    Absorption composes Q_B with the key map on the non-rotary channels.
    A gate between V_B and O prevents their offline composition.
    """

    heads: int
    nope: int
    rope: int
    value: int
    rank: int
    query: int
    gated: bool = False

    def __post_init__(self) -> None:
        _dimensions(self.heads, self.nope, self.value, self.rank, self.query)
        _dimensions(self.rope, minimum=0)
        if type(self.gated) is not bool:
            raise ValueError("expected a Boolean MLA gate")

    def pair_mac(self, absorbed: bool) -> int:
        return self.heads * (self.rope + (2 * self.rank if absorbed else self.nope + self.value))

    def matrices(self, hidden: int, absorbed: bool) -> tuple[Matrix, ...]:
        q = Matrix(
            "attention",
            self.heads * (self.rope + (self.rank if absorbed else self.nope)),
            self.query,
        )
        out = Matrix("output", hidden, self.heads * self.value)
        if not absorbed:
            return q, Matrix("expand", self.heads * (self.nope + self.value), self.rank), out
        if self.gated:
            return q, Matrix("value", self.heads * self.value, self.rank), out
        return q, Matrix("output", hidden, self.heads * self.rank)


@dataclass(frozen=True, slots=True)
class Edge:
    kind: Kind
    owner: int
    width: int  # elements per stored row
    mac: int = 0  # per selected row or recurrent update
    stride: int = 1  # tokens per completed row
    limit: int = 0  # row cap or lookups per query
    pool: int = 1
    tail: bool = False
    rows: int = 0  # fixed table height
    owners: tuple[int, ...] = ()  # admissible alternatives to owner
    format: Format = "default"
    block: int = 1  # rows in one candidate block

    groups: int = 1  # independently selected subsets of a KV bank
    lag: int = 0  # current, unfinished region belongs to the local attention path
    initial: int = 0
    local: int = 0
    retention: int = 0  # maximum causal history in tokens, independent of the shortlist

    def __post_init__(self) -> None:
        _typed(self.owners, int)
        _dimensions(self.width, self.stride, self.pool, self.block, self.groups)
        _dimensions(self.lag, self.initial, self.local, self.retention, minimum=0)
        if self.retention and (
            self.kind not in ("kv", "index") or self.kind == "kv" and self.stride != 1
        ):
            raise ValueError("bounded sparse history needs token KV or block indices")
        if self.lag and (self.lag != 1 or not self.tail and self.kind != "index"):
            raise ValueError("delayed selection requires a local tail")
        if (self.initial + self.local) * self.block > self.limit:
            raise ValueError("mandatory sparse blocks exceed the selection budget")
        _dimensions(self.owner, *self.owners, self.mac, self.limit, self.rows, minimum=0)
        if self.kind not in get_args(Kind) or self.format not in get_args(Format):
            raise ValueError("unknown edge kind or storage format")
        if type(self.tail) is not bool or len({self.owner, *self.owners}) != 1 + len(self.owners):
            raise ValueError("expected a Boolean tail and distinct sources")
        if (self.kind in {"lookup", "hash"}) != bool(self.rows) or (
            self.kind in {"window", "lookup", "hash"} and not self.limit
        ):
            raise ValueError("tables require rows and both windows and tables require a limit")
        if (
            self.limit % self.pool
            or (self.pool > 1 and (self.kind != "kv" or not self.limit))
            or (self.tail and self.pool == 1)
        ):
            raise ValueError("pooled selection requires a positive whole-pool KV budget")
        if self.block > 1 and (
            self.kind not in ("index", "kv") or not self.limit or self.limit % self.block
        ):
            raise ValueError("candidate reranking requires a whole-block index budget")
        if (self.format == "c1" and self.stride != 1) or (self.format == "c2" and self.stride != 2):
            raise ValueError("compressed cache format and stride disagree")
        required_kind = {
            "c1": "kv",
            "c2": "kv",
            "index": "index",
            "engram": "lookup",
            "ple": "lookup",
            "per_layer": "lookup",
            "compressed": "kv",
        }
        if self.kind != required_kind.get(self.format, self.kind):
            raise ValueError("storage format does not match the edge kind")

    def live_rows(self, length: int) -> int:
        rows = length // self.stride
        if self.kind == "window":
            return min(rows, self.limit)
        if self.retention:
            return min(rows, (self.retention + self.stride - 1) // self.stride)
        return rows


@dataclass(frozen=True, slots=True)
class Layer:
    tag: str
    matrices: tuple[Matrix, ...]
    edges: tuple[Edge, ...]
    experts: int = 0
    routed: int = 0
    routed_width: int = 0
    zero_experts: int = 0
    top_k: int = 0
    mla: MLA | None = None
    heads: int = 0
    kv_heads: int = 0
    routed_known: bool = True

    @property
    def routed_bounds(self) -> tuple[int, int]:
        """Distinct top-k choices among weighted and zero slots."""
        k = self.top_k or self.routed
        return max(0, k - self.zero_experts), min(k, self.experts)

    def __post_init__(self) -> None:
        if not isinstance(self.tag, str) or not self.tag:
            raise ValueError("expected a nonempty layer label")
        _typed(self.matrices, Matrix)
        _typed(self.edges, Edge)
        _dimensions(
            self.experts,
            self.routed,
            self.routed_width,
            self.zero_experts,
            self.top_k,
            self.heads,
            self.kv_heads,
            minimum=0,
        )
        if self.kv_heads and (not self.heads or self.heads % self.kv_heads):
            raise ValueError("query heads must form complete KV groups")
        if self.mla is not None and (
            not isinstance(self.mla, MLA)
            or self.heads not in (0, self.mla.heads)
            or self.kv_heads > 1
        ):
            raise ValueError("inconsistent MLA head geometry")
        if self.mla is not None and not any(
            e.kind == "kv" and e.width == self.mla.rank + self.mla.rope for e in self.edges
        ):
            raise ValueError("MLA requires a latent KV edge including the rotary suffix")
        if any(m.role == "expert" for m in self.matrices) != bool(self.experts):
            raise ValueError("expert matrices and nonzero expert slots must agree")
        if bool(self.experts) != bool(self.top_k or self.routed) or (
            self.zero_experts and not self.top_k
        ):
            raise ValueError("a routed layer requires a distinct top-k fanout")
        lo, hi = self.routed_bounds
        if (
            not lo <= self.routed <= hi
            or type(self.routed_known) is not bool
            or (not self.routed_known and self.routed != lo)
        ):
            raise ValueError(
                f"effective expert fanout outside {lo}..{hi} or missing its lower bound"
            )


@dataclass(frozen=True, slots=True)
class Iteration:
    image_tokens: int
    text_tokens: int
    steps: int
    branches: int
    patch_elements: int

    def __post_init__(self) -> None:
        _dimensions(self.image_tokens, self.steps, self.branches, self.patch_elements)
        _dimensions(self.text_tokens, minimum=0)


@dataclass(frozen=True, slots=True)
class Graph:
    hidden: int
    residual: int
    layers: tuple[Layer, ...]
    assumptions: tuple[str, ...] = ()
    mode: Literal["autoregressive", "bidirectional_iterative"] = "autoregressive"
    iteration: Iteration | None = None
    draft: Graph | None = None
    serial_draft: Graph | None = None
    prediction: Literal["none", "nextn", "dspark"] = "none"
    target_layer_ids: tuple[int, ...] = ()
    target_depth: int = 0
    block_size: int = 1
    identifier: str = ""
    native_dtype: str = ""
    residual_bytes: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("autoregressive", "bidirectional_iterative") or (
            (self.mode == "bidirectional_iterative") != isinstance(self.iteration, Iteration)
        ):
            raise ValueError("execution mode disagrees with iteration geometry")
        _typed(self.target_layer_ids, int)
        _dimensions(self.target_depth, *self.target_layer_ids, minimum=0)
        _dimensions(self.block_size)
        if self.prediction not in ("none", "nextn", "dspark") or self.residual_bytes not in (
            0,
            2,
            4,
        ):
            raise ValueError("invalid prediction or residual format")
        if (self.prediction != "none") != bool(self.target_layer_ids) or (
            tuple(sorted(set(self.target_layer_ids))) != self.target_layer_ids
            or any(i >= self.target_depth for i in self.target_layer_ids)
        ):
            raise ValueError("invalid target feature sources")
        for subgraph in (self.draft, self.serial_draft):
            if subgraph is not None and (
                not isinstance(subgraph, Graph)
                or self.prediction != "none"
                or self.iteration
                or subgraph.prediction == "none"
                or subgraph.target_depth != len(self.layers)
                or subgraph.hidden != self.hidden
            ):
                raise ValueError("incompatible draft and target geometry")
        if self.serial_draft and (
            self.serial_draft.prediction != "nextn"
            or not self.draft
            or self.draft.prediction != "dspark"
        ):
            raise ValueError("a serial alternative requires both NextN and DSpark geometry")
        _typed(self.layers, Layer)
        _typed(self.assumptions, str)
        _dimensions(self.hidden, self.residual, len(self.layers))
        if self.residual % self.hidden:
            raise ValueError("residual width must contain complete hidden streams")
        producers: dict[tuple[int, Kind], Edge] = {}
        for i, layer in enumerate(self.layers):
            seen: set[tuple[int, Kind]] = set()
            for edge in layer.edges:
                key = edge.owner, edge.kind
                if key in seen or (edge.owners and max(edge.owner, *edge.owners) >= i):
                    raise ValueError(f"duplicate or noncausal tensor {key} at layer {i}")
                seen.add(key)
                if edge.owner == i:
                    producers[key] = edge
                for owner in (edge.owner, *edge.owners):
                    src = producers.get((owner, edge.kind))
                    if src is None or (
                        src.width,
                        src.stride,
                        src.rows,
                        src.format,
                        src.retention,
                    ) != (
                        edge.width,
                        edge.stride,
                        edge.rows,
                        edge.format,
                        edge.retention,
                    ):
                        raise ValueError(
                            f"missing or incompatible {edge.kind} producer {owner} at layer {i}"
                        )
        if (
            any(not layer.routed_known for layer in self.layers)
            and "effective_routing" not in self.assumptions
        ):
            object.__setattr__(self, "assumptions", (*self.assumptions, "effective_routing"))

    @property
    def traits(self) -> frozenset[str]:
        roles = {m.role for layer in self.layers for m in layer.matrices}
        edges = [(i, e) for i, layer in enumerate(self.layers) for e in layer.edges]
        traits = {
            "moe": "expert" in roles,
            "shared": "shared" in roles,
            "mla": any(layer.mla is not None for layer in self.layers),
            "attention": "attention" in roles
            or any(e.kind in {"kv", "window", "state"} for _, e in edges),
            "output": "output" in roles or any(layer.mla is not None for layer in self.layers),
            "vocab": bool(roles & {"embedding", "head"}),
            "prepare": "prepare" in roles,
            "mhc": self.residual > self.hidden,
            "selector": any(
                e.kind == "selection" or (e.kind == "kv" and e.limit) for _, e in edges
            ),
            "kpool": any(e.pool > 1 for _, e in edges),
            "csa2": any(e.format in {"c1", "c2"} for _, e in edges),
            "draft_head": self.draft is not None,
            "draft_only": self.prediction != "none",
            "bidirectional": self.mode == "bidirectional_iterative",
            "cross_layer_sharing": any(i != e.owner for i, e in edges),
            "block_sparse": any(
                e.kind == "kv" and (e.block > 1 or e.groups > 1 or e.lag) for _, e in edges
            ),
            "hash_routing": any(e.kind == "hash" for _, e in edges),
            "weighted_compression": any(e.format == "compressed" for _, e in edges),
            "shared_expert": "shared" in roles,
            "lookup_table": any(e.kind == "lookup" for _, e in edges),
            "shared_kv": any(e.kind == "kv" and i != e.owner for i, e in edges),
            "shared_index": any(
                e.kind in {"index", "selection"} and i != e.owner for i, e in edges
            ),
        }
        traits["sparse"] = traits["selector"]
        traits["sparse_selector"] = traits["selector"]
        return (
            frozenset(k for k, v in traits.items() if v)
            | {e.kind for _, e in edges}
            | {e.format for _, e in edges if e.kind == "lookup" and e.format in {"engram", "ple"}}
        )

    def summary(self) -> Record:
        owners: dict[str, list[int]] = {}
        dependencies: Counter[str] = Counter()
        uncertain = []
        for i, layer in enumerate(self.layers):
            for edge in layer.edges:
                if i == edge.owner:
                    owners.setdefault(edge.kind, []).append(i)
                else:
                    dependencies[edge.kind] += 1
                if edge.owners:
                    uncertain.append(
                        {
                            "layer": i,
                            "kind": edge.kind,
                            "owner": edge.owner,
                            "alternatives": list(edge.owners),
                        }
                    )
        return {
            "identifier": self.identifier,
            "mode": self.mode,
            "patch_elements": self.iteration.patch_elements if self.iteration else 0,
            "prediction": self.prediction,
            "target_layer_ids": list(self.target_layer_ids),
            "block_size": self.block_size,
            "draft": self.draft.summary() if self.draft else None,
            "serial_draft": self.serial_draft.summary() if self.serial_draft else None,
            "native_dtype": self.native_dtype,
            "hidden": self.hidden,
            "residual": self.residual,
            "layers": dict(Counter(layer.tag for layer in self.layers)),
            "owners": {k: len(v) for k, v in owners.items()},
            "producer_layers": owners,
            "dependencies": dict(dependencies),
            "uncertain_layers": [
                i for i, layer in enumerate(self.layers) if any(e.owners for e in layer.edges)
            ],
            "uncertain_sources": uncertain,
            "routing_bounds": [
                {"layer": i, "range": list(layer.routed_bounds)}
                for i, layer in enumerate(self.layers)
                if not layer.routed_known
            ],
            "traits": sorted(self.traits),
            "assumptions": list(self.assumptions),
        }


def _object(value: object) -> Record:
    if not isinstance(value, dict) or not all(type(k) is str for k in value):
        raise ValueError("expected an object with string keys")
    return cast(Record, value)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected an array")
    return value


def _make(cls: Callable[..., T], obj: object) -> T:
    try:
        return cls(**_object(obj))
    except TypeError as exc:
        raise ValueError(f"invalid graph fields: {exc}") from exc


def _n(c: Record, *keys: str, default: int = 0) -> int:
    value = next((c[k] for k in keys if k in c), default)
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a natural number for {keys}")
    return value


def _inline(data: Record) -> Graph:
    layers = []
    for item in _array(data.get("layers")):
        obj = _object(item)
        matrices = tuple(_make(Matrix, x) for x in _array(obj.get("matrices", [])))
        edges = []
        for value in _array(obj.get("edges", [])):
            e = _object(value)
            edges.append(_make(Edge, e | {"owners": tuple(_array(e.get("owners", [])))}))
        args = {"tag": "anonymous", **obj, "matrices": matrices, "edges": tuple(edges)}
        if obj.get("mla") is not None:
            args["mla"] = _make(MLA, obj["mla"])
        if "routed" not in obj and "top_k" in obj:
            k, z = _n(obj, "top_k"), _n(obj, "zero_experts")
            lo, hi = max(0, k - z), min(k, _n(obj, "experts"))
            args.update(routed=lo, routed_known=lo == hi)
        layers.append(_make(Layer, args))
    return _make(
        Graph,
        {
            "residual": _n(data, "hidden"),
            **data,
            "layers": tuple(layers),
            "target_layer_ids": tuple(_array(data.get("target_layer_ids", []))),
            "iteration": _make(Iteration, data["iteration"])
            if data.get("iteration") is not None
            else None,
            "draft": _inline(_object(data["draft"])) if data.get("draft") is not None else None,
            "serial_draft": _inline(_object(data["serial_draft"]))
            if data.get("serial_draft") is not None
            else None,
            "assumptions": tuple(_array(data.get("assumptions", []))),
        },
    )


def _tables(c: Record) -> dict[int, Edge]:
    result = {}
    if "ngram_embedding" in c:
        # Consecutive odd offsets on a common base contribute heads² rows.
        ngram = _object(c["ngram_embedding"])
        heads = _n(ngram, "emb_split_num") * (_n(ngram, "emb_neighbor_num") - 1)
        _dimensions(heads)
        base = _n(ngram, "ngram_vocab_size_ratio") * _n(c, "vocab_size")
        result[0] = Edge(
            "lookup", 0, _n(c, "hidden_size") // heads, limit=heads, rows=heads * (base + heads)
        )
    for i, rows in zip(
        cast(list[int], c.get("engram_layer_ids", [])),
        cast(list[int], c.get("engram_num_embeddings", [])),
        strict=True,
    ):
        heads = (_n(c, "engram_max_ngram_size") - 1) * _n(c, "engram_n_heads")
        result[i] = Edge(
            "lookup", i, _n(c, "engram_head_dim"), limit=heads, rows=rows, format="engram"
        )
    # The PLE head vocabularies are consecutive primes, padded once per layer.
    prime = _n(c, "ngram_vocab_size_base")
    for number in cast(list[int], c.get("ple_layer_ids", [])):
        heads = (_n(c, "ngram_size") - 1) * _n(c, "heads_per_ngram")
        align = _n(c, "make_ngram_vocab_size_divisible_by", default=1)
        _dimensions(heads, align, prime)
        cols, rest = divmod(_n(c, "ple_embed_dim"), heads)
        if rest or prime < 2:
            raise ValueError("invalid PLE head geometry")
        total = 0
        for _ in range(heads):
            while any(prime % d == 0 for d in range(2, isqrt(prime) + 1)):
                prime += 1
            total += prime
            prime += 1
        i = number - 1  # PLE ids in the catalog are one-based
        result[i] = Edge(
            "lookup", i, cols, limit=heads, rows=(total + align - 1) // align * align, format="ple"
        )
    width = _n(c, "hidden_size_per_layer_input")
    if width:
        for i in range(_n(c, "num_hidden_layers", "num_layers")):
            if i in result:
                raise ValueError("conflicting auxiliary table declarations")
            result[i] = Edge(
                "lookup",
                i,
                width,
                limit=1,
                rows=_n(c, "vocab_size_per_layer_input"),
                format="per_layer",
            )
    return result


def _ids(value: object, depth: int, name: str) -> tuple[int, ...]:
    items = _array(value)
    if any(type(j) is not int or j < 0 or j >= depth for j in items) or len(set(items)) != len(
        items
    ):
        raise ValueError(f"invalid indices in {name}")
    return tuple(cast(list[int], items))


def _mask(value: object, depth: int, name: str) -> list[int]:
    items = _array(value)
    if len(items) != depth or any(type(j) not in (bool, int) or j not in (0, 1) for j in items):
        raise ValueError(f"invalid mask for {name}")
    return [int(cast(int, j)) for j in items]


def _schedule(c: Record, depth: int) -> Record:
    masks = []
    if "moe_layer_list" in c:
        masks.append(_ids(c["moe_layer_list"], depth, "moe_layer_list"))
    if "moe_layers_enum" in c:
        text = c["moe_layers_enum"]
        items = [int(s) for s in text.split(",")] if isinstance(text, str) else text
        masks.append(_ids(items, depth, "moe_layers_enum"))
    if isinstance(c.get("moe_layer_freq"), list):
        mask = _mask(c["moe_layer_freq"], depth, "moe_layer_freq")
        masks.append(tuple(i for i, x in enumerate(mask) if x))
    elif "moe_layer_freq" in c:
        _dimensions(_n(c, "moe_layer_freq"))
    for key, allowed in (
        ("mlp_layer_types", {"dense", "sparse"}),
        ("indexer_types", {"full", "shared"}),
    ):
        if key in c:
            seq = _array(c[key])
            if len(seq) != depth or any(not isinstance(x, str) or x not in allowed for x in seq):
                raise ValueError(f"invalid {key}")
            if key == "mlp_layer_types":
                masks.append(tuple(i for i, x in enumerate(seq) if x == "sparse"))
    if any(set(m) != set(masks[0]) for m in masks):
        raise ValueError("contradictory MoE layer schedules")
    if masks:
        return c | {
            "mlp_layer_types": ["sparse" if j in masks[0] else "dense" for j in range(depth)]
        }
    return c


def _ffn(
    c: Record, i: int, h: int, w: list[Matrix], active: int | None
) -> tuple[int, int, int, int, int, bool]:
    def gated(role: Role, width: int, mid: int) -> None:
        prefix = {"expert": "experts", "shared": "shared_experts", "linear": "mlp"}[role]
        w.extend(
            (
                Matrix(role, mid, width, 2, prefix + ".gate_proj"),
                Matrix(role, width, mid, 1, prefix + ".down_proj"),
            )
        )

    enabled = c.get("enable_moe_block", c.get("use_moe", True))
    if type(enabled) is not bool:
        raise ValueError("invalid enable_moe_block")
    experts = (
        _n(
            c,
            "n_routed_experts",
            "num_experts",
            "num_routed_experts",
            "num_local_experts",
            "moe_num_experts",
        )
        if enabled
        else 0
    )
    kinds = cast(list[str], c.get("mlp_layer_types", []))
    dense = i < _n(c, "first_k_dense_replace", "first_k_dense_layers")
    if kinds:
        dense = kinds[i] == "dense"
        if not dense and not experts:
            raise ValueError("sparse layer without experts")
    elif "moe_layer_freq" in c:
        dense |= bool(i % _n(c, "moe_layer_freq"))
    if not experts or dense or c.get("enable_moe_block"):
        gated("linear", h, _n(c, "dense_intermediate_size", "intermediate_size", "ffn_hidden_size"))
        if not experts or dense:
            return 0, 0, 0, 0, 0, True
    zeros = _n(c, "zero_expert_num")
    k = _n(c, "num_experts_per_tok", "num_experts_per_token", "top_k_experts", "moe_top_k", "top_k")
    mid = _n(c, "moe_intermediate_size", "intermediate_size")
    width = _n(c, "routed_expert_hidden_size", "latent_moe_hidden_size", default=h)
    gate_dtype: Literal["fp32", "inherit"] = "fp32" if c.get("need_fp32_gate") else "inherit"
    w.append(Matrix("router", experts + zeros, h, 1, "gate", native=gate_dtype))
    _dimensions(k)
    bias = c.get("scoring_func", c.get("moe_router_activation_func")) == "sigmoid" or c.get(
        "use_moe_router_bias"
    )
    if i >= _n(c, "num_hash_layers") and (bias or _n(c, "num_hash_layers")):
        w.append(Matrix("constant", 1, experts + zeros, 1, "moe.router_bias", native=gate_dtype))
    if width != h:
        w.extend(
            (
                Matrix("compress", width, h, 1, "routed_expert_down_proj"),
                Matrix("restore", h, width, 1, "routed_expert_up_proj"),
            )
        )
        if c.get("latent_moe_use_norm"):
            w.append(Matrix("constant", 1, width))
    gated("expert", width, mid)
    shared = _n(
        c,
        "shared_expert_intermediate_size",
        "shared_intermediate_size",
        "share_expert_dim",
        default=mid * _n(c, "n_shared_experts", "num_shared_experts"),
    )
    if shared:
        gated("shared", h, shared)
        if "shared_expert_intermediate_size" in c:
            w.append(Matrix("aux", 1, h))
    lo = max(0, k - zeros)
    return (
        experts,
        lo if active is None else active,
        width,
        zeros,
        k,
        active is not None or lo == min(k, experts),
    )


def _recurrent(
    c: Record, linear: Record, i: int, h: int, w: list[Matrix], e: list[Edge]
) -> tuple[str, int, int]:
    keys = _n(linear, "num_heads", "num_k_heads", default=_n(c, "linear_num_key_heads"))
    values = _n(linear, "num_v_heads", default=_n(c, "linear_num_value_heads", default=keys))
    k = _n(linear, "head_dim", "head_k_dim", default=_n(c, "linear_key_head_dim"))
    v = _n(linear, "head_v_dim", default=_n(c, "linear_value_head_dim", default=k))
    kernel = _n(
        linear,
        "short_conv_kernel_size",
        "conv_kernel_size",
        default=_n(c, "linear_conv_kernel_dim"),
    )
    channels, out = 2 * keys * k + values * v, values * v
    if linear:  # KDA, low-rank decay and optionally low-rank output gate
        w.extend(
            (
                Matrix("attention", keys * k, h, 1, "q_proj"),
                Matrix("attention", keys * k, h, 1, "k_proj"),
                Matrix("attention", out, h, 1, "v_proj"),
                Matrix("aux", values, h),
            )
        )
        copies = 1 if linear.get("use_full_rank_gate") else 2
        for name in ("f",) if copies == 1 else ("f", "g"):
            w.extend(
                (
                    Matrix("attention", k, h, 1, name + "_a_proj"),
                    Matrix("attention", out, k, 1, name + "_b_proj"),
                )
            )
        if copies == 1:
            w.append(Matrix("attention", out, h, 1, "g_proj"))
        bias = values + out
    else:  # GDN, fused QKVZ and beta/alpha projections
        w.extend(
            (
                Matrix("attention", channels + out, h, 1, "linear_attn.in_proj_qkvz"),
                Matrix("aux", 2 * values, h, 1, "linear_attn.in_proj_ba"),
            )
        )
        bias = 2 * values
    w.extend(
        (
            Matrix(
                "output", h, out, 1, "linear_attn.out_proj" if not linear else "self_attn.o_proj"
            ),
            Matrix("constant", 1, bias + v + channels * kernel),
        )
    )
    cells = values * k * v
    # Direct delta rule: read with k, apply the rank-one update, read with q.
    e.append(Edge("state", i, cells, mac=3 * cells, format="fp32"))
    e.append(Edge("conv", i, channels * (kernel - 1), mac=channels * kernel, format="activation"))
    return "kda" if linear else "gdn", values, keys


def _selection(c: Record, i: int, h: int, q: int, kv: Edge, w: list[Matrix], e: list[Edge]) -> None:
    """Keys, selected row IDs and candidate block IDs have independent writers."""
    d = _n(c, "index_head_dim", "indexer_head_dim")
    n = _n(c, "index_n_heads", "index_num_heads", "indexer_n_heads")
    schedule = cast(list[str], c.get("indexer_types", []))
    selection = _source(c, "index_source_layer_ids", i)
    alternatives: tuple[int, ...] = ()
    if schedule and schedule[i] == "shared":
        # A writer mask alone cannot establish which prior selector is read.
        writers = tuple(j for j in range(i) if schedule[j] == "full")
        if not writers:
            raise ValueError("a shared selector requires an earlier writer")
        selection, alternatives = writers[-1], writers[:-1]
    e.append(
        Edge(
            "selection", selection, kv.limit + (kv.pool - 1 if kv.tail else 0), owners=alternatives
        )
    )
    if i != selection:
        return
    cap, block = 0, 1
    if "candidate_source_layer_id" in c and i >= _n(c, "candidate_source_layer_id"):
        origin, blocks = _n(c, "candidate_source_layer_id"), _n(c, "candidate_topk_blocks")
        e.append(Edge("candidates", origin, blocks))
        if i > origin:
            block = _n(c, "candidate_block_size")
            cap = blocks * block
    e.append(
        Edge("index", kv.owner, d, d * n, kv.stride * kv.pool, cap, format="index", block=block)
    )
    fused = "indexer_kv_heads" in c
    if fused:
        w.append(
            Matrix("attention", d * (n + _n(c, "indexer_kv_heads")), h, 1, "indexer.index_qk_proj")
        )
    else:
        w.extend(
            (
                Matrix("attention", n * d, q, 1, "indexer.wq_b"),
                Matrix("aux", n, h, 1, "indexer.weights_proj"),
            )
        )
    if i == kv.owner:
        w.append(Matrix("constant", 1, 2 * d))
        if kv.pool > 1:
            # Gated KPool keeps two FP32 planes. A fused QK index pools
            # activation-precision keys without a second prepared projection.
            e.append(Edge("tail", i, 2 * kv.pool * d, format="activation" if fused else "fp32"))
        if kv.pool > 1 and not fused:
            w.extend((Matrix("prepare", d, h, 2), Matrix("constant", kv.pool, d)))
        elif not fused:
            w.append(
                Matrix(
                    "attention", d, kv.width if kv.format in {"c1", "c2"} else h, 1, "indexer.wk"
                )
            )


def _source(c: Record, name: str, i: int) -> int:
    candidates = [j for j in cast(list[int], c.get(name, [i])) if j <= i]
    if not candidates:
        raise ValueError(f"no producer at layer {i} for {name}")
    return max(candidates)


def _block_sparse(
    c: Record, i: int, h: int, kind: str, kv: Edge, w: list[Matrix], e: list[Edge]
) -> str:
    """Independent providers select whole regions. KV rows remain at token resolution."""
    if "sparse_attention_config" in c:
        s = _object(c["sparse_attention_config"])
        depth = _n(c, "num_hidden_layers", "num_layers")
        if not s.get("use_sparse_attention", True):
            return ""
        mask = _array(s.get("sparse_attention_freq", [1] * depth))
        disable = cast(list[int], s.get("sparse_disable_index_value", [0] * depth))
        if not mask[i]:
            return ""
        top, size = _n(s, "sparse_topk_blocks"), _n(s, "sparse_block_size")
        d, heads = _n(s, "sparse_index_dim"), _n(s, "sparse_num_index_heads")
        local, initial = _n(s, "sparse_local_block"), _n(s, "sparse_init_block")
        _dimensions(top, size, d, heads)
        if initial and kv.retention:
            raise ValueError("a permanent initial block conflicts with sliding eviction")
        width = heads * d
        w.extend(
            (
                Matrix("attention", width, h, 1, "index_q_proj"),
                Matrix("attention", width, h, 1, "index_k_proj"),
            )
        )
        if not disable[i]:
            w.append(Matrix("attention", width, h, 1, "index_v_proj"))
        e.extend(
            (
                replace(
                    kv, limit=top * size, block=size, groups=heads, initial=initial, local=local
                ),
                Edge(
                    "index",
                    i,
                    width * (2 - disable[i]),
                    width * (2 - disable[i]),
                    format="index",
                    retention=kv.retention,
                ),
                Edge("selection", i, top * heads),
            )
        )
        return "block_sparse"
    if "sparse_config" in c:
        s = _object(c["sparse_config"])
        if not s.get("enabled", True) or kind not in _array(
            s.get("apply_to_layer_types", ["full_attention"])
        ):
            return ""
        if s.get("compression_method") != "csa_block_compress":
            raise ValueError("unsupported sparse region compression")
        d, size, top = _n(s, "proxy_dim"), _n(s, "region_block_size"), _n(s, "topk")
        groups, heads, keys = (
            _n(s, "num_provider_groups"),
            _n(s, "sparse_indexer_num_heads"),
            _n(s, "sparse_indexer_num_k_heads"),
        )
        _dimensions(d, size, top, groups, heads, keys)
        if heads % groups or groups % keys:
            raise ValueError("region providers must group whole index heads")
        w.extend(
            (
                Matrix("attention", heads * d, h, 1, "sparse_indexer_q"),
                Matrix("attention", keys * d, h, 1, "sparse_indexer_k"),
                Matrix("attention", heads, h, 1, "sparse_indexer_w"),
                Matrix("attention", keys * d, h, 1, "sparse_indexer_z"),
                Matrix("constant", size, keys * d),
            )
        )
        e.extend(
            (
                replace(kv, limit=top * size, pool=size, tail=True, groups=groups, lag=1),
                Edge(
                    "index",
                    i,
                    d * keys,
                    d * heads,
                    size,
                    format="index",
                    lag=1,
                    retention=kv.retention,
                ),
                Edge("selection", i, groups * top),
                Edge("tail", i, 2 * size * keys * d, format="fp32"),
            )
        )
        return "region_sparse"
    return ""


def _compressor(w: list[Matrix], h: int, d: int, stride: int, overlap: bool, prefix: str) -> int:
    """Two weighted planes, positional bias and RMS scale; return FP32 ring width."""
    slots = 2 if overlap else 1
    width = d * slots
    w.extend(
        (
            Matrix("attention", width, h, 1, prefix + "wkv"),
            Matrix("attention", width, h, 1, prefix + "wgate"),
            Matrix("constant", stride, width, 1, prefix + "ape"),
            Matrix("constant", 1, d, 1, prefix + "norm"),
        )
    )
    return 2 * stride * slots * width


def _attention(
    c: Record, i: int, h: int, w: list[Matrix], e: list[Edge]
) -> tuple[str, int, int, MLA | None]:
    kinds = _array(c.get("layer_types", c.get("layer_attention_schedule", [])))
    kind = str(kinds[i]) if kinds else "full_attention"
    sliding = kind == "sliding_attention"
    heads = _n(
        c,
        "num_sliding_attention_heads" if sliding else "num_full_attention_heads",
        "num_attention_heads",
    )
    _dimensions(heads)
    rope = _n(c, "qk_rope_head_dim")
    q = _n(c, "q_lora_rank") if c.get("q_lora_rank") is not None else 0
    rank, out = _n(c, "kv_lora_rank"), _n(c, "o_lora_rank")
    ratios = cast(list[int], c.get("compress_ratios", []))
    ratio = ratios[i] if ratios else 1
    if q:
        w.extend((Matrix("attention", q, h, 1, "q_a_proj"), Matrix("constant", 1, q)))
    if rank:
        dim = _n(c, "qk_nope_head_dim") + rope
        value = _n(c, "v_head_dim", default=dim)
        if _n(c, "qk_head_dim", default=dim) != dim:
            raise ValueError("inconsistent MLA key width")
        mla = MLA(heads, dim - rope, rope, value, rank, q or h, bool(c.get("mla_use_output_gate")))
        width, groups = rank + rope, 1
        w.extend(
            (Matrix("attention", width, h, 1, "kv_a_proj_with_mqa"), Matrix("constant", 1, rank))
        )
        if mla.gated:
            w.append(Matrix("attention", heads * value, h, 1, "g_proj"))
    else:
        mla = None
        dim = _n(
            c,
            "head_dim_" + kind,
            "head_dim" if sliding else "global_head_dim",
            "head_dim",
            default=h // heads,
        )
        value = _n(c, "v_head_dim", default=dim)
        groups = _n(
            c,
            "num_attention_groups_" + kind,
            "num_key_value_heads" if sliding else "num_global_key_value_heads",
            "num_key_value_heads",
            "num_attention_groups",
            default=heads,
        )
        _dimensions(groups, dim, value)
        tied = not sliding and bool(c.get("attention_k_eq_v"))
        if tied and dim != value:
            raise ValueError("a tied K/V projection requires equal widths")
        width = dim if ratios else groups * (dim if tied else dim + value)
        if tied:
            rotary = _object(_object(c.get("rope_parameters", {})).get("full_attention", {}))
            fraction = rotary.get("partial_rotary_factor", 1)
            if type(fraction) not in (float, int) or not 0 <= cast(float, fraction) <= 1:
                raise ValueError("invalid rotary fraction")
            # Preserve raw V and only the independently rotated prefix of K.
            width += groups * ceil(dim * cast(float, fraction))
        gate = bool(
            c.get("output_gate_type")
            or c.get("attention_output_gate")
            or "linear_num_key_heads" in c
        )
        w.append(
            Matrix(
                "attention", heads * (dim + value * gate), q or h, 1, "q_b_proj" if q else "q_proj"
            )
        )
        if c.get("use_head_wise_attn_gate"):
            w.append(Matrix("attention", heads, h, 1, "g_proj"))
        if not ratios:
            w.append(Matrix("attention", groups * dim, h, 1, "k_proj"))
            if not tied:
                w.append(Matrix("attention", groups * value, h, 1, "v_proj"))
        else:
            w.append(Matrix("attention", width, h, 1, "kv_a_proj_with_mqa"))
        if c.get("qkv_bias") or c.get("attention_bias"):
            w.append(Matrix("constant", 1, heads * dim + width))
        if out:
            partitions = _n(c, "o_groups")
            if not partitions or heads % partitions:
                raise ValueError("output groups must divide the query heads")
            w.extend(
                (
                    Matrix(
                        "output",
                        out * partitions,
                        heads * value // partitions,
                        1,
                        "wo_a",
                        groups=partitions,
                    ),
                    Matrix("output", h, out * partitions, 1, "o_proj"),
                )
            )
        else:
            w.append(Matrix("output", h, heads * value, 1, "o_proj"))
        if ratios:
            w.append(Matrix("constant", 1, width))
        elif c.get("use_qk_norm") or "linear_num_key_heads" in c:
            w.append(
                Matrix(
                    "constant",
                    1,
                    (heads + groups) * dim if c.get("qk_norm_type") == "per_head" else 2 * dim,
                )
            )
    cost = heads * (dim + value)
    if sliding and not ratios and ("sparse_config" in c or "sparse_attention_config" in c):
        window = _n(c, "sliding_window")
        _dimensions(window)
        sliding_bank = Edge("kv", i, width, cost, retention=window)
        if sparse := _block_sparse(c, i, h, kind, sliding_bank, w, e):
            return sparse, heads, groups, mla
    if ratios or sliding:
        e.append(Edge("window", i, width, cost, limit=_n(c, "sliding_window")))
        if not ratio or sliding:
            return "swa", heads, groups, mla
    owner = _source(c, "kv_source_layer_ids", i)
    fmt: Format = "default"
    if ratio > 2:
        # Weighted compression uses the indexer stride for overlap
        # and index selection. Higher-stride banks are scanned in full.
        selective = ratio == _n(c, "index_compress_ratio", default=4)
        top = _n(c, "index_topk") if selective else 0
        ring = 0
        if i == owner:
            ring = _compressor(w, h, width, ratio, selective, "compressor.")
        e.append(Edge("kv", owner, width, cost, ratio, top, format="compressed"))
        if top:
            d, n = _n(c, "index_head_dim"), _n(c, "index_n_heads")
            _dimensions(d, n)
            w.extend(
                (
                    Matrix("attention", n * d, q or h, 1, "indexer.wq_b"),
                    Matrix("aux", n, h, 1, "indexer.weights_proj"),
                )
            )
            if i == owner:
                ring += _compressor(w, h, d, ratio, True, "indexer.compressor.")
            e.extend(
                (Edge("index", owner, d, d * n, ratio, format="index"), Edge("selection", i, top))
            )
        if ring:
            e.append(Edge("conv", i, ring, format="fp32"))
        return f"weighted_c{ratio}", heads, groups, mla
    if ratios:
        fmt = "c2" if ratio == 2 else "c1"
        if i == owner:
            # Gated C2 uses a 32-slot ring of key and gate planes. C1 has
            # only a current slot. Each producer owns its compressor once.
            w.extend(
                (
                    Matrix("attention", width, h, ratio),
                    Matrix("constant", 1, width * (3 if ratio == 2 else 1)),
                )
            )
            e.append(Edge("conv", i, 2 * width * (32 if ratio == 2 else 1), format="fp32"))
    k = _n(c, "index_topk", "indexer_budget")
    pool = (
        _n(c, "index_kpool", "indexer_compress_ratio", default=1)
        if c.get("index_kpool_compress", True)
        else 1
    )
    tail = pool > 1 and bool(c.get("index_kpool_always_select_tail", True))
    kv = Edge("kv", owner, width, cost, ratio, k, pool, tail, format=fmt)
    if sparse := _block_sparse(c, i, h, kind, kv, w, e):
        return sparse, heads, groups, mla
    e.append(kv)
    if k:
        _selection(c, i, h, q or h, kv, w, e)
    if ratios:
        tag = f"csa2_c{ratio}"
    elif rank:
        tag = "dsa" if k else "mla"
    else:
        tag = "indexed_gqa" if k else "gqa"
    return tag, heads, groups, mla


def _residual(c: Record, h: int, residual: int, w: list[Matrix], final: bool) -> None:
    streams, low = residual // h, _n(c, "hc_lowrank")
    if low:
        w.extend(
            (
                Matrix("aux", low + streams, residual, 2),
                Matrix("aux", residual, low, 2),
                Matrix("constant", 1, 2 * residual),
            )
        )
        if final:
            w.extend(
                (
                    Matrix("head_aux", low, residual),
                    Matrix("head_aux", residual, low),
                    Matrix("constant", 1, residual),
                )
            )
        return
    w.append(Matrix("constant", 1, h * (2 + int(final))))
    if streams > 1:
        mixing = streams * (streams + 2)
        w.extend((Matrix("aux", mixing, residual, 2), Matrix("constant", 1, 2 * (mixing + 3))))
    if c.get("attn_res_block_size"):
        w.extend((Matrix("aux", 1, h, 2), Matrix("constant", 1, 2 * h)))
        if final:
            w.extend((Matrix("head_aux", 1, h), Matrix("constant", 1, h)))


def _lookup(c: Record, table: Edge, h: int, residual: int, w: list[Matrix], e: list[Edge]) -> None:
    e.append(table)
    if table.format == "per_layer":
        w.extend(
            (
                Matrix("linear", table.width, h, 2, "layer_input_gate"),
                Matrix("linear", h, table.width, 1, "layer_input_proj"),
            )
        )
        return
    if table.format == "default":
        w.append(Matrix("linear", table.width, h, table.limit))
        return
    if table.format == "engram":
        w.append(Matrix("linear", residual + h, table.limit * table.width, 1, "engram.wkv"))
        w.append(Matrix("aux", residual // h, h, 2))
        return
    w.extend(
        (
            Matrix("linear", residual, table.limit * table.width, 1, "ple.key_proj"),
            Matrix("linear", h, table.limit * table.width, 1, "ple.value_proj"),
        )
    )
    kernel = _n(c, "ple_conv_kernel_size")
    w.append(Matrix("constant", 1, residual * (3 + kernel)))
    # PLE is dilated by ngram_size. Combine the device-local convolution
    # histories in one state at a layer that also has a recurrent block.
    width = residual * (kernel - 1) * _n(c, "ngram_size")
    mac = residual * kernel
    for x in tuple(e):
        if x.kind == "conv" and x.format == "activation":
            width += x.width
            mac += x.mac
            e.remove(x)
    e.append(Edge("conv", table.owner, width, mac=mac, format="activation"))


def _dit(c: Record) -> Graph:
    d = _object(c.get("dit_config"))
    if c.get("attention_type") != "dit_full_attention":
        raise ValueError("expected full bidirectional attention")
    h, heads, dim = _n(c, "hidden_size"), _n(c, "num_attention_heads"), _n(c, "head_dim")
    a, b = _n(c, "double_stream_layers"), _n(c, "single_stream_layers")
    mid = _n(c, "ffn_hidden_size", "intermediate_size")
    _dimensions(h, heads, dim, mid, a + b)
    if (
        a + b != _n(c, "num_layers", "num_hidden_layers")
        or h != heads * dim
        or _n(c, "num_key_value_heads", default=heads) != heads
    ):
        raise ValueError("inconsistent DiT depth or full-attention geometry")
    patch = _array(d.get("patch_size"))
    if len(patch) != 3 or any(type(n) is not int or n <= 0 for n in patch):
        raise ValueError("expected a positive 3D patch")
    t, y, x = cast(list[int], patch)
    spatial, temporal = _n(d, "vae_spatial_stride"), _n(d, "vae_temporal_stride")
    _dimensions(spatial, temporal, heads, dim)
    frames = (_n(d, "video_frames") - 1) // temporal + 1
    height, width = _n(d, "video_height"), _n(d, "video_width")
    if frames % t or height % (spatial * y) or width % (spatial * x):
        raise ValueError("nonintegral DiT patch grid")
    video = frames // t * (height // (spatial * y)) * (width // (spatial * x))
    patch_elements = t * y * x * _n(d, "latent_channels")
    loop = Iteration(
        video,
        _n(d, "text_sequence_len"),
        _n(d, "infer_steps"),
        _n(d, "cfg_branches", default=1),
        patch_elements,
    )
    layers = []
    for i in range(a + b):
        streams: tuple[Literal["all", "image", "text"], ...] = (
            ("image", "text") if i < a else ("all",)
        )
        matrices: list[Matrix] = []
        if i == 0:
            matrices.append(Matrix("attention", h, patch_elements, 1, "patch_embed", "image"))
        for stream in streams:
            matrices.extend(
                (
                    Matrix("attention", h, h, 3, "qkv", stream),
                    Matrix("output", h, h, 1, "o_proj", stream),
                    Matrix("linear", mid, h, 1, "mlp.up_proj", stream),
                    Matrix("linear", h, mid, 1, "mlp.down_proj", stream),
                    Matrix("aux", h * (6 if i < a else 3), h, 1, "modulation", "condition"),
                )
            )
        if i == a + b - 1:
            matrices.append(Matrix("linear", patch_elements, h, 1, "patch_out", "image"))
        layers.append(
            Layer(
                "double_stream" if i < a else "single_stream",
                tuple(matrices),
                (Edge("full", i, 2 * h, 2 * h, format="activation"),),
                heads=heads,
                kv_heads=heads,
            )
        )
    return Graph(h, h, tuple(layers), mode="bidirectional_iterative", iteration=loop)


def _prediction(c: Record, depth: int, active: int | None) -> Graph | None:
    n = _n(
        c,
        "num_nextn_predict_layers",
        "num_mtp_layers",
        "mtp_num_hidden_layers",
        "mtp_transformer_layers",
    )
    spec = _object(c.get("dspark_config", {}))
    if not n and not spec and "dspark_target_layer_ids" not in c:
        return None
    mtp = _object(c.get("mtp", {}))
    spark = c | spec
    parallel = "dspark_target_layer_ids" in spark
    ids = _ids(spark.get("dspark_target_layer_ids", [depth - 1]), depth, "dspark_target_layer_ids")
    ratios = _array(c.get("compress_ratios", []))[depth:]
    if parallel:
        n = _n(spec, "num_hidden_layers", default=len(ratios) or n)
        if not n or not ids or not _n(spark, "dspark_block_size"):
            raise ValueError("incomplete DSpark prediction stack")
    elif "mtp_transformer_layers" in c:
        n *= _n(c, "num_mtp_modules", default=1)
    kinds = _array(c.get("layer_types", c.get("layer_attention_schedule", [])))[depth:] or _array(
        mtp.get("layer_types", [])
    )
    # Draft blocks have their own schedules. In particular a recurrent last
    # target layer does not imply a recurrent prediction head.
    skip = {
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "indexer_types",
        "num_hash_layers",
        "candidate_source_layer_id",
        "moe_layer_freq",
        "mlp_layer_types",
        "linear_attn_config",
        "linear_attention_config",
        "layer_attention_schedule",
        "full_attention_interval",
        "dual_sublayers_per_block",
        "first_k_dense_replace",
        "first_k_dense_layers",
        "dspark_config",
        "engram_layer_ids",
        "engram_num_embeddings",
        "ple_layer_ids",
        "ngram_embedding",
        "hidden_size_per_layer_input",
        "sparse_attention_config",
        "sparse_config",
        "tie_word_embeddings",
        "moe_layer_list",
        "moe_layers_enum",
        "layer_types",
        "compress_ratios",
    }
    cfg = {k: v for k, v in c.items() if k not in skip}
    cfg["num_hidden_layers"] = n
    if ratios:
        cfg["compress_ratios"] = ratios[:n]
    if kinds:
        cfg["layer_types"] = kinds[:n]
    if "moe_layer_list" in c or "moe_layers_enum" in c:
        cfg["enable_moe_block"] = False
    if "dspark_n_routed_experts" in spark:
        cfg["n_routed_experts"] = _n(spark, "dspark_n_routed_experts")
        cfg["num_experts_per_tok"] = _n(spark, "dspark_num_experts_per_tok")
    if spec:
        cfg.update(
            layer_types=["sliding_attention"] * n,
            sliding_window=_n(spec, "sliding_window"),
            dense_intermediate_size=_n(spec, "dspark_ffn_hidden_size"),
            enable_moe_block=False,
        )
    cfg.update(
        block_size=_n(spark, "dspark_block_size") if parallel else 1,
        target_layer_ids=list(ids),
        target_num_hidden_layers=depth,
        markov_rank=_n(spark, "dspark_markov_rank") if parallel else 0,
        enable_confidence_head=parallel,
        confidence_head_with_markov=parallel,
    )
    return _catalog(
        cfg,
        active if cfg.get("enable_moe_block", True) else None,
        prediction="dspark" if parallel else "nextn",
    )


def _catalog(
    c: Record, active: int | None, *, prediction: Literal["none", "dspark", "nextn"] = "none"
) -> Graph:
    if "dit_config" in c or c.get("attention_type") == "dit_full_attention":
        if active is not None:
            raise ValueError("DiT has no routed experts")
        return _dit(c)
    if "sparse_attention_config" in c and "sparse_config" in c:
        raise ValueError("conflicting sparse attention schemes")
    for key in ("use_head_wise_attn_gate", "enable_moe_block", "attention_k_eq_v"):
        if key in c and type(c[key]) is not bool:
            raise ValueError(f"expected Boolean {key}")
    if "dspark_block_size" in c:
        _dimensions(_n(c, "dspark_block_size"))
    if "dflash_config" in c or "target_layer_ids" in c and prediction == "none":
        prediction = "dspark"
        flash = _object(c.get("dflash_config", {}))
        if (
            "target_layer_ids" in c
            and "target_layer_ids" in flash
            and c["target_layer_ids"] != flash["target_layer_ids"]
        ):
            raise ValueError("conflicting target layer IDs")
        c = c | {"target_layer_ids": flash.get("target_layer_ids", c.get("target_layer_ids"))}
    is_draft = prediction != "none"
    h, vocab = _n(c, "hidden_size"), _n(c, "vocab_size")
    depth = _n(c, "num_hidden_layers", "num_layers")
    _dimensions(h, vocab, depth, _n(c, "num_attention_heads"))
    if is_draft:
        if _n(c, "target_hidden_size", default=h) != h:
            raise ValueError("target and feature projection width disagree")
        vocab = _n(c, "draft_vocab_size", default=vocab)
    extent = _n(c, "target_num_hidden_layers", "num_target_layers") if is_draft else 0
    ids = _ids(c.get("target_layer_ids", []), extent, "target_layer_ids") if is_draft else ()
    if (
        is_draft
        and "target_num_hidden_layers" in c
        and _n(c, "num_target_layers", default=len(ids)) not in (len(ids), extent)
    ):
        raise ValueError("target feature count disagrees with source list")
    if "sparse_attention_config" in c:
        sparse = _object(c["sparse_attention_config"])
        if type(sparse.get("use_sparse_attention", True)) is not bool:
            raise ValueError("expected Boolean use_sparse_attention")
        if sparse.get("use_sparse_attention", True):
            for name in ("sparse_attention_freq", "sparse_disable_index_value"):
                if name in sparse:
                    _mask(sparse[name], depth, name)
            _dimensions(
                *(
                    _n(sparse, k)
                    for k in (
                        "sparse_topk_blocks",
                        "sparse_block_size",
                        "sparse_index_dim",
                        "sparse_num_index_heads",
                    )
                )
            )
            if _n(sparse, "sparse_init_block") + _n(sparse, "sparse_local_block") > _n(
                sparse, "sparse_topk_blocks"
            ):
                raise ValueError("invalid sparse attention block budget")
    if "sparse_config" in c:
        sparse = _object(c["sparse_config"])
        if type(sparse.get("enabled", True)) is not bool:
            raise ValueError("expected Boolean sparse_config.enabled")
        if sparse.get("enabled", True):
            apply = _array(sparse.get("apply_to_layer_types", ["full_attention"]))
            if (
                not apply
                or any(v not in ("full_attention", "sliding_attention") for v in apply)
                or len(set(apply)) != len(apply)
            ):
                raise ValueError("invalid sparse apply_to_layer_types")
    if _n(c, "num_hash_layers") > depth:
        raise ValueError("too many hash layers")
    for key in ("kv_source_layer_ids", "index_source_layer_ids"):
        if key in c:
            _ids(c[key], depth, key)
    ratios = _array(c.get("compress_ratios", []))
    if "compress_ratios" in c:
        extra = _n(c, "num_nextn_predict_layers")
        if "dspark_target_layer_ids" in c:
            extra = len(_array(c["dspark_target_layer_ids"]))
        if len(ratios) not in (depth, depth + extra) or any(
            type(r) is not int or r < 0 for r in ratios
        ):
            raise ValueError("invalid compression schedule")
    residual = h * _n(c, "hc_mult", "hc_count", default=1)
    tables = _tables(c)
    linear = _object(c.get("linear_attn_config", c.get("linear_attention_config", {})))
    kinds = cast(list[str], c.get("layer_types", c.get("layer_attention_schedule", [])))
    if "layer_types" in c or "layer_attention_schedule" in c:
        extra = _n(c, "num_nextn_predict_layers")
        if (
            not isinstance(kinds, list)
            or len(kinds) not in {depth, depth + extra}
            or any(
                t
                not in (
                    "linear_attention",
                    "kda",
                    "mla",
                    "deepseek_sparse_attention",
                    "sliding_attention",
                    "full_attention",
                )
                for t in kinds
            )
        ):
            raise ValueError("invalid attention schedule")
    interval = _n(c, "full_attention_interval")
    dsa = _object(c.get("dsa_config", {}))
    recurrent = {i for i, kind in enumerate(kinds) if kind in {"linear_attention", "kda"}}
    if "kda_layers" in linear:
        if "full_attn_layers" not in linear:
            raise ValueError("missing complement of KDA schedule")
        # KDA schedules are both zero- and one-based in the catalog. The two
        # complementary lists uniquely determine the common origin.
        kda = set(_ids(linear["kda_layers"], depth + 1, "kda_layers"))
        full = set(_ids(linear["full_attn_layers"], depth + 1, "full_attn_layers"))
        base = min(kda | full)
        if base not in {0, 1} or kda & full or kda | full != set(range(base, depth + base)):
            raise ValueError("incomplete KDA / full-attention partition")
        if kinds and recurrent != {i - base for i in kda}:
            raise ValueError("inconsistent KDA schedule")
        recurrent = {i - base for i in kda}
        if dsa and set(_ids(dsa.get("dsa_layers"), depth + 1, "dsa_layers")) != full:
            raise ValueError("supply an explicit graph for a partial DSA schedule")
        c = c | dsa
    elif not kinds and interval:
        recurrent = {i for i in range(depth) if (i + 1) % interval}
    assumptions = []
    if c.get("tie_word_embeddings"):
        assumptions.append("replicated_tied_embeddings")
    if _n(c, "indexer_compress_ratio", default=1) > 1 and "index_kpool_always_select_tail" not in c:
        assumptions.append("include_pool_tail")
    if c.get("dual_sublayers_per_block"):
        depth *= 2
        c = c | {
            "mlp_layer_types": ["sparse", "dense"] * (depth // 2),
            "shared_intermediate_size": _n(c, "ffn_hidden_size"),
        }
        assumptions.append("dual_sublayer_shortcut_schedule")
    c = _schedule(c, depth)
    if any(j < 0 or j >= depth for j in tables):
        raise ValueError("lookup layer outside the model body")
    layers = []
    for i in range(depth):
        w: list[Matrix] = []
        e: list[Edge] = []
        if i == 0 and prediction != "nextn":
            w.append(Matrix("embedding", _n(c, "vocab_size"), h, 1, "embed_tokens"))
        if prediction == "nextn" or i == 0 and is_draft:
            if prediction == "nextn" and c.get("mtp_use_dedicated_embeddings"):
                w.append(Matrix("embedding", vocab, h, 1, "embed_tokens"))
            if prediction == "nextn" and _object(c.get("mtp", {})).get("hybrid"):
                w.extend(
                    (
                        Matrix("attention", h, h, 1, "mtp.fc_embedding"),
                        Matrix("attention", h, h, 1, "mtp.fc_hidden"),
                    )
                )
            else:
                w.append(
                    Matrix(
                        "attention",
                        h,
                        h * (len(ids) if prediction == "dspark" else 2),
                        1,
                        "main_proj" if prediction == "dspark" else "mtp.fc",
                    )
                )
            w.append(Matrix("constant", 1, h * (len(ids) + 1)))
        if i in recurrent:
            tag, heads, groups = _recurrent(c, linear, i, h, w, e)
            mla = None
        else:
            tag, heads, groups, mla = _attention(c, i, h, w, e)
        if i in tables:
            _lookup(c, tables[i], h, residual, w, e)
        experts, routed, width, zeros, k, known = _ffn(c, i, h, w, active)
        if i < _n(c, "num_hash_layers"):
            if not experts:
                raise ValueError("a hash layer requires a routed expert bank")
            e.append(Edge("hash", i, k, limit=1, rows=vocab, format="fp32"))
        _residual(c, h, residual, w, i == depth - 1)
        if i == depth - 1 or prediction == "nextn":
            w.append(Matrix("head", vocab, h, 1, "lm_head"))
            if is_draft:
                rank = _n(c, "markov_rank")
                if rank:
                    w.extend(
                        (
                            Matrix("embedding", vocab, rank, 1, "markov_w1"),
                            Matrix("markov", vocab, rank, 1, "markov_w2"),
                        )
                    )
                if c.get("enable_confidence_head"):
                    w.append(
                        Matrix(
                            "head_aux",
                            1,
                            h + (rank if c.get("confidence_head_with_markov") else 0),
                            1,
                            "confidence",
                        )
                    )
        layers.append(
            Layer(
                tag, tuple(w), tuple(e), experts, routed, width, zeros, k, mla, heads, groups, known
            )
        )
    if active is not None and not any(layer.experts for layer in layers):
        raise ValueError("an effective routing count requires an expert bank")
    draft = None if is_draft else _prediction(c, depth, active)
    serial = None
    if draft and draft.prediction == "dspark" and _n(c, "num_nextn_predict_layers"):
        # Some weight inventories ship only the serial head even when the
        # architecture declares both types of predictor.
        serial = _prediction(
            {k: v for k, v in c.items() if not k.startswith("dspark_")}, depth, active
        )
    return Graph(
        h,
        residual,
        tuple(layers),
        tuple(assumptions),
        draft=draft,
        serial_draft=serial,
        prediction=prediction,
        target_layer_ids=ids,
        target_depth=extent,
        block_size=_n(c, "block_size") if is_draft else 1,
        residual_bytes=4 if c.get("fp32_residual_connection") else 0,
    )


def _dtype(cfg: Record, data: Record) -> str:
    dtype = (
        cfg.get("dtype")
        or cfg.get("torch_dtype")
        or data.get("dtype")
        or data.get("torch_dtype")
        or cfg.get("weight_dtype")
        or ""
    )
    if not isinstance(dtype, str):
        raise ValueError("expected a floating point dtype name")
    return dtype


def read_graph(model: str | Record | Graph) -> Graph:
    """Parse an anonymous graph, a catalog stem, or {catalog, routed}."""
    if isinstance(model, Graph):
        return model
    active = None
    draft = None
    if isinstance(model, dict):
        if "catalog" not in model:
            if "hidden_size" in model or "text_config" in model:
                cfg = _object(model.get("text_config", model))
                return replace(_catalog(cfg, None), native_dtype=_dtype(cfg, model))
            return _inline(model)
        if "draft" in model:
            if not isinstance(model["draft"], str):
                raise ValueError("draft requires a catalog identifier")
            draft = read_graph(model["draft"])
        if model.keys() - {"catalog", "routed", "draft"}:
            raise ValueError("expected catalog and optional effective fanout")
        active = _n(model, "routed") if "routed" in model else None
        name = model["catalog"]
    else:
        name = model
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("expected a catalog identifier")
    root = Path(__file__).resolve().parents[1] / "sim" / "_data" / "model_configs"
    path = (root / (name + ".json")).resolve()
    if path.parent != root or not path.is_file():
        raise ValueError(f"unknown catalog identifier {name}")
    data = _object(json.loads(path.read_text(encoding="utf-8")))
    cfg = _object(data.get("text_config", data))
    g = _catalog(cfg, active)
    if draft and not g.draft:
        # Some targets publish a contract for a separate predictor but no
        # predictor tensors. A block length alone never creates a native head.
        kind = cfg.get("dspark_attention_kind")
        if _n(cfg, "dspark_block_size", default=draft.block_size) != draft.block_size or (
            kind is not None and any(layer.tag != kind for layer in draft.layers)
        ):
            raise ValueError("draft violates the declared target attention or block size")
    return replace(
        g,
        identifier=name,
        native_dtype=_dtype(cfg, data),
        draft=draft or g.draft,
        serial_draft=None if draft else g.serial_draft,
    )
