# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tensor formats bound to semantic projections, independent of engine versions."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Literal, TypedDict, cast

from .graph import Graph, Layer, Matrix, Record, _array, _object
from .hardware import MODES, Compute, Hardware


def ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True, slots=True)
class Packing:
    bits: int
    group_size: int = 0
    scale_bits: int = 0
    zero_bits: int = 0
    alignment_bytes: int = 1
    group_rows: int = 1
    compute_mode: Compute | Literal["auto", "fp8"] = "auto"
    nz: bool = False
    auxiliary_row_bits: int = 0
    auxiliary_bytes: int = 0

    @property
    def mode(self) -> Compute:
        if self.compute_mode == "auto":
            return "int8" if self.bits == 8 else "fp32" if self.bits == 32 else "bf16"
        if self.compute_mode == "fp8":
            return "fp8_e4m3"
        return self.compute_mode

    @property
    def c0(self) -> int:
        return 256 // self.bits if self.nz else 1

    @classmethod
    def named(cls, name: str) -> Packing:
        """Unpadded scale layouts. For device row padding pass an explicit record."""
        formats = {
            "BF16": cls(16),
            "W8": cls(8, 128, 16),
            "W4": cls(4, 128, 16),
            "FP8": cls(8, 128, 32, compute_mode="fp8_e4m3"),
            "MXFP4": cls(4, 32, 8, compute_mode="mxfp4"),
            "MXFP8": cls(8, 32, 8, compute_mode="mxfp8"),
            "FP16": cls(16, compute_mode="fp16"),
            "FP32": cls(32, compute_mode="fp32"),
            "HF32": cls(32, compute_mode="hf32"),
            "INT4": cls(4, compute_mode="int4"),
            "INT8": cls(8, compute_mode="int8"),
            "W4A16": cls(4, 128, 16, compute_mode="bf16"),
            "W4A8_DYNAMIC": cls(4, 128, 16, compute_mode="int8"),
            "W8A8_DYNAMIC": cls(8, auxiliary_row_bits=16, compute_mode="int8"),
            "FP8_BF16": cls(8, 128, 32, compute_mode="bf16"),
            "MXFP4_BF16": cls(4, 32, 8, compute_mode="bf16"),
        }
        if name not in formats:
            raise ValueError(f"unknown packing {name!r}")
        return formats[name]

    def __post_init__(self) -> None:
        if (
            self.mode not in MODES
            or self.group_rows < 1
            or min(self.auxiliary_bytes, self.auxiliary_row_bits) < 0
        ):
            raise ValueError("invalid scale plane or Cube mode")
        if self.nz and (self.bits <= 0 or 256 % self.bits):
            raise ValueError("NZ requires a whole 32-byte storage group")
        if self.bits not in (2, 3, 4, 6, 8, 16, 32) or self.alignment_bytes < 1:
            raise ValueError("invalid bit width or row alignment")
        if min(self.group_size, self.scale_bits, self.zero_bits) < 0 or (
            not self.group_size and (self.scale_bits or self.zero_bits)
        ):
            raise ValueError("scale and zero planes require a positive group_size")

    def repack(self, bits: int) -> Packing:
        """A storage-only experiment keeps the original issue mode explicit."""
        return replace(self, bits=bits, compute_mode=self.mode) if bits else self

    def storage(self, rows: int, cols: int, copies: int = 1) -> int:
        """The last group belongs to its row. Each packed plane starts on a byte."""
        if self.nz:
            rows = ceil(rows, self.c0) * self.c0
            cols = ceil(cols, 16) * 16
        groups = ceil(cols, self.group_size) if self.group_size else 0
        planes = ceil(groups * self.scale_bits, 8) + ceil(groups * self.zero_bits, 8)
        row = ceil(cols * self.bits, 8)
        if self.group_rows == 1:
            row += planes
            planes = 0
        align = self.alignment_bytes
        return copies * (
            rows * ceil(row, align) * align
            + ceil(rows, self.group_rows) * planes
            + ceil(rows * self.auxiliary_row_bits, 8)
            + self.auxiliary_bytes
        )


@dataclass(frozen=True, slots=True)
class Precision:
    linear: Packing = Packing(16)
    expert: Packing = Packing(16)
    lookup: Packing = Packing(16)
    kv: Packing = Packing(16)
    index: Packing = Packing(8)
    c1: Packing = Packing(8)
    c2: Packing = Packing(16)
    activation_bytes: int = 2
    layout: Literal["ND", "NZ"] = "ND"
    execution: Literal["native", "weight_only"] = "native"

    def __post_init__(self) -> None:
        if self.layout not in ("ND", "NZ") or self.execution not in ("native", "weight_only"):
            raise ValueError("unknown weight layout or execution path")
        for bank in (self.kv, self.index, self.c1, self.c2):
            if bank.nz or bank.group_rows != 1 or bank.auxiliary_bytes or bank.auxiliary_row_bits:
                raise ValueError(
                    "cache rows require independent row packing and explicit cache scale planes"
                )
        if self.activation_bytes not in (1, 2, 4):
            raise ValueError("activation_bytes must be 1, 2 or 4")


STANDARD = ("BF16", "W8A8_DYNAMIC", "W4A8_DYNAMIC", "W4A16", "FP8_MXFP4")
_BITS = {"fp8_e8m0": 8, "int8": 8, "fp16": 16, "bf16": 16, "fp32": 32}
_TAGS = {
    "FLOAT",
    "INT8_SYM",
    "W8A8_DYNAMIC",
    "W8A8",
    "W8A8_MIX",
    "W4A8_DYNAMIC",
    "W8A8_MXFP8",
    "W4A8_MXFP",
    "W4A4_MXFP4",
}


class _Directory(TypedDict):
    checkpoints: dict[str, Record]
    default_checkpoints: dict[str, dict[str, list[object]]]
    model_aliases: dict[str, str]


@cache
def _directory() -> _Directory:
    path = Path(__file__).resolve().parents[1] / "sim/_data/checkpoints/curated_checkpoints.json"
    directory: _Directory = json.loads(path.read_bytes())
    return directory


def checkpoint_names() -> tuple[str, ...]:
    # The summary count is historical. The keys define the inventory.
    return tuple(_directory()["checkpoints"])


def checkpoints_for(model: str, family: str = "") -> tuple[str, ...]:
    """Real primary, alternative and explicitly named sibling checkpoints, in that order."""
    d = _directory()
    sources = d["default_checkpoints"]
    entries = sources.get(model, sources.get(d["model_aliases"].get(model, ""), {}))
    ids: list[object] = []
    for arch in sorted(entries, key=lambda k: k != family):
        name, _, notes = entries[arch]
        info = _object(notes)
        ids.extend(
            (
                name,
                *_array(info.get("alternatives", [])),
                *(v for k, v in info.items() if k.endswith("_repo_id")),
            )
        )
    ids.extend(
        k
        for k, v in d["checkpoints"].items()
        if v["source_format"] == "unquantized_native"
        and k.split("/")[-1].casefold().removesuffix("-instruct") == model.casefold()
    )
    return tuple(dict.fromkeys(str(k) for k in ids if str(k) in d["checkpoints"]))


def default_checkpoint(model: str, family: str) -> str:
    d = _directory()
    domain = d["default_checkpoints"].get(
        model, d["default_checkpoints"].get(d["model_aliases"].get(model, ""), {})
    )
    if family not in domain:
        return "BF16"
    name, kind, _ = domain[family]
    if str(name) in d["checkpoints"]:
        return str(name)
    if kind == "bf16":
        return "BF16"
    raise ValueError(f"default checkpoint {name} has no descriptor")


def _indices(value: object) -> tuple[int, ...]:
    out = []
    for item in _array(value):
        if type(item) is int and item >= 0:
            out.append(item)
        elif (
            isinstance(item, list)
            and len(item) == 2
            and type(item[0]) is int
            and type(item[1]) is int
            and 0 <= item[0] <= item[1]
        ):
            out.extend(range(item[0], item[1] + 1))
        else:
            raise ValueError(f"invalid closed interval {item}")
    if len(set(out)) != len(out):
        raise ValueError("overlapping index intervals")
    return tuple(out)


def _names(value: object) -> tuple[str, ...]:
    names = _array(value)
    if any(type(s) is not str or not s for s in names):
        raise ValueError("expected nonempty module names")
    return tuple(cast(list[str], names))


@cache
def _canonical(name: str) -> str:
    """Project storage dialects onto mathematical matrix names, retaining expert ownership."""
    name = re.split(r"(?:layers|mtp)\.\*\.", name)[-1].removeprefix("mtp_block.")
    if "ngram_embedding." in name or name.endswith("engram.embed.quant_type"):
        return "lookup"
    name = name.removeprefix("transformer.").removeprefix("self_attn.").removeprefix("attn.")
    name = name.removeprefix("attention.").removeprefix("forget_gate.")
    if name.startswith(("block_sparse_moe.", "ffn.")):
        name = name.split(".", 1)[1]
    name = name.replace(".w13_weight", ".gate_proj").replace(".w2_weight", ".down_proj")
    if name.startswith(("mlp.experts.", "moe.experts.", "mlp.shared_expert")):
        name = name.split(".", 1)[1]
    if name.startswith("moe.") and name.split(".")[-1] in ("gate_proj", "up_proj", "down_proj"):
        name = "experts." + name.split(".")[-1]
    name = (
        name.replace("experts.*.", "experts.")
        .replace("shared_expert.", "shared_experts.")
        .replace("share_expert.", "shared_experts.")
    )
    if name.startswith(("experts.", "shared_experts.")):
        name = (
            name.replace(".w1", ".gate_proj")
            .replace(".w3", ".up_proj")
            .replace(".w2", ".down_proj")
        )
    if name.startswith(("experts.", "shared_experts.", "mlp.")):
        name = name.replace(".up_proj", ".gate_proj").replace(".gate_up_proj", ".gate_proj")
    if name.endswith((".embed_tokens", ".word_embeddings")):
        name = "embed_tokens"
    if name.endswith(".lm_head"):
        name = "lm_head"
    return {
        "wq_a": "q_a_proj",
        "wq_b": "q_b_proj",
        "wkv": "kv_a_proj_with_mqa",
        "wo_b": "o_proj",
        "output": "lm_head",
        "head": "lm_head",
        "embed": "embed_tokens",
        "mlp.gate": "gate",
        "moe.gate": "gate",
        "router.proj": "gate",
        "dense": "o_proj",
        "eh_proj": "mtp.fc",
        "emb.tok_emb": "embed_tokens",
        "confidence_head.proj": "confidence",
        "markov_head.markov_w1": "markov_w1",
        "markov_head.markov_w2": "markov_w2",
        "markov_head.embed": "markov_w1",
        "markov_head.head": "markov_w2",
        "linear_attn.in_proj_qkv": "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_z": "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_a": "linear_attn.in_proj_ba",
        "linear_attn.in_proj_b": "linear_attn.in_proj_ba",
    }.get(name, name)


@dataclass(frozen=True, slots=True)
class CacheFormat:
    tag: str
    pack: Packing
    static_bits: int = 0
    split: bool = False

    def row(self, width: int) -> int:
        if self.split:
            # Dynamic K groups and static V scales share one physical KV row.
            return self.pack.storage(1, ceil(width, 2)) + width // 2
        return self.pack.storage(1, width)

    def metadata(self, width: int) -> int:
        return ceil((width // 2 if self.split else width) * self.static_bits, 8)


@dataclass(frozen=True, slots=True)
class _Rule:
    tag: str
    original: str
    experts: tuple[int, ...]
    path: str

    @property
    def exception(self) -> bool:
        return self.tag != self.original


@dataclass(frozen=True, slots=True)
class Descriptor:
    name: str
    source: str
    revision: str
    native: str
    groups: int
    paths: int
    exceptions: int
    rules: dict[tuple[str, int, str], _Rule]
    buffers: tuple[str, ...]
    auxiliary: dict[tuple[str, int, str], tuple[str, ...]]
    caches: dict[tuple[str, int], CacheFormat]
    hf: Packing | None
    expert: Packing | None
    ignored: frozenset[tuple[int, str]]
    notes: tuple[str, ...]

    @property
    def modes(self) -> tuple[Compute, ...]:
        modes: set[Compute] = {_native(self.native).mode}
        if self.hf:
            modes.add(self.hf.mode)
        if self.expert:
            modes.add(self.expert.mode)
        for tag in {
            rule.tag for (scope, _, _), rule in self.rules.items() if scope in ("target", "draft")
        }:
            modes.add(_tag_pack(tag, self.buffers, self.native).mode)
        return tuple(sorted(modes))

    def rejected(self, hw: Hardware) -> tuple[Compute, ...]:
        return tuple(x for x in self.modes if x in hw.unsupported_modes)

    def match(self, scope: str, i: int, module: str) -> _Rule | None:
        return self.rules.get((scope, i, _canonical(module))) or self.rules.get(
            (scope, -1, _canonical(module))
        )

    def report(self) -> Record:
        return {
            "checkpoint": self.name,
            "source": self.source,
            "sha256": self.revision,
            "groups": self.groups,
            "paths": self.paths,
            "layer_exceptions": self.exceptions,
            "auxiliary_buffers": list(self.buffers),
            "cache_rules": len(self.caches),
            "ignored": len(self.ignored),
            "modes": list(self.modes),
            "notes": list(self.notes),
        }


def _native(dtype: str) -> Packing:
    if dtype in ("bf16", "bfloat16", ""):
        return Packing(16)
    if dtype in ("fp16", "float16"):
        return Packing.named("FP16")
    if dtype in ("fp32", "float32"):
        return Packing.named("FP32")
    raise ValueError(f"unknown native dtype {dtype!r}")


@cache
def _tag_pack(tag: str, buffers: tuple[str, ...], native: str) -> Packing:
    if tag == "FLOAT":
        return _native(native)
    if tag == "INT8_SYM":
        return Packing(8, auxiliary_row_bits=16)
    if tag == "W8A8_MXFP8":
        return Packing.named("MXFP8")
    if tag == "W4A4_MXFP4":
        return Packing.named("MXFP4")
    if tag == "W4A8_MXFP":
        return Packing(4, 32, 8, compute_mode="mxfp8")
    if tag == "W4A8_DYNAMIC":
        return Packing(
            4,
            128,
            16,
            16 if "weight_offset" in buffers else 0,
            compute_mode="int8",
            auxiliary_row_bits=16 if "scale_bias" in buffers else 0,
        )
    if tag in {"W8A8_DYNAMIC", "W8A8", "W8A8_MIX"}:
        static = tag != "W8A8_DYNAMIC"
        bits = 16 * int("weight_scale" in buffers) + 16 * int("weight_offset" in buffers)
        if static:
            bits += 64 * int("deq_scale" in buffers) + 32 * int("quant_bias" in buffers)
        constants = 2 * sum(x in buffers for x in ("input_offset", "input_scale")) if static else 0
        return Packing(8, compute_mode="int8", auxiliary_row_bits=bits, auxiliary_bytes=constants)
    raise ValueError(f"unmapped weight tag {tag}")


def _cache_rules(raw: Record) -> dict[tuple[str, int], CacheFormat]:
    rules = {}
    for channel in ("kv", "index"):
        name = "layer_scoped_" + channel
        if name not in raw:
            if channel + "_tag" in raw:
                raise ValueError("cache quantization needs an explicit layer scope")
            continue
        scale = _BITS[str(raw[channel + "_scale_dtype"])]
        offset = (
            _BITS[str(raw[channel + "_offset_dtype"])] if channel + "_offset_dtype" in raw else 0
        )
        for tag, indices in _object(raw[name]).items():
            if tag in ("FAQuant", "C8"):
                fmt = CacheFormat(tag, Packing(8), scale + offset)
            elif tag in ("FP8_DYNAMIC", "INT8_DYNAMIC", "MXFP8_DYNAMIC"):
                fmt = CacheFormat(tag, Packing(8, 32 if tag == "MXFP8_DYNAMIC" else 1 << 31, scale))
            elif tag == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL":
                fmt = CacheFormat(tag, Packing(8, 32, scale), scale + offset, True)
            else:
                raise ValueError(f"unsupported cache format {tag}")
            for i in _indices(indices):
                if (channel, i) in rules:
                    raise ValueError("overlapping cache intervals")
                rules[channel, i] = fmt
    return rules


def _hf(raw: Record) -> tuple[Packing, Packing, frozenset[tuple[int, str]]]:
    method = raw["quant_method"]
    if method not in ("fp8", "mxfp8") or raw.get("scale_fmt", "ue8m0") not in ("fp32", "ue8m0"):
        raise ValueError("unsupported HF quantization")
    shape = raw["weight_block_size"]
    dims: list[object] = [shape] if type(shape) is int else _array(shape)
    if len(dims) not in (1, 2) or any(type(n) is not int or n < 1 for n in dims):
        raise ValueError("expected a one- or two-dimensional weight block")
    r, c = ([1] if len(dims) == 1 else []) + cast(list[int], dims)
    mode: Compute = "mxfp8" if method == "mxfp8" else "fp8_e4m3"
    scale = 8 if raw.get("scale_fmt") == "ue8m0" or method == "mxfp8" else 32
    pack = Packing(8, c, scale, group_rows=r, compute_mode=mode)
    expert = Packing.named("MXFP4") if raw.get("expert_dtype") == "fp4" else pack
    ignored = set()
    for key in ("ignored_layers", "modules_to_not_convert"):
        for name in _names(raw.get(key, [])):
            match = re.search(r"(?:^|\.)layers\.(\d+)\.(.*)", name)
            if match:
                ignored.add((int(match[1]), _canonical(match[2])))
            else:
                ignored.add((-1, _canonical(name)))
    return pack, expert, frozenset(ignored)


@cache
def descriptor(name: str) -> Descriptor:
    entries = _directory()["checkpoints"]
    if name not in entries:
        raise ValueError(f"unknown curated checkpoint {name}")
    raw = entries[name]
    prefixes = _names(raw.get("prefixes", []))

    def path(s: str) -> str:
        if not s.startswith("^"):
            return s
        idx, sep, tail = s[1:].partition("/")
        if not sep or not idx.isdecimal() or int(idx) >= len(prefixes):
            raise ValueError(f"invalid descriptor prefix {s}")
        return prefixes[int(idx)] + tail

    original: dict[tuple[str, int, str], _Rule] = {}
    groups = _array(raw.get("rule_groups", []))
    for group in groups:
        fields = _array(group)
        if len(fields) not in (5, 6):
            raise ValueError("expected five or six rule group fields")
        tag, scope = map(str, fields[:2])
        if tag not in _TAGS or scope not in ("target", "draft", "vision", "projector"):
            raise ValueError(f"unsupported rule {scope}/{tag}")
        indices, experts = _indices(fields[2]), _indices(fields[3])
        for names in fields[4:]:
            for short in _names(names):
                item = path(short)
                rule = _Rule(tag, tag, experts, item)
                for i in indices or (-1,):
                    key = (scope, i, item)
                    if key in original:
                        raise ValueError(f"duplicate checkpoint rule {key}")
                    original[key] = rule
    exceptions = 0
    for exception in _array(raw.get("layer_exceptions", [])):
        altered, area, layers, value = _array(exception)
        if value not in _TAGS:
            raise ValueError("unknown exception format")
        for i in _indices(layers):
            key = (str(area), i, path(str(altered)))
            if key not in original or original[key].exception:
                raise ValueError(f"unmatched or repeated exception {key}")
            original[key] = replace(original[key], tag=str(value))
            exceptions += 1
    rules: dict[tuple[str, int, str], _Rule] = {}
    for (scope, i, module), rule in original.items():
        key = (scope, i, _canonical(module))
        old = rules.setdefault(key, rule)
        if old.tag != rule.tag:
            # A .quant_type parameter describes the storage of the table itself.
            if key[2] != "lookup" or "INT8_SYM" not in (old.tag, rule.tag):
                raise ValueError(
                    f"ambiguous checkpoint module {name} {key}: {old.path}, {rule.path}"
                )
            rules[key] = old if old.tag == "INT8_SYM" else rule
    buffers = _names(raw.get("auxiliary_buffers", []))
    notes: set[str] = set()
    auxiliary: dict[tuple[str, int, str], tuple[str, ...]] = {}
    for obligation in _array(raw.get("auxiliary_obligations", [])):
        a = _object(obligation)
        for i in _indices(a["layer_indices"]) or (-1,):
            key = (str(a["scope"]), i, _canonical(str(a["pattern"])))
            if key in rules and rules[key].tag != a["raw_tag"]:
                notes.add("auxiliary_tag_differs_from_weight_rule")
            auxiliary[key] = tuple(sorted(set((*auxiliary.get(key, ()), str(a["suffix"])))))
    hf = expert = None
    ignored: frozenset[tuple[int, str]] = frozenset()
    if "hf_quant_config" in raw:
        config = _object(raw["hf_quant_config"])
        hf, expert, ignored = _hf(config)
        if "scale_fmt" not in config and config["quant_method"] == "fp8":
            notes.add("fp32_block_scale_assumed")
    elif not rules:
        raise ValueError(f"empty descriptor {name}")
    if buffers:
        notes.add("auxiliary_plane_widths_assumed")
    if not raw["native_float_dtype"]:
        notes.add("native_dtype_from_geometry_or_assumed_bf16")
    return Descriptor(
        name,
        str(raw["source_format"]),
        str(raw["source_sha256"]),
        str(raw["native_float_dtype"]),
        len(groups),
        len(original),
        exceptions,
        rules,
        buffers,
        auxiliary,
        _cache_rules(_object(raw.get("cache_rule", {}))),
        hf,
        expert,
        ignored,
        tuple(sorted(notes)),
    )


@dataclass(frozen=True, slots=True)
class Binding:
    module: str
    pack: Packing
    tag: str
    original: str
    source: Literal[
        "explicit", "recipe", "rule", "exception", "hf", "ignored", "native", "prepared"
    ]


@dataclass(frozen=True, slots=True)
class LayerFormat:
    weights: tuple[Binding, ...]
    kv: CacheFormat
    index: CacheFormat
    lookup: Packing

    def binding(self, x: Matrix) -> Binding:
        key = module_key(x)
        for item in self.weights:
            if key == item.module:
                return item
        raise ValueError(f"unbound projection {key}")


def module_key(x: Matrix) -> str:
    return x.module or "@" + x.role


def _base(x: Matrix, fmt: Precision) -> Packing:
    if x.role == "constant":
        return Packing(16)
    return fmt.expert if x.role == "expert" else fmt.linear


def _bind(
    x: Matrix,
    fmt: Precision,
    desc: Descriptor | None,
    native: str,
    scope: str,
    i: int,
    standard: bool,
    notes: set[str],
) -> Binding:
    module = module_key(x)
    pack = _base(x, fmt)
    tag = original = "explicit"
    source: Literal[
        "explicit", "recipe", "rule", "exception", "hf", "ignored", "native", "prepared"
    ] = "explicit"
    if standard:
        source = "recipe"
        if x.role in ("constant", "embedding", "router", "head", "head_aux", "markov", "aux"):
            pack = _native(native)
        tag = original = pack.mode
    if desc is not None:
        tag = original = "FLOAT"
        source = "native"
        pack = _native(native)
        if desc.hf:
            key = _canonical(module)
            aliases = [key]
            if key in ("q_proj", "k_proj", "v_proj"):
                aliases.append("qkv_proj")
            if key in (
                "sparse_indexer_q",
                "sparse_indexer_k",
                "sparse_indexer_w",
                "sparse_indexer_z",
            ):
                aliases.append("qkv_indexer_proj")
            exempt = any((j, a) in desc.ignored for a in aliases for j in (i, -1))
            if exempt:
                source = "ignored"
                original = desc.hf.mode
            elif x.role not in ("constant", "embedding", "router", "head_aux", "markov"):
                pack = desc.expert if x.role == "expert" and desc.expert else desc.hf
                tag = original = pack.mode
                source = "hf"
        elif rule := desc.match(scope, i, module):
            source = "exception" if rule.exception else "rule"
            tag, original = rule.tag, rule.original
            aux = desc.auxiliary.get((scope, i, _canonical(module)), desc.buffers)
            pack = _tag_pack(tag, aux, native)
        elif (
            x.role not in ("constant", "aux", "head_aux", "prepare")
            and desc.source != "unquantized_native"
        ):
            notes.add(f"undeclared_native:{scope}:{module}")
    if x.native == "fp32" and pack.bits >= 16:
        pack = Packing.named("FP32")
    if fmt.execution == "weight_only" and pack.bits < 16:
        pack = replace(pack, compute_mode="bf16")
    if fmt.layout == "NZ" and x.role not in ("constant", "embedding"):
        pack = replace(pack, nz=True)
    return Binding(module, pack, tag, original, source)


def projections(layer: Layer, hidden: int, absorbed: bool) -> tuple[Matrix, ...]:
    if not layer.mla:
        return layer.matrices
    variants = layer.mla.matrices(hidden, absorbed)
    names = {
        "attention": "q_b_proj",
        "output": "o_proj",
        "expand": "kv_b_proj",
        "value": "kv_b_proj",
    }
    return layer.matrices + tuple(replace(x, module=names[x.role]) for x in variants)


@dataclass(frozen=True, slots=True)
class Recipe:
    name: str
    fmt: Precision
    target: tuple[LayerFormat, ...]
    draft: tuple[LayerFormat, ...]
    predictor: Graph | None
    notes: tuple[str, ...]
    checkpoint: str
    modes: tuple[Compute, ...]
    draft_modes: tuple[Compute, ...]
    weight_quantized: bool
    kv_quantized: bool
    fixed_quantized: bool
    has_experts: bool
    has_kv: bool

    def projection(self, expert_bits: int, kv_bits: int) -> tuple[bool, bool]:
        weight = (
            self.fixed_quantized or (self.has_experts and expert_bits < 16)
            if expert_bits
            else self.weight_quantized
        )
        kv = self.has_kv and kv_bits < 16 if kv_bits else self.kv_quantized
        return weight, kv

    def report(self) -> Record:
        layouts: dict[LayerFormat, int] = {}
        target = [layouts.setdefault(layer, len(layouts)) for layer in self.target]
        draft = [layouts.setdefault(layer, len(layouts)) for layer in self.draft]
        return {
            "name": self.name,
            "precision": asdict(self.fmt),
            "checkpoint": self.checkpoint,
            "prediction": self.predictor.prediction if self.predictor else "none",
            "descriptor": descriptor(self.checkpoint).report() if self.checkpoint else {},
            "modes": list(self.modes),
            "draft_modes": list(self.draft_modes),
            "notes": list(self.notes),
            "weight_quantized": self.weight_quantized,
            "kv_quantized": self.kv_quantized,
            "fixed_quantized": self.fixed_quantized,
            "has_experts": self.has_experts,
            "has_kv": self.has_kv,
            "target": target,
            "draft": draft,
            "layouts": [asdict(x) | {"weights": [asdict(y) for y in x.weights]} for x in layouts],
        }


def _formats(
    g: Graph,
    fmt: Precision,
    desc: Descriptor | None,
    native: str,
    standard: bool,
    offset: int,
    notes: set[str],
) -> tuple[LayerFormat, ...]:
    draft = g.prediction != "none"
    draft_rules = desc and any(k[0] == "draft" for k in desc.rules)
    scope = "draft" if draft and draft_rules else "target"
    packs = []
    known: dict[tuple[Matrix, ...], LayerFormat] = {}
    fused: dict[LayerFormat, LayerFormat] = {}
    for j, layer in enumerate(g.layers):
        i = j + offset if scope == "target" else j
        matrices = projections(layer, g.hidden, False)
        if not desc and matrices in known:
            packs.append(known[matrices])
            continue
        names: dict[str, Binding] = {}
        for x in matrices:
            bound = _bind(x, fmt, desc, native, scope, i, standard, notes)
            if names.setdefault(bound.module, bound) != bound:
                raise ValueError("inconsistent storage for a fused projection")
            if desc and x.role == "expert":
                rule = desc.match(scope, i, bound.module)
                if rule and rule.experts and rule.experts != tuple(range(layer.experts)):
                    notes.add("expert_geometry_projected")
        kv = CacheFormat("default", fmt.kv)
        index = CacheFormat("default", fmt.index)
        lookup = fmt.lookup
        if desc:
            kv = desc.caches.get(("kv", offset + j), kv)
            index = desc.caches.get(("index", offset + j), index)
            if (rule := desc.match(scope, i, "lookup")) and rule.tag != "FLOAT":
                lookup = _tag_pack(rule.tag, desc.buffers, native)
        spec = LayerFormat(tuple(names.values()), kv, index, lookup)
        packs.append(fused.setdefault(spec, spec))
        known[matrices] = spec
    return tuple(packs)


def _modes(layers: tuple[LayerFormat, ...]) -> tuple[Compute, ...]:
    return tuple(
        sorted(
            {
                x.pack.mode
                for layer in layers
                for x in layer.weights
                if not x.module.startswith("@constant") and x.module != "embed_tokens"
            }
        )
    )


_DEFAULT_PRECISION = Precision()


def recipe(g: Graph, name: str, fmt: Precision = _DEFAULT_PRECISION) -> Recipe:
    base = name.removesuffix(":weight_only")
    if name != base:
        fmt = replace(fmt, execution="weight_only")
    desc = None
    standard = base != "explicit" and base not in _directory()["checkpoints"]
    notes: set[str] = set()
    if standard:
        if base == "FP8_MXFP4":
            fmt = replace(
                fmt,
                linear=Packing(8, 128, 8, group_rows=128, compute_mode="fp8_e4m3"),
                expert=Packing.named("MXFP4"),
            )
        else:
            pack = Packing.named(base)
            fmt = replace(fmt, linear=pack, expert=pack)
    elif base != "explicit":
        desc = descriptor(base)
        notes.update(desc.notes)
        if not desc.native and not g.native_dtype:
            notes.add("native_bf16_assumed")
        if g.identifier and base not in checkpoints_for(g.identifier):
            notes.add("checkpoint_geometry_projected")
        indices = [i for scope, i, _ in desc.rules if scope == "target" and i >= 0]
        if indices and not len(g.layers) <= max(indices) + 1 <= len(g.layers) + (
            len(g.draft.layers) if g.draft else 0
        ):
            notes.add("layer_geometry_projected")
    if base != "explicit":
        # A named BF16 or curated checkpoint never inherits the experimental
        # C1/index defaults of an explicit hand-written precision.
        fmt = replace(fmt, c1=fmt.kv, c2=fmt.kv, index=Packing(16))
    native = desc.native if desc and desc.native else g.native_dtype
    if not native:
        native = "bf16"
        if standard:
            notes.add("recipe_native_bf16")
    target = _formats(g, fmt, desc, native, standard, 0, notes)
    draft: tuple[LayerFormat, ...] = ()
    predictor = g.draft
    if desc and g.serial_draft:
        modules = {key for scope, _, key in desc.rules if scope == "draft"}
        if modules and {"e_proj", "h_proj"}.issubset(modules) and "main_proj" not in modules:
            predictor = g.serial_draft
            notes.add("descriptor_selects_nextn")
    if predictor:
        # A separately selected graph has no implied link to the target's
        # weight file. Its tensors are native unless its own weights are supplied.
        external = bool(predictor.identifier)
        dfmt = Precision(layout=fmt.layout) if external else fmt
        draft = _formats(
            predictor,
            dfmt,
            None if external else desc,
            native,
            standard and not external,
            len(g.layers),
            notes,
        )
        if external:
            notes.add("external_draft_native")
    weights = [
        (x.role, layout.binding(x).pack.bits)
        for layer, layout in zip(g.layers, target, strict=True)
        for x in projections(layer, g.hidden, False)
    ]
    fixed = any(bits < 16 and role != "expert" for role, bits in weights)
    fixed |= any(
        layout.lookup.bits < 16 and any(e.kind == "lookup" for e in layer.edges)
        for layer, layout in zip(g.layers, target, strict=True)
    )
    quant = fixed or any(bits < 16 for _, bits in weights)
    widths = []
    for i, layer in enumerate(g.layers):
        for e in layer.edges:
            if i == e.owner and e.kind in ("window", "kv"):
                bank = target[i].kv
                pack = bank.pack
                if bank.tag == "default" and e.format in ("c1", "c2"):
                    pack = fmt.c1 if e.format == "c1" else fmt.c2
                widths.append(pack.bits)
    cache = any(x < 16 for x in widths)
    return Recipe(
        name,
        fmt,
        target,
        draft,
        predictor,
        tuple(sorted(notes)),
        desc.name if desc else "",
        _modes(target),
        _modes(draft),
        quant,
        cache,
        fixed,
        any(role == "expert" for role, _ in weights),
        bool(widths),
    )
