# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Deterministic tokenizer with externalized vocab/, subword splitting, and directional CJK-EN bridge.

[Invariants]
- Loads externalized vocab/ files (ascend_compounds.yaml, cjk_en_aliases.yaml, stopwords.yaml)
  via core.io.safe_read_bounded; falls back to minimal built-in vocab when offline/unseeded.
- Splits camelCase, snake_case, separator-delimited, and numeric boundary subwords deterministically.
- Expands curated CJK-EN concept bridges at query time with 0.7x bridge weight while keeping
  document term_freqs compact.
- Zero sqlite3 or state_store imports; zero disk writes.
[Timeouts & Locks] None (pure read-only file loading and CPU tokenization).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from mindie_agent.core.io import safe_read_bounded

__all__ = (
    "ALIAS_BRIDGE_WEIGHT",
    "VocabBundle",
    "build_vocab_bundle",
    "default_vocab_bundle",
    "load_vocab",
    "tokenize_counts",
    "tokenize_query_weights",
)

ALIAS_BRIDGE_WEIGHT: float = 0.7
_MAX_VOCAB_FILE_BYTES: int = 2 * 1024 * 1024

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[./+:-][A-Za-z0-9_]+)*|[\u3400-\u9fff]+")
_SEP_SPLIT_RE = re.compile(r"[./+:_-]+")
_SUBWORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+[A-Za-z0-9]*")
_CJK_SPAN_RE = re.compile(r"^[\u3400-\u9fff]+$")
_IDENTIFIER_TAIL_RE = re.compile(r"[A-Za-z0-9_]|[./+:-][A-Za-z0-9_]")
_ACLGRAPH_QUERY_TRIGGER = re.compile(r"(?<![A-Za-z0-9_])acl\s*图|图模式|静态图|图捕获|整图|分段图", re.IGNORECASE)
_ACLGRAPH_QUERY_ALIASES = {
    "图捕获": ("capture",),
    "整图": ("full",),
    "分段图": ("piecewise",),
    "分桶": ("bucket",),
    "内存池": ("mempool", "memory", "pool"),
    "失效": ("invalidated", "invalidation"),
    "重放": ("replay", "replaying"),
}

_MINIMAL_COMPOUNDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "aclgraph": ("acl", "graph"),
        "npugraph_ex": ("npugraph", "npu", "graph", "ex"),
        "npugraph": ("npu", "graph"),
        "msmodelslim": ("ms", "modelslim", "model", "slim"),
        "modelslim": ("model", "slim"),
        "msprof": ("ms", "prof", "profiling"),
        "mindie": ("mind", "ie"),
        "vllm_ascend": ("vllm", "ascend"),
        "ascendc": ("ascend", "kernel"),
        "torch_npu": ("torch", "npu"),
        "datacopypad": ("data", "copy", "pad"),
        "flashattention": ("flash", "attention"),
        "pagedattention": ("paged", "attention"),
        "matmul": ("mat", "mul"),
        "allreduce": ("all", "reduce"),
        "allgather": ("all", "gather"),
        "reducescatter": ("reduce", "scatter"),
        "alltoall": ("all", "to", "all"),
        "kvcache": ("kv", "cache"),
        "multibuffer": ("multi", "buffer"),
        "doublebuffer": ("double", "buffer"),
        "aicore": ("ai", "core"),
        "aicpu": ("ai", "cpu"),
        "triton_ascend": ("triton", "ascend"),
        "aclnn": ("acl", "nn"),
        "opapi": ("op", "api"),
        "hccl": ("huawei", "comm"),
        "lccl": ("low", "latency", "comm"),
        "chunkedprefill": ("chunked", "prefill"),
        "speculative": ("spec", "decode"),
    }
)

_MINIMAL_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("显存", "内存", "hbm", "oom", "memory"),
    ("图模式", "静态图", "捕获", "aclgraph", "graph", "capture"),
    ("量化", "quant", "quantization", "w8a8", "mxfp8", "modelslim", "msmodelslim"),
    ("通信", "集合通信", "hccl", "allreduce", "allgather", "reducescatter", "communication"),
    ("算子", "核函数", "operator", "kernel", "ascendc", "tiling"),
    ("性能", "时延", "吞吐", "latency", "throughput", "profiling", "msprof"),
    ("精度", "误差", "溢出", "precision", "accuracy", "nan", "overflow"),
    ("缓存", "kvcache", "cache"),
    ("并行", "张量并行", "流水线", "parallel", "pipeline"),
    ("多缓冲", "双缓冲", "multibuffer", "doublebuffer", "ub"),
    ("预填充", "prefill"),
    ("解码", "decode"),
    ("编译", "图编译", "compile", "jit"),
)

_MINIMAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "not",
        "but",
        "can",
        "will",
        "into",
        "onto",
        "when",
        "where",
        "what",
        "which",
        "how",
        "why",
        "all",
        "any",
        "its",
        "our",
        "your",
        "their",
        "的",
        "了",
        "在",
        "是",
        "和",
        "与",
        "或",
        "中",
        "对",
        "为",
        "有",
        "也",
        "都",
        "就",
        "不",
        "被",
        "将",
        "把",
        "通过",
        "进行",
        "以及",
        "可以",
        "需要",
    }
)


@dataclass(frozen=True, slots=True)
class _AliasWindow:
    before: int
    after: int
    literals: frozenset[str]


def _mixed_alias_windows(aliases: Mapping[str, tuple[str, ...]]) -> Mapping[str, tuple[_AliasWindow, ...]]:
    """Index contiguous mixed-script literals by their first complete ASCII token."""
    grouped: dict[str, dict[tuple[int, int], set[str]]] = {}
    for literal in aliases.keys() | {target for values in aliases.values() for target in values}:
        if literal.isascii() or not re.search(r"[\u3400-\u9fff]", literal):
            continue
        anchor = next((m for m in _TOKEN_RE.finditer(literal) if m[0].isascii()), None)
        if anchor:
            extent = (anchor.start(), len(literal) - anchor.end())
            grouped.setdefault(anchor[0], {}).setdefault(extent, set()).add(literal)
    return MappingProxyType({
        key: tuple(
            _AliasWindow(left, right, frozenset(extents[left, right]))
            for left, right in sorted(extents, key=lambda span: (sum(span), span), reverse=True)
        )
        for key, extents in grouped.items()
    })


@dataclass(frozen=True, slots=True)
class VocabBundle:
    """Immutable deterministic vocabulary bundle for tokenization and CJK-EN bridging."""

    version: str
    vocab_digest: str
    compounds: Mapping[str, tuple[str, ...]]
    aliases: Mapping[str, tuple[str, ...]]
    stopwords: frozenset[str]
    cjk_phrase_keys: tuple[str, ...] = ()
    mixed_aliases: Mapping[str, tuple[_AliasWindow, ...]] = field(default_factory=lambda: MappingProxyType({}))


def build_vocab_bundle(
    *,
    version: str,
    compounds: Mapping[str, Sequence[str]],
    alias_groups: Sequence[Sequence[str]],
    stopwords: Sequence[str] | frozenset[str],
    directions: Mapping[str, Sequence[str]] | None = None,
) -> VocabBundle:
    """Build an immutable VocabBundle with directional alias expansion and digest."""
    norm_compounds: dict[str, tuple[str, ...]] = {}
    for raw_key, raw_parts in sorted(compounds.items()):
        key = str(raw_key).strip().lower()
        if not key:
            continue
        parts = tuple(
            dict.fromkeys(
                p.strip().lower()
                for p in raw_parts
                if isinstance(p, str) and p.strip()
            )
        )
        if parts:
            norm_compounds[key] = parts

    alias_sets: dict[str, set[str]] = {}
    for group in alias_groups:
        cleaned = [
            item.strip().lower()
            for item in group
            if isinstance(item, str) and item.strip()
        ]
        unique_group = list(dict.fromkeys(cleaned))
        if len(unique_group) < 2:
            continue
        for term in unique_group:
            bucket = alias_sets.setdefault(term, set())
            for other in unique_group:
                if bool(_CJK_SPAN_RE.fullmatch(term)) != bool(_CJK_SPAN_RE.fullmatch(other)):
                    bucket.add(other)

    for term, targets in (directions or {}).items():
        alias_sets.setdefault(term.lower(), set()).update(target.lower() for target in targets)

    norm_aliases: dict[str, tuple[str, ...]] = {
        term: tuple(sorted(targets)) for term, targets in sorted(alias_sets.items())
    }
    norm_stopwords = frozenset(
        s.strip().lower() for s in stopwords if isinstance(s, str) and s.strip()
    )
    cjk_phrases = tuple(
        sorted(
            (
                term
                for term in norm_aliases.keys() | norm_compounds.keys() | norm_stopwords
                if _CJK_SPAN_RE.fullmatch(term)
            ),
            key=lambda s: (-len(s), s),
        )
    )

    mixed_aliases = _mixed_alias_windows(norm_aliases)
    digest_payload = json.dumps(
        {
            "version": version,
            # Serialized postings built before whole mixed literals are incomplete.
            **({"mixed_alias_version": 1} if mixed_aliases else {}),
            "compounds": {k: list(v) for k, v in norm_compounds.items()},
            "aliases": {k: list(v) for k, v in norm_aliases.items()},
            "stopwords": sorted(norm_stopwords),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(digest_payload).hexdigest()

    return VocabBundle(
        version=version,
        vocab_digest=digest,
        compounds=MappingProxyType(norm_compounds),
        aliases=MappingProxyType(norm_aliases),
        stopwords=norm_stopwords,
        cjk_phrase_keys=cjk_phrases,
        mixed_aliases=mixed_aliases,
    )


_DEFAULT_VOCAB: VocabBundle = build_vocab_bundle(
    version="0.2.0-fallback",
    compounds=_MINIMAL_COMPOUNDS,
    alias_groups=_MINIMAL_ALIAS_GROUPS,
    stopwords=_MINIMAL_STOPWORDS,
)


def default_vocab_bundle() -> VocabBundle:
    """Return the minimal built-in fallback VocabBundle for offline/unseeded runs."""
    return _DEFAULT_VOCAB


def _extract_compounds(raw: Any) -> Mapping[str, Sequence[str]]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        inner = raw.get("compounds") if "compounds" in raw and isinstance(raw["compounds"], Mapping) else raw
        if isinstance(inner, Mapping):
            return {
                str(k): v
                for k, v in inner.items()
                if isinstance(v, (list, tuple))
            }
    raise ValueError("ascend_compounds.yaml must be a mapping of term -> list[str]")


def _extract_aliases(raw: Any) -> tuple[list[Sequence[str]], Mapping[str, Sequence[str]]]:
    if not isinstance(raw, Mapping):
        raise ValueError("cjk_en_aliases.yaml must be a mapping with groups and optional directions")
    groups = raw.get("groups")
    directions = raw.get("directions", {})
    if not isinstance(groups, list) or not isinstance(directions, Mapping):
        raise ValueError("Invalid CJK-EN alias vocabulary")
    return groups, directions


def _extract_stopwords(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        collected: list[str] = []
        for val in raw.values():
            if isinstance(val, (list, tuple)):
                collected.extend(str(item) for item in val)
        return collected
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    raise ValueError("stopwords.yaml must be a list of strings or mapping of lists")


def load_vocab(vocab_dir: Path | str | None) -> VocabBundle:
    """Load externalized vocab/ files via safe_read_bounded; fallback cleanly if absent."""
    if vocab_dir is None:
        return _DEFAULT_VOCAB
    root = Path(vocab_dir)
    if not root.is_dir():
        return _DEFAULT_VOCAB

    def read(name: str, limit: int) -> bytes | None:
        path = root / name
        if not path.is_file():
            return None
        result = safe_read_bounded(path, root=root, max_bytes=limit)
        if result.truncated:
            raise ValueError(f"Vocab file exceeds {limit} bytes: {path}")
        return result.data

    return load_vocab_members(read)


def load_vocab_members(read: Callable[[str, int], bytes | None]) -> VocabBundle:
    """Load the vocabulary with bounded reads from a directory or bundled archive."""
    version = "1.0.0"
    manifest_bytes = read("vocab-manifest.json", 65_536)
    if manifest_bytes is not None:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(manifest, Mapping) or manifest.get("schema") != "mindie-vocab/1":
            raise ValueError("Invalid vocab-manifest.json schema")
        raw_ver = manifest.get("version")
        if isinstance(raw_ver, str) and raw_ver.strip():
            version = raw_ver.strip()

    compounds_yaml = read("ascend_compounds.yaml", _MAX_VOCAB_FILE_BYTES)
    aliases_yaml = read("cjk_en_aliases.yaml", _MAX_VOCAB_FILE_BYTES)
    stopwords_yaml = read("stopwords.yaml", _MAX_VOCAB_FILE_BYTES)
    compounds = (
        _extract_compounds(yaml.safe_load(compounds_yaml.decode("utf-8")))
        if compounds_yaml is not None
        else _MINIMAL_COMPOUNDS
    )
    alias_groups, directions = (
        _extract_aliases(yaml.safe_load(aliases_yaml.decode("utf-8")))
        if aliases_yaml is not None
        else (_MINIMAL_ALIAS_GROUPS, {})
    )
    stopwords = (
        _extract_stopwords(yaml.safe_load(stopwords_yaml.decode("utf-8")))
        if stopwords_yaml is not None
        else _MINIMAL_STOPWORDS
    )
    return build_vocab_bundle(
        version=version,
        compounds=compounds,
        alias_groups=alias_groups,
        directions=directions,
        stopwords=stopwords,
    )


def _is_usable_term(term: str, stopwords: frozenset[str]) -> bool:
    if not term or term in stopwords:
        return False
    return not (len(term) == 1 and term.isascii())


def _cjk_terms(span: str, vocab: VocabBundle) -> dict[str, float]:
    terms: dict[str, float] = {}
    pos = 0
    while pos < len(span):
        phrase = next((key for key in vocab.cjk_phrase_keys if span.startswith(key, pos)), None)
        if phrase is not None:
            if phrase not in vocab.stopwords:
                terms[phrase] = 1.0
            pos += len(phrase)
            continue
        bigram = span[pos : pos + 2]
        if len(bigram) == 2 and bigram[1] not in vocab.stopwords:
            terms[bigram] = 0.18
        pos += 1
    return terms


def _expand_raw_token(raw_tok: str, vocab: VocabBundle) -> dict[str, float]:
    if _CJK_SPAN_RE.fullmatch(raw_tok):
        return _cjk_terms(raw_tok, vocab)

    lower = raw_tok.lower()
    terms = {lower: 1.0}
    if raw_tok.startswith("aclnn") and len(lower) > len("aclnn"):
        terms[lower.removeprefix("aclnn")] = 0.85
    parts = set(_SEP_SPLIT_RE.split(raw_tok)) - {""}
    for part in sorted(parts):
        terms.setdefault(part.lower(), 0.55)
        for sub in _SUBWORD_RE.findall(part):
            # A numeric suffix inside an operator/SKU does not name a runtime error.
            if not sub.isdecimal():
                terms.setdefault(sub.lower(), 0.30)
    for seed in tuple(terms):
        for extra in vocab.compounds.get(seed, ()):
            terms.setdefault(extra, terms[seed] * 0.35)
    return {term: weight for term, weight in terms.items() if _is_usable_term(term, vocab.stopwords)}


def _token_groups(text: str, vocab: VocabBundle) -> Iterator[dict[str, float]]:
    """Augment the anchor once, retaining the original component frequencies."""
    previous_end = 0
    for match in _TOKEN_RE.finditer(text):
        raw = match[0]
        terms = _expand_raw_token(raw, vocab)
        if vocab.mixed_aliases and raw.isascii():
            for window in vocab.mixed_aliases.get(raw.lower(), ()):
                start = match.start() - window.before
                end = match.end() + window.after
                if start < previous_end or end > len(text):
                    continue
                literal = text[start:end].lower()
                if literal not in window.literals or literal in vocab.stopwords:
                    continue
                if literal[-1].isascii() and _IDENTIFIER_TAIL_RE.match(text, end):
                    continue
                terms[literal] = 1.0
                previous_end = end
                break
        yield terms


def tokenize_counts(
    text: str,
    vocab: VocabBundle | None = None,
    *,
    expand_aliases: bool = False,
) -> dict[str, int]:
    """Deterministically tokenize text into term frequency counts.

    Indexing uses expand_aliases=False to keep snapshots compact; queries expand aliases via
    tokenize_query_weights (or expand_aliases=True for unweighted counts).
    """
    if not text:
        return {}
    active_vocab = _DEFAULT_VOCAB if vocab is None else vocab
    counts: dict[str, int] = {}
    for terms in _token_groups(text, active_vocab):
        local_terms = set(terms)
        if expand_aliases:
            bridge_terms: set[str] = set()
            for term in local_terms:
                for target in active_vocab.aliases.get(term, ()):
                    if _is_usable_term(target, active_vocab.stopwords):
                        bridge_terms.add(target)
            local_terms.update(bridge_terms)
        for term in local_terms:
            counts[term] = counts.get(term, 0) + 1
    return counts


def tokenize_query_weights(
    text: str,
    vocab: VocabBundle | None = None,
) -> dict[str, float]:
    """Tokenize a query string into weighted terms (1.0 direct, 0.7x directional CJK-EN bridge)."""
    if not text:
        return {}
    active_vocab = _DEFAULT_VOCAB if vocab is None else vocab
    weights: dict[str, float] = {}
    for group in _token_groups(text, active_vocab):
        for term, weight in group.items():
            direct = weight * 0.35 if _CJK_SPAN_RE.fullmatch(term) and term in active_vocab.aliases else weight
            weights[term] = max(weights.get(term, 0.0), direct)
            for target in active_vocab.aliases.get(term, ()):
                if _is_usable_term(target, active_vocab.stopwords):
                    weights[target] = max(weights.get(target, 0.0), weight * ALIAS_BRIDGE_WEIGHT)
    if _ACLGRAPH_QUERY_TRIGGER.search(text):
        weights["aclgraph"] = 1.0
    if "aclgraph" in weights:
        for phrase, terms in _ACLGRAPH_QUERY_ALIASES.items():
            if phrase in text:
                for term in terms:
                    weights[term] = max(weights.get(term, 0.0), ALIAS_BRIDGE_WEIGHT)
    return weights
