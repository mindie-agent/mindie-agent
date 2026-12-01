# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Deterministic tokenizer with externalized vocab/, subword splitting, and bidirectional CJK-EN bridge.

[Invariants]
- Loads externalized vocab/ files (ascend_compounds.yaml, cjk_en_aliases.yaml, stopwords.yaml)
  via core.io.safe_read_bounded; falls back to minimal built-in vocab when offline/unseeded.
- Splits camelCase, snake_case, separator-delimited, and numeric boundary subwords deterministically.
- Expands bidirectional CJK-EN concept bridges at query time with 0.7x bridge weight while keeping
  document term_freqs compact.
- Zero sqlite3 or state_store imports; zero disk writes.
[Timeouts & Locks] None (pure read-only file loading and CPU tokenization).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    ("预填充", "解码", "prefill", "decode"),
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
class VocabBundle:
    """Immutable deterministic vocabulary bundle for tokenization and CJK-EN bridging."""

    version: str
    vocab_digest: str
    compounds: Mapping[str, tuple[str, ...]]
    aliases: Mapping[str, tuple[str, ...]]
    stopwords: frozenset[str]
    cjk_phrase_keys: tuple[str, ...] = ()


def build_vocab_bundle(
    *,
    version: str,
    compounds: Mapping[str, Sequence[str]],
    alias_groups: Sequence[Sequence[str]],
    stopwords: Sequence[str] | frozenset[str],
) -> VocabBundle:
    """Build an immutable VocabBundle with bidirectional alias expansion and digest."""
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
                if other != term:
                    bucket.add(other)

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
                for term in norm_aliases
                if len(term) >= 2 and bool(_CJK_SPAN_RE.match(term))
            ),
            key=lambda s: (-len(s), s),
        )
    )

    digest_payload = json.dumps(
        {
            "version": version,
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


def _read_yaml_file(path: Path, root: Path) -> Any:
    res = safe_read_bounded(path, root=root, max_bytes=_MAX_VOCAB_FILE_BYTES)
    if res.truncated:
        raise ValueError(f"Vocab file exceeds {_MAX_VOCAB_FILE_BYTES} bytes: {path}")
    return yaml.safe_load(res.data.decode("utf-8"))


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


def _extract_alias_groups(raw: Any) -> list[Sequence[str]]:
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        for key in ("groups", "aliases", "cjk_en_aliases"):
            if key in raw:
                raw = raw[key]
                break
    if isinstance(raw, list):
        groups: list[Sequence[str]] = []
        for entry in raw:
            if isinstance(entry, (list, tuple)):
                groups.append(entry)
            elif isinstance(entry, Mapping):
                terms = entry.get("terms")
                if isinstance(terms, (list, tuple)):
                    groups.append(terms)
        return groups
    if isinstance(raw, Mapping):
        groups = []
        for key, val in raw.items():
            if isinstance(val, (list, tuple)):
                groups.append([str(key), *[str(v) for v in val]])
        return groups
    raise ValueError("cjk_en_aliases.yaml must be a list of concept groups or mapping")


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

    version = "1.0.0"
    manifest_path = root / "vocab-manifest.json"
    if manifest_path.is_file():
        m_res = safe_read_bounded(manifest_path, root=root, max_bytes=65_536)
        if m_res.truncated:
            raise ValueError(f"vocab-manifest.json exceeds 64 KiB: {manifest_path}")
        manifest = json.loads(m_res.data.decode("utf-8"))
        if not isinstance(manifest, Mapping) or manifest.get("schema") != "mindie-vocab/1":
            raise ValueError(f"Invalid vocab-manifest.json schema in {manifest_path}")
        raw_ver = manifest.get("version")
        if isinstance(raw_ver, str) and raw_ver.strip():
            version = raw_ver.strip()

    compounds_path = root / "ascend_compounds.yaml"
    aliases_path = root / "cjk_en_aliases.yaml"
    stopwords_path = root / "stopwords.yaml"

    compounds = (
        _extract_compounds(_read_yaml_file(compounds_path, root))
        if compounds_path.is_file()
        else _MINIMAL_COMPOUNDS
    )
    alias_groups = (
        _extract_alias_groups(_read_yaml_file(aliases_path, root))
        if aliases_path.is_file()
        else _MINIMAL_ALIAS_GROUPS
    )
    stopwords = (
        _extract_stopwords(_read_yaml_file(stopwords_path, root))
        if stopwords_path.is_file()
        else _MINIMAL_STOPWORDS
    )
    return build_vocab_bundle(
        version=version,
        compounds=compounds,
        alias_groups=alias_groups,
        stopwords=stopwords,
    )


def _is_usable_term(term: str, stopwords: frozenset[str]) -> bool:
    if not term or term in stopwords:
        return False
    return not (len(term) == 1 and term.isascii())


def _expand_raw_token(raw_tok: str, vocab: VocabBundle) -> set[str]:
    local_terms: set[str] = set()
    if _CJK_SPAN_RE.match(raw_tok):
        length = len(raw_tok)
        if length <= 6:
            local_terms.add(raw_tok)
        for i in range(length - 1):
            local_terms.add(raw_tok[i : i + 2])
        for phrase in vocab.cjk_phrase_keys:
            if len(phrase) <= length and phrase in raw_tok:
                local_terms.add(phrase)
    else:
        lower = raw_tok.lower()
        local_terms.add(lower)
        sep_parts = [p for p in _SEP_SPLIT_RE.split(raw_tok) if p]
        for part in sep_parts:
            part_lower = part.lower()
            local_terms.add(part_lower)
            for sub in _SUBWORD_RE.findall(part):
                local_terms.add(sub.lower())

        compound_seeds = list(local_terms)
        for seed in compound_seeds:
            extra = vocab.compounds.get(seed)
            if extra:
                local_terms.update(extra)

    return {t for t in local_terms if _is_usable_term(t, vocab.stopwords)}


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
    for match in _TOKEN_RE.finditer(text):
        local_terms = _expand_raw_token(match.group(0), active_vocab)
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
    """Tokenize a query string into weighted terms (1.0 direct, 0.7x bidirectional CJK-EN bridge)."""
    if not text:
        return {}
    active_vocab = _DEFAULT_VOCAB if vocab is None else vocab
    direct_counts = tokenize_counts(text, active_vocab, expand_aliases=False)
    weights: dict[str, float] = {term: 1.0 for term in direct_counts}

    for term in list(direct_counts.keys()):
        for bridged in active_vocab.aliases.get(term, ()):
            if not _is_usable_term(bridged, active_vocab.stopwords):
                continue
            if bridged not in weights:
                weights[bridged] = ALIAS_BRIDGE_WEIGHT
            if _CJK_SPAN_RE.match(bridged) and len(bridged) > 2:
                for i in range(len(bridged) - 1):
                    bigram = bridged[i : i + 2]
                    if _is_usable_term(bigram, active_vocab.stopwords) and bigram not in weights:
                        weights[bigram] = ALIAS_BRIDGE_WEIGHT
    return weights
