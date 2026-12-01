# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only safetensors header inspection for weight accounting.

[Role]
Parse only the 8-byte little-endian header length, the JSON header, and file
metadata.  Tensor payload bytes are never read, written, converted, or moved.
The manifest is consumed by the P3 weight source in ``memory_profile.py``.

[Invariants]
- A header is accepted only when its declared length fits the actual file.
- Tensor byte ranges come from ``data_offsets``; overlapping ranges are an
  error, and ranges beyond the payload are an error.
- Unknown dtypes are reported with ``bytes_per_element=None``; they are never
  silently treated as two bytes.
- Per-device sizes are rule-based sharding inference for col/row/expert
  parallel tensors.  They are labelled as inference, not hardware measurement.
- Catch-all categories (``other`` / ``attn_other`` / ``moe_other`` /
  ``mtp_other``) have no shard rule; they raise instead of guessing.
  Projection names match dotted path segments (``q_proj``, not
  ``not_q_proj``), including vision.  Known Qwen / MLA / ViT names
  (``in_proj_a`` / ``in_proj_b`` / ``in_proj_qkvz`` / ``in_proj_ba``,
  ``norm1`` / ``norm2``, ``fc1`` / ``fc2``, ``merger.mlp`` / ``ln_q``,
  ``q_a_layernorm``, ``kv_a_proj_with_mqa``, ``shared_expert_gate``,
  CLIP / LLaVA / ViT ``query`` / ``dense`` / ``classifier`` /
  ``mask_token``) keep explicit shard rules; other leftovers still raise.

[Timeouts & Locks]
No subprocess, network, lock, sleep, or unbounded read.  At most
``max_files`` files and ``max_header_bytes`` per header are examined.

[Side-Effect Policy]
The model directory is opened read-only.  This module only returns data and
never modifies model files; CLI usage is exposed via ``mindie-profiler memory weights``.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "mindie-weight-inspection/1"
DEFAULT_MAX_HEADER_BYTES = 100_000_000
DEFAULT_MAX_FILES = 4096
DEFAULT_MAX_TENSORS = 1_000_000

DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "U32": 4,
    "I32": 4,
    "U64": 8,
    "I64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2FNUZ": 1,
}

SHARD_COL_PARALLEL = "col_parallel"
SHARD_ROW_PARALLEL = "row_parallel"
SHARD_EXPERT_PARALLEL = "expert_parallel"
SHARD_REPLICATED = "replicated"
_SHARD_STRATEGIES = (SHARD_COL_PARALLEL, SHARD_ROW_PARALLEL, SHARD_EXPERT_PARALLEL, SHARD_REPLICATED)

CATEGORY_DISPLAY = {
    "embedding": "Embedding",
    "lm_head": "LM Head",
    "attn_q": "Attention Q",
    "attn_k": "Attention K",
    "attn_v": "Attention V",
    "attn_o": "Attention O",
    "attn_conv": "Attention Conv",
    "attn_kv_compress": "Attention KV Compress",
    "attn_other": "Attention Other",
    "linear_attn_qkv": "Linear Attn QKV",
    "linear_attn_proj": "Linear Attn Proj (Z/O)",
    "linear_attn_conv": "Linear Attn Conv1d",
    "linear_attn_param": "Linear Attn Param",
    "ffn": "FFN (Dense)",
    "moe_expert": "MoE Experts",
    "moe_shared_expert": "MoE Shared Expert",
    "moe_gate": "MoE Router Gate",
    "moe_other": "MoE Other",
    "norm": "LayerNorm / RMSNorm",
    "vision": "Vision Encoder",
    "mtp_expert": "MTP Experts",
    "mtp_shared_expert": "MTP Shared Expert",
    "mtp_gate": "MTP Router Gate",
    "mtp_attn": "MTP Attention",
    "mtp_fc": "MTP FC Proj",
    "mtp_norm": "MTP Norm",
    "mtp_other": "MTP Other",
    "quant_param": "Quant Scales/ZP",
    "other": "Other",
}

CATEGORY_ORDER = [
    "embedding", "lm_head",
    "attn_q", "attn_k", "attn_v", "attn_o",
    "attn_conv", "attn_kv_compress", "attn_other",
    "linear_attn_qkv", "linear_attn_proj", "linear_attn_conv", "linear_attn_param",
    "ffn",
    "moe_expert", "moe_shared_expert", "moe_gate", "moe_other",
    "norm", "vision",
    "mtp_expert", "mtp_shared_expert", "mtp_gate", "mtp_attn", "mtp_fc", "mtp_norm", "mtp_other",
    "quant_param", "other",
]


class SafetensorsError(ValueError):
    """A safetensors header or range is structurally invalid."""


class UnresolvedShardError(ValueError):
    """A tensor name has no explicit sharding rule."""

    def __init__(self, names: list[str], *, categories: Mapping[str, str] | None = None) -> None:
        listed = ", ".join(repr(name) for name in names)
        super().__init__(f"unresolved shard strategy for tensors: {listed}")
        self.names = list(names)
        self.categories = dict(categories or {})


_UNRESOLVED_SHARD_CATEGORIES = frozenset({
    "other", "attn_other", "moe_other", "mtp_other",
})
_Q_PROJ_PARTS = ("q_proj", "q_a_proj", "q_b_proj")
_K_PROJ_PARTS = ("k_proj", "k_a_proj", "k_b_proj")
_V_PROJ_PARTS = ("v_proj", "v_a_proj", "v_b_proj")
_O_PROJ_PARTS = ("o_proj", "out_proj")
_COL_FFN_PARTS = ("gate_proj", "up_proj", "w1", "w3")
_ROW_FFN_PARTS = ("down_proj", "w2")
_LINEAR_ATTN_COL_PARTS = ("a_log", "dt_bias")
_ATTN_NORM_PARTS = ("q_norm", "k_norm", "q_a_layernorm")
_MLA_COMPRESS_PARTS = ("kv_a_layernorm", "kv_b_proj", "kv_a_proj", "kv_a_proj_with_mqa")
_LINEAR_ATTN_IN_PROJ_PARTS = (
    "in_proj_qkv", "in_proj_qkvz", "in_proj_a", "in_proj_b", "in_proj_ba",
)
_VISION_COL_PARTS = (
    "qkv", "query", "key", "value", "linear_fc1", "fc1", "c_fc", "gate_up", "linear_1",
) + _COL_FFN_PARTS + _Q_PROJ_PARTS + _K_PROJ_PARTS + _V_PROJ_PARTS
_VISION_ROW_PARTS = (
    "linear_fc2", "fc2", "c_proj", "linear_2",
) + _ROW_FFN_PARTS + _O_PROJ_PARTS
_VISION_REPLICATED_PARTS = (
    "patch_embed", "pos_embed", "class_embedding", "cls_token", "mask_token",
    "patch_embedding", "patch_embeddings", "position_embedding", "position_embeddings",
    "classifier", "score",
)
_EXACT_NORM_PARTS = frozenset({
    "norm", "layernorm", "layer_norm", "rmsnorm", "ln_q",
    "pre_layrnorm", "post_layrnorm", "pre_layernorm", "post_layernorm",
    "layernorm_before", "layernorm_after",
})


def _name_parts(name: str) -> tuple[str, ...]:
    return tuple(part for part in name.lower().split(".") if part)


def _has_part(name: str, *tokens: str) -> bool:
    parts = set(_name_parts(name))
    return any(token in parts for token in tokens)


def _is_norm_segment(part: str) -> bool:
    if part in _EXACT_NORM_PARTS:
        return True
    if part.startswith("norm") and part[4:].isdigit():
        return True
    if part.startswith("ln_") and part[3:].isdigit():
        return True
    if part.startswith("layer_norm") and part[len("layer_norm"):].isdigit():
        return True
    return False


def _has_norm_segment(name: str) -> bool:
    return any(_is_norm_segment(part) for part in _name_parts(name))


def _sequential_linear_index(name: str) -> str | None:
    """Return the nn.Sequential index for ``mlp.N.weight`` / ``mlp.N.bias``."""
    parts = _name_parts(name)
    if len(parts) < 3 or parts[-1] not in ("weight", "bias"):
        return None
    if parts[-3] == "mlp" and parts[-2].isdigit():
        return parts[-2]
    return None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_exact(handle: Any, size: int) -> bytes:
    """Read up to size bytes, retrying short reads without reading ahead."""
    chunks: list[bytes] = []
    while size > 0:
        chunk = handle.read(size)
        if not chunk:
            break
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def read_safetensors_header(
    path: str | Path,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    with_sizes: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], int, int]:
    """Read a safetensors JSON header without reading tensor payload.

    By default this returns the header dict, matching the reference skill's
    interface.  ``with_sizes=True`` also returns ``(header, header_bytes,
    payload_bytes)`` so callers can validate tensor ranges.  Raises
    ``SafetensorsError`` for short files, impossible lengths, invalid JSON, or
    a non-object header.
    """
    if not _is_int(max_header_bytes) or max_header_bytes <= 0:
        raise ValueError("max_header_bytes must be a positive integer")
    file_path = Path(path)
    try:
        if not stat.S_ISREG(file_path.stat().st_mode):
            raise SafetensorsError(f"not a regular file: {file_path}")
        with file_path.open("rb", buffering=0) as handle:
            file_bytes = os.fstat(handle.fileno()).st_size
            prefix = _read_exact(handle, 8)
            if len(prefix) != 8:
                raise SafetensorsError(f"truncated length prefix: {file_path}")
            header_len = int.from_bytes(prefix, "little")
            if not 0 < header_len <= max_header_bytes or header_len > file_bytes - 8:
                raise SafetensorsError(f"invalid header length {header_len}: {file_path}")
            raw_header = _read_exact(handle, header_len)
    except TimeoutError:
        raise
    except OSError as exc:
        raise SafetensorsError(f"cannot read {file_path}: {exc}") from exc
    if len(raw_header) != header_len:
        raise SafetensorsError(f"truncated header JSON: {file_path}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"invalid header JSON in {file_path}: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsError(f"header is not a JSON object: {file_path}")
    if with_sizes:
        header_bytes = 8 + header_len
        return header, header_bytes, file_bytes - header_bytes
    return header


def parse_tensor_info(
    header: Mapping[str, Any],
    *,
    payload_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Validate a header and return tensor metadata sorted by data offset."""
    if not isinstance(header, Mapping):
        raise SafetensorsError("header must be a mapping")
    metadata = header.get("__metadata__")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise SafetensorsError("__metadata__ must be a mapping when present")

    tensors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name:
            raise SafetensorsError("tensor name must be a non-empty string")
        if name in seen:
            raise SafetensorsError(f"duplicate tensor name: {name}")
        seen.add(name)
        if not isinstance(info, Mapping):
            raise SafetensorsError(f"tensor {name!r} metadata is not a mapping")
        dtype = info.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise SafetensorsError(f"tensor {name!r} has no dtype")
        shape = info.get("shape")
        if not isinstance(shape, list) or any(not _is_int(d) or d < 0 for d in shape):
            raise SafetensorsError(f"tensor {name!r} has invalid shape")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not _is_int(v) or v < 0 for v in offsets)
            or offsets[1] < offsets[0]
        ):
            raise SafetensorsError(f"tensor {name!r} has invalid data_offsets")
        start, end = offsets
        if payload_bytes is not None and end > payload_bytes:
            raise SafetensorsError(
                f"tensor {name!r} ends at {end}, past payload size {payload_bytes}"
            )
        numel = 1
        for dim in shape:
            numel *= dim
        bpe = DTYPE_SIZES.get(dtype)
        expected = None if bpe is None else numel * bpe
        tensors.append({
            "name": name,
            "dtype": dtype,
            "shape": list(shape),
            "numel": numel,
            "data_offsets": [start, end],
            "byte_size": end - start,
            "bytes_per_element": bpe,
            "expected_byte_size": expected,
            "size_matches_dtype": expected is None or expected == end - start,
            "source": "safetensors_header",
            "unit": "byte",
        })

    ordered = sorted(tensors, key=lambda item: (item["data_offsets"][0], item["name"]))
    previous_end = 0
    for index, item in enumerate(ordered):
        start, end = item["data_offsets"]
        if index and start < previous_end:
            raise SafetensorsError(
                f"overlapping data_offsets: {item['name']!r} starts at {start}, "
                f"previous range ends at {previous_end}"
            )
        previous_end = end
    return ordered


def classify_tensor(name: str) -> str:
    """Classify a tensor name into a component category."""
    lowered = name.lower()
    if (
        "visual" in lowered or "vision" in lowered or "vit." in lowered
        or "image_encoder" in lowered or _has_part(name, "multi_modal_projector")
    ):
        return "vision"
    if "mtp" in lowered:
        if _has_part(name, "shared_expert_gate"):
            return "mtp_gate"
        if ".experts." in lowered and "shared_expert" not in lowered:
            return "mtp_expert"
        if "shared_expert" in lowered:
            return "mtp_shared_expert"
        if ".gate." in lowered:
            return "mtp_gate"
        if "norm" in lowered:
            return "mtp_norm"
        if ".self_attn." in lowered or ".attention." in lowered:
            if _has_part(name, *_Q_PROJ_PARTS, *_K_PROJ_PARTS, *_V_PROJ_PARTS, *_O_PROJ_PARTS, "kv_b_proj"):
                return "mtp_attn"
            return "mtp_other"
        if ".fc." in lowered:
            return "mtp_fc"
        if ".mlp." in lowered or ".feed_forward." in lowered or ".ffn." in lowered:
            if _has_part(name, *_COL_FFN_PARTS, *_ROW_FFN_PARTS):
                return "ffn"
            return "mtp_other"
        return "mtp_other"
    if "embed_tokens" in lowered or "wte." in lowered:
        return "embedding"
    if "lm_head" in lowered or _has_part(name, "classifier", "score"):
        return "lm_head"
    if ".linear_attn." in lowered:
        if _has_part(name, *_LINEAR_ATTN_IN_PROJ_PARTS):
            return "linear_attn_qkv"
        if _has_part(name, "in_proj_z", "out_proj"):
            return "linear_attn_proj"
        if _has_part(name, "conv", "conv1d"):
            return "linear_attn_conv"
        return "linear_attn_param"
    if ".self_attn." in lowered or ".attention." in lowered or ".attn." in lowered:
        if _has_part(name, *_Q_PROJ_PARTS):
            return "attn_q"
        if _has_part(name, *_K_PROJ_PARTS):
            return "attn_k"
        if _has_part(name, *_V_PROJ_PARTS):
            return "attn_v"
        if _has_part(name, *_O_PROJ_PARTS):
            return "attn_o"
        if _has_part(name, "conv", "conv1d"):
            return "attn_conv"
        if _has_part(name, *_MLA_COMPRESS_PARTS):
            return "attn_kv_compress"
        if _has_part(name, *_ATTN_NORM_PARTS):
            return "norm"
        return "attn_other"
    if ".mlp." in lowered or ".feed_forward." in lowered or ".ffn." in lowered:
        if _has_part(name, "shared_expert_gate"):
            return "moe_gate"
        if "expert" in lowered:
            return "moe_shared_expert" if "shared_expert" in lowered else "moe_expert"
        if "gate" in lowered and not any(token in lowered for token in ("proj", "up", "down")):
            return "moe_gate"
        return "ffn"
    if "block_sparse_moe" in lowered or "moe" in lowered:
        if _has_part(name, "shared_expert_gate"):
            return "moe_gate"
        if "expert" in lowered:
            return "moe_shared_expert" if "shared" in lowered else "moe_expert"
        if "gate" in lowered:
            return "moe_gate"
        return "moe_other"
    if "layernorm" in lowered or "layer_norm" in lowered or "norm" in lowered or "ln_" in lowered:
        return "norm"
    if "scale" in lowered or "zero_point" in lowered or "quant_" in lowered:
        return "quant_param"
    return "other"


def classify_shard_strategy(name: str, category: str) -> str:
    """Rule-based shard inference; this is not a hardware measurement."""
    if category in _UNRESOLVED_SHARD_CATEGORIES:
        raise UnresolvedShardError([name], categories={name: category})
    if category in ("norm", "quant_param", "moe_gate", "attn_conv"):
        return SHARD_REPLICATED
    if category == "moe_expert":
        return SHARD_EXPERT_PARALLEL
    if category == "attn_q":
        if not _has_part(name, *_Q_PROJ_PARTS):
            raise UnresolvedShardError([name], categories={name: category})
        return SHARD_COL_PARALLEL
    if category == "attn_k":
        if not _has_part(name, *_K_PROJ_PARTS):
            raise UnresolvedShardError([name], categories={name: category})
        return SHARD_COL_PARALLEL
    if category == "attn_v":
        if not _has_part(name, *_V_PROJ_PARTS):
            raise UnresolvedShardError([name], categories={name: category})
        return SHARD_COL_PARALLEL
    if category == "attn_kv_compress":
        if not _has_part(name, *_MLA_COMPRESS_PARTS):
            raise UnresolvedShardError([name], categories={name: category})
        return SHARD_COL_PARALLEL
    if category == "attn_o":
        if not _has_part(name, *_O_PROJ_PARTS):
            raise UnresolvedShardError([name], categories={name: category})
        return SHARD_ROW_PARALLEL
    if category == "linear_attn_qkv":
        return SHARD_COL_PARALLEL
    if category == "linear_attn_proj":
        return SHARD_ROW_PARALLEL if _has_part(name, "out_proj") else SHARD_COL_PARALLEL
    if category == "linear_attn_conv":
        return SHARD_COL_PARALLEL
    if category == "linear_attn_param":
        if _has_part(name, *_LINEAR_ATTN_COL_PARTS):
            return SHARD_COL_PARALLEL
        if _has_norm_segment(name):
            return SHARD_REPLICATED
        raise UnresolvedShardError([name], categories={name: category})
    if category in ("ffn", "moe_shared_expert", "mtp_shared_expert", "mtp_fc"):
        if _has_part(name, *_COL_FFN_PARTS):
            return SHARD_COL_PARALLEL
        if _has_part(name, *_ROW_FFN_PARTS):
            return SHARD_ROW_PARALLEL
        parts = _name_parts(name)
        if category == "mtp_fc" and "fc" in parts and parts[-1] in ("weight", "bias"):
            return SHARD_COL_PARALLEL
        raise UnresolvedShardError([name], categories={name: category})
    if category == "embedding":
        return SHARD_COL_PARALLEL
    if category == "lm_head":
        if _has_part(name, "classifier", "score"):
            return SHARD_REPLICATED
        return SHARD_COL_PARALLEL
    if category == "vision":
        parts = _name_parts(name)
        if _has_norm_segment(name) or _has_part(name, *_VISION_REPLICATED_PARTS):
            return SHARD_REPLICATED
        if _has_part(name, *_VISION_COL_PARTS):
            return SHARD_COL_PARALLEL
        if _has_part(name, *_VISION_ROW_PARTS):
            return SHARD_ROW_PARALLEL
        if _has_part(name, "dense"):
            return (
                SHARD_COL_PARALLEL if _has_part(name, "intermediate")
                else SHARD_ROW_PARALLEL
            )
        seq = _sequential_linear_index(name)
        if seq is not None:
            return SHARD_COL_PARALLEL if seq == "0" else SHARD_ROW_PARALLEL
        if "proj" in parts and parts[-1] in ("weight", "bias"):
            return SHARD_ROW_PARALLEL
        raise UnresolvedShardError([name], categories={name: category})
    if category == "mtp_expert":
        return SHARD_EXPERT_PARALLEL
    if category in ("mtp_gate", "mtp_norm"):
        return SHARD_REPLICATED
    if category == "mtp_attn":
        if _has_part(name, *_O_PROJ_PARTS):
            return SHARD_ROW_PARALLEL
        if _has_part(name, *_Q_PROJ_PARTS, *_K_PROJ_PARTS, *_V_PROJ_PARTS, "kv_b_proj"):
            return SHARD_COL_PARALLEL
        raise UnresolvedShardError([name], categories={name: category})
    raise UnresolvedShardError([name], categories={name: category})


def _resolve_ep(
    tp: int,
    dp: int,
    ep: int | None,
    enable_expert_parallel: bool,
) -> int:
    if not _is_int(tp) or tp <= 0:
        raise ValueError("tp must be a positive integer")
    if not _is_int(dp) or dp <= 0:
        raise ValueError("dp must be a positive integer")
    if ep is not None:
        if not _is_int(ep) or ep <= 0:
            raise ValueError("ep must be a positive integer")
        return ep
    return tp * dp if enable_expert_parallel else tp


def compute_per_device_bytes(
    tensors: Iterable[Mapping[str, Any]],
    *,
    tp: int = 1,
    dp: int = 1,
    ep: int | None = None,
    enable_expert_parallel: bool = False,
    require_strategy: bool = False,
) -> dict[str, Any]:
    """Sum inferred per-device bytes for already-classified tensors."""
    ep = _resolve_ep(tp, dp, ep, enable_expert_parallel)
    total = 0.0
    per_device = 0.0
    categories: dict[str, dict[str, Any]] = {}
    unresolved: list[str] = []
    unresolved_categories: dict[str, str] = {}
    classified: list[tuple[Mapping[str, Any], str, str, float]] = []
    for item in tensors:
        if not isinstance(item, Mapping):
            raise ValueError("tensor row must be an object")
        size = item.get("byte_size")
        if (not isinstance(size, int) or isinstance(size, bool) or size < 0):
            raise ValueError(f"invalid byte_size for {item.get('name')!r}")
        name = str(item.get("name", ""))
        category = str(item.get("category") or classify_tensor(name))
        strategy = item.get("shard_strategy")
        if strategy is None and not require_strategy:
            try:
                strategy = classify_shard_strategy(name, category)
            except UnresolvedShardError:
                strategy = None
        if strategy not in _SHARD_STRATEGIES:
            unresolved.append(name)
            unresolved_categories[name] = category
            continue
        classified.append((item, category, strategy, size))
    if unresolved:
        raise UnresolvedShardError(unresolved, categories=unresolved_categories)
    for item, category, strategy, size in classified:
        if strategy in (SHARD_COL_PARALLEL, SHARD_ROW_PARALLEL):
            device_size = size / tp
        elif strategy == SHARD_EXPERT_PARALLEL:
            device_size = size / ep
        else:
            device_size = size
        total += size
        per_device += device_size
        bucket = categories.setdefault(category, {
            "total_bytes": 0.0,
            "per_device_bytes": 0.0,
            "tensor_count": 0,
            "dtypes": set(),
            "shard_strategies": set(),
        })
        bucket["total_bytes"] += size
        bucket["per_device_bytes"] += device_size
        bucket["tensor_count"] += 1
        bucket["dtypes"].add(str(item.get("dtype", "?")))
        bucket["shard_strategies"].add(strategy)
    ordered = []
    for key in CATEGORY_ORDER:
        if key not in categories:
            continue
        bucket = categories[key]
        ordered.append({
            "category": key,
            "display_name": CATEGORY_DISPLAY.get(key, key),
            "total_bytes": bucket["total_bytes"],
            "total_gib": bucket["total_bytes"] / (1024 ** 3),
            "per_device_bytes": bucket["per_device_bytes"],
            "per_device_gib": bucket["per_device_bytes"] / (1024 ** 3),
            "tensor_count": bucket["tensor_count"],
            "dtypes": sorted(bucket["dtypes"]),
            "shard_strategies": sorted(bucket["shard_strategies"]),
        })
    return {
        "source": "safetensors_file_headers",
        "sharding": "rule_based_inference",
        "total_bytes": total,
        "total_gib": total / (1024 ** 3),
        "per_device_bytes": per_device,
        "per_device_gib": per_device / (1024 ** 3),
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "categories": ordered,
    }


def inspect_weights(
    model_dir: str | Path,
    *,
    tp: int = 1,
    dp: int = 1,
    ep: int | None = None,
    enable_expert_parallel: bool = False,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
    max_tensors: int = DEFAULT_MAX_TENSORS,
    include_tensors: bool = True,
) -> dict[str, Any]:
    """Inspect every top-level ``*.safetensors`` file in read-only mode."""
    effective_ep = _resolve_ep(tp, dp, ep, enable_expert_parallel)
    root = Path(model_dir)
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "error",
        "source": "safetensors_file_headers",
        "read_only": True,
        "model_dir": str(root),
        "unit": "byte",
        "tp": tp,
        "dp": dp,
        "ep": effective_ep,
        "enable_expert_parallel": bool(enable_expert_parallel),
        "files": [],
        "tensors": [],
        "errors": [],
        "limitations": [],
    }
    if not root.is_dir():
        result["error"] = f"model directory does not exist: {root}"
        return result
    files = sorted(root.glob("*.safetensors"))
    if not files:
        result["error"] = "no safetensors files found"
        return result
    if len(files) > max_files:
        result["limitations"].append({
            "code": "file_count_bounded",
            "message": f"examined the first {max_files} of {len(files)} safetensors files",
        })
        files = files[:max_files]

    all_tensors: list[dict[str, Any]] = []
    unresolved_names: list[str] = []
    unresolved_categories: dict[str, str] = {}
    total_header_bytes = 0
    total_payload_bytes = 0
    for file_path in files:
        entry: dict[str, Any] = {"name": file_path.name}
        try:
            header, header_bytes, payload_bytes = read_safetensors_header(
                file_path, max_header_bytes=max_header_bytes, with_sizes=True
            )
            tensors = parse_tensor_info(header, payload_bytes=payload_bytes)
            if len(all_tensors) + len(tensors) > max_tensors:
                raise SafetensorsError(
                    f"tensor count exceeds bound {max_tensors} at {file_path.name}"
                )
            for item in tensors:
                item["source_file"] = file_path.name
                item["category"] = classify_tensor(item["name"])
                try:
                    item["shard_strategy"] = classify_shard_strategy(item["name"], item["category"])
                except UnresolvedShardError:
                    item["shard_strategy"] = None
                    unresolved_names.append(item["name"])
                    unresolved_categories[item["name"]] = item["category"]
                if item["bytes_per_element"] is None:
                    result["limitations"].append({
                        "code": "unknown_dtype",
                        "message": f"unknown dtype {item['dtype']!r} for {item['name']!r}",
                        "tensor": item["name"],
                    })
                elif not item["size_matches_dtype"]:
                    result["limitations"].append({
                        "code": "dtype_size_mismatch",
                        "message": (
                            f"{item['name']!r} declares {item['byte_size']} bytes, "
                            f"shape/dtype implies {item['expected_byte_size']}"
                        ),
                        "tensor": item["name"],
                    })
            all_tensors.extend(tensors)
            entry.update({
                "header_bytes": header_bytes,
                "payload_bytes": payload_bytes,
                "tensor_count": len(tensors),
                "status": "ok",
            })
            total_header_bytes += header_bytes
            total_payload_bytes += payload_bytes
        except TimeoutError:
            raise
        except (OSError, SafetensorsError) as exc:
            entry.update({"status": "error", "error": str(exc)})
            result["errors"].append({"file": file_path.name, "message": str(exc)})
        result["files"].append(entry)

    if not all_tensors:
        result["error"] = "no readable safetensors headers"
        return result
    if unresolved_names:
        result["status"] = "error"
        result["error"] = str(UnresolvedShardError(unresolved_names, categories=unresolved_categories))
        result["unresolved_shard_tensors"] = unresolved_names
        result["tensors"] = all_tensors if include_tensors else []
        return result

    per_device = compute_per_device_bytes(
        all_tensors, tp=tp, dp=dp, ep=ep, enable_expert_parallel=enable_expert_parallel
    )
    result.update({
        "status": "ok" if not result["errors"] else "partial",
        "num_safetensors_files": len(files),
        "readable_files": sum(1 for item in result["files"] if item.get("status") == "ok"),
        "total_tensors": len(all_tensors),
        "total_bytes": per_device["total_bytes"],
        "total_gib": per_device["total_gib"],
        "per_device_bytes": per_device["per_device_bytes"],
        "per_device_gib": per_device["per_device_gib"],
        "header_bytes": total_header_bytes,
        "payload_bytes": total_payload_bytes,
        "categories": per_device["categories"],
        "sharding": per_device["sharding"],
        "tensors": all_tensors if include_tensors else [],
    })
    return result


__all__ = [
    "DTYPE_SIZES",
    "SafetensorsError",
    "UnresolvedShardError",
    "classify_shard_strategy",
    "classify_tensor",
    "compute_per_device_bytes",
    "inspect_weights",
    "parse_tensor_info",
    "read_safetensors_header",
]
