# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-NPU 8-byte safetensors header checkpoint preflight (`check checkpoint`).

[Role] Validate Ascend model checkpoints via 8-byte zero-weight-I/O safetensors headers:
1) shard integrity & truncation, 2) role-based per-Die HBM fit, 3) MoE fake-quantization
OOM trap detection, and 4) Ascend 32-byte Unified Buffer (UB) head_dim alignment, plus
single-round remote in-place execution wrapper.
[Invariants]
- Strictly zero `torch` / `torch_npu` / `safetensors` third-party imports.
- Never reads weight payload bytes beyond 8 + header_bytes (reuses core.safetensors_header).
- Rejects shard path traversal outside `model_dir` via `core.platform.is_subpath`.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Header-only reads (<100 ms local, max 100 MiB per shard header); zero locks.
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from decimal import Decimal
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol

from mindie_agent.check.api import (
    CheckpointPreflightReport,
    HardwareArch,
    HardwareArchSource,
    PreflightIssue,
    QuantizationFamily,
    TensorRole,
    TensorRoleBreakdown,
)
from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.platform import is_subpath
from mindie_agent.core.safetensors_header import TensorMeta, read_safetensors_header

__all__ = (
    "MAX_CHECKPOINT_HEADER_BYTES",
    "MAX_REMOTE_SCAN_WIRE_BYTES",
    "RemoteCheckpointRunner",
    "build_remote_checkpoint_scan_script",
    "build_remote_checkpoint_script",
    "check_checkpoint",
    "classify_tensor_role",
    "normalize_hardware_arch",
    "parse_npu_smi_chip_family",
    "parse_target_and_path",
    "scan_checkpoint_headers",
)

MAX_CHECKPOINT_HEADER_BYTES: int = 100 * 1024 * 1024
MAX_REMOTE_SCAN_WIRE_BYTES: int = 200 * 1024
_MAX_METADATA_JSON_BYTES: int = 16 * 1024 * 1024
_SCAN_SCHEMA: str = "mindie-checkpoint-header-scan/1"
_GIB: float = float(1024**3)
_ROLE_ORDER: tuple[TensorRole, ...] = (
    "routed_expert",
    "shared_expert",
    "attention",
    "lm_head_or_embed",
    "other",
)

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
    "C128": 16,
}

_DTYPE_ALIASES: dict[str, tuple[str, int]] = {
    alias: (tag, width)
    for tag, width, aliases in (
        ("FP8", 1, ("fp8", "float8", "float8_e4m3fn", "float8_e5m2", "f8_e4m3", "f8_e5m2")),
        ("INT8", 1, ("int8", "i8")),
        ("UINT8", 1, ("uint8", "u8")),
        ("FP16", 2, ("fp16", "float16", "f16", "half")),
        ("BF16", 2, ("bf16", "bfloat16")),
        ("FP32", 4, ("fp32", "float32", "f32", "float")),
        ("FP64", 8, ("fp64", "float64", "f64", "double")),
    )
    for alias in aliases
}


_UNQUANTIZED_FLOAT_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32"})
# Number of INT4 or INT8 weights packed into one storage element.
_PACKED_PROJECTION_FACTORS: dict[str, tuple[int, ...]] = {"I32": (8, 4), "I8": (2,), "U8": (2,)}
_QUANT_KEYWORDS: tuple[str, ...] = (
    "W8A8",
    "W4A8",
    "W4A4",
    "W8A16",
    "W4A16",
    "INT8",
    "INT4",
    "FP8",
    "FP4",
    "MXFP",
    "HIF8",
    "ASCEND_QUANT",
    "AWQ",
    "GPTQ",
    "SMOOTHQUANT",
)
_FP8_HEADER_DTYPES: frozenset[str] = frozenset({"F8_E4M3", "F8_E5M2", "F8_E8M0"})
_FP8_SCHEME_TOKENS: tuple[str, ...] = ("FP8", "MXFP", "HIF8", "FP4", "E4M3", "E5M2", "E8M0")
_INT8_SCHEME_TOKENS: tuple[str, ...] = ("INT8", "W8A8", "W4A8", "SMOOTHQUANT")
_NON_QUANT_SCHEME_TAGS: frozenset[str] = frozenset({"FLOAT", "NOT_QUANT", "NONE", "FAQUANT", "FAKQUANT"})
_INT8_ONLY_ARCHES: frozenset[HardwareArch] = frozenset({"A2", "A3", "310P"})
_FP8_ONLY_ARCHES: frozenset[HardwareArch] = frozenset({"A5", "A6"})
_VERSION_STRING_RE = re.compile(r"^\d+(?:\.\d+)+$")
_NPU_SMI_ROW_RE = re.compile(r"^\|\s*(\d+)\s+(?:\|\s*)?([A-Za-z0-9_.\-]+)")
_NPU_SMI_CHIP_COL_RE = re.compile(r"^\|\s*(\d+)\s+(\d+)\s+\|")
_BOARD_FIELD_RE = re.compile(r"^\s*(?:Chip\s+Name|NPU\s+Name)\s*:\s*(\S+)", re.IGNORECASE)
_NPU_SMI_TIMEOUT_S: float = 5.0
_NPU_SMI_MAX_BYTES: int = 256 * 1024
_ROUTED_SEG_RE = re.compile(r"(?:^|\.)(?:experts|w1|w2|w3)(?:\.|$)")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_QUANT_PARAM_SUFFIXES: tuple[str, ...] = (
    ".scale",
    ".scales",
    ".scale_inv",
    ".scale_bias",
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_scale_second",
    ".offset",
    ".weight_offset",
    ".weight_offset_second",
    ".input_scale",
    ".input_offset",
    ".deq_scale",
    ".quant_bias",
    ".act_scale",
    ".kv_scale",
    ".k_scale",
    ".v_scale",
    ".q_scale",
    ".qzeros",
    ".g_idx",
    ".zero_point",
    "_scale",
    "_scales",
    "_scale_inv",
    "_scale_second",
    "_scale_bias",
    "_offset",
    "_offset_second",
    "_quant_bias",
    "_qzeros",
    "_zp",
    "_zero_point",
)
_SCALE_OR_BIAS_SUFFIXES: tuple[str, ...] = (*_QUANT_PARAM_SUFFIXES, ".bias")

RemoteCheckpointRunner = Callable[[str, str, dict[str, Any]], Mapping[str, Any]]


def parse_target_and_path(spec: str) -> tuple[str | None, str]:
    """Split `<target>:<model_dir>` vs local `<model_dir>` safely across POSIX/Windows."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Checkpoint path specification must not be empty")
    if (
        _WIN_DRIVE_RE.match(raw)
        or raw.startswith(("/", "./", "../", "~", "\\"))
        or ":" not in raw
    ):
        return None, raw
    target, remote_path = raw.split(":", 1)
    if not target or not remote_path:
        return None, raw
    return target, remote_path


def classify_tensor_role(name: str) -> TensorRole:
    """Deterministically classify a tensor name into one of the 5 HBM accounting roles."""
    low = name.lower()
    if "shared_expert" in low:
        return "shared_expert"
    if (
        "experts." in low
        or "routed_expert" in low
        or ".mlp.experts" in low
        or "moe.experts" in low
        or _ROUTED_SEG_RE.search(low) is not None
    ):
        return "routed_expert"
    if any(
        tok in low
        for tok in (
            "self_attn",
            "attention",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "kv_a_proj",
            "kv_b_proj",
            "q_a_proj",
            "q_b_proj",
            "qkv_proj",
            "query_key_value",
        )
    ):
        return "attention"
    if any(tok in low for tok in ("embed_tokens", "lm_head", "wte", "word_embeddings")):
        return "lm_head_or_embed"
    return "other"


def _is_routed_weight_projection(tensor: TensorMeta) -> bool:
    low = tensor.name.lower()
    if any(low.endswith(sfx) for sfx in _SCALE_OR_BIAS_SUFFIXES):
        return False
    return len(tensor.shape) >= 2


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    read = safe_read_bounded(path, root=path.resolve().parent, max_bytes=_MAX_METADATA_JSON_BYTES)
    if read.truncated:
        raise ValueError(f"Metadata JSON exceeds {_MAX_METADATA_JSON_BYTES} bytes: {path}")
    parsed = json.loads(read.data.decode("utf-8-sig"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return parsed


def normalize_hardware_arch(raw: str | None) -> HardwareArch | None:
    """Normalize an Ascend chip family or SoC token (`A2`/`A3`/`A5`/`A6`/`310P`)."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    compact = "".join(cleaned.split()).casefold()
    stem = compact[6:] if compact.startswith("ascend") else compact
    if stem.startswith(("a6", "960", "910_96")):
        return "A6"
    family = detect_chip_family(cleaned)
    if family != "unknown":
        return family
    raise ValueError(
        f"Unsupported Ascend hardware_arch {raw!r}; expected A2, A3, A5, A6, 310P, "
        "or an Ascend SoC name (e.g. Ascend950DT, Ascend910_9391, Ascend910B4)."
    )


def _classify_arch_token(token: str, *, has_dual_die: bool = False) -> HardwareArch | None:
    compact = "".join(token.split()).casefold()
    if not compact:
        return None
    stem = compact[6:] if compact.startswith("ascend") else compact
    if stem.startswith(("a6", "960", "910_96")):
        return "A6"
    family = detect_chip_family(token, has_dual_die=has_dual_die)
    return None if family == "unknown" else family


def parse_npu_smi_chip_family(npu_smi_output: str, board_output: str = "") -> HardwareArch | None:
    """Extract Ascend hardware family (`A2`/`A3`/`A5`/`A6`/`310P`) from `npu-smi info` output."""
    if board_output:
        for line in board_output.splitlines():
            match = _BOARD_FIELD_RE.match(line)
            if match:
                arch = _classify_arch_token(match.group(1))
                if arch is not None:
                    return arch

    chip_ids_by_npu: dict[str, set[str]] = defaultdict(set)
    candidate_names: list[str] = []
    for line in npu_smi_output.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        chip_match = _NPU_SMI_CHIP_COL_RE.match(stripped)
        if chip_match:
            chip_ids_by_npu[chip_match.group(1)].add(chip_match.group(2))
            continue
        row_match = _NPU_SMI_ROW_RE.match(stripped)
        if row_match:
            token = row_match.group(2)
            if token.lower() not in {"npu", "id", "name", "chip", "na", "ok", "no"}:
                candidate_names.append(token)

    has_dual_die = any(len(chips) >= 2 for chips in chip_ids_by_npu.values())
    for name in candidate_names:
        arch = _classify_arch_token(name, has_dual_die=has_dual_die)
        if arch is not None:
            return arch
    return None


def _probe_local_hardware_arch(*, allow_under_pytest: bool = False) -> HardwareArch | None:
    """Detect local Ascend chip family via env or zero-context `npu-smi info`."""
    for env_key in ("ASCEND_SOC_VERSION", "SOC_VERSION"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            arch = _classify_arch_token(env_val)
            if arch is not None:
                return arch

    if not allow_under_pytest and "PYTEST_CURRENT_TEST" in os.environ:
        return None
    npu_smi = shutil.which("npu-smi")
    if not npu_smi:
        return None
    if importlib.util.find_spec("mindie_agent.core.process") is None:
        return None

    from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

    info = run_owned(
        ProcessSpec(
            argv=(npu_smi, "info"),
            deadline=Deadline.from_timeout(_NPU_SMI_TIMEOUT_S),
            max_capture_bytes=_NPU_SMI_MAX_BYTES,
        )
    )
    info_out = info.stdout.decode("utf-8", errors="replace") if info.exit_code == 0 else ""
    arch = parse_npu_smi_chip_family(info_out)
    if arch is not None:
        return arch

    board = run_owned(
        ProcessSpec(
            argv=(npu_smi, "info", "-t", "board", "-i", "0"),
            deadline=Deadline.from_timeout(_NPU_SMI_TIMEOUT_S),
            max_capture_bytes=_NPU_SMI_MAX_BYTES,
        )
    )
    board_out = board.stdout.decode("utf-8", errors="replace") if board.exit_code == 0 else ""
    return parse_npu_smi_chip_family(info_out, board_output=board_out)


def _resolve_target_hardware_arch(target: str) -> HardwareArch | None:
    """Read target `machine_type` from `machines.json` when registered."""
    if importlib.util.find_spec("mindie_agent.remote.target") is None:
        return None
    from mindie_agent.remote.target import load_machines_doc

    doc = load_machines_doc()
    machines = doc.get("machines")
    if not isinstance(machines, Mapping):
        return None
    alias = target.strip().split("/", 1)[0]
    for suffix in ("-host", "-docker"):
        if alias.endswith(suffix) and alias[:-len(suffix)] in machines:
            alias = alias[:-len(suffix)]
            break
    entry = machines.get(alias)
    if not isinstance(entry, Mapping):
        return None
    mtype = entry.get("machine_type")
    if isinstance(mtype, str) and mtype.strip():
        return _classify_arch_token(mtype)
    hw = entry.get("hardware")
    if isinstance(hw, Mapping):
        hw_mtype = hw.get("machine_type")
        if isinstance(hw_mtype, str) and hw_mtype.strip():
            return _classify_arch_token(hw_mtype)
    return None


def _extract_quantization_schemes(
    config: Mapping[str, Any] | None,
    quant_desc: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(raw: object) -> None:
        if not isinstance(raw, str):
            return
        val = raw.strip()
        up = val.upper()
        if not val or up in _NON_QUANT_SCHEME_TAGS or _VERSION_STRING_RE.match(val):
            return
        if up not in seen:
            seen.add(up)
            ordered.append(val)

    def _collect_cfg(cfg: Mapping[str, Any]) -> None:
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            for key in ("quant_method", "quant_type", "format", "model_quant_type", "expert_dtype", "scale_fmt"):
                _add(qcfg.get(key))
            bits = qcfg.get("bits")
            if isinstance(bits, int) and not isinstance(bits, bool) and bits in (4, 8):
                _add(f"INT{bits}")
        elif isinstance(qcfg, str):
            _add(qcfg)
        for key in ("quantize", "quant_method", "model_quant_type"):
            _add(cfg.get(key))

    if config:
        _collect_cfg(config)
        for nested_key in ("text_config", "decoder_config"):
            nested = config.get(nested_key)
            if isinstance(nested, Mapping):
                _collect_cfg(nested)

    if quant_desc:
        _add(quant_desc.get("model_quant_type"))
        counts: Counter[str] = Counter()
        canonical: dict[str, str] = {}
        for key, val in quant_desc.items():
            if key in {"version", "group_size", "fa_quant_type", "metadata"} or not isinstance(val, str):
                continue
            cleaned = val.strip()
            up = cleaned.upper()
            if not cleaned or up in _NON_QUANT_SCHEME_TAGS or _VERSION_STRING_RE.match(cleaned):
                continue
            counts[up] += 1
            canonical.setdefault(up, cleaned)
        for up, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            _add(canonical[up])

    return tuple(ordered)


def _detect_declared_quantization(
    config: Mapping[str, Any] | None,
    quant_desc: Mapping[str, Any] | None,
) -> str | None:
    for cand in _extract_quantization_schemes(config, quant_desc):
        up = cand.upper()
        if any(kw in up for kw in _QUANT_KEYWORDS):
            return cand
    return None


def _classify_quantization_family(
    schemes: tuple[str, ...],
    header_dtypes: frozenset[str],
    projection_dtypes: frozenset[str],
) -> QuantizationFamily:
    has_fp8 = bool(header_dtypes & _FP8_HEADER_DTYPES) or any(
        any(tok in scheme.upper() for tok in _FP8_SCHEME_TOKENS)
        for scheme in schemes
    )
    has_int8 = any(
        not any(ftok in scheme.upper() for ftok in _FP8_SCHEME_TOKENS)
        and any(itok in scheme.upper() for itok in _INT8_SCHEME_TOKENS)
        for scheme in schemes
    )
    if not has_fp8 and not has_int8 and not schemes and "I8" in projection_dtypes:
        has_int8 = True
    if has_fp8 and has_int8:
        return "mixed"
    if has_fp8:
        return "fp8"
    if has_int8:
        return "int8"
    return "float"


def _check_hardware_compatibility(
    hardware_arch: HardwareArch | None,
    quant_family: QuantizationFamily,
    schemes: tuple[str, ...],
    header_dtypes: frozenset[str],
    issues: list[PreflightIssue],
) -> bool | None:
    if hardware_arch is None:
        return None
    if quant_family == "float":
        return True
    fp8_dtypes = sorted(header_dtypes & _FP8_HEADER_DTYPES)
    evidence_parts = list(schemes[:5])
    if fp8_dtypes:
        evidence_parts.append(f"dtypes={','.join(fp8_dtypes)}")
    evidence = ", ".join(evidence_parts) if evidence_parts else quant_family

    if hardware_arch in _INT8_ONLY_ARCHES and quant_family in {"fp8", "mixed"}:
        issues.append(
            PreflightIssue(
                code="checkpoint_arch_incompatible",
                severity="error",
                detail=(
                    f"Checkpoint uses FP8/MXFP quantization ({evidence}), which is incompatible "
                    f"with Ascend {hardware_arch} (A2/A3/310P only support INT8 or unquantized BF16/FP16 checkpoints)."
                ),
                remediation=(
                    f"Switch to an Ascend {hardware_arch}-compatible INT8 or BF16/FP16 checkpoint, "
                    "or run this FP8/MXFP checkpoint on an Ascend A5+ host."
                ),
            )
        )
        return False

    if hardware_arch in _FP8_ONLY_ARCHES and quant_family in {"int8", "mixed"}:
        issues.append(
            PreflightIssue(
                code="checkpoint_arch_incompatible",
                severity="error",
                detail=(
                    f"Checkpoint uses A2/A3 INT8 quantization ({evidence}), which is incompatible "
                    f"with Ascend {hardware_arch} (A5+ uses FP8/MXFP quantized checkpoints or unquantized BF16/FP16)."
                ),
                remediation=(
                    "Switch to an Ascend A5 FP8/MXFP checkpoint (e.g. *-mxfp / W4A8_MXFP / W8A8_MXFP8 / FP8) "
                    "or unquantized BF16/FP16 weights, or run this INT8 checkpoint on an Ascend A2/A3 host."
                ),
            )
        )
        return False

    return True


def _language_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("decoder_config", "text_config"):
        if (nested := config.get(key)) is not None:
            if not isinstance(nested, Mapping):
                raise ValueError(f"{key} must be an object")
            return {"head_dim": config.get("head_dim"), **nested}
    return config


def _dimension(config: Mapping[str, Any], key: str) -> int | None:
    value = config.get(key)
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{key} must be a positive integer")
    return value


def _indexed_gate_modules(
    config: Mapping[str, Any], tensors: list[TensorMeta], hidden: int | None,
) -> set[str]:
    """QSA packs a gate alongside Q. Identify it from the same layer's replicated index projection."""
    suffix = ".indexer.index_qk_proj.weight"
    indices = [t for t in tensors if t.name.endswith(suffix)]
    if not indices or hidden is None:
        return set()
    query_heads = _dimension(config, "indexer_n_heads")
    key_heads = _dimension(config, "indexer_kv_heads")
    head_dim = _dimension(config, "indexer_head_dim")
    if query_heads is None or key_heads is None or head_dim is None:
        return set()
    expected = ((query_heads + key_heads) * head_dim, hidden)
    modules = set()
    for index in indices:
        if index.shape != expected:
            raise ValueError(f"{index.name!r} has shape {index.shape}, expected {expected}")
        modules.add(index.name.removesuffix(suffix))
    return modules


def _attention_geometry(
    config: Mapping[str, Any],
    tensors: list[TensorMeta],
    issues: list[PreflightIssue],
) -> tuple[int | None, tuple[int, ...]]:
    hidden = _dimension(config, "hidden_size")
    heads = _dimension(config, "num_attention_heads")
    kv_heads = _dimension(config, "num_key_value_heads")
    if kv_heads is None:
        kv_heads = 1 if config.get("multi_query") is True else heads
    if heads is not None and kv_heads is not None and heads % kv_heads:
        raise ValueError("num_key_value_heads must divide num_attention_heads")

    explicit = _dimension(config, "head_dim")
    nope = _dimension(config, "qk_nope_head_dim")
    rope = _dimension(config, "qk_rope_head_dim")
    value_dim = _dimension(config, "v_head_dim")
    head_dim = explicit
    if nope is not None or rope is not None:
        if nope is None or rope is None or value_dim is None:
            raise ValueError("MLA requires qk_nope_head_dim, qk_rope_head_dim and v_head_dim")
        head_dim = nope + rope
        if explicit is not None and explicit != head_dim:
            raise ValueError("head_dim disagrees with the MLA query/key dimensions")
    if head_dim is None and hidden is not None and heads is not None:
        if hidden % heads:
            raise ValueError("hidden_size must divide into heads or specify head_dim explicitly")
        head_dim = hidden // heads
    if head_dim is None:
        head_dim = next(
            (t.shape[0] for t in tensors if t.name.endswith(("q_norm.weight", "k_norm.weight"))
             and len(t.shape) == 1 and t.shape[0] > 0),
            None,
        )

    if head_dim is None:
        return None, ()

    v_dim = value_dim if value_dim is not None else head_dim
    kv_rank = _dimension(config, "kv_lora_rank")
    q_rank = _dimension(config, "q_lora_rank")
    indexed_gates = _indexed_gate_modules(config, tensors, hidden)
    projections = {
        "q_proj": (heads, head_dim, hidden),
        "k_proj": (kv_heads, head_dim, hidden),
        "v_proj": (kv_heads, v_dim, hidden),
    }
    if nope is not None and rope is not None:
        projections.update({
            "q_b_proj": (heads, head_dim, q_rank),
            "kv_a_proj_with_mqa": (1, kv_rank + rope, hidden) if kv_rank is not None else (None, rope, hidden),
            "kv_b_proj": (heads, nope + v_dim, kv_rank),
        })
    elif heads is not None and kv_heads is not None:
        projections["qkv_proj"] = (1, heads * head_dim + kv_heads * (head_dim + v_dim), hidden)
        projections["query_key_value"] = projections["qkv_proj"]

    for tensor in tensors:
        prefix, _, name = tensor.name.rpartition(".")
        module, _, component = prefix.rpartition(".")
        component = component.lower()
        if name.lower() != "weight" or component not in projections:
            continue
        count, width, input_width = projections[component]
        if config.get("attn_output_gate") is True or module in indexed_gates:
            if component == "q_proj":
                width *= 2
            elif component in ("qkv_proj", "query_key_value") and heads is not None:
                width += heads * head_dim
        output_width = count * width if count is not None else None
        shape = tensor.shape
        if len(shape) == 2 and shape[0] > 0:
            rows, columns = shape
            logical_shapes = [(rows, columns)]
            for factor in _PACKED_PROJECTION_FACTORS.get(tensor.dtype, ()):
                logical_shapes.extend(((rows * factor, columns), (rows, columns * factor)))
            if any(
                (out == output_width if output_width is not None else out % width == 0)
                and (input_width is None or inp == input_width)
                for out, inp in logical_shapes
            ):
                continue
        issues.append(PreflightIssue(
            code="attention_projection_shape_mismatch",
            severity="error",
            detail=(
                f"{tensor.name!r} has shape {shape}. Decoder geometry requires "
                f"{count if count is not None else 'one or more'} × {width} output features "
                f"and {input_width if input_width is not None else 'unspecified'} input features."
            ),
            remediation="Verify the language decoder config and restore matching projection shards.",
        ))
        return head_dim, ()

    aligned_dims = (head_dim,) if head_dim == v_dim else (head_dim, v_dim)
    return head_dim, aligned_dims


def _resolve_head_dim_elem_bytes(
    dtype_override: str | None,
    config: Mapping[str, Any] | None,
    attention_dtype_bytes: Mapping[str, int],
    issues: list[PreflightIssue] | None = None,
) -> int | None:
    if dtype_override is not None:
        if not isinstance(dtype_override, str):
            raise ValueError("--dtype must be a supported dtype string")
        entry = _DTYPE_ALIASES.get(dtype_override.strip().lower())
        if entry is None:
            raise ValueError(f"Unsupported --dtype value: {dtype_override!r}")
        return entry[1]

    if config:
        for cfg_key in ("dtype", "torch_dtype"):
            raw = config.get(cfg_key)
            if raw is None:
                continue
            mapped = _DTYPE_ALIASES.get(raw.strip().lower()) if isinstance(raw, str) else None
            if mapped is not None:
                return mapped[1]
            if issues is not None:
                issues.append(PreflightIssue(
                    code="decoder_dtype_unsupported", severity="warning",
                    detail=f"Decoder {cfg_key} is unsupported. Checking remaining dtype declarations and tensor headers.",
                    remediation="Specify the actual activation dtype with --dtype if it differs from the stored weights.",
                ))

    if attention_dtype_bytes:
        dominant_dtype = max(attention_dtype_bytes.items(), key=lambda kv: kv[1])[0]
        return _SAFETENSORS_DTYPE_BYTES.get(dominant_dtype)
    return None


def _discover_shards(
    root: Path,
    issues: list[PreflightIssue],
) -> tuple[list[str], bool]:
    index_path = root / "model.safetensors.index.json"
    try:
        index_stat = index_path.lstat()
    except FileNotFoundError:
        index_stat = None

    if index_stat is not None:
        weight_map = None
        try:
            if stat.S_ISREG(index_stat.st_mode) or stat.S_ISLNK(index_stat.st_mode):
                index_obj = _read_optional_json(index_path)
                weight_map = index_obj.get("weight_map") if index_obj is not None else None
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            issues.append(PreflightIssue(
                code="invalid_checkpoint_index", severity="error",
                detail=f"Cannot read model.safetensors.index.json: {exc}",
                remediation="Regenerate the index from valid shards.",
            ))
            return [], True

        if not isinstance(weight_map, Mapping) or not weight_map or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(shard, str) or not shard.strip()
            or not shard.endswith(".safetensors")
            for name, shard in weight_map.items()
        ):
            issues.append(PreflightIssue(
                code="invalid_checkpoint_index", severity="error",
                detail="model.safetensors.index.json requires a nonempty tensor-to-shard weight_map.",
                remediation="Regenerate the index from valid shards.",
            ))
            return [], True
        return sorted(set(weight_map.values())), True

    found: list[str] = []
    with os.scandir(root) as it:
        for entry in it:
            if entry.name.endswith(".safetensors") and entry.is_file(follow_symlinks=True):
                found.append(entry.name)
    found.sort()
    return found, False


def _role_divisor(role: TensorRole, tp_size: int, ep_size: int) -> int:
    if role == "routed_expert":
        return ep_size if ep_size > 1 else tp_size
    if role in ("shared_expert", "attention", "lm_head_or_embed"):
        return tp_size
    return 1


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _capacity_bytes(hbm_gb: float | None, percent: int) -> int | None:
    if hbm_gb is None:
        return None
    numerator, denominator = Decimal(str(hbm_gb)).as_integer_ratio()
    return numerator * 10_000_000 * percent // denominator


def _check_capacity(
    weight_bytes: int,
    complete: bool,
    hbm_gb: float | None,
    limit: int | None,
    issues: list[PreflightIssue],
) -> bool | None:
    if limit is None:
        return None
    if weight_bytes > limit:
        issues.append(PreflightIssue(
            code="hbm_weight_overflow", severity="error",
            detail=f"Estimated per-die weights are {weight_bytes:,} B, above the 95% HBM limit of {limit:,} B.",
            remediation="Increase --tp or --ep, use quantized weights, or target higher-HBM hardware.",
        ))
        return False
    if not complete:
        return None
    warning_limit = _capacity_bytes(hbm_gb, 85)
    if warning_limit is not None and weight_bytes > warning_limit:
        issues.append(PreflightIssue(
            code="hbm_weight_overflow", severity="warning",
            detail=f"Estimated per-die weights are {weight_bytes:,} B, above 85% of the specified HBM.",
            remediation="Increase --tp or --ep, or cap KV cache utilization.",
        ))
    return True


def _check_checkpoint_local(
    model_dir: Path,
    *,
    tp_size: int,
    ep_size: int,
    dtype: str | None,
    per_die_hbm_gb: float | None,
    hardware_arch: HardwareArch | None = None,
    hardware_arch_source: HardwareArchSource | None = None,
    allow_local_probe: bool = True,
) -> CheckpointPreflightReport:
    t0 = time.perf_counter()
    issues: list[PreflightIssue] = []
    missing_shards: list[str] = []
    truncated_shards: list[str] = []
    hbm_limit = _capacity_bytes(per_die_hbm_gb, 95)

    resolved_arch = hardware_arch
    resolved_arch_source = hardware_arch_source
    if resolved_arch is None and allow_local_probe:
        probed = _probe_local_hardware_arch()
        if probed is not None:
            resolved_arch = probed
            resolved_arch_source = "local_probe"

    if not model_dir.is_dir():
        issues.append(
            PreflightIssue(
                code="missing_shard",
                severity="error",
                detail=f"Checkpoint directory does not exist: {model_dir}",
                remediation="Verify the checkpoint path or pass <target>:<remote_model_dir>.",
            )
        )
        return CheckpointPreflightReport(
            schema="mindie-checkpoint-preflight/1",
            valid=False,
            target=None,
            model_dir=str(model_dir),
            executed_remotely=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            tp_size=tp_size,
            ep_size=ep_size,
            per_die_hbm_gb=per_die_hbm_gb,
            shard_count=0,
            missing_shards=(),
            truncated_shards=(),
            declared_quantization=None,
            total_weight_bytes=0,
            estimated_per_die_weight_bytes=0,
            weight_totals_complete=False,
            structurally_valid=False,
            fits_hbm=None,
            hbm_weight_limit_bytes=hbm_limit,
            total_weight_gib=0.0,
            estimated_per_die_weight_gib=0.0,
            head_dim=None,
            head_dim_elem_bytes=None,
            ub_32b_aligned=None,
            role_breakdown=(),
            issues=tuple(issues),
            hardware_arch=resolved_arch,
            hardware_arch_source=resolved_arch_source,
        )

    root_resolved = model_dir.resolve()
    config: dict[str, Any] | None = None
    quant_desc: dict[str, Any] | None = None
    try:
        config = _read_optional_json(model_dir / "config.json")
        quant_desc = _read_optional_json(model_dir / "quant_model_description.json")
    except TimeoutError:
        raise
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        issues.append(
            PreflightIssue(
                code="invalid_checkpoint_metadata",
                severity="error",
                detail=f"Failed to parse checkpoint JSON metadata: {exc}",
                remediation="Verify config.json and quant_model_description.json are valid UTF-8 JSON.",
            )
        )

    quant_schemes = _extract_quantization_schemes(config, quant_desc)
    declared_quant = _detect_declared_quantization(config, quant_desc)
    shard_names, _ = _discover_shards(model_dir, issues)
    if not shard_names and not any(i.severity == "error" for i in issues):
        issues.append(
            PreflightIssue(
                code="missing_shard",
                severity="error",
                detail=f"No .safetensors shards found in {model_dir}.",
                remediation="Ensure model.safetensors or sharded *.safetensors files exist.",
            )
        )

    role_counts: dict[TensorRole, int] = defaultdict(int)
    role_bytes: dict[TensorRole, int] = defaultdict(int)
    role_dtype_bytes: dict[TensorRole, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    all_header_dtypes: set[str] = set()
    projection_dtypes: set[str] = set()
    attention_tensors: list[TensorMeta] = []
    language_dtype_bytes: dict[str, int] = defaultdict(int)
    counted_shards = 0
    routed_proj_total_bytes = 0
    routed_proj_unquant_bytes = 0
    routed_unquant_shards: set[str] = set()

    for shard_name in shard_names:
        candidate = model_dir / shard_name
        if Path(shard_name).is_absolute() or not is_subpath(
            candidate.resolve(strict=False), root_resolved
        ):
            issues.append(
                PreflightIssue(
                    code="unsafe_shard_path",
                    severity="error",
                    detail=f"Shard entry escapes checkpoint root: {shard_name!r}",
                    remediation="Ensure model.safetensors.index.json references relative local filenames only.",
                    affected_shards=(shard_name,),
                )
            )
            continue

        if not candidate.is_file():
            missing_shards.append(shard_name)
            issues.append(
                PreflightIssue(
                    code="missing_shard",
                    severity="error",
                    detail=f"Referenced safetensors shard is missing: {shard_name}",
                    remediation="Re-download or restore the missing shard before loading on NPU.",
                    affected_shards=(shard_name,),
                )
            )
            continue

        try:
            header = read_safetensors_header(
                candidate,
                max_header_bytes=MAX_CHECKPOINT_HEADER_BYTES,
            )
        except TimeoutError:
            raise
        except ValueError as exc:
            truncated_shards.append(shard_name)
            msg = str(exc)
            code = (
                "tensor_offset_out_of_bounds"
                if "out of bounds" in msg
                else "truncated_shard"
            )
            issues.append(
                PreflightIssue(
                    code=code,
                    severity="error",
                    detail=msg,
                    remediation="Re-download or verify SHA-256 of the damaged safetensors shard.",
                    affected_shards=(shard_name,),
                )
            )
            continue
        except OSError as exc:
            truncated_shards.append(shard_name)
            issues.append(
                PreflightIssue(
                    code="truncated_shard",
                    severity="error",
                    detail=f"I/O error reading safetensors header {shard_name}: {exc}",
                    remediation="Verify file permissions and storage health for this shard.",
                    affected_shards=(shard_name,),
                )
            )
            continue

        for tensor in header.tensors:
            start, end = tensor.data_offsets
            elem_b = _SAFETENSORS_DTYPE_BYTES.get(tensor.dtype)
            if elem_b is None:
                continue
            expected = math.prod(tensor.shape) * elem_b
            if end - start != expected:
                truncated_shards.append(shard_name)
                issues.append(PreflightIssue(
                    code="tensor_byte_size_mismatch",
                    severity="error",
                    detail=(
                        f"Tensor {tensor.name!r} in {shard_name} declares shape "
                        f"{tensor.shape} ({tensor.dtype}, expected {expected} B) "
                        f"but data_offsets span {end - start} B."
                    ),
                    remediation="Re-export or re-download the corrupted checkpoint shard.",
                    affected_shards=(shard_name,),
                ))
                break
        else:
            counted_shards += 1
        if shard_name in truncated_shards:
            continue

        for tensor in header.tensors:
            start, end = tensor.data_offsets
            nbytes = end - start
            all_header_dtypes.add(tensor.dtype)
            if _is_routed_weight_projection(tensor):
                projection_dtypes.add(tensor.dtype)
            role = classify_tensor_role(tensor.name)
            role_counts[role] += 1
            role_bytes[role] += nbytes
            role_dtype_bytes[role][tensor.dtype] += nbytes
            if role == "attention" and not any(
                part in tensor.name.lower().split(".")
                for part in ("vision_tower", "visual", "vision_model", "audio_encoder", "acoustic_tokenizer",
                             "semantic_tokenizer", "speech_encoder")
            ):
                attention_tensors.append(tensor)
                language_dtype_bytes[tensor.dtype] += nbytes
            elif role == "routed_expert" and _is_routed_weight_projection(tensor):
                routed_proj_total_bytes += nbytes
                # ModelSlim's exact FLOAT entry opts this tensor out of quantization.
                # Its physical bytes still count toward role and per-die HBM totals.
                if tensor.dtype in _UNQUANTIZED_FLOAT_DTYPES and (
                    quant_desc is None or quant_desc.get(tensor.name) != "FLOAT"
                ):
                    routed_proj_unquant_bytes += nbytes
                    routed_unquant_shards.add(shard_name)

    breakdown: list[TensorRoleBreakdown] = []
    total_bytes = 0
    total_per_die_bytes = 0
    for role in _ROLE_ORDER:
        t_bytes = role_bytes.get(role, 0)
        t_count = role_counts.get(role, 0)
        if t_count == 0 and t_bytes == 0:
            continue
        div = _role_divisor(role, tp_size, ep_size)
        per_die = _ceil_div(t_bytes, div)
        total_bytes += t_bytes
        total_per_die_bytes += per_die
        breakdown.append(
            TensorRoleBreakdown(
                role=role,
                tensor_count=t_count,
                total_bytes=t_bytes,
                dtypes=tuple(sorted(role_dtype_bytes[role].items())),
                per_die_bytes=per_die,
            )
        )

    total_weight_gib = round(total_bytes / _GIB, 4)
    est_per_die_gib = round(total_per_die_bytes / _GIB, 4)

    if declared_quant is not None and routed_proj_total_bytes > 0:
        unquant_ratio = routed_proj_unquant_bytes / routed_proj_total_bytes
        if unquant_ratio > 0.50 or routed_proj_unquant_bytes > 0:
            quant_factor = 4.0 if "4" in declared_quant else 2.0
            actual_gib = routed_proj_unquant_bytes / _GIB
            expected_gib = actual_gib / quant_factor
            delta_gib = actual_gib - expected_gib
            issues.append(
                PreflightIssue(
                    code="moe_fake_quant_oom_risk",
                    severity="error",
                    detail=(
                        f"Checkpoint declares {declared_quant} quantization, but "
                        f"{unquant_ratio * 100:.1f}% of routed_expert projection weights "
                        f"({actual_gib:.3f} GiB) remain unquantized BF16/F16/F32 "
                        f"(+{delta_gib:.3f} GiB excess vs expected {expected_gib:.3f} GiB)."
                    ),
                    remediation=(
                        "Re-quantize routed MoE experts with true weight quantization "
                        "(e.g. msmodelslim W8A8/W4A8) or increase EP/HBM capacity."
                    ),
                    affected_shards=tuple(sorted(routed_unquant_shards)),
                )
            )

    head_dim: int | None = None
    elem_bytes: int | None = None
    alignment_dims: tuple[int, ...] = ()
    try:
        language = _language_config(config if config is not None else {})
        elem_bytes = _resolve_head_dim_elem_bytes(dtype, language, language_dtype_bytes, issues)
        head_dim, alignment_dims = _attention_geometry(language, attention_tensors, issues)
    except ValueError as exc:
        issues.append(PreflightIssue(
            code="invalid_attention_geometry", severity="error", detail=str(exc),
            remediation="Correct the language decoder dimensions in config.json.",
        ))

    ub_32b_aligned: bool | None = None
    if shard_names and (head_dim is None or elem_bytes is None) and not any(
        issue.code == "invalid_attention_geometry" for issue in issues
    ):
        issues.append(PreflightIssue(
            code="ascend_ub_alignment_unavailable", severity="error",
            detail=f"Cannot verify Ascend UB alignment with head_dim={head_dim} and elem_bytes={elem_bytes}.",
            remediation="Provide attention head geometry and a supported activation dtype.",
        ))
    elif elem_bytes is not None and alignment_dims:
        unaligned = tuple(dim for dim in alignment_dims if dim * elem_bytes % 32)
        ub_32b_aligned = not unaligned
        for dim in unaligned:
            stride_bytes = dim * elem_bytes
            aligned_stride = _ceil_div(stride_bytes, 32) * 32
            issues.append(PreflightIssue(
                code="ascend_ub_32b_unaligned",
                severity="error",
                detail=f"head_dim={dim} with elem_bytes={elem_bytes} produces a {stride_bytes} B row stride.",
                remediation=(
                    f"Pad head_dim to {aligned_stride // elem_bytes} ({aligned_stride} B) "
                    "or verify FIA/AscendC custom kernel alignment support."
                ),
            ))

    structurally_valid = not any(item.severity == "error" for item in issues)
    totals_complete = bool(shard_names) and counted_shards == len(shard_names) and not truncated_shards
    fits_hbm = _check_capacity(total_per_die_bytes, totals_complete, per_die_hbm_gb, hbm_limit, issues)
    quant_family = _classify_quantization_family(
        quant_schemes,
        frozenset(all_header_dtypes),
        frozenset(projection_dtypes),
    )
    hw_compat = _check_hardware_compatibility(
        resolved_arch,
        quant_family,
        quant_schemes,
        frozenset(all_header_dtypes),
        issues,
    )
    valid = structurally_valid and fits_hbm is not False and hw_compat is not False
    return CheckpointPreflightReport(
        schema="mindie-checkpoint-preflight/1",
        valid=valid,
        target=None,
        model_dir=str(model_dir),
        executed_remotely=False,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
        tp_size=tp_size,
        ep_size=ep_size,
        per_die_hbm_gb=per_die_hbm_gb,
        shard_count=len(shard_names),
        missing_shards=tuple(missing_shards),
        truncated_shards=tuple(truncated_shards),
        declared_quantization=declared_quant,
        total_weight_bytes=total_bytes,
        estimated_per_die_weight_bytes=total_per_die_bytes,
        weight_totals_complete=totals_complete,
        structurally_valid=structurally_valid,
        fits_hbm=fits_hbm,
        hbm_weight_limit_bytes=hbm_limit,
        total_weight_gib=total_weight_gib,
        estimated_per_die_weight_gib=est_per_die_gib,
        head_dim=head_dim,
        head_dim_elem_bytes=elem_bytes,
        ub_32b_aligned=ub_32b_aligned,
        role_breakdown=tuple(breakdown),
        issues=tuple(issues),
        hardware_arch=resolved_arch,
        hardware_arch_source=resolved_arch_source,
        quantization_family=quant_family,
        quantization_schemes=quant_schemes,
        hardware_compatible=hw_compat,
    )


# Source modules bundled for the isolated, read-only checkpoint worker.
_CHECKPOINT_RUNTIME_MODULES = (
    "contracts.ascend_identity", "core.outcome", "core.platform", "core.io",
    "core.safetensors_header", "check.api", "check.checkpoint",
)
_MAX_CHECKPOINT_RUNTIME_BYTES = 272 * 1024
MAX_REMOTE_CHECKPOINT_SCRIPT_BYTES = 80 * 1024

_REMOTE_CHECKPOINT_RUNTIME = """
import base64, builtins, dataclasses, functools, hashlib, json, os, pathlib, shutil, subprocess, sys, types, zlib

def _probe_remote_arch(api):
    for key in ("ASCEND_SOC_VERSION", "SOC_VERSION"):
        val = os.environ.get(key, "").strip()
        if val:
            arch = api._classify_arch_token(val)
            if arch is not None:
                return arch
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    npu_smi = shutil.which("npu-smi")
    if not npu_smi:
        return None
    info_out = ""
    try:
        proc = subprocess.run([npu_smi, "info"], capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode == 0:
            info_out = proc.stdout
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError):
        return None
    arch = api.parse_npu_smi_chip_family(info_out)
    if arch is not None:
        return arch
    board_out = ""
    try:
        proc = subprocess.run([npu_smi, "info", "-t", "board", "-i", "0"], capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode == 0:
            board_out = proc.stdout
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError):
        return None
    return api.parse_npu_smi_chip_family(info_out, board_output=board_out)

def run(payload):
    if sys.version_info < (3, 11):
        raise RuntimeError("The MindIE checkpoint helper requires Python 3.11 or newer")
    packed = base64.b85decode(_RUNTIME)
    if hashlib.sha256(packed).hexdigest() != _RUNTIME_SHA256:
        raise RuntimeError("Checkpoint runtime failed SHA-256 validation")
    decoder = zlib.decompressobj()
    contents = decoder.decompress(packed, _RUNTIME_LIMIT + 1)
    if not decoder.eof or decoder.unused_data or len(contents) > _RUNTIME_LIMIT:
        raise RuntimeError("Checkpoint runtime exceeds its decompression bound")
    sources = json.loads(contents)
    loaded = {}
    isolated_names = []
    original_import = builtins.__import__

    def load(name, globals=None, locals=None, fromlist=(), level=0):
        if level or not name.startswith("mindie_agent."):
            return original_import(name, globals, locals, fromlist, level)
        if name not in sources or not fromlist:
            raise ImportError("Unsupported checkpoint runtime import: " + name)
        if name in loaded:
            return loaded[name]
        module_name = f"_mindie_checkpoint_runtime_{id(loaded)}." + name
        module = types.ModuleType(module_name)
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=load)
        if name == "mindie_agent.core.safetensors_header":
            # Bound physical reads as well as parser reads in the remote runtime.
            module.__dict__["open"] = functools.partial(builtins.open, buffering=0)
        sys.modules[module_name] = module
        isolated_names.append(module_name)
        loaded[name] = module
        exec(compile(sources[name], "<" + name + ">", "exec"), module.__dict__)
        return module

    try:
        api = load("mindie_agent.check.checkpoint", fromlist=("check_checkpoint",))
        if _MODE == "preflight":
            arch = payload.get("hardware_arch")
            arch_source = payload.get("hardware_arch_source")
            if arch is None:
                arch = _probe_remote_arch(api)
                if arch is not None:
                    arch_source = "local_probe"
            report = api._check_checkpoint_local(
                pathlib.Path(payload["model_dir"]), tp_size=payload["tp_size"],
                ep_size=payload["ep_size"], dtype=payload["dtype"],
                per_die_hbm_gb=payload["per_die_hbm_gb"],
                hardware_arch=arch,
                hardware_arch_source=arch_source,
                allow_local_probe=False,
            )
            return dict(dataclasses.asdict(report), executed_remotely=True)
        report = api.scan_checkpoint_headers(
            pathlib.Path(payload["model_path"]), max_shards=payload["max_shards"],
        )
        source = "remote_ssh_dir" if report["source_kind"] == "local_dir" else "remote_config_only"
        return dict(report, source_kind=source, executed_remotely=True, host=payload.get("host"))
    finally:
        for name in reversed(isolated_names):
            del sys.modules[name]

if __name__ == "__main__":
    result = json.dumps(run(json.load(sys.stdin)), separators=(",", ":"), allow_nan=False)
    if len(result.encode("utf-8")) >= _RESULT_LIMIT:
        raise ValueError("Remote checkpoint result exceeds its wire cap")
    sys.stdout.write(result)
"""


@lru_cache(maxsize=2)
def _build_remote_checkpoint_runtime(mode: str) -> str:
    package = files("mindie_agent")
    sources = {}
    for name in _CHECKPOINT_RUNTIME_MODULES:
        directory, module = name.split(".")
        sources[f"mindie_agent.{name}"] = package.joinpath(directory, f"{module}.py").read_text(encoding="utf-8")
    contents = json.dumps(sources, ensure_ascii=False).encode("utf-8")
    if len(contents) > _MAX_CHECKPOINT_RUNTIME_BYTES:
        raise ValueError("Checkpoint worker sources exceed their runtime bound")
    packed = zlib.compress(contents, level=9)
    script = (
        f"_MODE = {mode!r}\n"
        f"_RUNTIME_LIMIT = {_MAX_CHECKPOINT_RUNTIME_BYTES}\n"
        f"_RESULT_LIMIT = {MAX_REMOTE_SCAN_WIRE_BYTES}\n"
        f"_RUNTIME_SHA256 = {hashlib.sha256(packed).hexdigest()!r}\n"
        f"_RUNTIME = {base64.b85encode(packed)!r}\n"
        + _REMOTE_CHECKPOINT_RUNTIME
    )
    if len(script.encode("utf-8")) > MAX_REMOTE_CHECKPOINT_SCRIPT_BYTES:
        raise ValueError("Checkpoint worker script exceeds its wire cap")
    return script


def build_remote_checkpoint_script() -> str:
    """Return the canonical preflight in a bounded stdlib-only Python worker."""
    return _build_remote_checkpoint_runtime("preflight")


class _DefaultCheckpointRunner(Protocol):
    def __call__(
        self, target: str, script: str, payload: Mapping[str, object], /, *,
        max_stdout_bytes: int = ...,
    ) -> Mapping[str, object]: ...


def _resolve_default_remote_runner() -> _DefaultCheckpointRunner | None:
    if importlib.util.find_spec("mindie_agent.remote") is None:
        return None
    remote_mod = importlib.import_module("mindie_agent.remote")
    runner = getattr(remote_mod, "run_remote_python_json", None)
    return runner if callable(runner) else None


def _decode_remote_checkpoint_report(
    target: str,
    remote_path: str,
    data: Mapping[str, Any],
    *,
    tp_size: int,
    ep_size: int,
    per_die_hbm_gb: float | None,
) -> CheckpointPreflightReport:
    if (
        data.get("schema") != "mindie-checkpoint-preflight/1"
        or any(type(data.get(key)) is not bool for key in ("valid", "structurally_valid", "weight_totals_complete"))
        or any(type(data.get(key)) is not int or data[key] < 0 for key in (
            "total_weight_bytes", "estimated_per_die_weight_bytes",
        ))
        or "fits_hbm" not in data or (data["fits_hbm"] is not None and type(data["fits_hbm"]) is not bool)
        or "hbm_weight_limit_bytes" not in data
        or data["hbm_weight_limit_bytes"] != _capacity_bytes(per_die_hbm_gb, 95)
    ):
        raise ValueError("Invalid remote checkpoint preflight document")

    hw_compat = data.get("hardware_compatible")
    if hw_compat is not None and type(hw_compat) is not bool:
        raise ValueError("Invalid remote checkpoint hardware_compatible field")
    if data["valid"] != (
        data["structurally_valid"] and data["fits_hbm"] is not False and hw_compat is not False
    ):
        raise ValueError("Remote checkpoint verdict contradicts the structural, capacity, or hardware result")
    raw_issues = data["issues"]
    if not isinstance(raw_issues, (list, tuple)) or not all(isinstance(item, Mapping) for item in raw_issues):
        raise ValueError("Remote checkpoint preflight issues must be an array of objects")
    if data["valid"] and (data.get("ub_32b_aligned") is not True or any(
        item.get("severity") == "error" for item in raw_issues
    )):
        raise ValueError("Remote checkpoint preflight verdict contradicts validation evidence")
    issues = tuple(
        PreflightIssue(
            code=str(item.get("code", "remote_issue")),
            severity=item.get("severity", "error"),
            detail=str(item.get("detail", "")),
            remediation=str(item.get("remediation", "")),
            env_keys=tuple(str(k) for k in item.get("env_keys", ())),
            affected_shards=tuple(str(s) for s in item.get("affected_shards", ())),
        )
        for item in raw_issues
    )
    raw_bd = data.get("role_breakdown", ())
    breakdown = tuple(
        TensorRoleBreakdown(
            role=item["role"],
            tensor_count=int(item["tensor_count"]),
            total_bytes=int(item["total_bytes"]),
            dtypes=tuple((str(k), int(v)) for k, v in item.get("dtypes", ())),
            per_die_bytes=int(item["per_die_bytes"]),
        )
        for item in raw_bd
        if isinstance(item, Mapping)
    )
    return CheckpointPreflightReport(
        schema="mindie-checkpoint-preflight/1",
        valid=data["valid"],
        target=target,
        model_dir=str(data.get("model_dir", remote_path)),
        executed_remotely=True,
        elapsed_ms=max(0, int(data.get("elapsed_ms", 0))),
        tp_size=int(data.get("tp_size", tp_size)),
        ep_size=int(data.get("ep_size", ep_size)),
        per_die_hbm_gb=data.get("per_die_hbm_gb", per_die_hbm_gb),
        shard_count=int(data.get("shard_count", 0)),
        missing_shards=tuple(str(s) for s in data.get("missing_shards", ())),
        truncated_shards=tuple(str(s) for s in data.get("truncated_shards", ())),
        declared_quantization=data.get("declared_quantization"),
        total_weight_bytes=data["total_weight_bytes"],
        estimated_per_die_weight_bytes=data["estimated_per_die_weight_bytes"],
        weight_totals_complete=data["weight_totals_complete"],
        structurally_valid=data["structurally_valid"],
        fits_hbm=data["fits_hbm"],
        hbm_weight_limit_bytes=data["hbm_weight_limit_bytes"],
        total_weight_gib=float(data["total_weight_gib"]),
        estimated_per_die_weight_gib=float(data.get("estimated_per_die_weight_gib", 0.0)),
        head_dim=data.get("head_dim"),
        head_dim_elem_bytes=data.get("head_dim_elem_bytes"),
        ub_32b_aligned=data.get("ub_32b_aligned"),
        role_breakdown=breakdown,
        issues=issues,
        hardware_arch=data.get("hardware_arch"),
        hardware_arch_source=data.get("hardware_arch_source"),
        quantization_family=data.get("quantization_family", "float"),
        quantization_schemes=tuple(str(s) for s in data.get("quantization_schemes", ())),
        hardware_compatible=hw_compat,
    )


def check_checkpoint(
    model_spec: Path | str,
    *,
    tp_size: int = 1,
    ep_size: int = 1,
    dtype: str | None = None,
    per_die_hbm_gb: float | None = None,
    hardware_arch: str | None = None,
    remote_runner: RemoteCheckpointRunner | None = None,
) -> CheckpointPreflightReport:
    """Validate a local or remote `<target>:<dir>` safetensors checkpoint with 0 weight I/O."""
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    if ep_size < 1:
        raise ValueError(f"ep_size must be >= 1, got {ep_size}")
    if per_die_hbm_gb is not None and (not math.isfinite(per_die_hbm_gb) or per_die_hbm_gb <= 0):
        raise ValueError(f"per_die_hbm_gb must be finite and > 0, got {per_die_hbm_gb}")

    _resolve_head_dim_elem_bytes(dtype, None, {})
    explicit_arch = normalize_hardware_arch(hardware_arch)
    explicit_source: HardwareArchSource | None = "explicit" if explicit_arch is not None else None

    if isinstance(model_spec, Path):
        return _check_checkpoint_local(
            model_spec,
            tp_size=tp_size,
            ep_size=ep_size,
            dtype=dtype,
            per_die_hbm_gb=per_die_hbm_gb,
            hardware_arch=explicit_arch,
            hardware_arch_source=explicit_source,
        )

    target, path_str = parse_target_and_path(model_spec)
    if target is None:
        return _check_checkpoint_local(
            Path(path_str),
            tp_size=tp_size,
            ep_size=ep_size,
            dtype=dtype,
            per_die_hbm_gb=per_die_hbm_gb,
            hardware_arch=explicit_arch,
            hardware_arch_source=explicit_source,
        )

    effective_arch = explicit_arch
    effective_source = explicit_source
    if effective_arch is None:
        target_arch = _resolve_target_hardware_arch(target)
        if target_arch is not None:
            effective_arch = target_arch
            effective_source = "machines_json"

    runner = remote_runner or _resolve_default_remote_runner()
    if runner is None:
        issue = PreflightIssue(
            code="remote_runner_unavailable",
            severity="error",
            detail=f"Remote execution transport is unavailable for target {target!r}.",
            remediation=(
                "Run `mindie-agent check checkpoint` directly on the remote host "
                "or configure mindie_agent.remote."
            ),
        )
        return CheckpointPreflightReport(
            schema="mindie-checkpoint-preflight/1",
            valid=False,
            target=target,
            model_dir=path_str,
            executed_remotely=False,
            elapsed_ms=0,
            tp_size=tp_size,
            ep_size=ep_size,
            per_die_hbm_gb=per_die_hbm_gb,
            shard_count=0,
            missing_shards=(),
            truncated_shards=(),
            declared_quantization=None,
            total_weight_bytes=0,
            estimated_per_die_weight_bytes=0,
            weight_totals_complete=False,
            structurally_valid=False,
            fits_hbm=None,
            hbm_weight_limit_bytes=_capacity_bytes(per_die_hbm_gb, 95),
            total_weight_gib=0.0,
            estimated_per_die_weight_gib=0.0,
            head_dim=None,
            head_dim_elem_bytes=None,
            ub_32b_aligned=None,
            role_breakdown=(),
            issues=(issue,),
            hardware_arch=effective_arch,
            hardware_arch_source=effective_source,
        )

    payload = {
        "model_dir": path_str,
        "tp_size": tp_size,
        "ep_size": ep_size,
        "dtype": dtype,
        "per_die_hbm_gb": per_die_hbm_gb,
        "hardware_arch": effective_arch,
        "hardware_arch_source": effective_source,
    }
    remote_data = runner(target, build_remote_checkpoint_script(), payload)
    return _decode_remote_checkpoint_report(
        target,
        path_str,
        remote_data,
        tp_size=tp_size,
        ep_size=ep_size,
        per_die_hbm_gb=per_die_hbm_gb,
    )


_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")
_EXPERT_IDX_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")
_BLUEPRINT_SCALE_SUFFIXES: tuple[str, ...] = _QUANT_PARAM_SUFFIXES
_BLUEPRINT_SCALE_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "scale",
        "scales",
        "offset",
        "qzeros",
        "g_idx",
        "weight_scale",
        "weight_scale_inv",
        "weight_scale_second",
        "deq_scale",
        "input_scale",
        "weight_offset",
        "weight_offset_second",
        "input_offset",
        "quant_bias",
        "scale_bias",
        "act_scale",
        "scale_inv",
        "zero_point",
    }
)
_LINEAR_ATTN_TOKENS: tuple[str, ...] = (
    "linear_attn",
    "mamba",
    "ssm",
    "in_proj_qkvz",
    "in_proj_ba",
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "a_log",
    "dt_bias",
    "dt_proj",
    "x_proj",
)
_MLA_TENSOR_TOKENS: tuple[str, ...] = (
    "kv_a_proj_with_mqa",
    "kv_a_proj",
    "kv_b_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_layernorm",
    "q_a_layernorm",
)
_MTP_TENSOR_TOKENS: tuple[str, ...] = (
    "mtp.",
    ".mtp.",
    "eh_proj",
    "enorm",
    "hnorm",
    "shared_head",
)
_VISION_PREFIXES: tuple[str, ...] = (
    "visual.",
    "vision.",
    "vision_tower.",
    "vision_model.",
    "mm_projector.",
    "multi_modal_projector.",
)
_NORM_TOKENS: tuple[str, ...] = (
    "layernorm",
    "layer_norm",
    "rmsnorm",
    "q_norm",
    "k_norm",
    "q_a_layernorm",
    "kv_a_layernorm",
    "rotary_emb",
)
_BLUEPRINT_CATEGORIES: tuple[str, ...] = (
    "embedding",
    "lm_head",
    "attn_projections",
    "linear_attn",
    "ffn_dense",
    "moe_routed_experts",
    "moe_shared_experts",
    "moe_gate_and_norms",
    "quant_scales",
    "mtp",
    "vision",
    "unclassified",
)
_MAX_CONFIG_TRIM_BYTES: int = 64 * 1024
_MAX_UNCLASSIFIED_SAMPLES: int = 20


def _trim_config_json(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    if not cfg:
        return {}
    raw = dict(cfg)
    encoded = json.dumps(raw, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(encoded) <= _MAX_CONFIG_TRIM_BYTES:
        return raw
    trimmed: dict[str, Any] = {}
    for key, val in raw.items():
        val_bytes = len(json.dumps(val, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        if val_bytes <= 4096 or key in ("quantization_config", "layer_types", "text_config", "vision_config"):
            trimmed[key] = val
    return trimmed


def _summarize_quant_description(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    counts: dict[str, int] = defaultdict(int)
    for key, val in raw.items():
        if key in ("model_quant_type", "version", "group_size", "kv_cache_type"):
            continue
        if isinstance(val, str):
            counts[val.strip()] += 1
    out: dict[str, Any] = {
        "model_quant_type": raw.get("model_quant_type"),
        "version": raw.get("version"),
        "group_size": raw.get("group_size"),
        "kv_cache_type": raw.get("kv_cache_type"),
        "layer_quant_counts": dict(sorted(counts.items())),
        "raw_keys_count": len(raw),
    }
    return {k: v for k, v in out.items() if v is not None}


def _find_quant_description_file(root: Path) -> Path | None:
    primary = root / "quant_model_description.json"
    if primary.is_file():
        return primary
    candidates = sorted(
        p
        for p in root.iterdir()
        if p.is_file()
        and p.name.startswith("quant_model_description")
        and p.name.endswith(".json")
    )
    return candidates[0] if candidates else None


def _classify_base_category(
    low: str,
    num_hidden_layers: int | None,
    layer_idx: int | None,
    expert_idx: int | None,
) -> str:
    if any(tok in low for tok in _MTP_TENSOR_TOKENS) or (
        num_hidden_layers is not None
        and num_hidden_layers > 0
        and layer_idx is not None
        and layer_idx >= num_hidden_layers
    ):
        return "mtp"
    if low.startswith(_VISION_PREFIXES) or ".vision_" in low or ".visual." in low:
        return "vision"
    if any(tok in low for tok in ("embed_tokens", "word_embeddings", "tok_embeddings", "wte")):
        return "embedding"
    if "lm_head" in low or low in ("output.weight", "output.bias"):
        return "lm_head"
    if "shared_expert" in low and "shared_expert_gate" not in low:
        return "moe_shared_experts"
    if (
        expert_idx is not None
        or "routed_expert" in low
        or ".mlp.experts." in low
        or ".moe.experts." in low
        or "block_sparse_moe.experts" in low
    ):
        return "moe_routed_experts"
    if (
        "shared_expert_gate" in low
        or low.endswith(
            (
                ".mlp.gate.weight",
                ".mlp.gate.bias",
                ".mlp.gate.e_score_correction_bias",
                ".moe.gate.weight",
                ".block_sparse_moe.gate.weight",
                ".router.weight",
                ".norm.weight",
                ".norm.bias",
            )
        )
        or any(tok in low for tok in _NORM_TOKENS)
    ):
        return "moe_gate_and_norms"
    if any(tok in low for tok in _LINEAR_ATTN_TOKENS) or ".mixer." in low:
        return "linear_attn"
    if any(
        tok in low
        for tok in (
            "self_attn",
            "attention",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "qkv_proj",
            "kv_a_proj",
            "kv_b_proj",
            "q_a_proj",
            "q_b_proj",
            "indexer.",
        )
    ):
        return "attn_projections"
    if any(
        tok in low
        for tok in (
            "gate_proj",
            "up_proj",
            "down_proj",
            "gate_up_proj",
            ".mlp.fc1",
            ".mlp.fc2",
            ".mlp.w1",
            ".mlp.w2",
            ".mlp.w3",
            ".feed_forward.w1",
            ".feed_forward.w2",
            ".feed_forward.w3",
            "dense_h_to_4h",
            "dense_4h_to_h",
        )
    ):
        return "ffn_dense"
    return "unclassified"


def _classify_blueprint_tensor(
    name: str,
    num_hidden_layers: int | None,
) -> tuple[str, str | None, int | None, int | None]:
    low = name.lower()
    layer_match = _LAYER_IDX_RE.search(low)
    layer_idx = int(layer_match.group(1)) if layer_match else None
    expert_match = _EXPERT_IDX_RE.search(low)
    expert_idx = int(expert_match.group(1)) if expert_match else None

    leaf = low.rsplit(".", 1)[-1]
    is_scale = leaf in _BLUEPRINT_SCALE_LEAF_NAMES or any(
        low.endswith(sfx) for sfx in _BLUEPRINT_SCALE_SUFFIXES
    )
    base_cat = _classify_base_category(low, num_hidden_layers, layer_idx, expert_idx)
    if is_scale:
        return "quant_scales", base_cat, layer_idx, expert_idx
    return base_cat, None, layer_idx, expert_idx


def _extract_sample_shape_key(name: str) -> str | None:
    low = name.lower()
    if any(low.endswith(sfx) for sfx in _BLUEPRINT_SCALE_SUFFIXES):
        return None
    mapping = (
        ("embed_tokens", "embed_tokens"),
        ("lm_head", "lm_head"),
        ("kv_a_proj_with_mqa", "kv_a_proj_with_mqa"),
        ("kv_a_proj", "kv_a_proj"),
        ("kv_b_proj", "kv_b_proj"),
        ("q_a_proj", "q_a_proj"),
        ("q_b_proj", "q_b_proj"),
        ("qkv_proj", "qkv_proj"),
        ("q_proj", "q_proj"),
        ("k_proj", "k_proj"),
        ("v_proj", "v_proj"),
        ("o_proj", "o_proj"),
        ("gate_up_proj", "gate_up_proj"),
        ("in_proj_qkvz", "linear_in_proj_qkvz"),
        ("conv1d", "linear_conv1d"),
        ("a_log", "mamba_a_log"),
        ("q_norm", "q_norm"),
        ("k_norm", "k_norm"),
    )
    for token, key in mapping:
        if token in low:
            if "shared_expert" in low:
                return f"shared_{key}"
            if "experts." in low:
                return f"expert_{key}"
            return key
    for token in ("gate_proj", "up_proj", "down_proj"):
        if token in low:
            if "shared_expert" in low:
                return f"shared_{token}"
            if "experts." in low:
                return f"expert_{token}"
            return token
    return None


def _fallback_dtype_tag(
    config: Mapping[str, Any],
    dtype_histogram: Mapping[str, int],
) -> str | None:
    for header, tag in (
        ("BF16", "BF16"), ("F16", "FP16"), ("F32", "FP32"), ("F64", "FP64"),
        ("F8_E4M3", "FP8"), ("F8_E5M2", "FP8"), ("F8_E8M0", "FP8"),
        ("I8", "INT8"), ("U8", "UINT8"),
    ):
        if dtype_histogram.get(header, 0) > 0:
            return tag
    for key in ("torch_dtype", "dtype"):
        raw = config.get(key)
        if isinstance(raw, str) and (entry := _DTYPE_ALIASES.get(raw.strip().lower())) is not None:
            return entry[0]
    return None


def _update_quant_markers(
    low: str,
    dtype: str,
    quant_markers: dict[str, bool],
) -> None:
    if low.endswith(".qweight") or ".qweight." in low:
        quant_markers["has_qweight"] = True
        if dtype == "I32":
            quant_markers["has_i32_packed"] = True
        elif dtype in ("U8", "I8"):
            quant_markers["has_u8_packed"] = True
    for suffix, key in (
        (".qzeros", "has_qzeros"),
        (".scales", "has_scales"),
        (".g_idx", "has_g_idx"),
        (".weight_scale_inv", "has_weight_scale_inv"),
        (".deq_scale", "has_deq_scale"),
        (".weight_scale", "has_weight_scale"),
    ):
        if low.endswith(suffix):
            quant_markers[key] = True
    if dtype.startswith("F8_"):
        quant_markers["has_fp8_tensors"] = True
    elif dtype == "I8":
        quant_markers["has_i8_tensors"] = True


def _finalize_patterns(
    config: Mapping[str, Any],
    quant_summary: Mapping[str, Any],
    dtype_histogram: Mapping[str, int],
    category_bytes: Mapping[str, int],
    *,
    seen_mla_tensor: bool,
    seen_fused_qkv: bool,
    seen_fused_gate_up: bool,
    dense_layers: set[int],
    moe_layers: set[int],
    full_attn_layers: set[int],
    linear_attn_layers: set[int],
    mtp_layers: set[int],
    expert_indices: set[int],
    inferred_shapes: Mapping[str, list[int]],
    quant_markers: Mapping[str, bool],
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Merge config, quant metadata, and header signals into pattern summary."""
    text_config = config.get("text_config")
    if isinstance(text_config, Mapping):
        config = {**config, **text_config}
    layer_types = config.get("layer_types")
    if isinstance(layer_types, list):
        for idx, ltype in enumerate(layer_types):
            lstr = str(ltype).lower()
            if any(tok in lstr for tok in ("linear", "mamba", "ssm", "deltanet", "gla")):
                linear_attn_layers.add(idx)
            elif "full" in lstr or "attention" in lstr:
                full_attn_layers.add(idx)

    has_mla = bool(
        seen_mla_tensor
        or config.get("kv_lora_rank")
        or config.get("q_lora_rank")
        or config.get("qk_nope_head_dim")
    )
    n_routed_cfg = int(
        config.get("n_routed_experts")
        or config.get("num_experts")
        or config.get("num_local_experts")
        or 0
    )
    has_moe = bool(n_routed_cfg > 1 or expert_indices or category_bytes.get("moe_routed_experts", 0) > 0)
    n_shared_cfg = int(
        config.get("n_shared_experts")
        or (1 if config.get("shared_expert_intermediate_size") else 0)
        or 0
    )
    has_shared = bool(n_shared_cfg > 0 or category_bytes.get("moe_shared_experts", 0) > 0)
    has_hybrid_ssm = bool(
        linear_attn_layers
        or category_bytes.get("linear_attn", 0) > 0
        or config.get("linear_num_key_heads")
        or config.get("ssm_state_size")
        or config.get("conv_kernel")
        or config.get("linear_conv_kernel_dim")
    )
    has_mtp = bool(
        int(config.get("num_nextn_predict_layers") or 0) > 0
        or mtp_layers
        or category_bytes.get("mtp", 0) > 0
    )
    has_vision = bool(
        config.get("vision_config")
        or config.get("vision_tower")
        or category_bytes.get("vision", 0) > 0
    )

    n_heads = int(config.get("num_attention_heads") or 0)
    n_kv = int(config.get("num_key_value_heads") or n_heads)
    if has_mla:
        attention_kind = "mla"
    elif has_hybrid_ssm and (full_attn_layers or n_heads > 0):
        attention_kind = "hybrid"
    elif n_heads > 0 and n_kv == 1 and n_heads > 1:
        attention_kind = "mqa"
    elif n_heads > 0 and 0 < n_kv < n_heads:
        attention_kind = "gqa"
    else:
        attention_kind = "mha"

    features: set[str] = set()
    if has_mla:
        features.add("mla")
    elif attention_kind in ("gqa", "mha", "mqa"):
        features.add(attention_kind)
    if has_moe:
        features.add("moe")
    else:
        features.add("dense")
    if has_shared:
        features.add("shared_experts")
    if has_hybrid_ssm:
        features.add("hybrid_ssm")
        if any(k in config for k in ("ssm_state_size", "mamba_d_state")) or "mamba_a_log" in inferred_shapes:
            features.add("mamba")
        if any(k in config for k in ("linear_num_key_heads", "layer_types")) or "linear_in_proj_qkvz" in inferred_shapes:
            features.add("linear_attention")
    if has_mtp:
        features.add("mtp")
    if has_vision:
        features.add("vision")
    if seen_fused_qkv:
        features.add("fused_qkv")
    if seen_fused_gate_up:
        features.add("fused_gate_up")

    quant_detected: list[str] = []

    def _add_quant(tag: str) -> None:
        up = tag.strip().upper()
        if up and up not in quant_detected:
            quant_detected.append(up)

    mqt = quant_summary.get("model_quant_type")
    if isinstance(mqt, str) and mqt.strip():
        _add_quant(mqt)
    for lq in (quant_summary.get("layer_quant_counts") or {}):
        up = str(lq).strip().upper()
        if any(kw in up for kw in _QUANT_KEYWORDS):
            _add_quant(up)

    qcfg = config.get("quantization_config")
    if isinstance(qcfg, Mapping):
        qm = str(qcfg.get("quant_method") or qcfg.get("quant_type") or "").strip().upper()
        bits = qcfg.get("bits")
        if "AWQ" in qm:
            _add_quant("AWQ")
        elif "GPTQ" in qm:
            _add_quant("GPTQ")
        elif qm:
            _add_quant(qm)
        if isinstance(bits, int) and not isinstance(bits, bool) and bits in (4, 8):
            _add_quant(f"INT{bits}")
    if quant_markers.get("has_qweight"):
        if quant_markers.get("has_g_idx"):
            _add_quant("GPTQ")
        elif quant_markers.get("has_qzeros"):
            _add_quant("AWQ")
        _add_quant("INT4")
    if quant_markers.get("has_fp8_tensors") or quant_markers.get("has_weight_scale_inv"):
        _add_quant("FP8")
    if quant_markers.get("has_i8_tensors") and (
        quant_markers.get("has_deq_scale") or quant_markers.get("has_weight_scale")
    ):
        _add_quant("W8A8")
        _add_quant("INT8")
    elif quant_markers.get("has_i8_tensors"):
        _add_quant("INT8")

    dtype_tag = _fallback_dtype_tag(config, dtype_histogram)
    if not quant_detected and dtype_tag is not None:
        _add_quant(dtype_tag)

    all_layers = sorted(dense_layers | moe_layers | full_attn_layers | linear_attn_layers)
    return {
        "detected_features": sorted(features),
        "detected_quantization": quant_detected,
        "detected_dtype": dtype_tag,
        "dtype_detection_status": "detected" if dtype_tag is not None else "unavailable",
        "attention_kind": attention_kind,
        "has_mla": has_mla,
        "has_moe": has_moe,
        "has_shared_experts": has_shared,
        "has_hybrid_ssm": has_hybrid_ssm,
        "has_mtp": has_mtp,
        "has_vision": has_vision,
        "layer_indices": all_layers,
        "dense_layer_ids": sorted(dense_layers - moe_layers),
        "moe_layer_ids": sorted(moe_layers),
        "full_attn_layer_ids": sorted(full_attn_layers - linear_attn_layers),
        "linear_attn_layer_ids": sorted(linear_attn_layers),
        "mtp_layer_ids": sorted(mtp_layers),
        "routed_expert_count_observed": len(expert_indices),
        "inferred_shapes": dict(inferred_shapes),
        "quant_markers": dict(quant_markers),
    }


def _scan_checkpoint_headers_local(
    path: Path,
    *,
    max_shards: int,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Scan local checkpoint directory or config.json with 0 weight-tensor I/O."""
    warnings: list[str] = []
    if path.is_file():
        config_raw = _read_optional_json(path) or {}
        parent = path.parent
        gen_cfg = _read_optional_json(parent / "generation_config.json") or {}
        qdesc_path = _find_quant_description_file(parent)
        quant_summary = _summarize_quant_description(
            _read_optional_json(qdesc_path) if qdesc_path else None
        )
        cfg_trimmed = _trim_config_json(config_raw)
        fp = hashlib.sha256(
            json.dumps(
                {"config": cfg_trimmed, "quant": quant_summary, "shards": []},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        cat_acc = {cat: {"bytes": 0, "tensor_count": 0, "params": 0} for cat in _BLUEPRINT_CATEGORIES}
        patterns = _finalize_patterns(
            cfg_trimmed,
            quant_summary,
            {},
            {cat: 0 for cat in _BLUEPRINT_CATEGORIES},
            seen_mla_tensor=False,
            seen_fused_qkv=False,
            seen_fused_gate_up=False,
            dense_layers=set(),
            moe_layers=set(),
            full_attn_layers=set(),
            linear_attn_layers=set(),
            mtp_layers=set(),
            expert_indices=set(),
            inferred_shapes={},
            quant_markers={},
        )
        warnings.append("config_only_mode: no .safetensors shards scanned; weight accounting is theoretical")
        return {
            "schema": _SCAN_SCHEMA,
            "source_kind": "local_config_only",
            "host": None,
            "model_path": str(path),
            "executed_remotely": False,
            "inspection_mode": "config_only",
            "config_json": cfg_trimmed,
            "generation_config": gen_cfg,
            "quant_model_description": quant_summary,
            "shard_count": 0,
            "shards_truncated": False,
            "tensor_count": 0,
            "total_weight_bytes": 0,
            "checkpoint_file_bytes": 0,
            "total_params": 0,
            "dtype_histogram": {},
            "dtype_bytes": {},
            "category_accounting": cat_acc,
            "scale_parent_bytes": {},
            "unclassified_sample_names": [],
            "tensor_name_patterns": patterns,
            "scan_fingerprint_sha256": fp,
            "wire_transfer_bytes": 0,
            "warnings": warnings,
        }

    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    root_resolved = path.resolve()
    config_raw = _read_optional_json(path / "config.json") or {}
    gen_cfg = _read_optional_json(path / "generation_config.json") or {}
    qdesc_path = _find_quant_description_file(path)
    quant_summary = _summarize_quant_description(
        _read_optional_json(qdesc_path) if qdesc_path else None
    )
    cfg_trimmed = _trim_config_json(config_raw)

    issues: list[PreflightIssue] = []
    shard_names, _ = _discover_shards(path, issues)
    if issues:
        raise ValueError(issues[0].detail)
    for shard_name in shard_names:
        candidate = path / shard_name
        if Path(shard_name).is_absolute() or not is_subpath(
            candidate.resolve(strict=False), root_resolved
        ):
            raise ValueError(f"Unsafe shard path escapes checkpoint directory: {shard_name!r}")

    if not shard_names:
        if not cfg_trimmed:
            raise ValueError(f"No config.json or .safetensors shards found in {path}")
        fp = hashlib.sha256(
            json.dumps(
                {"config": cfg_trimmed, "quant": quant_summary, "shards": []},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        cat_acc = {cat: {"bytes": 0, "tensor_count": 0, "params": 0} for cat in _BLUEPRINT_CATEGORIES}
        patterns = _finalize_patterns(
            cfg_trimmed,
            quant_summary,
            {},
            {cat: 0 for cat in _BLUEPRINT_CATEGORIES},
            seen_mla_tensor=False,
            seen_fused_qkv=False,
            seen_fused_gate_up=False,
            dense_layers=set(),
            moe_layers=set(),
            full_attn_layers=set(),
            linear_attn_layers=set(),
            mtp_layers=set(),
            expert_indices=set(),
            inferred_shapes={},
            quant_markers={},
        )
        warnings.append("config_only_mode: no .safetensors shards found; weight accounting is theoretical")
        return {
            "schema": _SCAN_SCHEMA,
            "source_kind": "local_config_only",
            "host": None,
            "model_path": str(path),
            "executed_remotely": False,
            "inspection_mode": "config_only",
            "config_json": cfg_trimmed,
            "generation_config": gen_cfg,
            "quant_model_description": quant_summary,
            "shard_count": 0,
            "shards_truncated": False,
            "tensor_count": 0,
            "total_weight_bytes": 0,
            "checkpoint_file_bytes": 0,
            "total_params": 0,
            "dtype_histogram": {},
            "dtype_bytes": {},
            "category_accounting": cat_acc,
            "scale_parent_bytes": {},
            "unclassified_sample_names": [],
            "tensor_name_patterns": patterns,
            "scan_fingerprint_sha256": fp,
            "wire_transfer_bytes": 0,
            "warnings": warnings,
        }

    shards_truncated = len(shard_names) > max_shards
    if shards_truncated:
        warnings.append(f"shards_truncated: scanned {max_shards} of {len(shard_names)} shards")
    scanned_shards = shard_names[:max_shards]

    num_hidden_layers = (
        int(cfg_trimmed["num_hidden_layers"])
        if isinstance(cfg_trimmed.get("num_hidden_layers"), int)
        and not isinstance(cfg_trimmed.get("num_hidden_layers"), bool)
        else None
    )
    qcfg = cfg_trimmed.get("quantization_config")
    packed_bits = (
        int(qcfg["bits"])
        if isinstance(qcfg, Mapping)
        and isinstance(qcfg.get("bits"), int)
        and not isinstance(qcfg.get("bits"), bool)
        and int(qcfg["bits"]) in (4, 8)
        else 4
    )

    dtype_hist: dict[str, int] = defaultdict(int)
    dtype_bytes: dict[str, int] = defaultdict(int)
    cat_bytes: dict[str, int] = defaultdict(int)
    cat_counts: dict[str, int] = defaultdict(int)
    cat_params: dict[str, int] = defaultdict(int)
    scale_parent_bytes: dict[str, int] = defaultdict(int)
    unclassified_samples: list[str] = []
    inferred_shapes: dict[str, list[int]] = {}
    dense_layers: set[int] = set()
    moe_layers: set[int] = set()
    full_attn_layers: set[int] = set()
    linear_attn_layers: set[int] = set()
    mtp_layers: set[int] = set()
    expert_indices: set[int] = set()
    quant_markers: dict[str, bool] = defaultdict(bool)
    seen_mla_tensor = False
    seen_fused_qkv = False
    seen_fused_gate_up = False
    total_weight_bytes = 0
    checkpoint_file_bytes = 0
    total_params = 0
    tensor_count = 0
    shard_digests: list[tuple[str, int, str]] = []

    for shard_name in scanned_shards:
        candidate = path / shard_name
        if not candidate.is_file():
            raise FileNotFoundError(f"Referenced safetensors shard is missing: {candidate}")
        header = read_safetensors_header(candidate, max_header_bytes=MAX_CHECKPOINT_HEADER_BYTES)
        checkpoint_file_bytes += header.file_bytes
        hdr_hash = hashlib.sha256(
            json.dumps(
                [(t.name, t.dtype, list(t.shape), list(t.data_offsets)) for t in header.tensors],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        shard_digests.append((shard_name, header.file_bytes, hdr_hash))

        for tensor in header.tensors:
            nbytes = tensor.data_offsets[1] - tensor.data_offsets[0]
            tensor_count += 1
            total_weight_bytes += nbytes
            dtype_hist[tensor.dtype] += 1
            dtype_bytes[tensor.dtype] += nbytes

            low = tensor.name.lower()
            if any(tok in low for tok in _MLA_TENSOR_TOKENS):
                seen_mla_tensor = True
            if "qkv_proj" in low:
                seen_fused_qkv = True
            if "gate_up_proj" in low:
                seen_fused_gate_up = True

            _update_quant_markers(low, tensor.dtype, quant_markers)

            cat, parent_cat, layer_idx, expert_idx = _classify_blueprint_tensor(
                tensor.name, num_hidden_layers
            )
            raw_elems = math.prod(tensor.shape) if tensor.shape else 1
            if cat == "quant_scales":
                logical_params = 0
                if parent_cat:
                    scale_parent_bytes[parent_cat] += nbytes
            elif low.endswith(".qweight") and tensor.dtype == "I32":
                logical_params = raw_elems * (32 // packed_bits)
            elif low.endswith(".qweight") and tensor.dtype in ("U8", "I8") and packed_bits == 4:
                logical_params = raw_elems * 2
            else:
                logical_params = raw_elems

            cat_bytes[cat] += nbytes
            cat_counts[cat] += 1
            cat_params[cat] += logical_params
            total_params += logical_params

            if cat == "unclassified" and len(unclassified_samples) < _MAX_UNCLASSIFIED_SAMPLES:
                unclassified_samples.append(tensor.name)
            if expert_idx is not None:
                expert_indices.add(expert_idx)
            layer_sets = {
                "mtp": mtp_layers,
                "moe_routed_experts": moe_layers,
                "ffn_dense": dense_layers,
                "linear_attn": linear_attn_layers,
                "attn_projections": full_attn_layers,
            }
            if layer_idx is not None and cat in layer_sets:
                layer_sets[cat].add(layer_idx)

            skey = _extract_sample_shape_key(tensor.name)
            if skey and skey not in inferred_shapes:
                inferred_shapes[skey] = list(tensor.shape)

    if unclassified_samples:
        warnings.append(
            f"unclassified_tensors_present: {cat_counts['unclassified']} tensor(s) conservatively treated as replicated"
        )

    fp = hashlib.sha256(
        json.dumps(
            {"config": cfg_trimmed, "quant": quant_summary, "shards": shard_digests},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    cat_acc = {
        cat: {
            "bytes": int(cat_bytes.get(cat, 0)),
            "tensor_count": int(cat_counts.get(cat, 0)),
            "params": int(cat_params.get(cat, 0)),
        }
        for cat in _BLUEPRINT_CATEGORIES
    }
    patterns = _finalize_patterns(
        cfg_trimmed,
        quant_summary,
        dtype_hist,
        cat_bytes,
        seen_mla_tensor=seen_mla_tensor,
        seen_fused_qkv=seen_fused_qkv,
        seen_fused_gate_up=seen_fused_gate_up,
        dense_layers=dense_layers,
        moe_layers=moe_layers,
        full_attn_layers=full_attn_layers,
        linear_attn_layers=linear_attn_layers,
        mtp_layers=mtp_layers,
        expert_indices=expert_indices,
        inferred_shapes=inferred_shapes,
        quant_markers=quant_markers,
    )
    return {
        "schema": _SCAN_SCHEMA,
        "source_kind": "local_dir",
        "host": None,
        "model_path": str(path),
        "executed_remotely": False,
        "inspection_mode": "safetensors_headers",
        "config_json": cfg_trimmed,
        "generation_config": gen_cfg,
        "quant_model_description": quant_summary,
        "shard_count": len(scanned_shards),
        "shards_truncated": shards_truncated,
        "tensor_count": tensor_count,
        "total_weight_bytes": total_weight_bytes,
        "checkpoint_file_bytes": checkpoint_file_bytes,
        "total_params": total_params,
        "dtype_histogram": dict(sorted(dtype_hist.items())),
        "dtype_bytes": dict(sorted(dtype_bytes.items())),
        "category_accounting": cat_acc,
        "scale_parent_bytes": dict(sorted(scale_parent_bytes.items())),
        "unclassified_sample_names": unclassified_samples,
        "tensor_name_patterns": patterns,
        "scan_fingerprint_sha256": fp,
        "wire_transfer_bytes": 0,
        "warnings": warnings,
    }


def build_remote_checkpoint_scan_script() -> str:
    """Return the canonical header scanner in a bounded stdlib-only Python worker."""
    return _build_remote_checkpoint_runtime("scan")


def scan_checkpoint_headers(
    model_path: str | Path,
    *,
    host: str | None = None,
    remote_runner: RemoteCheckpointRunner | None = None,
    max_shards: int = 512,
) -> dict[str, Any]:
    """Scan local or remote checkpoint headers with zero weight-tensor I/O (Seam W9 SSOT).

    Supports local directories, direct `config.json` paths, `<host>:<remote_path>`, or explicit
    `host=<alias>` remote 1-RTT SSH aggregation guaranteed `< 200 KiB` wire payload.
    """
    if isinstance(max_shards, bool) or not isinstance(max_shards, int) or max_shards < 1:
        raise ValueError(f"max_shards must be an int >= 1, got {max_shards!r}")

    effective_host = host.strip() if isinstance(host, str) and host.strip() else None
    if effective_host is None and isinstance(model_path, str):
        parsed_target, parsed_path = parse_target_and_path(model_path)
        if parsed_target is not None:
            effective_host = parsed_target
            raw_path = parsed_path
        else:
            raw_path = parsed_path
    elif effective_host is not None:
        raw_str = str(model_path).strip()
        prefix = f"{effective_host}:"
        raw_path = raw_str[len(prefix) :] if raw_str.startswith(prefix) else raw_str
    else:
        raw_path = str(model_path)

    if effective_host is None:
        return _scan_checkpoint_headers_local(Path(raw_path), max_shards=max_shards)

    script = build_remote_checkpoint_scan_script()
    payload = {
        "model_path": raw_path,
        "host": effective_host,
        "max_shards": max_shards,
    }
    if remote_runner is not None:
        remote_data = remote_runner(effective_host, script, payload)
    else:
        default_runner = _resolve_default_remote_runner()
        if default_runner is None:
            raise RuntimeError(
                f"Remote execution transport is unavailable for host {effective_host!r}"
            )
        remote_data = default_runner(
            effective_host,
            script,
            payload,
            max_stdout_bytes=MAX_REMOTE_SCAN_WIRE_BYTES,
        )

    result = dict(remote_data)
    if result.get("schema") != _SCAN_SCHEMA or result.get("source_kind") not in (
        "remote_ssh_dir", "remote_config_only",
    ):
        raise ValueError("Invalid remote checkpoint header scan document")
    encoded_bytes = len(json.dumps(result, separators=(",", ":")).encode("utf-8"))
    if encoded_bytes >= MAX_REMOTE_SCAN_WIRE_BYTES:
        raise ValueError(
            f"Remote checkpoint header scan payload {encoded_bytes} B exceeds "
            f"{MAX_REMOTE_SCAN_WIRE_BYTES} B wire cap"
        )
    result["executed_remotely"] = True
    result["host"] = effective_host
    result["wire_transfer_bytes"] = encoded_bytes
    return result
