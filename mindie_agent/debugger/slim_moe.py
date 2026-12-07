# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-stdlib 1 MiB streaming safetensors MoE checkpoint slicer (`debug slim-moe`).

[Role] Slim MoE safetensors checkpoints down to `target_routed_experts` in O(1) memory
using 1 MiB streaming chunks and `core.safetensors_header`, enforcing strict dim-0 shape
validation for stacked expert tensors and generating deterministic 32-bit LCG stimuli.
[Invariants]
- Strictly zero `torch` / `torch_npu` / `numpy` / `safetensors` third-party imports.
- Streaming copy chunk size is fixed at 1 MiB (`STREAM_CHUNK_BYTES = 1024 * 1024`).
- Stacked expert/router tensors MUST slice along dim-0 (contiguous byte prefix); any
  non-dim-0 layout raises `UnsupportedExpertLayoutError` immediately (fail-fast).
- Output shards are written via same-volume temp file + `os.replace()` with byte-exact
  safetensors headers and updated `config.json` / `model.safetensors.index.json`.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] O(1) RAM streaming I/O; zero long-lived locks.
[Side-Effect Policy] Writes only inside the caller-specified `output_dir`; cleans up
temp files unconditionally on error.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import struct
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from mindie_agent.core.io import atomic_write_text, staged_atomic_publish
from mindie_agent.core.platform import is_subpath
from mindie_agent.core.safetensors_header import TensorMeta, read_safetensors_header

__all__ = (
    "MAX_SLIM_HEADER_BYTES",
    "STREAM_CHUNK_BYTES",
    "RemoteSlimRunner",
    "SlimMoeReport",
    "UnsupportedExpertLayoutError",
    "build_deterministic_stimulus",
    "build_remote_slim_moe_script",
    "slim_moe_checkpoint",
)

STREAM_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB fixed O(1)-RAM streaming chunk
MAX_SLIM_HEADER_BYTES: int = 256 * 1024 * 1024

_DTYPE_BYTES: dict[str, int] = {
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

_EXPERT_INDEX_RE = re.compile(r"(?:^|\.)(?:routed_)?experts\.(\d+)(?:\.|$)")
_STACKED_EXPERT_RE = re.compile(r"(?:^|\.)(?:routed_)?experts(?:\.|$)")
_ROUTER_GATE_RE = re.compile(
    r"(?:^|\.)(?:mlp|moe|block_sparse_moe)\.(?:gate|router)\.(?:weight|bias|e_score_correction_bias)$"
)
_EXPERT_CONFIG_KEYS: tuple[str, ...] = (
    "num_routed_experts",
    "num_local_experts",
    "n_routed_experts",
    "num_experts",
    "moe_num_experts",
)
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")

RemoteSlimRunner = Callable[[str, str, dict[str, Any]], Mapping[str, Any]]


def _parse_target_and_path(spec: str) -> tuple[str | None, str]:
    raw = spec.strip()
    if (
        not raw
        or _WIN_DRIVE_RE.match(raw)
        or raw.startswith(("/", "./", "../", "~", "\\"))
        or ":" not in raw
    ):
        return None, raw
    target, remote_path = raw.split(":", 1)
    if not target or not remote_path:
        return None, raw
    return target, remote_path


class UnsupportedExpertLayoutError(ValueError):
    """Raised when a stacked MoE tensor cannot be sliced contiguously along dim-0."""


@dataclass(frozen=True, slots=True)
class SlimMoeReport:
    """Compact frozen report returned by `slim_moe_checkpoint`."""

    schema: str
    input_dir: str
    output_dir: str
    original_routed_experts: int
    target_routed_experts: int
    shards_processed: int
    shards_written: int
    tensors_kept: int
    tensors_sliced: int
    tensors_dropped: int
    original_weight_bytes: int
    output_weight_bytes: int
    executed_remotely: bool = False


@dataclass(frozen=True, slots=True)
class _TensorPlan:
    name: str
    dtype: str
    new_shape: tuple[int, ...]
    src_offset: int
    copy_bytes: int
    sliced: bool


def build_deterministic_stimulus(
    vocab_size: int,
    seq_len: int,
    seed: int = 42,
) -> tuple[int, ...]:
    """Generate a deterministic token-ID sequence via a 32-bit LCG (zero torch/numpy)."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    state = seed & 0xFFFFFFFF
    tokens: list[int] = []
    for _ in range(seq_len):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        tokens.append(state % vocab_size)
    return tuple(tokens)


def _infer_original_experts(
    config: Mapping[str, Any] | None,
    all_headers: list[tuple[str, tuple[TensorMeta, ...]]],
) -> int:
    if config is not None:
        for key in _EXPERT_CONFIG_KEYS:
            val = config.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val

    max_idx = -1
    for _, tensors in all_headers:
        for t in tensors:
            low = t.name.lower()
            if "shared_expert" in low:
                continue
            m = _EXPERT_INDEX_RE.search(low)
            if m is not None:
                max_idx = max(max_idx, int(m.group(1)))
    if max_idx >= 0:
        return max_idx + 1

    raise ValueError(
        "Unable to determine original routed expert count from config.json or tensor names."
    )


def _plan_tensor(
    tensor: TensorMeta,
    *,
    orig_experts: int,
    target_experts: int,
) -> _TensorPlan | None:
    low = tensor.name.lower()
    start, end = tensor.data_offsets
    orig_nbytes = end - start
    elem_b = _DTYPE_BYTES.get(tensor.dtype)
    if elem_b is not None:
        expected = math.prod(tensor.shape) * elem_b
        if orig_nbytes != expected:
            raise ValueError(
                f"Corrupted tensor {tensor.name!r}: shape {tensor.shape} ({tensor.dtype}) "
                f"expects {expected} B, got {orig_nbytes} B."
            )

    if "shared_expert" in low:
        return _TensorPlan(
            name=tensor.name,
            dtype=tensor.dtype,
            new_shape=tensor.shape,
            src_offset=start,
            copy_bytes=orig_nbytes,
            sliced=False,
        )

    idx_match = _EXPERT_INDEX_RE.search(low)
    if idx_match is not None:
        idx = int(idx_match.group(1))
        if idx >= target_experts:
            return None
        return _TensorPlan(
            name=tensor.name,
            dtype=tensor.dtype,
            new_shape=tensor.shape,
            src_offset=start,
            copy_bytes=orig_nbytes,
            sliced=False,
        )

    is_stacked = _STACKED_EXPERT_RE.search(low) is not None
    is_router = _ROUTER_GATE_RE.search(low) is not None
    if is_stacked or is_router:
        if not tensor.shape:
            raise UnsupportedExpertLayoutError(
                f"Stacked expert/router tensor {tensor.name!r} has scalar shape (); "
                f"expected dim-0 == {orig_experts}."
            )
        if tensor.shape[0] != orig_experts:
            raise UnsupportedExpertLayoutError(
                f"Tensor {tensor.name!r} has shape {tensor.shape}; strict dim-0 slicing "
                f"requires shape[0] == {orig_experts} (contiguous byte prefix)."
            )
        if orig_nbytes % orig_experts != 0:
            raise UnsupportedExpertLayoutError(
                f"Tensor {tensor.name!r} byte size {orig_nbytes} is not divisible by "
                f"original expert count {orig_experts}."
            )
        slice_bytes = (orig_nbytes // orig_experts) * target_experts
        new_shape = (target_experts, *tensor.shape[1:])
        return _TensorPlan(
            name=tensor.name,
            dtype=tensor.dtype,
            new_shape=new_shape,
            src_offset=start,
            copy_bytes=slice_bytes,
            sliced=True,
        )

    return _TensorPlan(
        name=tensor.name,
        dtype=tensor.dtype,
        new_shape=tensor.shape,
        src_offset=start,
        copy_bytes=orig_nbytes,
        sliced=False,
    )


def _write_slim_shard(
    src_path: Path,
    dst_path: Path,
    *,
    src_data_start: int,
    metadata: tuple[tuple[str, str], ...],
    plans: list[_TensorPlan],
    chunk_bytes: int = STREAM_CHUNK_BYTES,
) -> int:
    header_obj: dict[str, Any] = {}
    if metadata:
        header_obj["__metadata__"] = dict(metadata)

    cursor = 0
    for plan in plans:
        header_obj[plan.name] = {
            "dtype": plan.dtype,
            "shape": list(plan.new_shape),
            "data_offsets": [cursor, cursor + plan.copy_bytes],
        }
        cursor += plan.copy_bytes

    header_bytes = json.dumps(
        header_obj,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    def write_shard(dst_fh: BinaryIO) -> None:
        with src_path.open("rb") as src_fh:
            dst_fh.write(struct.pack("<Q", len(header_bytes)))
            dst_fh.write(header_bytes)
            for plan in plans:
                src_fh.seek(src_data_start + plan.src_offset)
                remaining = plan.copy_bytes
                while remaining > 0:
                    chunk = src_fh.read(min(chunk_bytes, remaining))
                    if not chunk:
                        raise ValueError(
                            f"Unexpected EOF while streaming tensor {plan.name!r} from {src_path}"
                        )
                    dst_fh.write(chunk)
                    remaining -= len(chunk)

    staged_atomic_publish(dst_path, write_shard, expected_size=8 + len(header_bytes) + cursor)
    return cursor


def _update_config_experts(
    config: dict[str, Any],
    *,
    target_experts: int,
) -> dict[str, Any]:
    updated = dict(config)
    matched_any = False
    for key in _EXPERT_CONFIG_KEYS:
        if key in updated:
            updated[key] = target_experts
            matched_any = True
    if not matched_any:
        updated["num_routed_experts"] = target_experts

    for topk_key in ("num_experts_per_tok", "top_k"):
        val = updated.get(topk_key)
        if isinstance(val, int) and not isinstance(val, bool) and val > target_experts:
            updated[topk_key] = target_experts

    n_group = updated.get("n_group")
    if isinstance(n_group, int) and not isinstance(n_group, bool) and n_group > 0:
        best_group = 1
        for candidate in range(min(n_group, target_experts), 0, -1):
            if target_experts % candidate == 0:
                best_group = candidate
                break
        updated["n_group"] = best_group
        topk_group = updated.get("topk_group")
        if isinstance(topk_group, int) and not isinstance(topk_group, bool):
            updated["topk_group"] = min(topk_group, best_group)

    return updated


def _run_remote_slim_moe(payload: Mapping[str, Any]) -> dict[str, Any]:
    report = slim_moe_checkpoint(
        Path(payload["input_dir"]),
        Path(payload["output_dir"]),
        target_routed_experts=payload["target_routed_experts"],
        chunk_bytes=payload.get("chunk_bytes", STREAM_CHUNK_BYTES),
    )
    return asdict(replace(report, executed_remotely=True))


def build_remote_slim_moe_script() -> str:
    """Build a self-contained remote entrypoint using the canonical checkpoint pipeline."""
    from mindie_agent.debugger import _build_remote_script

    return _build_remote_script(
        __name__,
        "_run_remote_slim_moe",
        (
            "mindie_agent.core.io",
            "mindie_agent.core.outcome",
            "mindie_agent.core.platform",
            "mindie_agent.core.process",
            "mindie_agent.core.result",
            "mindie_agent.core.safetensors_header",
        ),
    )


def _resolve_default_remote_runner() -> RemoteSlimRunner | None:
    if importlib.util.find_spec("mindie_agent.remote") is None:
        return None
    remote_mod = importlib.import_module("mindie_agent.remote")
    runner = getattr(remote_mod, "run_remote_python_json", None)
    return runner if callable(runner) else None


def slim_moe_checkpoint(
    input_spec: Path | str,
    output_dir: Path | str,
    *,
    target_routed_experts: int,
    chunk_bytes: int = STREAM_CHUNK_BYTES,
    remote_runner: RemoteSlimRunner | None = None,
) -> SlimMoeReport:
    """Stream-slice a MoE safetensors checkpoint to `target_routed_experts` in O(1) memory."""
    if type(target_routed_experts) is not int or target_routed_experts <= 0:
        raise ValueError(
            f"target_routed_experts must be a positive integer, got {target_routed_experts!r}"
        )
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")

    if isinstance(input_spec, str):
        target, remote_in = _parse_target_and_path(input_spec)
        if target is not None:
            runner = remote_runner or _resolve_default_remote_runner()
            if runner is None:
                raise RuntimeError(
                    f"Remote execution transport unavailable for target {target!r}."
                )
            out_target, remote_out = _parse_target_and_path(str(output_dir))
            if out_target is not None and out_target != target:
                raise ValueError(
                    f"Output target {out_target!r} does not match input target {target!r}."
                )
            payload = {
                "input_dir": remote_in,
                "output_dir": remote_out if out_target is not None else str(output_dir),
                "target_routed_experts": target_routed_experts,
                "chunk_bytes": chunk_bytes,
            }
            data = runner(target, build_remote_slim_moe_script(), payload)
            if data.get("schema") != "mindie-slim-moe/1" or data.get("executed_remotely") is not True:
                raise ValueError("Invalid remote slim-moe report schema or execution provenance.")
            return SlimMoeReport(**data)
        in_dir = Path(remote_in)
    else:
        in_dir = input_spec

    out_dir = Path(output_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input checkpoint directory not found: {in_dir}")
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError("output_dir must be distinct from input_dir to preserve source weights.")

    config_path = in_dir / "config.json"
    config: dict[str, Any] | None = None
    if config_path.is_file():
        parsed_cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(parsed_cfg, dict):
            raise ValueError(f"Expected JSON object in {config_path}")
        config = parsed_cfg

    index_path = in_dir / "model.safetensors.index.json"
    index_obj: dict[str, Any] | None = None
    if index_path.is_file():
        parsed_idx = json.loads(index_path.read_text(encoding="utf-8-sig"))
        if not isinstance(parsed_idx, dict) or not isinstance(parsed_idx.get("weight_map"), dict):
            raise ValueError(f"Invalid model.safetensors.index.json in {in_dir}")
        index_obj = parsed_idx
        shard_names = sorted({str(v) for v in index_obj["weight_map"].values()})
    else:
        shard_names = sorted(
            e.name
            for e in os.scandir(in_dir)
            if e.name.endswith(".safetensors") and e.is_file(follow_symlinks=True)
        )

    if not shard_names:
        raise FileNotFoundError(f"No .safetensors shards found in {in_dir}")

    in_resolved = in_dir.resolve()
    parsed_shards: list[tuple[str, Path, Any]] = []
    for sn in shard_names:
        sp = in_dir / sn
        if Path(sn).is_absolute() or not is_subpath(sp.resolve(strict=False), in_resolved):
            raise ValueError(f"Shard path escapes input directory: {sn!r}")
        if not sp.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {sp}")
        hdr = read_safetensors_header(sp, max_header_bytes=MAX_SLIM_HEADER_BYTES)
        parsed_shards.append((sn, sp, hdr))

    orig_experts = _infer_original_experts(
        config,
        [(sn, hdr.tensors) for sn, _, hdr in parsed_shards],
    )
    if target_routed_experts > orig_experts:
        raise ValueError(
            f"target_routed_experts ({target_routed_experts}) exceeds original "
            f"routed experts ({orig_experts})."
        )

    # Validate ALL tensors before writing any output files (strict fail-fast).
    shard_plans: list[tuple[str, Path, Any, list[_TensorPlan], int]] = []
    tensors_kept = 0
    tensors_sliced = 0
    tensors_dropped = 0
    orig_weight_bytes = 0

    for sn, sp, hdr in parsed_shards:
        plans: list[_TensorPlan] = []
        for tensor in hdr.tensors:
            orig_weight_bytes += tensor.data_offsets[1] - tensor.data_offsets[0]
            plan = _plan_tensor(
                tensor,
                orig_experts=orig_experts,
                target_experts=target_routed_experts,
            )
            if plan is None:
                tensors_dropped += 1
            else:
                plans.append(plan)
                tensors_kept += 1
                if plan.sliced:
                    tensors_sliced += 1
        shard_plans.append((sn, sp, hdr, plans, 8 + hdr.header_bytes))

    out_dir.mkdir(parents=True, exist_ok=True)
    new_weight_map: dict[str, str] = {}
    output_weight_bytes = 0
    shards_written = 0

    for sn, sp, hdr, plans, data_start in shard_plans:
        if not plans:
            continue
        written_bytes = _write_slim_shard(
            sp,
            out_dir / sn,
            src_data_start=data_start,
            metadata=hdr.metadata,
            plans=plans,
            chunk_bytes=chunk_bytes,
        )
        output_weight_bytes += written_bytes
        shards_written += 1
        for plan in plans:
            new_weight_map[plan.name] = sn

    if config is not None:
        updated_cfg = _update_config_experts(config, target_experts=target_routed_experts)
        atomic_write_text(
            out_dir / "config.json",
            json.dumps(updated_cfg, indent=2, ensure_ascii=False) + "\n",
        )

    if index_obj is not None:
        meta = dict(index_obj.get("metadata", {})) if isinstance(index_obj.get("metadata"), dict) else {}
        meta["total_size"] = output_weight_bytes
        updated_index = {"metadata": meta, "weight_map": new_weight_map}
        atomic_write_text(
            out_dir / "model.safetensors.index.json",
            json.dumps(updated_index, indent=2, ensure_ascii=False) + "\n",
        )

    return SlimMoeReport(
        schema="mindie-slim-moe/1",
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        original_routed_experts=orig_experts,
        target_routed_experts=target_routed_experts,
        shards_processed=len(parsed_shards),
        shards_written=shards_written,
        tensors_kept=tensors_kept,
        tensors_sliced=tensors_sliced,
        tensors_dropped=tensors_dropped,
        original_weight_bytes=orig_weight_bytes,
        output_weight_bytes=output_weight_bytes,
        executed_remotely=False,
    )
