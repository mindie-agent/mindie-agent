# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-copy MemoryWatchpoint with NPU dual-channel device checksum prescreen.

[Role] Detects silent in-place tensor corruption and storage rebinding with zero-copy CPU
`ctypes`/`memoryview` hashing (<=1.1x heap) and 128-bit NPU dual-channel on-device checksum
prescreening (strictly 0 B payload D2H on clean NPU steps).
[Invariants]
- Strictly zero top-level `torch` / `torch_npu` imports.
- Strictly FORBIDDEN: `bytes(...tolist())` heap amplification anywhere.
- Clean NPU `check()` steps transfer strictly `0` payload bytes D2H (`bytes_transferred_d2h == 0`).
- Uses iterative `selected_byte_runs` and `views_overlap` from `storage_graph.py`.
[Timeouts & Locks] Pure in-memory/device checks; no filesystem locks or subprocesses.
[Side-Effect Policy] Read-only inspection of watched tensors; optional forward hooks on caller
modules cleaned up via returned hook handles.
"""

from __future__ import annotations

import ctypes
import hashlib
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mindie_agent.debugger.api import WatchpointDiff
from mindie_agent.debugger.storage_graph import (
    DEFAULT_GAP_MERGE_BYTES,
    ArchivedTensor,
    StorageEvidence,
    compare_storage_evidence,
    is_tensor_like,
    lazy_import_torch,
    merge_byte_runs,
    require_torch_tensor,
    selected_byte_runs,
    storage_identity,
    views_overlap,
)

__all__ = (
    "D2H_CHUNK_BYTES",
    "MAX_DEVICE_SCRATCH_BYTES",
    "DualChannelChecksum",
    "MemoryWatchpoint",
    "compute_dual_channel_checksum",
    "update_sha256_zero_copy",
    "views_overlap",
)

D2H_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
MAX_DEVICE_SCRATCH_BYTES = 8 * 1024 * 1024  # <= 8 MiB device scratch cap
_PRIME_LANE0 = 65521
_PRIME_LANE1 = 65519
_INT64_MASK = (1 << 64) - 1
_INT64_SIGN = 1 << 63


def _to_signed_i64(val: int) -> int:
    masked = val & _INT64_MASK
    return masked - (1 << 64) if masked >= _INT64_SIGN else masked


@dataclass(frozen=True, slots=True)
class DualChannelChecksum:
    """128-bit dual-channel checksum result (device tensor or host int64 pair)."""

    lane0: int | None
    lane1: int | None
    device_tensor: Any | None = None
    total_bytes: int = 0

    def hex_digest(self) -> str:
        """Deterministic 64-hex SHA-256 fingerprint of the 128-bit dual-channel state."""
        l0, l1 = self.as_ints()
        return hashlib.sha256(struct.pack("<qq", _to_signed_i64(l0), _to_signed_i64(l1))).hexdigest()

    def as_ints(self) -> tuple[int, int]:
        if self.lane0 is not None and self.lane1 is not None:
            return (int(self.lane0), int(self.lane1))
        if self.device_tensor is not None:
            cpu_pair = self.device_tensor.detach().to("cpu")
            return (int(cpu_pair[0].item()), int(cpu_pair[1].item()))
        raise ValueError("Checksum requires both host lanes or a device tensor")


def update_sha256_zero_copy(digest: Any, cpu_u8_contig: Any) -> int:
    """Feed contiguous CPU uint8 bytes into `hashlib.sha256` with zero-copy `ctypes`/`memoryview`.

    Returns the number of bytes hashed. Strictly forbids `.tolist()` allocation.
    """
    n = int(cpu_u8_contig.numel())
    if n == 0:
        return 0
    ptr = int(cpu_u8_contig.data_ptr())
    if ptr == 0:
        raise ValueError("Nonempty CPU uint8 tensor has no data pointer")
    digest.update(memoryview((ctypes.c_uint8 * n).from_address(ptr)))
    return n


def _device_type(tensor: Any) -> str:
    dev = getattr(tensor, "device", "cpu")
    dev_type = getattr(dev, "type", None)
    if isinstance(dev_type, str) and dev_type:
        return dev_type
    return str(dev).split(":", 1)[0]


def _tensor_active_runs(tensor: Any, *, gap_merge_bytes: int = DEFAULT_GAP_MERGE_BYTES) -> tuple[tuple[int, int], ...]:
    storage = tensor.untyped_storage()
    orig_nbytes = int(storage.nbytes())
    elem_size = int(tensor.element_size())
    raw_runs = selected_byte_runs(
        tuple(int(d) for d in tensor.shape),
        tuple(int(s) for s in tensor.stride()),
        int(tensor.storage_offset()),
        elem_size,
    )
    return merge_byte_runs(raw_runs, max_gap_bytes=gap_merge_bytes, upper_bound=orig_nbytes)


def compute_dual_channel_checksum(
    tensor: Any,
    runs: Sequence[tuple[int, int]] | None = None,
    *,
    chunk_bytes: int = D2H_CHUNK_BYTES,
    torch_mod: Any | None = None,
) -> DualChannelChecksum:
    """Compute 128-bit dual-channel checksum on device in bounded `1 MiB` streaming chunks.

    - Lane 0: sum_i (b_i + 1) * ((i % 65521) + 1) in int64
    - Lane 1: sum_i (b_i ^ 0x5A) * (((i * 131) % 65519) + 3) in int64
    """
    if chunk_bytes <= 0 or chunk_bytes > MAX_DEVICE_SCRATCH_BYTES:
        raise ValueError(
            f"chunk_bytes must be in (0, {MAX_DEVICE_SCRATCH_BYTES}], got {chunk_bytes}"
        )

    t_mod = lazy_import_torch(torch_mod)
    require_torch_tensor(tensor, t_mod)
    active_runs = tuple(runs) if runs is not None else _tensor_active_runs(tensor)
    total_bytes = sum(end - start for start, end in active_runs)
    storage = tensor.untyped_storage()
    device = tensor.device
    u8_view = t_mod.empty((0,), dtype=t_mod.uint8, device=device).set_(
        storage, 0, (int(storage.nbytes()),), (1,)
    )
    lane0 = t_mod.zeros((), dtype=t_mod.int64, device=device)
    lane1 = t_mod.zeros((), dtype=t_mod.int64, device=device)
    global_pos = 0
    for start, end in active_runs:
        cursor = start
        while cursor < end:
            stop = min(cursor + chunk_bytes, end)
            length = stop - cursor
            chunk_i64 = u8_view[cursor:stop].to(dtype=t_mod.int64)
            idx = t_mod.arange(global_pos, global_pos + length, dtype=t_mod.int64, device=device)
            w0 = (idx % _PRIME_LANE0) + 1
            w1 = ((idx * 131) % _PRIME_LANE1) + 3
            lane0 = lane0 + ((chunk_i64 + 1) * w0).sum(dtype=t_mod.int64)
            lane1 = lane1 + (t_mod.bitwise_xor(chunk_i64, 0x5A) * w1).sum(dtype=t_mod.int64)
            global_pos += length
            cursor = stop
    return DualChannelChecksum(
        lane0=None,
        lane1=None,
        device_tensor=t_mod.stack((lane0, lane1)),
        total_bytes=total_bytes,
    )


def _hash_active_runs_sha256(
    tensor: Any,
    runs: Sequence[tuple[int, int]],
    *,
    chunk_bytes: int = D2H_CHUNK_BYTES,
    torch_mod: Any | None = None,
) -> tuple[str, int]:
    """Hash physical active byte runs with zero-copy CPU `ctypes`/`memoryview`.

    Returns `(sha256_hex, bytes_transferred_d2h)`.
    """
    digest = hashlib.sha256()
    dev_type = _device_type(tensor)
    storage = tensor.untyped_storage()
    d2h_bytes = 0

    if dev_type == "cpu":
        ptr = int(storage.data_ptr())
        for start, end in runs:
            span = end - start
            if span <= 0:
                continue
            if ptr == 0:
                raise ValueError("Nonempty CPU storage has no data pointer")
            digest.update(memoryview((ctypes.c_uint8 * span).from_address(ptr + start)))
        return digest.hexdigest(), 0

    # Non-CPU (NPU/CUDA) D2H copy in bounded 1 MiB chunks -> zero-copy CPU SHA-256.
    t_mod = lazy_import_torch(torch_mod)
    u8_view = t_mod.empty((0,), dtype=t_mod.uint8, device=tensor.device).set_(
        storage, 0, (int(storage.nbytes()),), (1,)
    )
    for start, end in runs:
        cursor = start
        while cursor < end:
            stop = min(cursor + chunk_bytes, end)
            cpu_chunk = u8_view[cursor:stop].detach().to(device="cpu", copy=True).contiguous()
            d2h_bytes += update_sha256_zero_copy(digest, cpu_chunk)
            cursor = stop
    return digest.hexdigest(), d2h_bytes


@dataclass(slots=True)
class _WatchedEntry:
    name: str
    tensor: Any
    device_type: str
    storage_key: str
    storage_ident: tuple[str, int, int]
    active_runs: tuple[tuple[int, int], ...]
    baseline_sha256: str
    baseline_checksum: DualChannelChecksum | None


@dataclass(frozen=True, slots=True)
class DeferredWatchpointDiff:
    """Historical mutation evidence from a deferred device checksum."""

    step: int
    watched_name: str
    module_name: str | None
    op_name: Literal["pre", "post", "manual"]
    previous_sha256: str
    storage_key: str
    overlapping_mutators: tuple[str, ...]
    mutation_kind: Literal["in_place_corrupted"] = "in_place_corrupted"
    observed_sha256: None = None
    bytes_transferred_d2h: Literal[0] = 0
    note: str = "Deferred device checksum detected a mutation. Step-time SHA-256 was not captured."


class MemoryWatchpoint:
    """Watches registered tensors for in-place corruption or storage rebinding."""

    def __init__(
        self,
        *,
        chunk_bytes: int = D2H_CHUNK_BYTES,
        gap_merge_bytes: int = DEFAULT_GAP_MERGE_BYTES,
        torch_mod: Any | None = None,
    ) -> None:
        if chunk_bytes <= 0 or chunk_bytes > MAX_DEVICE_SCRATCH_BYTES:
            raise ValueError(
                f"chunk_bytes must be in (0, {MAX_DEVICE_SCRATCH_BYTES}], got {chunk_bytes}"
            )
        self.chunk_bytes = int(chunk_bytes)
        self.gap_merge_bytes = int(gap_merge_bytes)
        self._torch_mod = torch_mod
        self._watched: dict[str, _WatchedEntry] = {}
        self._diffs: list[WatchpointDiff | DeferredWatchpointDiff] = []
        self._deferred_checks: list[tuple[Any, DeferredWatchpointDiff]] = []
        self._total_d2h_bytes = 0
        self._clean_check_count = 0

    @property
    def total_d2h_bytes(self) -> int:
        return self._total_d2h_bytes

    @property
    def clean_check_count(self) -> int:
        return self._clean_check_count

    def watch(
        self,
        name: str,
        tensor: Any,
        *,
        compute_baseline_sha256: bool | None = None,
    ) -> str:
        """Register `tensor` under `name` and capture its baseline checksum/digest."""
        if not name or not name.strip():
            raise ValueError("watchpoint name must be non-empty")
        require_torch_tensor(tensor, lazy_import_torch(self._torch_mod))
        ident = storage_identity(tensor)
        dev_str, ptr, nbytes = ident
        dev_type = _device_type(tensor)
        storage_key = f"{dev_str}:{ptr:x}:{nbytes}"
        runs = _tensor_active_runs(tensor, gap_merge_bytes=self.gap_merge_bytes)

        if dev_type == "cpu":
            sha, _ = _hash_active_runs_sha256(
                tensor, runs, chunk_bytes=self.chunk_bytes, torch_mod=self._torch_mod
            )
            checksum: DualChannelChecksum | None = None
        else:
            checksum = compute_dual_channel_checksum(
                tensor, runs, chunk_bytes=self.chunk_bytes, torch_mod=self._torch_mod
            )
            eager_sha = bool(compute_baseline_sha256) if compute_baseline_sha256 is not None else False
            if eager_sha:
                sha, d2h = _hash_active_runs_sha256(
                    tensor, runs, chunk_bytes=self.chunk_bytes, torch_mod=self._torch_mod
                )
                self._total_d2h_bytes += d2h
            else:
                sha = f"devsig:{storage_key}"

        self._watched[name] = _WatchedEntry(
            name=name,
            tensor=tensor,
            device_type=dev_type,
            storage_key=storage_key,
            storage_ident=ident,
            active_runs=runs,
            baseline_sha256=sha,
            baseline_checksum=checksum,
        )
        return storage_key

    def _find_overlapping_mutators(
        self,
        watched_tensor: Any,
        candidate_mutators: Mapping[str, Any] | None,
    ) -> tuple[str, ...]:
        if not candidate_mutators:
            return ()
        overlaps: list[str] = []
        for cand_name, cand_tensor in candidate_mutators.items():
            if is_tensor_like(cand_tensor, torch_mod=self._torch_mod) and views_overlap(watched_tensor, cand_tensor):
                overlaps.append(str(cand_name))
        return tuple(sorted(set(overlaps)))

    def check(
        self,
        *,
        step: int = 0,
        module_name: str | None = None,
        op_name: Literal["pre", "post", "manual"] = "manual",
        candidate_mutators: Mapping[str, Any] | None = None,
        defer_sync: bool = False,
        record_clean: bool = False,
        update_baseline_on_mutation: bool = True,
    ) -> tuple[WatchpointDiff, ...]:
        """Verify all watched tensors; transfers 0 B payload D2H on clean NPU steps."""
        emitted: list[WatchpointDiff] = []
        for entry in self._watched.values():
            cur_ident = storage_identity(entry.tensor)
            cur_dev, cur_ptr, cur_nbytes = cur_ident
            cur_storage_key = f"{cur_dev}:{cur_ptr:x}:{cur_nbytes}"
            rebound = cur_ident != entry.storage_ident

            if entry.device_type == "cpu":
                cur_runs = (
                    _tensor_active_runs(entry.tensor, gap_merge_bytes=self.gap_merge_bytes)
                    if rebound
                    else entry.active_runs
                )
                observed_sha, _ = _hash_active_runs_sha256(
                    entry.tensor,
                    cur_runs,
                    chunk_bytes=self.chunk_bytes,
                    torch_mod=self._torch_mod,
                )
                if rebound:
                    mutation_kind: Literal["in_place_corrupted", "rebound_storage", "clean"] = (
                        "rebound_storage"
                    )
                elif observed_sha != entry.baseline_sha256:
                    mutation_kind = "in_place_corrupted"
                else:
                    mutation_kind = "clean"

                if mutation_kind == "clean":
                    self._clean_check_count += 1
                    if not record_clean:
                        continue
                overlaps = (
                    self._find_overlapping_mutators(entry.tensor, candidate_mutators)
                    if mutation_kind != "clean"
                    else ()
                )
                diff = WatchpointDiff(
                    step=int(step),
                    watched_name=entry.name,
                    module_name=module_name,
                    op_name=op_name,
                    mutation_kind=mutation_kind,
                    previous_sha256=entry.baseline_sha256,
                    observed_sha256=observed_sha,
                    storage_key=cur_storage_key,
                    bytes_transferred_d2h=0,
                    overlapping_mutators=overlaps,
                )
                emitted.append(diff)
                self._diffs.append(diff)
                if mutation_kind != "clean" and update_baseline_on_mutation:
                    entry.storage_ident = cur_ident
                    entry.storage_key = cur_storage_key
                    entry.active_runs = cur_runs
                    entry.baseline_sha256 = observed_sha
                continue

            # Non-CPU (NPU / CUDA): run 128-bit dual-channel device checksum prescreen FIRST.
            cur_runs = (
                _tensor_active_runs(entry.tensor, gap_merge_bytes=self.gap_merge_bytes)
                if rebound
                else entry.active_runs
            )
            cur_sig = compute_dual_channel_checksum(
                entry.tensor,
                cur_runs,
                chunk_bytes=self.chunk_bytes,
                torch_mod=self._torch_mod,
            )

            if not rebound and entry.baseline_checksum is not None:
                dirty_flag_t = (cur_sig.device_tensor != entry.baseline_checksum.device_tensor).any()
                if defer_sync:
                    overlaps = self._find_overlapping_mutators(entry.tensor, candidate_mutators)
                    self._deferred_checks.append(
                        (
                            dirty_flag_t,
                            DeferredWatchpointDiff(
                                step=int(step),
                                watched_name=entry.name,
                                module_name=module_name,
                                op_name=op_name,
                                previous_sha256=entry.baseline_sha256,
                                storage_key=entry.storage_key,
                                overlapping_mutators=overlaps,
                            ),
                        )
                    )
                    continue

                if not bool(dirty_flag_t.item()):
                    # Strictly 0 B payload D2H when clean on NPU!
                    self._clean_check_count += 1
                    if record_clean:
                        diff = WatchpointDiff(
                            step=int(step),
                            watched_name=entry.name,
                            module_name=module_name,
                            op_name=op_name,
                            mutation_kind="clean",
                            previous_sha256=entry.baseline_sha256,
                            observed_sha256=entry.baseline_sha256,
                            storage_key=cur_storage_key,
                            bytes_transferred_d2h=0,
                            overlapping_mutators=(),
                        )
                        emitted.append(diff)
                        self._diffs.append(diff)
                    continue

            # Prescreen detected mutation or storage rebinding -> pull ONLY active_runs in 1 MiB chunks.
            observed_sha, d2h_bytes = _hash_active_runs_sha256(
                entry.tensor,
                cur_runs,
                chunk_bytes=self.chunk_bytes,
                torch_mod=self._torch_mod,
            )
            self._total_d2h_bytes += d2h_bytes
            mutation_kind = "rebound_storage" if rebound else "in_place_corrupted"
            overlaps = self._find_overlapping_mutators(entry.tensor, candidate_mutators)
            diff = WatchpointDiff(
                step=int(step),
                watched_name=entry.name,
                module_name=module_name,
                op_name=op_name,
                mutation_kind=mutation_kind,
                previous_sha256=entry.baseline_sha256,
                observed_sha256=observed_sha,
                storage_key=cur_storage_key,
                bytes_transferred_d2h=d2h_bytes,
                overlapping_mutators=overlaps,
            )
            emitted.append(diff)
            self._diffs.append(diff)
            if update_baseline_on_mutation:
                entry.storage_ident = cur_ident
                entry.storage_key = cur_storage_key
                entry.active_runs = cur_runs
                entry.baseline_sha256 = observed_sha
                entry.baseline_checksum = cur_sig

        return tuple(emitted)

    def attach_module(
        self,
        module: Any,
        module_name: str,
        *,
        step_fn: Callable[[], int] | None = None,
    ) -> list[Any]:
        """Attach pre/post forward hooks to `module` to attribute mutations per module call."""
        handles: list[Any] = []
        get_step = step_fn if step_fn is not None else (lambda: 0)

        def _pre_hook(_mod: Any, inputs: Any) -> None:
            mutators: dict[str, Any] = {}
            if isinstance(inputs, tuple):
                for idx, item in enumerate(inputs):
                    if is_tensor_like(item, torch_mod=self._torch_mod):
                        mutators[f"{module_name}.in[{idx}]"] = item
            self.check(
                step=get_step(),
                module_name=module_name,
                op_name="pre",
                candidate_mutators=mutators,
            )

        def _post_hook(_mod: Any, _inputs: Any, output: Any) -> None:
            mutators: dict[str, Any] = {}
            if is_tensor_like(output, torch_mod=self._torch_mod):
                mutators[f"{module_name}.out"] = output
            elif isinstance(output, tuple | list):
                for idx, item in enumerate(output):
                    if is_tensor_like(item, torch_mod=self._torch_mod):
                        mutators[f"{module_name}.out[{idx}]"] = item
            self.check(
                step=get_step(),
                module_name=module_name,
                op_name="post",
                candidate_mutators=mutators,
            )

        if hasattr(module, "register_forward_pre_hook"):
            handles.append(module.register_forward_pre_hook(_pre_hook))
        if hasattr(module, "register_forward_hook"):
            handles.append(module.register_forward_hook(_post_hook))
        return handles

    def report(self) -> tuple[WatchpointDiff | DeferredWatchpointDiff, ...]:
        """Resolve deferred device dirty flags and return recorded mutation evidence."""
        if self._deferred_checks:
            pending = self._deferred_checks
            self._deferred_checks = []
            for dirty_flag_t, diff in pending:
                if bool(dirty_flag_t.detach().to("cpu").item()):
                    self._diffs.append(diff)
                else:
                    self._clean_check_count += 1
        return tuple(self._diffs)

@dataclass(frozen=True, slots=True)
class WatchpointEvidence:
    name: str
    status: Literal["same_storage_bytes_changed", "rebound_storage", "clean", "unavailable"]
    bytes_changed: bool | None


def inspect_watchpoint_evidence(
    before: StorageEvidence, after: StorageEvidence | None, *, name: str | None = None,
) -> tuple[WatchpointEvidence, ...]:
    """Attribute a byte change only when both snapshots identify the same allocation."""
    names = {item.name for item in before.tensors}
    if name is not None and name not in names:
        raise ValueError(f"Watchpoint {name!r} was not recorded in the before snapshot.")
    if after is None:
        return tuple(
            WatchpointEvidence(item.name, "unavailable", None)
            for item in before.tensors if name is None or item.name == name
        )
    observations = []
    for change in compare_storage_evidence(before, after):
        if change.name not in names or (name is not None and change.name != name):
            continue
        status: Literal["same_storage_bytes_changed", "rebound_storage", "clean", "unavailable"] = "unavailable"
        if change.identity == "rebound":
            status = "rebound_storage"
        elif change.identity == "same_allocation" and change.bytes_changed is not None:
            status = "same_storage_bytes_changed" if change.bytes_changed else "clean"
        observations.append(WatchpointEvidence(change.name, status, change.bytes_changed))
    return tuple(observations)


def inspect_archived_watchpoint(
    before: Mapping[str, ArchivedTensor], after: Mapping[str, ArchivedTensor] | None, *, name: str | None = None,
) -> tuple[WatchpointEvidence, ...]:
    """Compare archived tensor bytes with allocation identity marked unavailable."""
    if name is not None and name not in before:
        raise ValueError(f"Watchpoint {name!r} was not recorded in the before snapshot.")
    observations = []
    for key, tensor in before.items():
        if name is not None and key != name:
            continue
        target = after.get(key) if after is not None else None
        comparable = target is not None and (target.dtype, target.shape) == (tensor.dtype, tensor.shape)
        observations.append(WatchpointEvidence(
            key, "unavailable", target.data != tensor.data if comparable else None,
        ))
    return tuple(observations)
