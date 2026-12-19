# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Target-side 2-Die Compute-Comm Fusion runtime probe and vertical-slice benchmark (Slice 07).

Pure-Python imports remain 100% ``torch``/``torch_npu``-free. Live hardware probing and
multi-rank Ascend execution lazily load ``torch`` and ``torch_npu`` only inside runtime
entrypoints and spawned worker ranks, reusing ``target_kit/distributed_bench.py`` rendezvous,
deadline-join, and dtype-proxy utilities.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.contracts.ascend_smi import parse_npu_smi_info, parse_npu_smi_topology
from mindie_agent.contracts.comm_fusion import (
    COMM_FUSION_PROTOCOL_VERSION,
    CausalOverlapReport,
    ChannelAuditSummary,
    CommFusionStageProgression,
    CommTopologyKind,
    DeviceTimeInterval,
    FabricBackend,
    FabricCapabilityMatrix,
    HandshakeVerificationResult,
    PeerHandshakeOffer,
    ProtocolStage,
    RuntimeProtocolEvent,
    RuntimeProtocolEventKind,
    TokenRouteAssignment,
    TransferDirection,
)
from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES, resolve_scaffold_sku
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.comm_fusion import (
    audit_runtime_protocol_events,
    comm_dtype_spec,
    compute_causal_overlap,
    compute_route_conservation,
    evaluate_stage_progression,
    merge_rank_protocol_event_logs,
    require_backend_available,
    resolve_fabric_capability_matrix,
    static_fabric_capabilities,
    summarize_slowest_rank_latencies,
    verify_prelaunch_handshake,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import _require_npu_runtime
from mindie_agent.kernel.target_kit.distributed_bench import (
    init_hccl_rank,
    join_spawn_context_with_deadline,
    resolve_hccl_init_method,
    resolve_wire_dtype,
)


def _visible_phy_ids_from_env() -> tuple[int, ...]:
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("MINDIE_ALLOWED_PHY_IDS") or ""
    if not raw.strip():
        return ()
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if not tok.isdigit():
            raise ValueError(f"invalid device ID token {tok!r} in visible devices {raw!r}")
        out.append(int(tok))
    return tuple(out)


def _classify_observed_pair_links(
    links: Sequence[str],
    *,
    die_count: int,
) -> CommTopologyKind:
    """Classify topology strictly from observed bidirectional inter-die links between allocated dies."""
    if die_count <= 0:
        return "unknown"
    if die_count == 1:
        return "1die"
    cleaned = [tok.strip().upper() for tok in links if tok.strip()]
    if not cleaned or any(tok in ("X", "NA", "N/A") for tok in cleaned):
        return "unknown"
    unique = set(cleaned)
    if unique == {"UB"}:
        return "2die_ub"
    if unique == {"SIO"}:
        return "2die_sio"
    if all(tok.startswith("HCCS") for tok in unique):
        return "2die_hccs"
    return "2die"


def resolve_allocated_dies_sku_and_topology(
    smi_info_text: str,
    smi_topo_text: str,
    allocated_phy_ids: Sequence[int] = (),
    *,
    explicit_sku: str | None = None,
) -> tuple[str, CommTopologyKind, tuple[int, ...]]:
    """Resolve exact canonical SKU and inter-die topology exclusively from allocated dies' npu-smi observations.

    - Validates EVERY allocated physical die's observed canonical SKU (never letting ``explicit_sku``
      override hardware identity; contradictions raise ``RuntimeError``).
    - Inspects ONLY the bidirectional matrix cells ``(die_a, die_b)`` and ``(die_b, die_a)`` between
      the selected allocated dies in ``npu-smi info -t topo`` (never taking the machine-wide union).
    """
    if explicit_sku is not None and explicit_sku.strip() and explicit_sku not in CANONICAL_SKU_PROFILES:
        raise ValueError(
            f"explicit sku {explicit_sku!r} must be an exact canonical SKU in "
            f"{sorted(CANONICAL_SKU_PROFILES)}"
        )

    parsed = parse_npu_smi_info(smi_info_text)
    by_phy_id = {dev.phy_id: dev for dev in parsed.devices}

    if allocated_phy_ids:
        resolved_phy_ids = tuple(int(d) for d in allocated_phy_ids)
        if len(resolved_phy_ids) != len(set(resolved_phy_ids)) or any(d < 0 for d in resolved_phy_ids):
            raise ValueError(f"allocated_phy_ids must contain distinct non-negative IDs, got {resolved_phy_ids!r}")
        missing = [d for d in resolved_phy_ids if d not in by_phy_id]
        if missing:
            raise RuntimeError(
                f"allocated physical die(s) {missing} not observed in npu-smi info "
                f"(visible phy_ids={sorted(by_phy_id)})"
            )
        target_devices = [by_phy_id[d] for d in resolved_phy_ids]
    else:
        target_devices = list(parsed.devices)
        resolved_phy_ids = tuple(dev.phy_id for dev in target_devices)

    if not target_devices:
        raise RuntimeError("npu-smi info reported zero Ascend NPU devices; cannot resolve observed SKU")

    observed_skus: dict[int, str] = {}
    for dev in target_devices:
        if not dev.soc_name:
            raise RuntimeError(f"npu-smi info reported empty SoC name for physical die {dev.phy_id}")
        observed_skus[dev.phy_id] = resolve_scaffold_sku(dev.soc_name)

    unique_skus = sorted(set(observed_skus.values()))
    if len(unique_skus) != 1:
        raise RuntimeError(f"heterogeneous canonical SKUs observed across allocated dies: {observed_skus}")
    observed_sku = unique_skus[0]

    if explicit_sku is not None and explicit_sku.strip() and explicit_sku != observed_sku:
        raise RuntimeError(
            f"requested --sku {explicit_sku!r} contradicts observed hardware SKU {observed_sku!r} "
            f"on allocated dies {list(resolved_phy_ids)}"
        )

    if len(resolved_phy_ids) == 1:
        return observed_sku, "1die", resolved_phy_ids

    rows = parse_npu_smi_topology(smi_topo_text) if smi_topo_text.strip() else ()
    if not rows:
        return observed_sku, "unknown", resolved_phy_ids

    id_kind = rows[0].id_kind
    index_by_id = {row.device_id: idx for idx, row in enumerate(rows)}
    row_indices: list[int] = []
    for phy_id in resolved_phy_ids:
        lookup_id = phy_id if id_kind == "Phy-ID" else by_phy_id[phy_id].npu_id
        if lookup_id not in index_by_id:
            return observed_sku, "unknown", resolved_phy_ids
        row_indices.append(index_by_id[lookup_id])

    pair_links: list[str] = []
    for i in range(len(resolved_phy_ids)):
        for j in range(i + 1, len(resolved_phy_ids)):
            idx_a = row_indices[i]
            idx_b = row_indices[j]
            if idx_a == idx_b:
                # Two distinct physical dies on the same card when topo only reports card-level NPU rows:
                # cannot certify UB vs SIO from card diagonal 'X' alone -> fail closed as unknown.
                return observed_sku, "unknown", resolved_phy_ids
            if idx_b >= len(rows[idx_a].links) or idx_a >= len(rows[idx_b].links):
                return observed_sku, "unknown", resolved_phy_ids
            link_ab = rows[idx_a].links[idx_b].upper()
            link_ba = rows[idx_b].links[idx_a].upper()
            if link_ab != link_ba:
                raise RuntimeError(
                    f"asymmetric npu-smi topo link between dies ({resolved_phy_ids[i]}, {resolved_phy_ids[j]}): "
                    f"{link_ab!r} vs {link_ba!r}"
                )
            pair_links.append(link_ab)
            pair_links.append(link_ba)

    topology = _classify_observed_pair_links(pair_links, die_count=len(resolved_phy_ids))
    return observed_sku, topology, resolved_phy_ids


def _detect_local_sku_and_topology(*, explicit_sku: str | None) -> tuple[str, CommTopologyKind, int, tuple[int, ...]]:
    """Read real local SKU and exact allocated-pair topology via `npu-smi` without fabricating defaults."""
    if explicit_sku is not None and explicit_sku.strip() and explicit_sku not in CANONICAL_SKU_PROFILES:
        raise ValueError(
            f"explicit sku {explicit_sku!r} must be an exact canonical SKU in "
            f"{sorted(CANONICAL_SKU_PROFILES)}"
        )

    allocated_ids = _visible_phy_ids_from_env()
    npu_smi = shutil.which("npu-smi")
    if npu_smi is None:
        if not (explicit_sku is not None and explicit_sku.strip()):
            raise RuntimeError(
                "npu-smi binary not found and no explicit canonical --sku supplied; "
                "pass an explicit canonical --sku or run on an Ascend target"
            )
        return explicit_sku, "unknown", 0, allocated_ids

    info_res = run_owned(
        ProcessSpec(
            argv=(npu_smi, "info"),
            deadline=Deadline.from_timeout(15.0),
        )
    )
    if info_res.exit_code != 0:
        raise RuntimeError(
            f"npu-smi info failed (rc={info_res.exit_code}): "
            f"{info_res.stderr.decode('utf-8', errors='replace').strip()}"
        )
    smi_info_text = info_res.stdout.decode("utf-8", errors="replace")

    smi_topo_text = ""
    topo_res = run_owned(
        ProcessSpec(
            argv=(npu_smi, "info", "-t", "topo"),
            deadline=Deadline.from_timeout(15.0),
        )
    )
    if topo_res.exit_code == 0:
        smi_topo_text = topo_res.stdout.decode("utf-8", errors="replace")

    observed_sku, observed_topology, resolved_phy_ids = resolve_allocated_dies_sku_and_topology(
        smi_info_text,
        smi_topo_text,
        allocated_ids,
        explicit_sku=explicit_sku,
    )
    return observed_sku, observed_topology, len(resolved_phy_ids), resolved_phy_ids


def _probe_dlopen_symbol(lib_name: str, symbol: str) -> tuple[bool, str]:
    found = ctypes.util.find_library(lib_name)
    if not found:
        return False, f"shared library lib{lib_name}.so not found in runtime linker search path"
    try:
        handle = ctypes.CDLL(found)
    except TimeoutError:
        raise
    except OSError as exc:
        return False, f"failed to load {found}: {exc}"
    try:
        _ = handle[symbol]
    except AttributeError:
        return False, f"loaded {found} but required symbol {symbol!r} is absent"
    return True, f"verified {found} exporting {symbol}"


def probe_local_fabric_capabilities(
    *,
    sku: str | None = None,
    offline: bool = False,
) -> FabricCapabilityMatrix:
    """Independently probe UBMEM, URMA, and HCOMM capabilities on the local host or offline SKU table.

    - ``offline=True`` returns static SKU capabilities only (zero NPU / subprocess access;
      requires exact canonical ``sku``).
    - ``offline=False`` runs real runtime probes and never claims an unavailable fabric is ready.
    """
    if offline:
        if sku is None or not sku.strip():
            raise ValueError("offline capability probe requires an explicit canonical --sku")
        return resolve_fabric_capability_matrix(
            sku=sku,
            topology="unknown",
            visible_die_count=0,
        )

    resolved_sku, topology, smi_count, _resolved_phy_ids = _detect_local_sku_and_topology(explicit_sku=sku)
    static_by_backend = {c.backend: c for c in static_fabric_capabilities(resolved_sku)}

    # Probe torch + torch_npu + HCCL (HCOMM).
    visible_die_count = 0
    hcomm_avail = False
    hcomm_detail = ""
    try:
        torch_mod, _torch_npu = _require_npu_runtime()
        if not torch_mod.npu.is_available():
            hcomm_detail = "torch.npu.is_available() returned False"
        else:
            visible_die_count = int(torch_mod.npu.device_count())
            dist_mod = torch_mod.distributed
            dist_ok = bool(dist_mod.is_available())
            dist_vars = vars(dist_mod)
            hccl_ok = dist_ok
            if "is_hccl_available" in dist_vars:
                hccl_fn = dist_vars["is_hccl_available"]
                if callable(hccl_fn):
                    hccl_ok = bool(hccl_fn())
            if dist_ok and hccl_ok and visible_die_count >= 1:
                hcomm_avail = True
                hcomm_detail = (
                    f"torch.distributed HCCL verified on {resolved_sku} "
                    f"(visible_dies={visible_die_count}, topology={topology})"
                )
            else:
                hcomm_detail = (
                    f"torch.distributed/HCCL unavailable (dist={dist_ok}, hccl={hccl_ok}, "
                    f"visible_dies={visible_die_count})"
                )
    except RuntimeError as exc:
        hcomm_detail = str(exc)
        env_ids = _visible_phy_ids_from_env()
        visible_die_count = len(env_ids) if env_ids else smi_count

    if visible_die_count == 1 and topology.startswith("2die"):
        topology = "1die"

    # Probe UBMEM independently (never conflate with HCOMM).
    if not static_by_backend[FabricBackend.UBMEM].hardware_supported:
        ubmem_probe = (False, static_by_backend[FabricBackend.UBMEM].detail)
    else:
        ubmem_probe = _probe_dlopen_symbol("ubmem", "ubmem_init")

    # Probe URMA independently (never conflate with HCOMM or UBMEM).
    if not static_by_backend[FabricBackend.URMA].hardware_supported:
        urma_probe = (False, static_by_backend[FabricBackend.URMA].detail)
    else:
        urma_probe = _probe_dlopen_symbol("urma", "urma_init")

    return resolve_fabric_capability_matrix(
        sku=resolved_sku,
        topology=topology,
        visible_die_count=visible_die_count,
        runtime_probes={
            FabricBackend.UBMEM: ubmem_probe,
            FabricBackend.URMA: urma_probe,
            FabricBackend.HCOMM: (hcomm_avail, hcomm_detail),
        },
    )


def _event_offset_ns(anchor_ev: Any, target_ev: Any, *, label: str) -> int:
    elapsed_ms = float(anchor_ev.elapsed_time(target_ev))
    if not math.isfinite(elapsed_ms):
        raise RuntimeError(f"non-finite NPU event elapsed time for {label}: {elapsed_ms!r}")
    if elapsed_ms < -1e-4:
        raise RuntimeError(f"non-monotonic device clock for {label}: {elapsed_ms} ms relative to anchor")
    return max(0, int(round(elapsed_ms * 1_000_000.0)))


def _gather_trial_matrix_us(
    torch_mod: Any,
    dist: Any,
    rank: int,
    world_size: int,
    local_trials_us: Sequence[float],
) -> list[list[float]]:
    """Gather all trials from every rank via HCCL and return shape ``[trials][world_size]``."""
    n_trials = len(local_trials_us)
    local = torch_mod.tensor(
        [float(v) for v in local_trials_us],
        device=f"npu:{rank}",
        dtype=torch_mod.float32,
    )
    gathered = torch_mod.empty((world_size, n_trials), device=f"npu:{rank}", dtype=torch_mod.float32)
    dist.all_gather_into_tensor(gathered, local)
    torch_mod.npu.synchronize()
    rows = gathered.cpu().tolist()
    return [[float(rows[r][t]) for r in range(world_size)] for t in range(n_trials)]


_CTRL_OP_CREDIT_RETURN: int = 1
_CTRL_OP_EMPTY_PEER_DONE: int = 2
_DIRECTION_TO_WIRE_CODE: dict[TransferDirection, int] = {
    TransferDirection.DISPATCH: 1,
    TransferDirection.COMBINE: 2,
    TransferDirection.UNIDIRECTIONAL: 3,
}
_WIRE_CODE_TO_DIRECTION: dict[int, TransferDirection] = {
    code: direction for direction, code in _DIRECTION_TO_WIRE_CODE.items()
}


def _wire_direction_or_invalid(code: int) -> TransferDirection | str:
    """Decode wire direction code strictly; preserve unknown codes as invalid strings for audit rejection."""
    decoded = _WIRE_CODE_TO_DIRECTION.get(code)
    return decoded if decoded is not None else f"invalid_wire_direction_{code}"


def _build_observed_event_dict(
    *,
    kind: RuntimeProtocolEventKind,
    epoch: int,
    src: int,
    dst: int,
    direction_code: int,
    sequence: int,
    rank: int,
    timestamp_ns: int,
    payload_bytes: int = 0,
    slot_idx: int | None = None,
) -> dict[str, object]:
    """Serialize an observed wire event without masking invalid direction codes or bad wire metadata."""
    direction_val = _wire_direction_or_invalid(direction_code)
    if isinstance(direction_val, TransferDirection):
        return RuntimeProtocolEvent(
            kind=kind,
            epoch=epoch,
            src=src,
            dst=dst,
            direction=direction_val,
            sequence=sequence,
            rank=rank,
            timestamp_ns=timestamp_ns,
            payload_bytes=payload_bytes,
            slot_idx=slot_idx,
        ).to_dict()
    return {
        "kind": kind,
        "epoch": epoch,
        "src": src,
        "dst": dst,
        "direction": direction_val,
        "sequence": sequence,
        "rank": rank,
        "timestamp_ns": timestamp_ns,
        "payload_bytes": payload_bytes,
        "slot_idx": slot_idx,
        "parity_ok": None,
    }


def bf16_chunk_reference_value(chunk_idx: int) -> float:
    """Common deterministic BF16 source scalar value for chunk ``chunk_idx`` (zero modulo wrap)."""
    if type(chunk_idx) is not int or chunk_idx < 0:
        raise ValueError(f"chunk_idx must be a non-negative int, got {chunk_idx!r}")
    return 0.125 * float(chunk_idx + 1)


def compute_low_bit_symmetric_scale(num_chunks: int, *, qmax: int = 127) -> float:
    """Compute symmetric 1-byte quantization scale covering the exact BF16 workload across all chunks."""
    if type(num_chunks) is not int or num_chunks < 1:
        raise ValueError(f"num_chunks must be an int >= 1, got {num_chunks!r}")
    if type(qmax) is not int or qmax < 1 or qmax > 127:
        raise ValueError(f"qmax must be in [1, 127], got {qmax!r}")
    max_abs = max(abs(bf16_chunk_reference_value(c)) for c in range(num_chunks))
    return max(max_abs, 1e-6) / float(qmax)


def quantize_bf16_value_symmetric_int8(bf16_val: float, scale: float, *, qmax: int = 127) -> int:
    """Quantize a BF16 source value symmetrically into signed int8 using the matched workload scale."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be positive finite, got {scale!r}")
    q = int(round(float(bf16_val) / float(scale)))
    return max(-qmax, min(qmax, q))


def low_bit_quantization_error_budget(expected_bf16: float, scale: float) -> float:
    """Declared maximum absolute error budget comparing dequantized low-bit output to exact BF16 source."""
    if not math.isfinite(expected_bf16) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"expected_bf16={expected_bf16!r} and scale={scale!r} must be finite (scale > 0)")
    # Symmetric int8 rounding error is strictly <= 0.5 * scale; add BF16 matmul accumulation tolerance.
    return max(2e-2, 3e-2 * abs(expected_bf16)) + 0.55 * float(scale)


def verify_matched_low_bit_workload(
    *,
    num_chunks: int,
    low_bit_dtype: str,
    observed_dequant_outputs: Sequence[float],
) -> tuple[bool, bool, float, float]:
    """Verify dequantized low-bit outputs against the exact BF16 source workload under the declared budget.

    Returns ``(all_ok, wire_transport_proxy, scale, max_observed_abs_error)``.
    """
    elem_bytes, wire_proxy = comm_dtype_spec(low_bit_dtype)
    if elem_bytes != 1:
        raise ValueError(f"low_bit_dtype must be a 1-byte dtype, got {low_bit_dtype!r}")
    if len(observed_dequant_outputs) != num_chunks:
        raise ValueError(
            f"observed_dequant_outputs length {len(observed_dequant_outputs)} != num_chunks {num_chunks}"
        )
    scale = compute_low_bit_symmetric_scale(num_chunks)
    max_err = 0.0
    all_ok = True
    for c, obs in enumerate(observed_dequant_outputs):
        if isinstance(obs, bool) or not isinstance(obs, (int, float)) or not math.isfinite(float(obs)):
            return False, wire_proxy, scale, float("inf")
        expected = bf16_chunk_reference_value(c)
        err = abs(float(obs) - expected)
        max_err = max(max_err, err)
        if err > low_bit_quantization_error_budget(expected, scale):
            all_ok = False
    return all_ok, wire_proxy, scale, max_err


def _decode_live_handshake_offers(
    handshake_rows: Sequence[Sequence[int]],
    *,
    backend: FabricBackend,
    sku: str,
    direction: TransferDirection,
    dtype: str,
    layout: str,
    registration_scope: str,
) -> tuple[PeerHandshakeOffer, ...]:
    """Decode live HCCL-gathered integer handshake vectors into typed PeerHandshakeOffer records."""
    offers: list[PeerHandshakeOffer] = []
    for row in handshake_rows:
        if len(row) != 15:
            raise ValueError(f"expected 15-field live handshake row, got len={len(row)}")
        offers.append(
            PeerHandshakeOffer(
                rank=int(row[0]),
                world_size=int(row[1]),
                group_epoch=int(row[2]),
                protocol_version=int(row[3]),
                rank_map=(int(row[4]), int(row[5])),
                backend=backend,
                sku=sku,
                direction=direction,
                dtype=dtype,
                layout=layout,
                send_counts=(int(row[6]), int(row[7])),
                recv_counts=(int(row[8]), int(row[9])),
                slot_capacity_bytes=int(row[10]),
                credit_depth=int(row[11]),
                reserved_control_slots=int(row[12]),
                memory_registered=bool(int(row[13])),
                registration_scope=registration_scope,
                completion_probe_ok=bool(int(row[14])),
            )
        )
    return tuple(offers)


def audit_live_worker_channel_receipts(
    *,
    handshake_rows: Sequence[Sequence[int]],
    runtime_events: Sequence[RuntimeProtocolEvent | Mapping[str, object]],
    payload_bytes: int,
    backend: FabricBackend,
    sku: str,
    direction: TransferDirection,
    dtype: str,
    layout: str,
    registration_scope: str,
    capabilities: FabricCapabilityMatrix | None = None,
) -> tuple[HandshakeVerificationResult, tuple[ChannelAuditSummary, ...]]:
    """Verify live HCCL handshake offers and audit per-edge FSMs directly from observed runtime events."""
    offers = _decode_live_handshake_offers(
        handshake_rows,
        backend=backend,
        sku=sku,
        direction=direction,
        dtype=dtype,
        layout=layout,
        registration_scope=registration_scope,
    )
    return audit_runtime_protocol_events(
        offers=offers,
        runtime_events=runtime_events,
        capabilities=capabilities,
        required_payload_bytes=payload_bytes,
    )


def audit_stage_protocol_histories(
    *,
    handshake_rows: Sequence[Sequence[int]],
    overlap_bf16_events: Sequence[RuntimeProtocolEvent | Mapping[str, object]],
    bf16_payload_bytes: int,
    low_bit_events: Sequence[RuntimeProtocolEvent | Mapping[str, object]] | None,
    low_bit_dtype: str | None,
    low_bit_payload_bytes: int | None,
    backend: FabricBackend,
    sku: str,
    direction: TransferDirection,
    layout: str,
    registration_scope: str,
    capabilities: FabricCapabilityMatrix | None = None,
) -> tuple[HandshakeVerificationResult, tuple[ChannelAuditSummary, ...], tuple[ChannelAuditSummary, ...]]:
    """Independently audit BOTH overlap_enabled (BF16) and low_bit_cutover observed wire-protocol histories."""
    ovl_hs, ovl_audits = audit_live_worker_channel_receipts(
        handshake_rows=handshake_rows,
        runtime_events=overlap_bf16_events,
        payload_bytes=bf16_payload_bytes,
        backend=backend,
        sku=sku,
        direction=direction,
        dtype="bf16",
        layout=layout,
        registration_scope=registration_scope,
        capabilities=capabilities,
    )
    if low_bit_dtype is None:
        return ovl_hs, ovl_audits, ()

    lb_events = () if low_bit_events is None else low_bit_events
    lb_bytes = bf16_payload_bytes if low_bit_payload_bytes is None else low_bit_payload_bytes
    _lb_hs, lb_audits = audit_live_worker_channel_receipts(
        handshake_rows=handshake_rows,
        runtime_events=lb_events,
        payload_bytes=lb_bytes,
        backend=backend,
        sku=sku,
        direction=direction,
        dtype=low_bit_dtype,
        layout=layout,
        registration_scope=registration_scope,
        capabilities=capabilities,
    )
    return ovl_hs, ovl_audits, lb_audits


def _merge_per_rank_protocol_events(
    r0_raw: Sequence[Mapping[str, object]],
    r1_raw: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Merge rank-0 and rank-1 observed wire events, preserving corrupt events intact for audit rejection."""
    try:
        r0_events = [RuntimeProtocolEvent.from_dict(e) for e in r0_raw]
        r1_events = [RuntimeProtocolEvent.from_dict(e) for e in r1_raw]
        return [ev.to_dict() for ev in merge_rank_protocol_event_logs(r0_events, r1_events)]
    except ValueError:
        return [dict(e) for e in r0_raw] + [dict(e) for e in r1_raw]


def _dual_die_comm_fusion_worker(
    rank: int,
    world_size: int,
    sku: str,
    topology: str,
    group_epoch: int,
    rank_map: tuple[int, int],
    slot_capacity_bytes: int,
    reserved_control_slots: int,
    num_chunks: int,
    chunk_rows: int,
    hidden_dim: int,
    ffn_dim: int,
    credit_depth: int,
    low_bit_dtype: str | None,
    warmup: int,
    iters: int,
    init_method: str,
    master_port: int | None,
    timeout_s: int,
    result_file: str,
) -> None:
    """2-Die unidirectional BF16 sync -> BF16 overlap -> independent low-bit cutover worker."""
    torch_mod, dist = init_hccl_rank(rank, world_size, init_method, master_port, timeout_s)
    dev = f"npu:{rank}"
    try:
        bf16 = torch_mod.bfloat16
        comm_stream = torch_mod.npu.Stream()
        compute_stream = torch_mod.npu.Stream()
        join_stream = torch_mod.npu.current_stream()

        # Deterministic per-chunk BF16 payloads: chunk c carries bf16_chunk_reference_value(c) = (c + 1) * 0.125.
        weight_bf16 = torch_mod.full((hidden_dim, ffn_dim), 1.0 / float(hidden_dim), device=dev, dtype=bf16)
        send_chunks_bf16 = [
            torch_mod.full((chunk_rows, hidden_dim), bf16_chunk_reference_value(c), device=dev, dtype=bf16)
            for c in range(num_chunks)
        ]
        local_x_bf16 = [
            torch_mod.full((chunk_rows, hidden_dim), 0.0625 * float(c + 1), device=dev, dtype=bf16)
            for c in range(num_chunks)
        ]
        # Deterministically initialize recv_sync_bf16 so warmup=0 never reads uninitialized memory
        # during _run_isolated_compute_once().
        recv_sync_bf16 = [
            torch_mod.full((chunk_rows, hidden_dim), bf16_chunk_reference_value(c), device=dev, dtype=bf16)
            for c in range(num_chunks)
        ]
        recv_slots_bf16 = [
            torch_mod.full((chunk_rows, hidden_dim), float("nan"), device=dev, dtype=bf16)
            for _ in range(credit_depth)
        ]
        out_chunks_bf16 = [
            torch_mod.full((chunk_rows, ffn_dim), float("nan"), device=dev, dtype=bf16)
            for _ in range(num_chunks)
        ]

        send_chunks_lb: list[Any] = []
        recv_slots_lb: list[Any] = []
        out_chunks_lb: list[Any] = []
        lb_scale = compute_low_bit_symmetric_scale(num_chunks)
        if low_bit_dtype is not None:
            lb_tdtype, _lb_eb, _lb_proxy = resolve_wire_dtype(torch_mod, low_bit_dtype)
            # Quantize the EXACT SAME deterministic BF16 source tensors (zero c % 31 workload divergence!).
            send_chunks_lb = [
                torch_mod.clamp(torch_mod.round(src.float() / lb_scale), -127.0, 127.0).to(lb_tdtype)
                for src in send_chunks_bf16
            ]
            recv_slots_lb = [
                torch_mod.full((chunk_rows, hidden_dim), -128, device=dev, dtype=lb_tdtype)
                for _ in range(credit_depth)
            ]
            out_chunks_lb = [
                torch_mod.full((chunk_rows, ffn_dim), float("nan"), device=dev, dtype=bf16)
                for _ in range(num_chunks)
            ]

        # Real live HCCL pre-launch completion probe & mutual handshake exchange over NPU wire.
        probe_in = torch_mod.tensor([rank + 1], device=dev, dtype=torch_mod.int64)
        probe_out = torch_mod.empty((world_size,), device=dev, dtype=torch_mod.int64)
        dist.all_gather_into_tensor(probe_out, probe_in)
        torch_mod.npu.synchronize()
        completion_probe_ok = probe_out.cpu().tolist() == [1, 2]

        send_0 = 0
        send_1 = num_chunks if rank == 0 else 0
        recv_0 = num_chunks if rank == 1 else 0
        recv_1 = 0
        local_hs_vec = torch_mod.tensor(
            [
                rank,
                world_size,
                group_epoch,
                COMM_FUSION_PROTOCOL_VERSION,
                rank_map[0],
                rank_map[1],
                send_0,
                send_1,
                recv_0,
                recv_1,
                slot_capacity_bytes,
                credit_depth,
                reserved_control_slots,
                1,
                1 if completion_probe_ok else 0,
            ],
            device=dev,
            dtype=torch_mod.int64,
        )
        gathered_hs = torch_mod.empty((world_size, 15), device=dev, dtype=torch_mod.int64)
        dist.all_gather_into_tensor(gathered_hs, local_hs_vec)
        torch_mod.npu.synchronize()
        handshake_rows = [[int(v) for v in row] for row in gathered_hs.cpu().tolist()]
        live_offers = _decode_live_handshake_offers(
            handshake_rows,
            backend=FabricBackend.HCOMM,
            sku=sku,
            direction=TransferDirection.UNIDIRECTIONAL,
            dtype="bf16",
            layout="row_major",
            registration_scope=topology,
        )
        live_hs = verify_prelaunch_handshake(
            live_offers,
            capabilities=None,
            required_payload_bytes=slot_capacity_bytes,
        )
        if not live_hs.accepted:
            raise RuntimeError(f"live pre-launch handshake rejected on rank {rank}: {list(live_hs.reasons)}")

        def _poison_stage_buffers(*, use_low_bit: bool) -> None:
            """Poison receiver input & output tensors before each verified stage so stale outputs cannot pass."""
            if use_low_bit:
                for buf in recv_slots_lb:
                    buf.fill_(-128)
                for out_t in out_chunks_lb:
                    out_t.fill_(float("nan"))
            else:
                for buf in recv_sync_bf16:
                    buf.fill_(float("nan"))
                for buf in recv_slots_bf16:
                    buf.fill_(float("nan"))
                for out_t in out_chunks_bf16:
                    out_t.fill_(float("nan"))
            torch_mod.npu.synchronize()

        def _run_isolated_comm_once(use_low_bit: bool) -> float:
            dist.barrier()
            s_ev = torch_mod.npu.Event(enable_timing=True)
            e_ev = torch_mod.npu.Event(enable_timing=True)
            s_ev.record(comm_stream)
            with torch_mod.npu.stream(comm_stream):
                for c in range(num_chunks):
                    if use_low_bit:
                        buf = send_chunks_lb[c] if rank == 0 else recv_slots_lb[c % credit_depth]
                    else:
                        buf = send_chunks_bf16[c] if rank == 0 else recv_slots_bf16[c % credit_depth]
                    dist.broadcast(buf, src=0)
            e_ev.record(comm_stream)
            e_ev.synchronize()
            dist.barrier()
            return float(s_ev.elapsed_time(e_ev)) * 1000.0

        def _run_isolated_compute_once() -> float:
            dist.barrier()
            s_ev = torch_mod.npu.Event(enable_timing=True)
            e_ev = torch_mod.npu.Event(enable_timing=True)
            s_ev.record(compute_stream)
            with torch_mod.npu.stream(compute_stream):
                for c in range(num_chunks):
                    src = local_x_bf16[c] if rank == 0 else recv_sync_bf16[c]
                    torch_mod.matmul(src, weight_bf16, out=out_chunks_bf16[c])
            e_ev.record(compute_stream)
            e_ev.synchronize()
            dist.barrier()
            return float(s_ev.elapsed_time(e_ev)) * 1000.0

        def _run_sync_baseline_bf16_once(*, capture_intervals: bool) -> tuple[float, list[dict[str, object]]]:
            dist.barrier()
            t0_ev = torch_mod.npu.Event(enable_timing=True)
            end_ev = torch_mod.npu.Event(enable_timing=True)
            all_comm_done = torch_mod.npu.Event(enable_timing=False)
            comp_done = torch_mod.npu.Event(enable_timing=False)

            comm_s: list[Any] = []
            comm_e: list[Any] = []
            comp_s: list[Any] = []
            comp_e: list[Any] = []

            t0_ev.record(join_stream)
            comm_stream.wait_event(t0_ev)
            with torch_mod.npu.stream(comm_stream):
                for c in range(num_chunks):
                    if capture_intervals:
                        ev_s = torch_mod.npu.Event(enable_timing=True)
                        ev_e = torch_mod.npu.Event(enable_timing=True)
                        ev_s.record(comm_stream)
                        comm_s.append(ev_s)
                    buf = send_chunks_bf16[c] if rank == 0 else recv_sync_bf16[c]
                    dist.broadcast(buf, src=0)
                    if capture_intervals:
                        ev_e.record(comm_stream)
                        comm_e.append(ev_e)
                all_comm_done.record(comm_stream)

            # Strictly serial sync baseline: compute waits for ALL comm chunks before starting.
            compute_stream.wait_event(all_comm_done)
            with torch_mod.npu.stream(compute_stream):
                for c in range(num_chunks):
                    if capture_intervals:
                        ev_s = torch_mod.npu.Event(enable_timing=True)
                        ev_e = torch_mod.npu.Event(enable_timing=True)
                        ev_s.record(compute_stream)
                        comp_s.append(ev_s)
                    src = local_x_bf16[c] if rank == 0 else recv_sync_bf16[c]
                    torch_mod.matmul(src, weight_bf16, out=out_chunks_bf16[c])
                    if capture_intervals:
                        ev_e.record(compute_stream)
                        comp_e.append(ev_e)
                comp_done.record(compute_stream)

            join_stream.wait_event(all_comm_done)
            join_stream.wait_event(comp_done)
            end_ev.record(join_stream)
            end_ev.synchronize()
            dist.barrier()
            elapsed_us = float(t0_ev.elapsed_time(end_ev)) * 1000.0

            intervals: list[dict[str, object]] = []
            if capture_intervals:
                domain = f"npu:{rank}:event_elapsed_ns"
                for c in range(num_chunks):
                    cs = _event_offset_ns(t0_ev, comm_s[c], label=f"sync_comm_s_{c}")
                    ce = _event_offset_ns(t0_ev, comm_e[c], label=f"sync_comm_e_{c}")
                    intervals.append(
                        {
                            "interval_id": f"comm_{c}",
                            "rank": rank,
                            "stream_kind": "comm",
                            "clock_domain": domain,
                            "start_ns": cs,
                            "end_ns": max(cs, ce),
                            "causal_group_id": f"chunk_{c}",
                            "depends_on": [],
                        }
                    )
                for c in range(num_chunks):
                    ps = _event_offset_ns(t0_ev, comp_s[c], label=f"sync_comp_s_{c}")
                    pe = _event_offset_ns(t0_ev, comp_e[c], label=f"sync_comp_e_{c}")
                    intervals.append(
                        {
                            "interval_id": f"comp_{c}",
                            "rank": rank,
                            "stream_kind": "compute",
                            "clock_domain": domain,
                            "start_ns": ps,
                            "end_ns": max(ps, pe),
                            "causal_group_id": f"chunk_{c}",
                            "depends_on": [f"comm_{c}"] if rank == 1 else [],
                        }
                    )
            return elapsed_us, intervals

        dir_code = _DIRECTION_TO_WIRE_CODE[TransferDirection.UNIDIRECTIONAL]
        lb_payload_bytes = max(1, chunk_rows * hidden_dim)
        # Pre-allocate wire header, credit-return ACK, and empty-peer control buffers ONCE so every
        # timed, interval-captured, and protocol-audited trial executes the EXACT same wire protocol.
        hdr_bufs_bf16 = [
            (
                torch_mod.tensor(
                    [group_epoch, 0, 1, dir_code, c, c % credit_depth, slot_capacity_bytes],
                    device=dev,
                    dtype=torch_mod.int64,
                )
                if rank == 0
                else torch_mod.zeros((7,), device=dev, dtype=torch_mod.int64)
            )
            for c in range(num_chunks)
        ]
        hdr_bufs_lb = [
            (
                torch_mod.tensor(
                    [group_epoch, 0, 1, dir_code, c, c % credit_depth, lb_payload_bytes],
                    device=dev,
                    dtype=torch_mod.int64,
                )
                if rank == 0
                else torch_mod.zeros((7,), device=dev, dtype=torch_mod.int64)
            )
            for c in range(num_chunks)
        ]
        ack_bufs = [torch_mod.zeros((6,), device=dev, dtype=torch_mod.int64) for _ in range(num_chunks)]
        ack_ctrl_op_const = torch_mod.tensor([_CTRL_OP_CREDIT_RETURN], device=dev, dtype=torch_mod.int64)
        empty_peer_ctrl_template = torch_mod.tensor(
            [group_epoch, 1, 0, dir_code, 0, _CTRL_OP_EMPTY_PEER_DONE],
            device=dev,
            dtype=torch_mod.int64,
        )
        empty_peer_ctrl_buf = torch_mod.zeros((6,), device=dev, dtype=torch_mod.int64)

        def _run_pipelined_overlap_once(
            *,
            use_low_bit: bool,
            capture_intervals: bool,
            record_protocol_events: bool = False,
        ) -> tuple[float, list[dict[str, object]], list[dict[str, object]]]:
            hdr_bufs = hdr_bufs_lb if use_low_bit else hdr_bufs_bf16
            # Reset receiver-side headers and ACK/control buffers before every trial so stale wire state
            # from an earlier trial can never mask a missing broadcast in this trial.
            for c in range(num_chunks):
                if rank != 0:
                    hdr_bufs[c].zero_()
                ack_bufs[c].zero_()
            if rank == 1:
                empty_peer_ctrl_buf.copy_(empty_peer_ctrl_template)
            else:
                empty_peer_ctrl_buf.zero_()
            torch_mod.npu.synchronize()

            dist.barrier()
            t0_ev = torch_mod.npu.Event(enable_timing=True)
            end_ev = torch_mod.npu.Event(enable_timing=True)
            t0_ev.record(join_stream)
            comm_stream.wait_event(t0_ev)
            compute_stream.wait_event(t0_ev)

            # Slot credit events: slot s is reusable by comm_stream only after consumer finishes slot s.
            slot_free_ev: list[Any] = [t0_ev for _ in range(credit_depth)]
            slot_owner: list[int | None] = [None for _ in range(credit_depth)]
            comm_s: list[Any] = []
            comm_e: list[Any] = []
            comp_s: list[Any] = []
            comp_e: list[Any] = []
            ack_evs: dict[int, Any] = {}
            empty_ctrl_ev: Any | None = None
            sender_action_order: list[tuple[str, int]] = []

            need_events = capture_intervals or record_protocol_events
            for c in range(num_chunks):
                slot = c % credit_depth
                prev_c = slot_owner[slot]
                comm_stream.wait_event(slot_free_ev[slot])
                if prev_c is not None:
                    # Production wire protocol: ALWAYS exchange credit-return ACK before reusing slot.
                    with torch_mod.npu.stream(comm_stream):
                        dist.broadcast(ack_bufs[prev_c], src=1)
                        if record_protocol_events:
                            ack_ev = torch_mod.npu.Event(enable_timing=True)
                            ack_ev.record(comm_stream)
                            ack_evs[prev_c] = ack_ev
                    if record_protocol_events:
                        sender_action_order.append(("ack", prev_c))

                ready_ev = torch_mod.npu.Event(enable_timing=need_events)
                with torch_mod.npu.stream(comm_stream):
                    if need_events:
                        ev_s = torch_mod.npu.Event(enable_timing=True)
                        ev_s.record(comm_stream)
                        comm_s.append(ev_s)
                    # Production wire protocol: ALWAYS transmit wire header + chunk payload on EVERY trial.
                    dist.broadcast(hdr_bufs[c], src=0)
                    if use_low_bit:
                        buf = send_chunks_lb[c] if rank == 0 else recv_slots_lb[slot]
                    else:
                        buf = send_chunks_bf16[c] if rank == 0 else recv_slots_bf16[slot]
                    dist.broadcast(buf, src=0)
                    ready_ev.record(comm_stream)
                    if need_events:
                        comm_e.append(ready_ev)
                if record_protocol_events:
                    sender_action_order.append(("send", c))

                # Receiver compute depends strictly on chunk c arriving; rank 0 local compute is independent.
                if rank == 1:
                    compute_stream.wait_event(ready_ev)
                consumed_ev = torch_mod.npu.Event(enable_timing=need_events)
                with torch_mod.npu.stream(compute_stream):
                    if need_events:
                        ev_s = torch_mod.npu.Event(enable_timing=True)
                        ev_s.record(compute_stream)
                        comp_s.append(ev_s)
                    if rank == 0:
                        torch_mod.matmul(local_x_bf16[c], weight_bf16, out=out_chunks_bf16[c])
                    elif use_low_bit:
                        dequant = (recv_slots_lb[slot].float() * lb_scale).to(bf16)
                        torch_mod.matmul(dequant, weight_bf16, out=out_chunks_lb[c])
                    else:
                        torch_mod.matmul(recv_slots_bf16[slot], weight_bf16, out=out_chunks_bf16[c])
                    if rank == 1:
                        # Production wire protocol: ALWAYS populate credit-return ACK from wire-received header.
                        ack_bufs[c][0:5].copy_(hdr_bufs[c][0:5])
                        ack_bufs[c][5:6].copy_(ack_ctrl_op_const)
                    consumed_ev.record(compute_stream)
                    if need_events:
                        comp_e.append(consumed_ev)
                slot_free_ev[slot] = consumed_ev
                slot_owner[slot] = c

            # Production wire protocol: ALWAYS drain tail credit-return ACKs and empty-peer completion.
            tail_start = max(0, num_chunks - credit_depth)
            for tail_c in range(tail_start, num_chunks):
                comm_stream.wait_event(slot_free_ev[tail_c % credit_depth])
                with torch_mod.npu.stream(comm_stream):
                    dist.broadcast(ack_bufs[tail_c], src=1)
                    if record_protocol_events:
                        ack_ev = torch_mod.npu.Event(enable_timing=True)
                        ack_ev.record(comm_stream)
                        ack_evs[tail_c] = ack_ev
                if record_protocol_events:
                    sender_action_order.append(("ack", tail_c))

            with torch_mod.npu.stream(comm_stream):
                dist.broadcast(empty_peer_ctrl_buf, src=1)
                if record_protocol_events:
                    empty_ctrl_ev = torch_mod.npu.Event(enable_timing=True)
                    empty_ctrl_ev.record(comm_stream)

            final_comm = torch_mod.npu.Event(enable_timing=False)
            final_comp = torch_mod.npu.Event(enable_timing=False)
            final_comm.record(comm_stream)
            final_comp.record(compute_stream)
            join_stream.wait_event(final_comm)
            join_stream.wait_event(final_comp)
            end_ev.record(join_stream)
            end_ev.synchronize()
            dist.barrier()
            elapsed_us = float(t0_ev.elapsed_time(end_ev)) * 1000.0

            intervals: list[dict[str, object]] = []
            if capture_intervals:
                domain = f"npu:{rank}:event_elapsed_ns"
                for c in range(num_chunks):
                    cs = _event_offset_ns(t0_ev, comm_s[c], label=f"ovl_comm_s_{c}")
                    ce = _event_offset_ns(t0_ev, comm_e[c], label=f"ovl_comm_e_{c}")
                    intervals.append(
                        {
                            "interval_id": f"comm_{c}",
                            "rank": rank,
                            "stream_kind": "comm",
                            "clock_domain": domain,
                            "start_ns": cs,
                            "end_ns": max(cs, ce),
                            "causal_group_id": f"chunk_{c}",
                            "depends_on": [],
                        }
                    )
                for c in range(num_chunks):
                    ps = _event_offset_ns(t0_ev, comp_s[c], label=f"ovl_comp_s_{c}")
                    pe = _event_offset_ns(t0_ev, comp_e[c], label=f"ovl_comp_e_{c}")
                    intervals.append(
                        {
                            "interval_id": f"comp_{c}",
                            "rank": rank,
                            "stream_kind": "compute",
                            "clock_domain": domain,
                            "start_ns": ps,
                            "end_ns": max(ps, pe),
                            "causal_group_id": f"chunk_{c}",
                            "depends_on": [f"comm_{c}"] if rank == 1 else [],
                        }
                    )

            proto_events: list[dict[str, object]] = []
            if record_protocol_events:
                if rank == 0:
                    for action_kind, c_idx in sender_action_order:
                        if action_kind == "send":
                            hdr = [int(v) for v in hdr_bufs[c_idx].cpu().tolist()]
                            ts_start = _event_offset_ns(t0_ev, comm_s[c_idx], label=f"proto_send_s_{c_idx}")
                            ts_end = _event_offset_ns(t0_ev, comm_e[c_idx], label=f"proto_send_e_{c_idx}")
                            send_steps: tuple[tuple[RuntimeProtocolEventKind, int, int], ...] = (
                                ("credit_acquired", ts_start, hdr[6]),
                                ("send_accepted", ts_start, hdr[6]),
                                ("src_reusable", ts_end, hdr[6]),
                            )
                            for ev_kind, ts_val, pbytes in send_steps:
                                proto_events.append(
                                    _build_observed_event_dict(
                                        kind=ev_kind,
                                        epoch=hdr[0],
                                        src=hdr[1],
                                        dst=hdr[2],
                                        direction_code=hdr[3],
                                        sequence=hdr[4],
                                        rank=0,
                                        timestamp_ns=ts_val,
                                        payload_bytes=pbytes,
                                        slot_idx=hdr[5],
                                    )
                                )
                        elif action_kind == "ack":
                            ack = [int(v) for v in ack_bufs[c_idx].cpu().tolist()]
                            if ack[5] == _CTRL_OP_CREDIT_RETURN:
                                ts_ack = _event_offset_ns(t0_ev, ack_evs[c_idx], label=f"proto_ack_{c_idx}")
                                proto_events.append(
                                    _build_observed_event_dict(
                                        kind="credit_returned",
                                        epoch=ack[0],
                                        src=ack[1],
                                        dst=ack[2],
                                        direction_code=ack[3],
                                        sequence=ack[4],
                                        rank=0,
                                        timestamp_ns=ts_ack,
                                        slot_idx=ack[4] % credit_depth,
                                    )
                                )
                    ctrl_vals = [int(x) for x in empty_peer_ctrl_buf.cpu().tolist()]
                    if (
                        ctrl_vals[5] == _CTRL_OP_EMPTY_PEER_DONE
                        and ctrl_vals[0] >= 1
                        and ctrl_vals[1] != ctrl_vals[2]
                    ):
                        ts_empty = (
                            _event_offset_ns(t0_ev, empty_ctrl_ev, label="proto_empty_peer")
                            if empty_ctrl_ev is not None
                            else 0
                        )
                        proto_events.append(
                            _build_observed_event_dict(
                                kind="empty_peer_done",
                                epoch=ctrl_vals[0],
                                src=ctrl_vals[1],
                                dst=ctrl_vals[2],
                                direction_code=ctrl_vals[3],
                                sequence=ctrl_vals[4],
                                rank=0,
                                timestamp_ns=ts_empty,
                            )
                        )
                else:
                    for c_idx in range(num_chunks):
                        hdr = [int(v) for v in hdr_bufs[c_idx].cpu().tolist()]
                        ts_arr = _event_offset_ns(t0_ev, comm_e[c_idx], label=f"proto_arr_{c_idx}")
                        ts_cs = _event_offset_ns(t0_ev, comp_s[c_idx], label=f"proto_cs_{c_idx}")
                        ts_ce = _event_offset_ns(t0_ev, comp_e[c_idx], label=f"proto_ce_{c_idx}")
                        proto_events.append(
                            _build_observed_event_dict(
                                kind="dst_readable",
                                epoch=hdr[0],
                                src=hdr[1],
                                dst=hdr[2],
                                direction_code=hdr[3],
                                sequence=hdr[4],
                                rank=1,
                                timestamp_ns=ts_arr,
                                payload_bytes=hdr[6],
                                slot_idx=hdr[5],
                            )
                        )
                        proto_events.append(
                            _build_observed_event_dict(
                                kind="compute_started",
                                epoch=hdr[0],
                                src=hdr[1],
                                dst=hdr[2],
                                direction_code=hdr[3],
                                sequence=hdr[4],
                                rank=1,
                                timestamp_ns=ts_cs,
                                slot_idx=hdr[5],
                            )
                        )
                        proto_events.append(
                            _build_observed_event_dict(
                                kind="compute_completed",
                                epoch=hdr[0],
                                src=hdr[1],
                                dst=hdr[2],
                                direction_code=hdr[3],
                                sequence=hdr[4],
                                rank=1,
                                timestamp_ns=ts_ce,
                                slot_idx=hdr[5],
                            )
                        )

            return elapsed_us, intervals, proto_events

        def _verify_receiver_parity(*, use_low_bit: bool) -> tuple[bool, list[bool]]:
            """Verify full-tensor finiteness and max-abs error against the EXACT BF16 source workload."""
            if rank != 1:
                return True, [True for _ in range(num_chunks)]
            per_chunk_ok: list[bool] = []
            for c in range(num_chunks):
                expected = bf16_chunk_reference_value(c)
                if use_low_bit:
                    out_t = out_chunks_lb[c]
                    tol = low_bit_quantization_error_budget(expected, lb_scale)
                else:
                    out_t = out_chunks_bf16[c]
                    tol = max(2e-2, 3e-2 * abs(expected))
                if not bool(torch_mod.isfinite(out_t).all().item()):
                    per_chunk_ok.append(False)
                    continue
                max_err = float((out_t.float() - expected).abs().max().item())
                per_chunk_ok.append(math.isfinite(max_err) and max_err <= tol)
            return all(per_chunk_ok), per_chunk_ok

        torch_mod.npu.synchronize()
        dist.barrier()

        # Warmup all code paths before measurement.
        for _ in range(warmup):
            _run_sync_baseline_bf16_once(capture_intervals=False)
            _run_pipelined_overlap_once(use_low_bit=False, capture_intervals=False)
            if low_bit_dtype is not None:
                _run_pipelined_overlap_once(use_low_bit=True, capture_intervals=False)

        # Measure isolated comm & compute under matched payload and chunking.
        iso_comm_bf16_local = [_run_isolated_comm_once(False) for _ in range(iters)]
        iso_comp_bf16_local = [_run_isolated_compute_once() for _ in range(iters)]

        # Step 1: Sync baseline (BF16) — poison buffers before verified trace trial.
        sync_bf16_local: list[float] = []
        for _ in range(iters):
            el, _ = _run_sync_baseline_bf16_once(capture_intervals=False)
            sync_bf16_local.append(el)
        _poison_stage_buffers(use_low_bit=False)
        _, sync_intervals_local = _run_sync_baseline_bf16_once(capture_intervals=True)
        parity_sync_bf16, _sync_chunk_ok = _verify_receiver_parity(use_low_bit=False)

        # Step 2: Overlap enabled (BF16) — timed trials execute the EXACT same wire protocol (headers + ACKs +
        # empty-peer control); the poisoned audit trial also captures device intervals and host event logs.
        ovl_bf16_local: list[float] = []
        for _ in range(iters):
            el, _, _ = _run_pipelined_overlap_once(
                use_low_bit=False,
                capture_intervals=False,
                record_protocol_events=False,
            )
            ovl_bf16_local.append(el)
        _poison_stage_buffers(use_low_bit=False)
        _, ovl_bf16_intervals_local, ovl_protocol_events_local = _run_pipelined_overlap_once(
            use_low_bit=False,
            capture_intervals=True,
            record_protocol_events=True,
        )
        parity_ovl_bf16, ovl_chunk_ok = _verify_receiver_parity(use_low_bit=False)
        if rank == 1:
            for ev_dict in ovl_protocol_events_local:
                if ev_dict.get("kind") == "compute_completed":
                    seq_raw = ev_dict["sequence"]
                    if type(seq_raw) is int and 0 <= seq_raw < len(ovl_chunk_ok):
                        ev_dict["parity_ok"] = bool(ovl_chunk_ok[seq_raw])
        bf16_parity_ok = parity_sync_bf16 and parity_ovl_bf16

        # Step 3: Independent low-bit cutover (optional) — executes the EXACT same wire protocol (headers + ACKs
        # + empty-peer control) in EVERY timed trial AND audits its own observed wire-protocol history!
        lb_local: list[float] = []
        iso_comm_lb_local: list[float] = []
        lb_intervals_local: list[dict[str, object]] = []
        lb_protocol_events_local: list[dict[str, object]] = []
        lb_parity_ok: bool | None = None
        if low_bit_dtype is not None:
            iso_comm_lb_local = [_run_isolated_comm_once(True) for _ in range(iters)]
            for _ in range(iters):
                el, _, _ = _run_pipelined_overlap_once(
                    use_low_bit=True,
                    capture_intervals=False,
                    record_protocol_events=False,
                )
                lb_local.append(el)
            _poison_stage_buffers(use_low_bit=True)
            _, lb_intervals_local, lb_protocol_events_local = _run_pipelined_overlap_once(
                use_low_bit=True,
                capture_intervals=True,
                record_protocol_events=True,
            )
            lb_parity_ok, lb_chunk_ok = _verify_receiver_parity(use_low_bit=True)
            if rank == 1:
                for ev_dict in lb_protocol_events_local:
                    if ev_dict.get("kind") == "compute_completed":
                        seq_raw = ev_dict["sequence"]
                        if type(seq_raw) is int and 0 <= seq_raw < len(lb_chunk_ok):
                            ev_dict["parity_ok"] = bool(lb_chunk_ok[seq_raw])

        # Gather full per-trial per-rank matrices after full group drain.
        iso_comm_bf16_mat = _gather_trial_matrix_us(torch_mod, dist, rank, world_size, iso_comm_bf16_local)
        iso_comp_bf16_mat = _gather_trial_matrix_us(torch_mod, dist, rank, world_size, iso_comp_bf16_local)
        sync_bf16_mat = _gather_trial_matrix_us(torch_mod, dist, rank, world_size, sync_bf16_local)
        ovl_bf16_mat = _gather_trial_matrix_us(torch_mod, dist, rank, world_size, ovl_bf16_local)
        lb_mat: list[list[float]] | None = None
        iso_comm_lb_mat: list[list[float]] | None = None
        if low_bit_dtype is not None:
            iso_comm_lb_mat = _gather_trial_matrix_us(torch_mod, dist, rank, world_size, iso_comm_lb_local)
            lb_mat = _gather_trial_matrix_us(torch_mod, dist, rank, world_size, lb_local)

        # Exchange per-rank interval traces, observed protocol event logs, and parity flags via temp dir.
        rank_file = Path(result_file).with_name(f"rank_{rank}.json")
        rank_payload: dict[str, object] = {
            "rank": rank,
            "bf16_parity_ok": bf16_parity_ok,
            "low_bit_parity_ok": lb_parity_ok,
            "sync_intervals": sync_intervals_local,
            "overlap_bf16_intervals": ovl_bf16_intervals_local,
            "low_bit_intervals": lb_intervals_local,
            "protocol_events": ovl_protocol_events_local,
            "overlap_bf16_protocol_events": ovl_protocol_events_local,
            "low_bit_protocol_events": lb_protocol_events_local if low_bit_dtype is not None else None,
            "wire_protocol_active": True,
        }
        tmp_rf = rank_file.with_suffix(".tmp")
        tmp_rf.write_text(json.dumps(rank_payload), encoding="utf-8")
        tmp_rf.replace(rank_file)

        dist.barrier()
        if rank == 0:
            per_rank_docs = [
                json.loads(Path(result_file).with_name(f"rank_{r}.json").read_text(encoding="utf-8"))
                for r in range(world_size)
            ]
            merged_ovl_events = _merge_per_rank_protocol_events(
                per_rank_docs[0]["overlap_bf16_protocol_events"],
                per_rank_docs[1]["overlap_bf16_protocol_events"],
            )
            merged_lb_events: list[dict[str, object]] | None = None
            if low_bit_dtype is not None:
                merged_lb_events = _merge_per_rank_protocol_events(
                    per_rank_docs[0]["low_bit_protocol_events"] or [],
                    per_rank_docs[1]["low_bit_protocol_events"] or [],
                )
            summary = {
                "handshake_rows": handshake_rows,
                "wire_protocol_active": all(bool(d.get("wire_protocol_active", False)) for d in per_rank_docs),
                "runtime_protocol_events": merged_ovl_events,
                "overlap_bf16_protocol_events": merged_ovl_events,
                "low_bit_protocol_events": merged_lb_events,
                "low_bit_payload_bytes": lb_payload_bytes if low_bit_dtype is not None else None,
                "iso_comm_bf16_mat": iso_comm_bf16_mat,
                "iso_comp_bf16_mat": iso_comp_bf16_mat,
                "sync_bf16_mat": sync_bf16_mat,
                "ovl_bf16_mat": ovl_bf16_mat,
                "iso_comm_lb_mat": iso_comm_lb_mat,
                "lb_mat": lb_mat,
                "bf16_parity_ok": all(bool(d["bf16_parity_ok"]) for d in per_rank_docs),
                "low_bit_parity_ok": (
                    all(bool(d["low_bit_parity_ok"]) for d in per_rank_docs)
                    if low_bit_dtype is not None
                    else None
                ),
                "sync_intervals_by_rank": [d["sync_intervals"] for d in per_rank_docs],
                "overlap_bf16_intervals_by_rank": [d["overlap_bf16_intervals"] for d in per_rank_docs],
                "low_bit_intervals_by_rank": [d["low_bit_intervals"] for d in per_rank_docs],
            }
            out_path = Path(result_file)
            tmp_out = out_path.with_suffix(".tmp")
            tmp_out.write_text(json.dumps(summary), encoding="utf-8")
            tmp_out.replace(out_path)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        torch_mod.npu.empty_cache()


def run_dual_die_comm_fusion_bench(
    *,
    sku: str | None = None,
    backend: FabricBackend = FabricBackend.HCOMM,
    num_chunks: int = 8,
    chunk_rows: int = 128,
    hidden_dim: int = 2048,
    ffn_dim: int = 1024,
    credit_depth: int = 2,
    reserved_control_slots: int = 2,
    low_bit_dtype: str | None = "int8",
    warmup: int = 2,
    iters: int = 7,
    group_epoch: int = 1,
    master_port: int | None = None,
    timeout_s: int = 75,
) -> CommFusionStageProgression:
    """Execute the Slice 07 2-Die unidirectional vertical slice: BF16 sync -> BF16 overlap -> low-bit cutover."""
    if not isinstance(backend, FabricBackend):
        raise ValueError(f"backend must be FabricBackend, got {backend!r}")
    for label, val, min_v in (
        ("num_chunks", num_chunks, 2),
        ("chunk_rows", chunk_rows, 1),
        ("hidden_dim", hidden_dim, 16),
        ("ffn_dim", ffn_dim, 16),
        ("credit_depth", credit_depth, 2),
        ("reserved_control_slots", reserved_control_slots, 1),
        ("warmup", warmup, 0),
        ("iters", iters, 1),
        ("group_epoch", group_epoch, 1),
        ("timeout_s", timeout_s, 10),
    ):
        if type(val) is not int or val < min_v:
            raise ValueError(f"{label} must be an integer >= {min_v}, got {val!r}")
    if low_bit_dtype is not None:
        lb_eb, _ = comm_dtype_spec(low_bit_dtype)
        if lb_eb != 1:
            raise ValueError(f"low_bit_dtype must be a 1-byte dtype (int8/fp8), got {low_bit_dtype!r}")

    # 1. Probe capabilities and reject unavailable backends fail-closed (never silently substitute!).
    caps = probe_local_fabric_capabilities(sku=sku, offline=False)
    require_backend_available(caps, backend, require_dual_die=True)
    if backend is not FabricBackend.HCOMM:
        raise ValueError(
            f"vertical slice live runner currently executes HCOMM (HCCL); requested {backend.value} "
            "has no live transport kernel bound"
        )

    # 2. Construct unidirectional asymmetric route (rank 0 -> rank 1 = num_chunks, rank 1 -> rank 0 = 0 empty peer).
    assignments = tuple(
        TokenRouteAssignment(src_rank=0, token_idx=c, expert_ids=(0, 2))
        for c in range(num_chunks)
    )
    route = compute_route_conservation(
        world_size=2,
        expert_to_rank=(0, 0, 1, 1),
        assignments=assignments,
        top_k=2,
        hidden_dim=hidden_dim,
        dtype="bf16",
        phase="cold_dispatch",
    )
    bf16_chunk_bytes = max(route.record_bytes_per_packet, chunk_rows * hidden_dim * 2)
    visible_ids = _visible_phy_ids_from_env()
    rank_map = (visible_ids[0], visible_ids[1]) if len(visible_ids) >= 2 else (0, 1)

    # 3. Execute real 2-die NPU workers (live HCCL handshake + transfers + empty-peer control + parity).
    torch_mod, _torch_npu = _require_npu_runtime()
    mp = torch_mod.multiprocessing
    with tempfile.TemporaryDirectory(prefix="mindie_comm_fusion_") as tmpdir:
        init_method, resolved_port = resolve_hccl_init_method(master_port, tmpdir)
        result_file = str(Path(tmpdir) / "comm_fusion_result.json")
        ctx = mp.spawn(
            _dual_die_comm_fusion_worker,
            args=(
                2,
                caps.sku,
                caps.topology,
                group_epoch,
                rank_map,
                bf16_chunk_bytes,
                reserved_control_slots,
                num_chunks,
                chunk_rows,
                hidden_dim,
                ffn_dim,
                credit_depth,
                low_bit_dtype,
                warmup,
                iters,
                init_method,
                resolved_port,
                timeout_s,
                result_file,
            ),
            nprocs=2,
            join=False,
        )
        join_spawn_context_with_deadline(
            ctx,
            timeout_s=float(timeout_s),
            label=f"dual-die comm-fusion bench (sku={caps.sku}, backend={backend.value})",
        )
        raw = json.loads(Path(result_file).read_text(encoding="utf-8"))

    # 4. Audit live HCCL handshake and EACH stage's own observed wire-protocol history independently.
    wire_protocol_active = bool(raw.get("wire_protocol_active", False))
    lb_payload_bytes = (
        int(raw["low_bit_payload_bytes"])
        if low_bit_dtype is not None and raw.get("low_bit_payload_bytes") is not None
        else max(1, chunk_rows * hidden_dim)
    )
    live_handshake, channel_audits, lb_channel_audits = audit_stage_protocol_histories(
        handshake_rows=raw["handshake_rows"],
        overlap_bf16_events=raw.get("overlap_bf16_protocol_events", raw["runtime_protocol_events"]),
        bf16_payload_bytes=bf16_chunk_bytes,
        low_bit_events=raw.get("low_bit_protocol_events") if low_bit_dtype is not None else None,
        low_bit_dtype=low_bit_dtype,
        low_bit_payload_bytes=lb_payload_bytes if low_bit_dtype is not None else None,
        backend=backend,
        sku=caps.sku,
        direction=TransferDirection.UNIDIRECTIONAL,
        layout="row_major",
        registration_scope=caps.topology,
        capabilities=caps,
    )

    def _build_overlap_reports(
        intervals_by_rank: Sequence[Sequence[dict[str, object]]],
        *,
        baseline_us: float | None = None,
        overlapped_us: float | None = None,
    ) -> tuple[CausalOverlapReport, ...]:
        reports: list[CausalOverlapReport] = []
        for r_idx, raw_ivs in enumerate(intervals_by_rank):
            typed_ivs = tuple(DeviceTimeInterval.from_dict(entry) for entry in raw_ivs)
            reports.append(
                compute_causal_overlap(
                    typed_ivs,
                    rank=r_idx,
                    baseline_serial_us=baseline_us,
                    overlapped_e2e_us=overlapped_us,
                )
            )
        return tuple(reports)

    sync_prelim = summarize_slowest_rank_latencies(
        stage=ProtocolStage.SYNC_BASELINE,
        dtype="bf16",
        per_trial_rank_us=raw["sync_bf16_mat"],
        full_group_drained=True,
        isolated_comm_per_trial_rank_us=raw["iso_comm_bf16_mat"],
        isolated_compute_per_trial_rank_us=raw["iso_comp_bf16_mat"],
    )
    sync_summary = summarize_slowest_rank_latencies(
        stage=ProtocolStage.SYNC_BASELINE,
        dtype="bf16",
        per_trial_rank_us=raw["sync_bf16_mat"],
        full_group_drained=True,
        isolated_comm_per_trial_rank_us=raw["iso_comm_bf16_mat"],
        isolated_compute_per_trial_rank_us=raw["iso_comp_bf16_mat"],
        overlap_reports=_build_overlap_reports(raw["sync_intervals_by_rank"]),
    )

    ovl_prelim = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=raw["ovl_bf16_mat"],
        full_group_drained=True,
        isolated_comm_per_trial_rank_us=raw["iso_comm_bf16_mat"],
        isolated_compute_per_trial_rank_us=raw["iso_comp_bf16_mat"],
    )
    ovl_summary = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=raw["ovl_bf16_mat"],
        full_group_drained=True,
        isolated_comm_per_trial_rank_us=raw["iso_comm_bf16_mat"],
        isolated_compute_per_trial_rank_us=raw["iso_comp_bf16_mat"],
        overlap_reports=_build_overlap_reports(
            raw["overlap_bf16_intervals_by_rank"],
            baseline_us=sync_prelim.slowest_rank_p50_us,
            overlapped_us=ovl_prelim.slowest_rank_p50_us,
        ),
        wire_protocol_active=wire_protocol_active,
        channel_audits=channel_audits,
    )

    lb_summary = None
    if low_bit_dtype is not None and raw["lb_mat"] is not None:
        lb_prelim = summarize_slowest_rank_latencies(
            stage=ProtocolStage.LOW_BIT_CUTOVER,
            dtype=low_bit_dtype,
            per_trial_rank_us=raw["lb_mat"],
            full_group_drained=True,
            isolated_comm_per_trial_rank_us=raw["iso_comm_lb_mat"],
            isolated_compute_per_trial_rank_us=raw["iso_comp_bf16_mat"],
        )
        lb_summary = summarize_slowest_rank_latencies(
            stage=ProtocolStage.LOW_BIT_CUTOVER,
            dtype=low_bit_dtype,
            per_trial_rank_us=raw["lb_mat"],
            full_group_drained=True,
            isolated_comm_per_trial_rank_us=raw["iso_comm_lb_mat"],
            isolated_compute_per_trial_rank_us=raw["iso_comp_bf16_mat"],
            overlap_reports=_build_overlap_reports(
                raw["low_bit_intervals_by_rank"],
                baseline_us=sync_prelim.slowest_rank_p50_us,
                overlapped_us=lb_prelim.slowest_rank_p50_us,
            ),
            wire_protocol_active=wire_protocol_active,
            channel_audits=lb_channel_audits,
        )

    return evaluate_stage_progression(
        sku=caps.sku,
        topology=caps.topology,
        backend=backend,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=group_epoch,
        route_conservation=route,
        handshake=live_handshake,
        channel_audits=channel_audits,
        low_bit_channel_audits=lb_channel_audits if low_bit_dtype is not None else None,
        sync_baseline_bf16=sync_summary,
        overlap_enabled_bf16=ovl_summary,
        low_bit_cutover=lb_summary,
        numerical_parity_bf16_ok=bool(raw["bf16_parity_ok"]),
        numerical_parity_low_bit_ok=raw["low_bit_parity_ok"],
    )


__all__ = (
    "audit_live_worker_channel_receipts",
    "audit_stage_protocol_histories",
    "bf16_chunk_reference_value",
    "compute_low_bit_symmetric_scale",
    "low_bit_quantization_error_budget",
    "probe_local_fabric_capabilities",
    "quantize_bf16_value_symmetric_int8",
    "resolve_allocated_dies_sku_and_topology",
    "run_dual_die_comm_fusion_bench",
    "verify_matched_low_bit_workload",
)
