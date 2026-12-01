# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared frozen bindings, independent of the graphs and protocols that use them."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from inspect import getattr_static
from json import dumps
from math import isfinite, log2
from operator import attrgetter
from typing import Literal, Protocol

from mindie_agent.contracts.calibration_custody import CalibrationReceipt as CalibrationReceipt
from mindie_agent.contracts.cann_abi import CannVersionSpec as CannVersionSpec


def _sorted_json(value: object) -> str:
    # Python's JSON encoder emits shortest round-trip floats. Reject non-JSON numbers.
    return dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _fraction_value(value: Fraction) -> float | dict[str, list[int]]:
    try:
        number = float(value)
    except OverflowError:
        pass
    else:
        if number == value:
            return number
    return {"$fraction": [value.numerator, value.denominator]}


def canonical_json_value(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "$type": type(value).__qualname__,
            **{item.name: canonical_json_value(attrgetter(item.name)(value))
               for item in fields(value) if item.compare}
        }
    match value:
        case Enum():
            return {"$enum": f"{type(value).__qualname__}.{value.name}",
                    "value": canonical_json_value(value.value)}
        case Fraction():
            return _fraction_value(value)
        case Mapping():
            return {key: canonical_json_value(item) for key, item in value.items()}
        case tuple() | list():
            return [canonical_json_value(item) for item in value]
        case frozenset():
            return sorted((canonical_json_value(item) for item in value), key=_sorted_json)
        case _:
            return value


def canonical_sha256(obj: object) -> str:
    """Hash canonical type-tagged JSON over record fields, string-keyed mappings and immutable values."""
    return sha256(_sorted_json(canonical_json_value(obj)).encode("utf-8")).hexdigest()


class _CachedDigest(Protocol):
    _digest_cache: str


def cached_canonical_sha256(obj: _CachedDigest) -> str:
    """Compute a digest once and memoize it in the non-comparing slot."""
    if not obj._digest_cache:
        digest = canonical_sha256(obj)
        getattr_static(type(obj), "_digest_cache").__set__(obj, digest)
        return digest
    return obj._digest_cache


OccurrenceKey = tuple[int, int, int, str]

PrimitiveId = Literal[
    "P01_datacopy",
    "P02_load_data",
    "P03_fixpipe",
    "P04_mte3_store",
    "P05_l2_residency_reuse",
    "P06_mmad",
    "P07_vec_alu",
    "P08_vec_sfu",
    "P09_vec_reduce_cast",
    "P10_sort_topk",
    "P11_simt",
    "P12_intracore_flag",
    "P13_crosscore_sync",
    "P14_mutex_block_mmad",
    "P15_rts_stars",
    "P16_multistream_core_control",
    "P17_aicpu_metadata_launch",
    "P18_hccl_collective_band",
    "P19_direct_peer_window",
    "P20_host_dma_sync",
]

BandStat = Literal["p05", "p50", "p95", "p99", "trimmed_mean", "certified_upper_capacity"]


@dataclass(frozen=True, slots=True)
class PrimitiveBandKey:
    """Strongly-typed key into PrimitiveTableBinding.bands (zero raw string concatenation)."""

    primitive_id: PrimitiveId
    metric: str
    mode: str | None = None
    stat: BandStat = "p50"

    @property
    def canonical_key(self) -> str:
        if self.mode:
            return f"{self.primitive_id}.{self.mode}.{self.metric}.{self.stat}"
        return f"{self.primitive_id}.{self.metric}.{self.stat}"


@dataclass(frozen=True, slots=True)
class GatherColdSurfacePoint:
    """One calibrated point from P01_datacopy.parameters.gather_v2_cold_surface."""

    row_bytes: float
    random_scatter_rw_bps: float
    sequential_rw_bps: float


@dataclass(frozen=True, slots=True)
class DispatchEnvelopeSpec:
    """Sealed P12/P13/P15/P16 dispatch & cross-core barrier envelope (replaces resolve_dispatch_envelope)."""

    aiv_count: int
    aic_count: int
    mode4_supported: bool
    issue_interval_ms: float
    aiv_barrier_ms: float
    aic_barrier_ms: float
    paired_sync_ms: float
    stream_event_ms: float
    clock_period_ms: float
    aiv_min_block_floor_ms: float
    aiv_full_die_floor_ms: float
    host_submit_ms: float = field(default=0.0, kw_only=True)  # One eager op.
    host_submit_burst_ms: float = field(default=0.0, kw_only=True)  # Sustained eager launch.
    npugraph_issue_ms: float = field(default=0.0, kw_only=True)  # ACLGraph replay.
    issue_interval_includes_min_kernel: bool = field(default=False, kw_only=True)
    min_kernel_floor_ms: float = field(default=0.0, kw_only=True)
    aic_first_issue_ms: float = field(default=0.0, kw_only=True)
    aiv_first_issue_ms: float = field(default=0.0, kw_only=True)
    stars_queue_depth: int = field(default=64, kw_only=True)
    graph_task_update_ms: float = field(default=0.0, kw_only=True)
    aicpu_launch_floor_ms: float = field(default=0.0, kw_only=True)
    task_queue_level: Literal[0, 1, 2] = field(default=2, kw_only=True)
    provenance: str = field(default="unmeasured", kw_only=True)

    @property
    def mutable_task_update_ms(self) -> float:
        return self.graph_task_update_ms or self.host_submit_ms / 4

    def aiv_floor_ms(self, active_aiv: int) -> float:
        clamped = max(1, min(self.aiv_count, int(active_aiv)))
        if self.aiv_count <= 1:
            return self.aiv_min_block_floor_ms
        frac = float(clamped - 1) / float(self.aiv_count - 1)
        return self.aiv_min_block_floor_ms + frac * (
            self.aiv_full_die_floor_ms - self.aiv_min_block_floor_ms
        )

    def aiv_sync_floor_ms(self, active_aiv: int) -> float:
        return self.aiv_floor_ms(active_aiv) + self.aiv_barrier_ms

    def mix_aic_floor_ms(
        self,
        cube_floor_ms: float,
        *,
        aiv_barrier_rounds: int = 1,
        aic_barrier_rounds: int = 1,
        paired_sync_rounds: int = 2,
    ) -> float:
        handoff = (
            aiv_barrier_rounds * self.aiv_barrier_ms
            + aic_barrier_rounds * self.aic_barrier_ms
            + paired_sync_rounds * self.paired_sync_ms
            + self.stream_event_ms
        )
        return float(cube_floor_ms) + self.aiv_full_die_floor_ms + handoff


@dataclass(frozen=True, slots=True)
class ObservedClockSpec:
    """Thermal/power dynamic AICore clock specification applied ONCE at env construction."""

    nominal_clock_mhz: float          # From ascend.json source.declaration.configured_clock_mhz
    calibration_clock_mhz: int      # From PrimitiveTable SiliconFingerprint (or nominal if disabled)
    observed_clock_mhz: float         # Effective runtime AICore clock (defaults to nominal_clock_mhz)
    provenance: Literal["nominal", "measured_probe", "caller_override"] = "nominal"

    def __post_init__(self) -> None:
        if type(self.calibration_clock_mhz) is not int or self.calibration_clock_mhz <= 0:
            raise ValueError("calibration_clock_mhz_must_be_positive_int")
        if any(not isfinite(clock) or clock <= 0 for clock in (self.nominal_clock_mhz, self.observed_clock_mhz)):
            raise ValueError("observed_clock_must_be_finite_and_positive")

    @property
    def ratio_vs_nominal(self) -> float:
        return self.observed_clock_mhz / self.nominal_clock_mhz

    @property
    def ratio_vs_calibration(self) -> float:
        return self.observed_clock_mhz / self.calibration_clock_mhz


@dataclass(frozen=True, slots=True)
class StridedColdSurfacePoint:
    """One pure P01_datacopy 2D strided cold-HBM measurement point."""

    row_bytes: int
    stride_bytes: int
    bps_p50: float
    l2_cached: bool  # True = L2-allocating 512B line; False = CACHE_MODE_DISABLE HBM burst!


@dataclass(frozen=True, slots=True)
class DieMicroarchSpec:
    """Resolved per-die Ascend microarchitecture constants passed into L3 leaves."""

    aic_count: int
    aiv_count: int
    clock_hz: float
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    ub_bytes: int
    l2_bytes: int
    l2_effective_fraction: float = 0.75
    l2_line_bytes: int = 512
    l2_sector_bytes: int = 32
    hbm_read_gbps: float = 0.0
    hbm_write_gbps: float = 0.0
    hbm_rw_alpha: float = 1.0
    has_l0c_to_ub: bool = False
    has_ub_to_l1: bool = False
    simt_supported: bool = False
    pipe_rates_per_s: tuple[tuple[str, float], ...] = ()
    service_mode_rates_per_s: tuple[tuple[str, float], ...] = ()
    invocation_floors_ms: tuple[tuple[str, float], ...] = ()  # ("cube", ...), ("vector", ...)
    nominal_clock_hz: float = 0.0
    hbm_burst_granule_bytes: int = 128
    simt_ub_carveout_bytes: int = 0
    native_matrix_dtypes: frozenset[str] = frozenset()
    compute_peak_aliases: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PrimitiveTableBinding:
    """Verified primitive table binding with O(log N) frozen lookup & calibrated surfaces."""

    mode: Literal["bundled", "sealed_overlay", "disabled"]
    sku_id: str
    manifest_sha256: str
    verified_member_hashes: tuple[tuple[str, str], ...]
    bands: tuple[tuple[str, float], ...]
    gather_cold_surface: tuple[GatherColdSurfacePoint, ...] = ()
    dispatch_envelope: DispatchEnvelopeSpec | None = None
    strided_cold_surface: tuple[StridedColdSurfacePoint, ...] = ()

    def lookup_band(self, key: PrimitiveBandKey) -> float | None:
        if self.mode == "disabled" or not self.bands:
            return None
        target = key.canonical_key
        idx = bisect_left(self.bands, (target, -float("inf")))
        if idx < len(self.bands) and self.bands[idx][0] == target:
            val = self.bands[idx][1]
            return val if isfinite(val) and val > 0.0 else None
        return None

    def gather_cold_bw(self, row_bytes: int | float, *, scatter: bool = True) -> float | None:
        if self.mode == "disabled" or not self.gather_cold_surface:
            return None
        target = float(row_bytes)
        if not isfinite(target) or target <= 0.0:
            raise ValueError(f"gather_cold_bw_row_bytes_invalid:{row_bytes!r}")
        pick = (
            (lambda pt: pt.random_scatter_rw_bps)
            if scatter
            else (lambda pt: pt.sequential_rw_bps)
        )
        pts = tuple(point for point in self.gather_cold_surface if pick(point) > 0.0)
        if not pts:
            return None
        if target <= pts[0].row_bytes:
            return pick(pts[0])
        if target >= pts[-1].row_bytes:
            return pick(pts[-1])
        for p0, p1 in zip(pts, pts[1:], strict=False):
            if target == p0.row_bytes:
                return pick(p0)
            if target == p1.row_bytes:
                return pick(p1)
            if p0.row_bytes < target < p1.row_bytes:
                frac = (log2(target) - log2(p0.row_bytes)) / (
                    log2(p1.row_bytes) - log2(p0.row_bytes)
                )
                return pick(p0) + (pick(p1) - pick(p0)) * frac
        return pick(pts[-1])


FabricTier = Literal[
    "d2d_intra_package",    # Tier 1: A3 dual-die SIO (270 peak / 126.7 P2P / 107.9 2-die AR)
    "d2d_intra_4p",         # Tier 2a: 4P subgroup (A3 4P / A5 Server 4P / A5 PCIe quad)
    "d2d_intra_8p",         # Tier 2b: 8P subgroup (A3 8P / A5 Server 8P / A5 PCIe octa)
    "d2d_intra_node",       # Tier 2c: Intra-node HCCS / Direct-Mesh / UB-Direct / PCIe-16P
    "d2d_superpod",         # Tier 3: SuperPoD optical HCCS (A3 768-die) / UB (A5 8192-die)
    "d2d_inter_node",       # Tier 4: Inter-node RoCE (25/50/200 GB/s)
    "d2d_inter_pod",        # Tier 5: Inter-pod RoCE/Optical (A3 25 GB/s / A5 100 GB/s)
    "host_h2d",             # Tier 6a: Host->Device PCIe-UVA / DMA (Engram / KV offload)
    "host_d2h",             # Tier 6b: Device->Host PCIe-UVA / DMA
]

LinkSemantics = Literal["direct", "per_pair", "per_port", "shared"]
BwProvenance = Literal["declared_nominal", "calibrated_p18", "live_hccl_fit", "caller_override"]

@dataclass(frozen=True, slots=True)
class FabricTierSpec:
    """Single canonical representation of one physical interconnect tier (ZERO double-discounting)."""

    tier: FabricTier
    scope: Literal["package", "node", "cross_node", "host"]
    protocol: str                       # "SIO", "HCCS", "HCCS_SW", "HCCS_OPTICAL_SUPERPOD", "UB", "UB_SUPERPOD", "ROCE", "PCIE_GEN5"
    semantics: LinkSemantics
    physical_peak_gbps: float           # Un-derated wire peak (used ONLY for Law 1 L* physical lower bound!)
    service_bw_gbps: float              # Effective single-link/port service rate (<= physical_peak_gbps; derated ONCE!)
    latency_us: float                   # Per-hop wire/switch propagation alpha
    switch_hops: int = 0
    switch_hop_latency_us: float = 0.0
    switch_capacity_gbps: float | None = None
    rails: int = 1
    domain_max_ranks: int = 1           # Max ranks sharing one domain (2 pkg, 8/16/64 node, 768/8192 pod)
    node_rc_ceiling_gbps: float | None = None  # Host PCIe root-complex ceiling (Tier 6 ONLY; never pre-divided!)
    bw_provenance: BwProvenance = "declared_nominal"
    usable_for_override: bool = True

    def __post_init__(self) -> None:
        if any(not isfinite(bw) or bw <= 0 for bw in (self.service_bw_gbps, self.physical_peak_gbps)):
            raise ValueError(f"fabric_tier_bw_nonpositive:{self.tier}")
        if self.service_bw_gbps > self.physical_peak_gbps * (1.0 + 1e-9):
            raise ValueError(
                f"fabric_tier_service_exceeds_physical_peak:{self.tier}:"
                f"{self.service_bw_gbps}>{self.physical_peak_gbps}"
            )

    def aggregate_physical_peak_gbps(self, group_size: int) -> float:
        """Exact per-rank physical ceiling (GB/s) for a collective of `group_size` ranks."""
        w = max(2, int(group_size))
        if self.semantics == "per_pair":
            cap = self.physical_peak_gbps * float(w - 1) * float(self.rails)
        elif self.semantics == "shared":
            cap = (self.physical_peak_gbps / float(w)) * float(self.rails)
        else:  # "per_port" or "direct"
            cap = self.physical_peak_gbps * float(self.rails)
        if self.switch_capacity_gbps is not None:
            cap = min(cap, self.switch_capacity_gbps)
        return cap


@dataclass(frozen=True, slots=True)
class CommFabricTopology:
    """Domain-indexed interconnect model attached to ResolvedHardwareEnv."""

    dies_per_package: int
    ranks_per_node: int                 # Canonical physical node width (9381/9382 = 8, 9362/9392 = 16, A2 = 8, A5 Pod = 64)
    superpod_size: int | None
    tiers: tuple[FabricTierSpec, ...]   # Sorted, unique by tier name

    def __post_init__(self) -> None:
        if len({item.tier for item in self.tiers}) != len(self.tiers):
            raise ValueError("duplicate_comm_fabric_tiers")

    def tier(self, name: FabricTier) -> FabricTierSpec | None:
        for item in self.tiers:
            if item.tier == name:
                return item
        return None

    def resolve_tier_for_group(
        self, group_size: int, *, spans_packages: bool, spans_nodes: bool, spans_pods: bool,
    ) -> FabricTierSpec:
        """Deterministic tier selection: package -> 4P/8P/node -> superpod -> inter_node -> inter_pod."""
        if not spans_packages and self.dies_per_package > 1 and (t := self.tier("d2d_intra_package")):
            return t
        if not spans_nodes:
            if group_size <= 4 and (t := self.tier("d2d_intra_4p")):
                return t
            if group_size <= 8 and (t := self.tier("d2d_intra_8p")):
                return t
            if (t := self.tier("d2d_intra_node")):
                return t
        if not spans_pods and self.superpod_size and (t := self.tier("d2d_superpod")):
            return t
        if spans_pods and (t := self.tier("d2d_inter_pod")):
            return t
        if (t := self.tier("d2d_inter_node")):
            return t
        raise ValueError(f"comm_fabric_tier_missing:w={group_size}:nodes={spans_nodes}:pods={spans_pods}")

    def host_channel_service_gbps(self, direction: Literal["h2d", "d2h"], active_ranks_on_node: int = 1) -> float:
        """PCIe-UVA / DMA ceiling: solo endpoint bounded by shared RC ceiling divided by ACTIVE ranks only."""
        spec = self.tier("host_h2d" if direction == "h2d" else "host_d2h")
        if spec is None:
            raise ValueError(f"host_channel_undeclared:{direction}")
        if spec.node_rc_ceiling_gbps is None:
            return spec.service_bw_gbps
        return min(spec.service_bw_gbps, spec.node_rc_ceiling_gbps / float(max(1, active_ranks_on_node)))


@dataclass(frozen=True, slots=True)
class LinkCalibrationOverlay:
    fabric_tier: str
    bw_gbps: float
    latency_us: float
    usable_for_link_override: bool
    provenance: Literal["base_profile", "live_hccl_fit"]
    physical_peak_gbps: float = 0.0
    semantics: LinkSemantics = "per_port"
    rails: int = 1
    switch_capacity_gbps: float | None = None

    @classmethod
    def from_fabric_tier(cls, spec: FabricTierSpec) -> "LinkCalibrationOverlay":
        return cls(
            spec.tier, spec.service_bw_gbps, spec.latency_us, spec.usable_for_override,
            "live_hccl_fit" if spec.bw_provenance == "live_hccl_fit" else "base_profile",
            spec.physical_peak_gbps, spec.semantics, spec.rails, spec.switch_capacity_gbps,
        )


HcclOpExpansionMode = Literal[
    "AIV",        # Vector-core collective execution (A2/A3 default; contends with AIV compute!)
    "AI_CPU",     # AICPU task-scheduler + SDMA execution
    "HOST",       # Host-orchestrated collective dispatch
    "SDMA",       # Pure SDMA copy-engine collective execution
    "CCU_MS",     # A5 dedicated CCU multi-stream one-shot/mesh (zero AIV contention)
    "CCU_SCHED",  # A5 dedicated CCU scheduled collective (A5 shipping default; zero AIV contention)
]

@dataclass(frozen=True, slots=True)
class AllocatorConfSemantics:
    """Parsed PYTORCH_NPU_ALLOC_CONF semantics governing Pillar 6 HBM fragmentation."""
    expandable_segments: bool = True
    max_split_size_mb: int | None = None
    garbage_collection_threshold: float | None = None

@dataclass(frozen=True, slots=True)
class RuntimeEnvSemantics:
    """Frozen, typed runtime environment physics contract (L0).

    Single source of truth parsed ONCE from launch scripts / CLI options / stack profiles
    by `resolve_runtime_env_semantics()` in L2 (`hub/hardware_env.py`), embedded on
    `ResolvedHardwareEnv.runtime_env`, and hashed into `env_sha256`.
    Tier-3 non-physics env vars are intentionally excluded from this physics record.
    """
    # --- CANN & Optional Provider Identity ---
    cann_version: CannVersionSpec                  # Normalized (e.g. 8.5, 9.0, 9.3, 26.2.rc1)
    installed_providers: frozenset[str] = frozenset({"cann_aclnn", "hccl_mc2", "torch_npu", "triton", "vllm_ascend_csrc"})
    # Optional wheels explicitly declared present: e.g. "cann_ops_transformer", "fla_npu", "catlass", "mindie_sd"

    # --- Pillar 4: HCCL Execution Engine & Interconnect Physics ---
    hccl_op_expansion_mode: HcclOpExpansionMode = "AIV"
    hccl_op_expansion_origin: Literal["env_explicit", "stack_policy", "arch_default"] = "arch_default"
    hccl_buffsize_mib: int = 512                    # Default 512 MiB (shipping) or 200 MiB (raw-eager); e.g. 1024 on live A3
    hccl_buffsize_ep_mib: int | None = None         # Optional EP-domain override (e.g. 2048 MiB); None -> inherits hccl_buffsize_mib
    hccl_intra_roce_enable: bool = False           # Forces intra-node RoCE override on A2/A3 (rejected on A5!)
    hccl_intra_pcie_enable: bool = False           # Forces intra-node PCIe P2P on A2/A3 (rejected on A5!)
    hccl_algo_overrides: tuple[tuple[str, str], ...] = ()  # Sorted ((collective, algo), ...) from HCCL_ALGO

    # --- Execution Launch / Host Dispatch Physics ---
    task_queue_level: Literal[0, 1, 2] = 2         # TASK_QUEUE_ENABLE: 0=sync, 1=async-1t, 2=async-2t

    # --- Pillar 6: HBM Allocator Physics ---
    allocator_conf: AllocatorConfSemantics = field(default_factory=AllocatorConfSemantics)

    pp_layer_partition: tuple[int, ...] | None = None  # VLLM_PP_LAYER_PARTITION (fixes H1-6-06!)

    def effective_buffsize_bytes(self, comm_axis: str) -> int:
        mib = self.hccl_buffsize_mib
        if comm_axis == "ep" and self.hccl_buffsize_ep_mib is not None:
            mib = self.hccl_buffsize_ep_mib
        return mib * 1024 * 1024


class PhysicalRateOverlay(Protocol):
    """Read-only rate and custody view of an admitted primitive envelope."""

    @property
    def envelope_sha256(self) -> str: ...
    @property
    def rates(self) -> tuple[tuple[str, float], ...]: ...
    @property
    def compute_peaks(self) -> tuple[tuple[str, float], ...]: ...
    @property
    def coverage_gaps(self) -> tuple[str, ...]: ...
    @property
    def hbm_read_bytes_per_s(self) -> float | None: ...
    @property
    def hbm_write_bytes_per_s(self) -> float | None: ...
    @property
    def hbm_rw_alpha(self) -> float | None: ...
    @property
    def l2_die_bytes_per_s(self) -> float | None: ...


class TileLangCalibrationBinding(Protocol):
    """Pure TileLang calibration methods exported to the template layer."""

    @property
    def envelope_sha256(self) -> str: ...
    @property
    def aclgraph_issue_us(self) -> float: ...
    @property
    def simd_usable_ub_bytes(self) -> int: ...
    @property
    def simt_usable_ub_bytes(self) -> int: ...
    def ub_ceiling_bytes(self, *, uses_simt: bool) -> int: ...
    def dispatch_floor_us(self, *, aclgraph_captured: bool = True, callee_alloc: bool = False) -> float: ...
    def cube_attainment(
        self, dtype: str, *, epilogue: str = "fixpipe", blockscaled: bool = False, hf32: bool = False,
    ) -> float: ...
    def dma_attainment(self, stages: int = 2, *, uses_simt: bool | None = None, rw_pattern: str = "rw11") -> float: ...
    def vector_gops_per_aiv(self, *, uses_simt: bool, op_kind: str | None = None) -> float: ...
    def vector_ops_per_s_per_aiv(self, *, uses_simt: bool, op_kind: str | None = None) -> float: ...
    def simt_vs_simd_ub_wall_warning(self, ub_live_bytes: int) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ResolvedHardwareEnv:
    canonical_sku: str
    soc_arch: Literal["A2", "A3", "A5"]
    die_count_per_node: int
    installed_hbm_bytes: int
    usable_hbm_ratio: float
    cube_peaks_tflops: tuple[tuple[str, float], ...]
    vector_peaks_tflops: tuple[tuple[str, float], ...]
    hbm_peak_gbps: float
    links: tuple[LinkCalibrationOverlay, ...]
    primitive_binding: PrimitiveTableBinding
    microarch: DieMicroarchSpec | None = None
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

    fabric: CommFabricTopology | None = None
    runtime_env: RuntimeEnvSemantics | None = None
    calibration_receipt: CalibrationReceipt | None = None
    observed_clock: ObservedClockSpec | None = None
    rate_overlay: PhysicalRateOverlay | None = None
    tilelang_calibration: TileLangCalibrationBinding | None = field(default=None, hash=False)

    @property
    def cube_peak_aliases(self) -> tuple[tuple[str, str], ...]:
        return self.microarch.compute_peak_aliases if self.microarch is not None else ()

    def native_cube_peak_tflops(self, dtype: str) -> float:
        key = dtype.strip().lower().replace("-", "_")
        mode = dict(self.cube_peak_aliases).get(key, key)
        native = self.microarch.native_matrix_dtypes if self.microarch is not None else frozenset()
        peak = dict(self.cube_peaks_tflops).get(mode)
        if (native and mode not in native) or peak is None:
            raise ValueError(f"native_compute_mode_unsupported:matrix:{dtype}")
        return peak

    def primitive_band(
        self,
        primitive_id: PrimitiveId,
        metric: str,
        *,
        mode: str | None = None,
        stat: BandStat = "p50",
    ) -> float | None:
        return self.primitive_binding.lookup_band(
            PrimitiveBandKey(primitive_id=primitive_id, metric=metric, mode=mode, stat=stat)
        )

    def gather_cold_bw(self, row_bytes: int | float, *, scatter: bool = True) -> float | None:
        return self.primitive_binding.gather_cold_bw(row_bytes, scatter=scatter)

    @property
    def dispatch_envelope(self) -> DispatchEnvelopeSpec | None:
        return self.primitive_binding.dispatch_envelope

    @property
    def l2_service_bytes_per_s(self) -> float:
        hardware = dict(self.microarch.pipe_rates_per_s).get("l2", 0.0) if self.microarch else 0.0
        return hardware or self.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s") or 0.0

    @property
    def env_sha256(self) -> str:
        return cached_canonical_sha256(self)


@dataclass(frozen=True, slots=True)
class ResolvedAbiCapability:
    implementation_id: str
    aclnn_symbol: str
    abi_available: bool
    fallback_reason: str | None
    launch_path: Literal[
        "aclnn", "catlass", "triton", "fla_npu", "hccl", "shmem", "megamoe", "torch_composite",
        "ascendc", "tilelang", "third_party_wheel",
    ]
    binding_origin: Literal["caller", "stack_policy", "auto_default"]
    comm_quant_mode: int | None
    fused_mc2_mode: int = 0
    mc2_comm_alg: str = "default"
    upstream_source_ref: str = ""
    active_feature_flags: frozenset[str] = frozenset()
    abi_id: str = ""
    abi_verification_basis: Literal[
        "verified_shipping", "range_inferred_shipping", "proposed_pr", "caller_unverified", "composite_fallback"
    ] = "composite_fallback"
    hccl_expansion_mode: HcclOpExpansionMode | None = None
    device_kernel_expansion: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CacheStorageBinding:
    """Resolved storage formats and residency for a checkpoint's cache planes."""
    main_kv_dtype: str
    prefill_kv_handoff_dtype: str | None
    index_cache_dtype: str | None
    mamba_ssm_state_dtype: str
    mamba_conv_state_dtype: str
    gdn_prefill_checkpoint_enabled: bool
    kv_layout: Literal[
        "ND",
        "NZ",
        "PA_BSND",
        "PA_BBND",
        "PACKED_LATENT",
        "TURBOQUANT_V4",
        "TURBOQUANT_SFA",
        "C8_MXFP",
    ]
    fa_quant_mode: Literal[
        "none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"
    ]


    kv_block_size_tokens: int = 128
    index_scale_dtype: str | None = None
    fa_quant_layer_indices: tuple[int, ...] = ()
    packed_row_bytes_override: int = 0
    kpool_tail_rows: int = 0
    static_kv_scale_bytes_per_layer: int = 0
    kvpp_layer_owner_rank: tuple[int, ...] = ()
    kvpp_scratch_slots_per_rank: int = 0
    engram_residency: Literal["none", "hbm", "host_uva", "host_pinned"] = "none"


@dataclass(frozen=True, slots=True)
class PostLoadWeightABI:
    """Separates checkpoint source format from post-load device storage & auxiliary scales
    (closes H1-5-07/08/09/10/11/12 + live A2/A3 FRACTAL_NZ padding).
    """

    role: str                                # e.g. "attn.qkv", "routed_expert", "lm_head", "engram_table"
    source_format: str                       # e.g. "fp8_block128", "w4a8_modelslim", "w8a8_dynamic", "bf16"
    resident_format: str                     # post-load format: "mxfp8", "mxfp4", "int8", "int4_pack", "bf16"
    storage_format: Literal["ND", "FRACTAL_NZ", "INT4PACK"]
    nz_m_align: int = 1                      # 16 when FRACTAL_NZ, 1 when ND
    nz_k_align: int = 1                      # C0: 64(4b), 32(1B), 16(2B), 8(4B) when FRACTAL_NZ, else 1
    aux_bytes_per_out_channel: int = 0       # W4A8=16 (8B INT64 scale + 4B offset + 4B bias); W8A8_dyn_lin=8; W8A8_static=14
    aux_bytes_per_in_channel: int = 0        # W8A8_static=6
    aux_bytes_fixed_per_tensor: int = 0      # W8A8_static=3
    scale_group_size: int = 0                # 32 for A5 E8M0 MXFP, 128 for group-wise W4A8/FP8
    scale_elem_bytes: int = 0                # 1 for E8M0, 2 for FP16, 4 for FP32
    scale_pair_padded: bool = False          # True for A5 MX E8M0 (rounds odd K/32 up to even: H1-5-12)
    pdmix_mode: Literal["none", "static_decode_consumer", "dynamic"] = "none"  # H1-5-09: role-based only!
    host_offloaded: bool = False             # True for Engram cpu_offload=True tables

    def physical_matrix_bytes(self, rows: int, cols: int, elem_bits: int) -> tuple[int, int, int]:
        """Return exact (logical_payload_bytes, nz_pad_bytes, aux_scale_bytes)."""
        logical_payload = (rows * cols * elem_bits + 7) // 8
        pad_rows = ((rows + self.nz_m_align - 1) // self.nz_m_align) * self.nz_m_align
        pad_cols = ((cols + self.nz_k_align - 1) // self.nz_k_align) * self.nz_k_align
        physical_payload = (pad_rows * pad_cols * elem_bits + 7) // 8
        nz_pad = max(0, physical_payload - logical_payload)
        aux = (
            rows * self.aux_bytes_per_out_channel
            + cols * self.aux_bytes_per_in_channel
            + self.aux_bytes_fixed_per_tensor
        )
        if self.scale_group_size > 0 and self.scale_elem_bytes > 0:
            groups = (cols + self.scale_group_size - 1) // self.scale_group_size
            if self.scale_pair_padded and (groups % 2 == 1):
                groups += 1
            aux += rows * groups * self.scale_elem_bytes
        return logical_payload, nz_pad, aux


@dataclass(frozen=True, slots=True)
class LayerQuantBinding:
    layer_idx: int
    attn_qkv_weight: str
    attn_o_weight: str
    ffn_routed_weight: str
    ffn_shared_weight: str
    activation_dtype: str
    quant_origin: Literal["curated_checkpoint", "hf_config", "runtime_override", "stack_default"]
    post_load_weight_abi: PostLoadWeightABI | None = None


@dataclass(frozen=True, slots=True)
class ResolvedWeightQuant:
    model_id: str
    curated_checkpoint_id: str | None
    layer_bindings: tuple[LayerQuantBinding, ...]
    post_load_weight_abi: PostLoadWeightABI | None = None

    @property
    def weight_quant_sha256(self) -> str:
        return canonical_sha256(self)


@dataclass(frozen=True, slots=True)
class ResolvedCheckpointQuant:
    model_id: str
    curated_checkpoint_id: str | None
    layer_bindings: tuple[LayerQuantBinding, ...]
    cache_state_abi: CacheStorageBinding
    post_load_weight_abi: PostLoadWeightABI | None = None

    @property
    def quant_sha256(self) -> str:
        return canonical_sha256(self)
