# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, TypeGuard, TypeVar, cast

from .capture_evidence import positive_clock_mhz
from .codec import _is_json_array, _is_json_object, load_json
from .digest import canonical_bytes, canonical_digest, canonical_sha256, verify_digest
from .errors import CodecError as CodecError

T = TypeVar("T")

ONE_LAYER_PROBE_SUMMARY_SCHEMA = "mindie-sim.one-layer-probe-summary/1"


@dataclass(frozen=True, slots=True)
class PublicPacket:
    identity: str
    egress_field: str | None
    ingress_fields: tuple[str, ...]
    aliases: tuple[str, ...]
    max_bytes: int


MODEL_STRUCTURE = PublicPacket(
    "mindie-model-structure/1", "schema_version", ("schema_version",), (), 2 << 20
)
BENCH_PLAN = PublicPacket(
    "mindie-bench-plan/2",
    "schema",
    ("schema", "schema_version"),
    (),
    128 << 20,
)
_ARCHIVED_BENCH_PLAN = PublicPacket(
    "mindie-bench-subgraph-plan/1", "schema", ("schema", "schema_version"), (), 128 << 20
)
PROFILE_SUMMARY = PublicPacket(
    "mindie-profile-summary/1", "schema_version", ("schema_version",), (), 64 << 10
)
MEASURED_SUPPLY = PublicPacket(
    "mindie-profiler-measured-supply/1",
    "schema_version",
    ("schema_version", "schema"),
    ("measured-supply/1",),
    32 << 10,
)
SIM_CASE = PublicPacket("export-sim-case", None, (), (), 30_720)
BENCH_OBSERVATION = PublicPacket(
    "mindie-bench-observation/2", "schema", ("schema", "schema_version"), (), 512 << 20
)
FABRIC_PROFILE = PublicPacket(
    "mindie-calibrated-fabric-profile/3", "schema", ("schema", "schema_version"), (), 64 << 10
)
BENCH_BUILDERS = PublicPacket(
    "mindie-bench-builders/1", "schema", ("schema", "schema_version"), (), 256 << 10
)
PUBLIC_PACKETS = (
    MODEL_STRUCTURE,
    BENCH_PLAN,
    PROFILE_SUMMARY,
    MEASURED_SUPPLY,
    SIM_CASE,
    BENCH_OBSERVATION,
    FABRIC_PROFILE,
    BENCH_BUILDERS,
)

SIM_KEYS = frozenset({"hardware", "model", "parallelism", "workload", "runtime"})
BLIND_FORBIDDEN = frozenset(
    {
        "reference_eval",
        "reference_metrics",
        "sim_reference",
        "expected_latency",
        "latency",
        "latency_us",
        "p50",
        "p90",
        "p50_ns",
        "p90_ns",
        "duration_ns",
        "samples_ns",
        "mfu",
        "mbu",
        "step_share_ratio",
        "relative_error_pct",
    }
)


_BLIND_PLAN_FIELDS = frozenset(
    {
        "schema",
        "schema_version",
        "plan_id",
        "plan_sha256",
        "cases",
        "sku",
        "soc_arch",
        "plan_kind",
        "world_size",
        "stage",
        "cache_partition",
        "timing_protocol",
        "execution_modes",
    }
)
_BLIND_CASE_FIELDS = frozenset(
    {
        "case_id",
        "acquisition_uid",
        "acquisition",
        "canonical_key",
        "canonical_key_digest",
        "boundary",
        "capture_mode",
        "clock_operator",
        "edges",
        "kind",
        "level",
        "nodes",
        "phase",
        "residency",
        "split",
        "stage",
        "timed_boundary",
        "work_bytes",
        "work_flops",
        "placement",
        "declared_resident_hbm_bytes",
        "work_hbm_bytes",
        "work_link_payload_bytes",
    }
)
_BLIND_FREE_FIELDS = frozenset(
    {
        "metadata",
        "reverse_index",
        "reference",
        "results",
        "result_path",
        "result_file",
        "scores",
        "score_path",
        "score_file",
        "runtime_clock_mhz",
        "live_clock_mhz",
        "timing_share",
    }
)


def _blind_fields(row: dict[str, object]) -> None:
    if row.keys() - _BLIND_PLAN_FIELDS:
        raise CodecError("$", "blind_plan_fields")
    for case in _objects(_required(row, "cases", list, nonempty=True), "cases"):
        if any(name not in _BLIND_CASE_FIELDS for name, _ in case.fields):
            raise CodecError("$.cases", "blind_case_fields")
    _reject_blind_carriers(row, "$")


def _reject_blind_carriers(value: object, path: str) -> None:
    if _is_json_object(value):
        for name, child in value.items():
            if name.lower() in _BLIND_FREE_FIELDS:
                raise CodecError(f"{path}.{name}", "blind_unapproved_carrier")
            _reject_blind_carriers(child, f"{path}.{name}")
    elif _is_json_array(value):
        for index, child in enumerate(value):
            _reject_blind_carriers(child, f"{path}[{index}]")


def reject_prediction_fields(value: object, path: str) -> None:
    if _is_json_array(value):
        for i, item in enumerate(value):
            reject_prediction_fields(item, f"{path}[{i}]")
    if _is_json_object(value):
        for name, item in value.items():
            low = name.lower()
            if low in BLIND_FORBIDDEN or low.startswith(("predicted_", "measured_", "observed_")):
                raise CodecError(f"{path}.{name}", "blind_prediction_field")
            reject_prediction_fields(item, f"{path}.{name}")


def verify_public_plan(row: dict[str, object], *, required: bool) -> None:
    if "plan_sha256" not in row and not required:
        return
    seal = row.get("plan_sha256")
    body = {name: value for name, value in row.items() if name != "plan_sha256"}
    observed = canonical_sha256(body)
    if type(seal) is not str or not verify_digest(seal, observed):
        raise CodecError("$.plan_sha256", "public_plan_seal_mismatch")


def _reject_internal_tags(value: object) -> None:
    if _is_json_object(value):
        if {"__schema__", "__type__"} & value.keys():
            raise CodecError("$", "internal_tag_in_public_wire")
        for child in value.values():
            _reject_internal_tags(child)
    elif _is_json_array(value):
        for child in value:
            _reject_internal_tags(child)


def envelope(packet: PublicPacket, raw: object, *, writing: bool, blind: bool) -> str:
    if not _is_json_object(raw):
        raise CodecError("$", "public_object_required")
    _reject_internal_tags(raw)
    if packet is SIM_CASE:
        if raw.keys() != SIM_KEYS or any(
            type(value) is not dict or not value for value in raw.values()
        ):
            raise CodecError("$", "five_key_case")
        return packet.identity
    labels = tuple(raw[k] for k in packet.ingress_fields if k in raw)
    if not labels or type(labels[0]) is not str or any(x != labels[0] for x in labels):
        raise CodecError("$", "ambiguous_public_schema")
    version = labels[0]
    if writing and (
        packet.egress_field not in raw or version != packet.identity or len(labels) != 1
    ):
        raise CodecError("$", "public_egress_schema")
    if version not in (packet.identity, *packet.aliases):
        raise CodecError("$", "unknown_public_schema")
    if packet is BENCH_PLAN:
        verify_public_plan(raw, required=writing or blind)
        if blind or writing:
            reject_prediction_fields(raw, "$")
        if blind:
            _blind_fields(raw)
    if packet in (BENCH_OBSERVATION, MEASURED_SUPPLY) and raw.get("simulated") is True:
        raise CodecError("$.simulated", "simulated_clock_domain_forbidden")
    return version


@dataclass(frozen=True, slots=True)
class PublicAdapter(Generic[T]):
    packet: PublicPacket
    from_public: Callable[[str, dict[str, object]], T]
    to_public: Callable[[T], dict[str, object]]

    def read(self, data: bytes, *, blind: bool = False) -> T:
        row = load_json(data, max_bytes=self.packet.max_bytes)
        version = envelope(self.packet, row, writing=False, blind=blind)
        assert _is_json_object(row)
        return self.from_public(version, row)

    def write(self, value: T) -> bytes:
        row = self.to_public(value)
        envelope(self.packet, row, writing=True, blind=False)
        data = canonical_bytes(row)
        if len(data) > self.packet.max_bytes:
            raise CodecError("$", "wire_size")
        return data


BENCH_ENV_STATIC_KEYS: tuple[str, ...] = (
    "sku",
    "soc_arch",
    "hw_geometry",
    "driver_version",
    "cann_version",
    "cann_innerversion",
    "cann_packages",
    "torch_version",
    "torch_npu_version",
    "va_commit",
    "triton_version",
    "custom_op_libs",
    "profiler_version",
    "timing_protocol_id",
    "cache_partition",
)

CANONICAL_KERNEL_KEY_FIELDS: tuple[str, ...] = (
    "sig_version",
    "kind",
    "sku",
    "soc_arch",
    "abi_backend",
    "upstream_abi",
    "bench_builder",
    "canonical_shapes",
    "strides",
    "storage_offsets",
    "dtypes",
    "layouts",
    "kv_allocator_block_size",
    "kv_kernel_block_size",
    "cp_kv_cache_interleave_size",
    "page_geometry",
    "per_expert_token_counts",
    "per_rank_token_counts",
    "capture_mode",
    "aclgraph_padded_bucket",
    "workspace_policy",
    "stream_dependencies",
    "residency",
    "quant_meta",
    "op_attrs",
    "ordered_rank_placement",
    "link_tiers",
    "collective_algorithm",
    "split_sizes",
    "timed_nodes",
    "edges",
)


@dataclass(frozen=True, slots=True)
class WireObject:
    fields: tuple[tuple[str, WireValue], ...]

    def project(self) -> dict[str, object]:
        return {name: _project(value) for name, value in self.fields}


WireValue = WireObject | tuple["WireValue", ...] | str | int | float | bool | None


def _freeze(value: object) -> WireValue:
    if _is_json_object(value):
        return _freeze_object(value)
    if _is_json_array(value):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise CodecError("$", "unsupported_wire_value")


def _freeze_object(value: Mapping[str, object]) -> WireObject:
    return WireObject(tuple((name, _freeze(item)) for name, item in value.items()))


def _project(value: WireValue) -> object:
    if type(value) is WireObject:
        return value.project()
    if type(value) is tuple:
        return [_project(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ModelStructure:
    model: str | WireObject
    nodes: tuple[WireObject, ...]
    execution: WireObject | None
    subgraphs: tuple[WireObject, ...]
    document: WireObject


@dataclass(frozen=True, slots=True)
class PlanCase:
    case_id: str
    acquisition_uid: str | None
    canonical_key_digest: str
    ordered_ranks: tuple[int, ...] | None
    nodes: tuple[WireObject, ...]


@dataclass(frozen=True, slots=True)
class PublicBenchPlan:
    plan_id: str
    cases: tuple[PlanCase, ...]
    source_schema: str
    document: WireObject


@dataclass(frozen=True, slots=True)
class ProfileSummary:
    windows: tuple[WireObject, ...]
    source_identity: WireObject | None
    hotspots: tuple[WireObject, ...]
    document: WireObject
    observed_aicore_freq_mhz: float | None = None
    capture_mode: str | None = None


@dataclass(frozen=True, slots=True)
class MeasuredSupply:
    status: str | None
    rate_flops_per_s: float | None
    source_sha256: str | None
    document: WireObject


@dataclass(frozen=True, slots=True)
class SimCase:
    hardware: WireObject
    model: WireObject
    parallelism: WireObject
    workload: WireObject
    runtime: WireObject


@dataclass(frozen=True, slots=True)
class BenchObservation:
    env_fingerprint_id: str | None
    canonical_key_digest: str | None
    acquisition_uid: str | None
    document: WireObject
    aic_metrics: str | None = None


@dataclass(frozen=True, slots=True)
class ObservationIndex:
    environments: WireObject
    canonical_keys: WireObject
    sha256: str

    def __post_init__(self) -> None:
        expected = _observation_index_digest(self.environments, self.canonical_keys)
        if not verify_digest(self.sha256, expected):
            raise CodecError("$.observation_index.sha256", "seal_mismatch")


def _observation_index_digest(environments: WireObject, canonical_keys: WireObject) -> str:
    return canonical_digest(
        "bench-observation-index/1", [environments.project(), canonical_keys.project()]
    )


def seal_observation_index(
    environments: tuple[dict[str, object], ...], keys: tuple[dict[str, object], ...]
) -> ObservationIndex:
    indexed_envs = {}
    for environment in environments:
        identity = _required(environment, "env_fingerprint_id", str, nonempty=True)
        if not set(BENCH_ENV_STATIC_KEYS) <= environment.keys():
            raise CodecError("$.observation_index.environments", "env_static_fields")
        static = {name: environment[name] for name in BENCH_ENV_STATIC_KEYS}
        if identity.rsplit("-", 1)[-1] != canonical_sha256(static)[:16]:
            raise CodecError("$.observation_index.environments", "env_digest_mismatch")
        if identity in indexed_envs:
            raise CodecError("$.observation_index.environments", "duplicate_environment")
        indexed_envs[identity] = environment
    indexed_keys = {_public_key_digest(key): key for key in keys}
    if len(indexed_keys) != len(keys):
        raise CodecError("$.observation_index.canonical_keys", "duplicate_canonical_key")
    env_records, key_records = _freeze_object(indexed_envs), _freeze_object(indexed_keys)
    return ObservationIndex(
        env_records, key_records, _observation_index_digest(env_records, key_records)
    )


@dataclass(frozen=True, slots=True)
class FabricProfile:
    topology_label: str | None
    status: str | None
    tiers: WireObject | None
    document: WireObject


@dataclass(frozen=True, slots=True)
class BenchBuilders:
    builder_ids: tuple[str, ...]
    builders: tuple[WireObject, ...]
    document: WireObject


def _is_exact_type(value: object, kind: type[T]) -> TypeGuard[T]:
    return type(value) is kind


def _required(row: dict[str, object], name: str, kind: type[T], *, nonempty: bool = False) -> T:
    value = row.get(name)
    if not _is_exact_type(value, kind) or nonempty and not value:
        raise CodecError(f"$.{name}", f"public_{kind.__name__}_required")
    return value


def _objects(items: object, name: str) -> tuple[WireObject, ...]:
    if not _is_object_list(items):
        raise CodecError(f"$.{name}", "public_object_list_required")
    return tuple(_freeze_object(item) for item in items)


def _is_object_list(value: object) -> TypeGuard[list[dict[str, object]]]:
    return _is_json_array(value) and all(_is_json_object(item) for item in value)


def _optional_object(row: dict[str, object], name: str) -> WireObject | None:
    value = row.get(name)
    if value is None:
        return None
    if not _is_json_object(value):
        raise CodecError(f"$.{name}", "public_object_required")
    return _freeze_object(value)


def _canonical_document(packet: PublicPacket, row: dict[str, object]) -> WireObject:
    members = {key: value for key, value in row.items() if key not in packet.ingress_fields}
    assert packet.egress_field is not None
    return _freeze_object({packet.egress_field: packet.identity, **members})


def _structure_from_public(_version: str, row: dict[str, object]) -> ModelStructure:
    model = row.get("model")
    if (type(model) is not str and type(model) is not dict) or not model:
        raise CodecError("$.model", "structure_model_required")
    for legacy in ("layers", "cohorts"):
        if legacy in row:
            raise CodecError(f"$.{legacy}", "structure_legacy_carrier_requires_migration")
    raw_nodes = _required(row, "nodes", list, nonempty=True)
    reject_prediction_fields(raw_nodes, "$.nodes")
    return ModelStructure(
        model if isinstance(model, str) else _freeze_object(model),
        _objects(raw_nodes, "nodes"),
        _optional_object(row, "execution"),
        _objects(row.get("subgraphs", []), "subgraphs"),
        _canonical_document(MODEL_STRUCTURE, row),
    )


def migrate_legacy_model_structure(data: bytes) -> ModelStructure:
    """Translate an exclusively layers/cohorts document into the canonical carrier."""
    row = load_json(data, max_bytes=MODEL_STRUCTURE.max_bytes)
    version = envelope(MODEL_STRUCTURE, row, writing=False, blind=False)
    assert _is_json_object(row)
    for canonical in ("nodes", "subgraphs"):
        if canonical in row:
            raise CodecError(f"$.{canonical}", "structure_legacy_carrier_required")
    row["nodes"] = _required(row, "layers", list, nonempty=True)
    del row["layers"]
    if "cohorts" in row:
        row["subgraphs"] = row.pop("cohorts")
    return _structure_from_public(version, row)


def read_archived_bench_plan(data: bytes) -> WireObject:
    """Read a v1 packet for inspection without constructing executable plan cases."""
    row = load_json(data, max_bytes=_ARCHIVED_BENCH_PLAN.max_bytes)
    envelope(_ARCHIVED_BENCH_PLAN, row, writing=False, blind=False)
    assert _is_json_object(row)
    verify_public_plan(row, required=False)
    return _freeze_object(row)


def _require_canonical_key(key: object, path: str) -> dict[str, object]:
    if not _is_json_object(key) or key.keys() != frozenset(CANONICAL_KERNEL_KEY_FIELDS):
        raise CodecError(path, "canonical_key_fields")
    return key


def _public_key_digest(key: object, path: str = "$.canonical_key") -> str:
    _require_canonical_key(key, path)
    return canonical_sha256(key)[:16]


def _verify_node_key(
    node: dict[str, object], key: dict[str, object], *, node_path: str, key_path: str,
) -> None:
    for name in ("dtypes", "layouts", "canonical_shapes"):
        if type(key[name]) is not dict:
            raise CodecError(f"{key_path}.{name}", "public_dict_required")
    for name in ("bench_builder", "upstream_abi", "abi_backend"):
        if type(key[name]) is not str:
            raise CodecError(f"{key_path}.{name}", "public_str_required")
    dtypes, layouts = key["dtypes"], key["layouts"]
    assert _is_json_object(dtypes) and _is_json_object(layouts)
    for field, expected in (
        ("builder", key["bench_builder"]),
        ("upstream_abi", key["upstream_abi"]),
        ("abi_backend", key["abi_backend"]),
        ("dtype", dtypes.get("input")),
        ("layout", layouts.get("input")),
        ("shape", key["canonical_shapes"]),
        ("kv_dtype", dtypes.get("cache")),
        ("cache_layout", layouts.get("cache")),
        ("kv_kernel_block_size", key["kv_kernel_block_size"]),
        ("page_geometry", key["page_geometry"]),
    ):
        if node.get(field) is not None and node[field] != expected:
            raise CodecError(f"{node_path}.{field}", "effective_key_mismatch")
    for field, expected_fields in (("dtypes", dtypes), ("layouts", layouts)):
        if field not in node:
            continue
        actual_fields = node[field]
        if not _is_json_object(actual_fields):
            raise CodecError(f"{node_path}.{field}", "public_dict_required")
        if any(
            name not in expected_fields or expected_fields[name] != value
            for name, value in actual_fields.items()
        ):
            raise CodecError(f"{node_path}.{field}", "effective_key_mismatch")


def _plan_case(case: dict[str, object], *, index: int) -> PlanCase:
    path = f"$.cases[{index}]"
    nodes = case.get("nodes")
    if not _is_object_list(nodes) or not nodes:
        raise CodecError(f"{path}.nodes", "public_nonempty_object_list_required")
    key_path = f"{path}.canonical_key"
    key = _require_canonical_key(case.get("canonical_key"), key_path)
    digest = canonical_sha256(key)[:16]
    if case.get("canonical_key_digest", digest) != digest:
        raise CodecError(f"{path}.canonical_key_digest", "canonical_key_digest_mismatch")
    case_id = case.get("case_id", f"k2-{digest}")
    if not isinstance(case_id, str):
        raise CodecError("$.case_id", "public_str_required")
    if case_id.startswith("k2-") and case_id != f"k2-{digest}":
        raise CodecError("$.case_id", "canonical_key_digest_mismatch")
    if len(nodes) == 1:
        _verify_node_key(nodes[0], key, node_path=f"{path}.nodes[0]", key_path=key_path)
    timed_nodes = key["timed_nodes"]
    timed_path = f"{key_path}.timed_nodes"
    if len(nodes) > 1 or timed_nodes is not None:
        if not _is_json_array(timed_nodes):
            raise CodecError(timed_path, "public_object_list_required")
        if len(timed_nodes) != len(nodes):
            raise CodecError(timed_path, "timed_node_cardinality_mismatch")
        for i, (node, node_key) in enumerate(zip(nodes, timed_nodes, strict=True)):
            node_key_path = f"{timed_path}[{i}]"
            timed_key = _require_canonical_key(node_key, node_key_path)
            _verify_node_key(node, timed_key, node_path=f"{path}.nodes[{i}]", key_path=node_key_path)
    ranks = key["ordered_rank_placement"]
    if ranks is not None and (
        not _is_json_array(ranks) or any(type(rank) is not int or rank < 0 for rank in ranks)
    ):
        raise CodecError(f"{key_path}.ordered_rank_placement", "canonical_rank_list_required")
    acquisition_uid = case.get("acquisition_uid")
    if acquisition_uid is not None and type(acquisition_uid) is not str:
        raise CodecError(f"{path}.acquisition_uid", "public_str_required")
    return PlanCase(
        case_id, acquisition_uid, digest, None if ranks is None else tuple(cast(list[int], ranks)),
        tuple(_freeze_object(node) for node in nodes),
    )


def _canonical_plan_document(row: dict[str, object]) -> WireObject:
    if "schema_version" not in row:
        return _freeze_object(row)
    normalized = {
        name: value for name, value in row.items() if name not in ("schema_version", "plan_sha256")
    }
    normalized["schema"] = BENCH_PLAN.identity
    if "plan_sha256" in row:
        normalized["plan_sha256"] = canonical_sha256(normalized)
    return _freeze_object(normalized)


def _plan_from_public(version: str, row: dict[str, object]) -> PublicBenchPlan:
    cases: list[object] = _required(row, "cases", list, nonempty=True)
    if not _is_object_list(cases):
        raise CodecError("$.cases", "public_object_list_required")
    return PublicBenchPlan(
        _required(row, "plan_id", str, nonempty=True),
        tuple(_plan_case(case, index=index) for index, case in enumerate(cases)),
        version,
        _canonical_plan_document(row),
    )


def _has_window(row: dict[str, object]) -> bool:
    return any(
        row.get(key) is not None
        for key in (
            "step",
            "steps",
            "step_id",
            "step_ids",
            "step_window",
            "time_window",
            "time_windows",
            "window",
            "windows",
            "window_start_ns",
            "start_ns",
            "requested_boundary_ms",
            "time_range",
            "step_range",
            "selected_steps",
            "explicit_window",
        )
    )


def _profile_from_public(_version: str, row: dict[str, object]) -> ProfileSummary:
    windows = row.get("window_accounting")
    windows = [windows] if _is_json_object(windows) else windows
    typed = _objects(windows, "window_accounting")
    window_rows = cast(list[dict[str, object]], windows)
    scene = _optional_object(row, "scene")
    if scene is None and "scene" in row:
        raise CodecError("$.scene", "public_object_required")
    signature = cast(dict[str, object], row.get("input_signature", {}))
    sources = [signature, scene.project() if scene else {}, *window_rows]
    if any(source.get("implicit_full_scan") is True for source in sources):
        raise CodecError("$.window_accounting", "implicit_full_scan")
    if not any(_has_window(source) for source in sources):
        raise CodecError("$.window_accounting", "explicit_window_required")
    hotspots = _objects(row.get("top_hotspot_kernels"), "top_hotspot_kernels")
    frequency = row.get("observed_aicore_freq_mhz")
    frequency_path = "$.observed_aicore_freq_mhz"
    dvfs = row.get("dvfs")
    if frequency is None and isinstance(dvfs, dict) and cast(dict[str, object], dvfs).get("status") == "observed":
        frequency = cast(dict[str, object], dvfs).get("observed_aicore_freq_mhz")
        frequency_path = "$.dvfs.observed_aicore_freq_mhz"
    observed_mhz = positive_clock_mhz(frequency)
    if frequency is not None and observed_mhz is None:
        raise CodecError(frequency_path, "public_positive_finite_number_required")

    mode = row.get("capture_mode")
    mode_path = "$.capture_mode"
    if isinstance(mode, dict):
        mode = cast(dict[str, object], mode).get("canonical_mode")
        mode_path = "$.capture_mode.canonical_mode"
    if mode is not None and (not isinstance(mode, str) or not mode):
        raise CodecError(mode_path, "public_str_required")
    return ProfileSummary(
        typed,
        _optional_object(row, "source_identity"),
        hotspots,
        _canonical_document(PROFILE_SUMMARY, row),
        observed_aicore_freq_mhz=observed_mhz,
        capture_mode=mode,
    )


def _supply_from_public(_version: str, row: dict[str, object]) -> MeasuredSupply:
    status = row.get("status")
    rate = row.get("rate_flops_per_s")
    if status == "measured" and ((type(rate) is not int and type(rate) is not float) or rate <= 0):
        raise CodecError("$.rate_flops_per_s", "positive_issue_rate_required")
    if row.get("not_end_to_end_kernel_latency") is False or status not in (
        None,
        "measured",
        "not_applicable",
        "unknown",
    ):
        raise CodecError("$.status", "invalid_supply_domain")
    if status is None and not all(
        type(row.get(name)) in (list, dict) for name in ("pmu_supply_curves", "issue_rates")
    ):
        raise CodecError("$", "measured_supply_fields")
    source = _optional_object(row, "source")
    if source is None and "source" in row:
        raise CodecError("$.source", "public_object_required")
    source_fields = source.project() if source else {}
    digest = row.get("source_sha256") or source_fields.get("source_sha256") or source_fields.get("sha256")
    if digest is not None and (
        type(digest) is not str or digest == "0" * 64 or not verify_digest(digest, digest)
    ):
        raise CodecError("$.source_sha256", "invalid_source_digest")
    return MeasuredSupply(
        status,
        None if rate is None else float(cast(float | str | bytes, rate)),
        digest,
        _canonical_document(MEASURED_SUPPLY, row),
    )


def _sim_case_from_public(_version: str, row: dict[str, object]) -> SimCase:
    # The SIM_CASE envelope has verified that all five values are objects.
    objects = cast(dict[str, dict[str, object]], row)
    runtime = objects["runtime"]
    metadata: dict[str, object] = _required(runtime, "metadata", dict)
    provenance: dict[str, object] = _required(metadata, "profiler_provenance", dict)
    _required(provenance, "source_kind", str, nonempty=True)
    if provenance.get("no_forward_latency_leakage") is False:
        raise CodecError("$.runtime.metadata.profiler_provenance", "forward_latency_leakage")
    return SimCase(**{name: _freeze_object(objects[name]) for name in SIM_KEYS})


def _observation_from_public(_version: str, row: dict[str, object]) -> BenchObservation:
    env_id = row.get("env_fingerprint_id")
    digest = row.get("canonical_key_digest")
    acquisition = cast(str | None, row.get("acquisition_uid"))
    if row.get("kv_len_contract", "per_sequence") != "per_sequence":
        raise CodecError("$.kv_len_contract", "per_sequence_kv_required")
    embedded = row.get("canonical_key", row.get("canonical_kernel_key"))
    if embedded is not None and _public_key_digest(embedded) != digest and digest is not None:
        raise CodecError("$.canonical_key", "canonical_key_digest_mismatch")
    if env_id is not None:
        _required(row, "acquisition_uid", str, nonempty=True)
        _short_digest(digest, "canonical_key_digest")
        _short_digest(
            _required(row, "env_fingerprint_id", str).rsplit("-", 1)[-1], "env_fingerprint_id"
        )
    else:
        fingerprint = row.get("env_fingerprint")
        if not _is_json_object(fingerprint) or not set(BENCH_ENV_STATIC_KEYS) <= fingerprint.keys():
            raise CodecError("$.env_fingerprint", "env_static_fields")
    policy = cast(dict[str, object], row.get("campaign_policy", {}))
    if policy.get("overwrite_qualified") is True:
        raise CodecError("$.campaign_policy", "overwrite_qualified")
    aic_metrics = row.get("aic_metrics")
    if aic_metrics is not None and (type(aic_metrics) is not str or not aic_metrics):
        raise CodecError("$.aic_metrics", "public_str_required")
    return BenchObservation(
        cast(str | None, env_id), cast(str | None, digest), acquisition,
        _canonical_document(BENCH_OBSERVATION, row), aic_metrics=aic_metrics,
    )


def _short_digest(value: object, field: str) -> None:
    if (
        type(value) is not str
        or len(value) != 16
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise CodecError(f"$.{field}", "short_digest_required")


def _fabric_from_public(_version: str, row: dict[str, object]) -> FabricProfile:
    status = row.get("status")
    label = row.get("topology_label", row.get("topology_kind"))
    if not label and not row.get("topology"):
        raise CodecError("$.topology", "topology_required")
    if (
        row.get("inter_node_loopback") is True
        or cast(dict[str, object], row.get("holdout_metrics", {})).get("leakage_detected") is True
    ):
        raise CodecError("$.topology", "invalid_fabric_evidence")
    if status is not None:
        _required(row, "tiers", dict)
        if status not in ("calibrated", "partial"):
            raise CodecError("$.status", "invalid_fabric_status")
    return FabricProfile(
        cast(str | None, label), status,
        _optional_object(row, "tiers"), _canonical_document(FABRIC_PROFILE, row)
    )


def _builders_from_public(_version: str, row: dict[str, object]) -> BenchBuilders:
    builders = row.get("builders")
    if _is_json_object(builders) and builders:
        ids = tuple(builders)
        records = []
        for name, spec in builders.items():
            if (
                not _is_json_object(spec)
                or spec.get("builder_id") != name
                or not spec.get("backend_kind")
                or not spec.get("upstream_abi")
            ):
                raise CodecError(f"$.builders.{name}", "builder_binding_required")
            records.append(spec)
    elif (
        _is_json_array(builders)
        and builders
        and row.get("registry_schema") == "mindie-op-abi-registry/3"
    ):
        records = cast(list[dict[str, object]], builders)
        ids = tuple(_required(spec, "op_name", str, nonempty=True) for spec in records)
    else:
        raise CodecError("$.builders", "builder_catalog_required")
    if any(type(spec.get("supports_cold_ring")) is not bool for spec in records):
        raise CodecError("$.builders", "cold_ring_declaration_required")
    return BenchBuilders(
        ids, _objects(records, "builders"), _canonical_document(BENCH_BUILDERS, row)
    )


_MODEL: PublicAdapter[ModelStructure] = PublicAdapter(
    MODEL_STRUCTURE, _structure_from_public, lambda value: value.document.project()
)
_PLAN: PublicAdapter[PublicBenchPlan] = PublicAdapter(BENCH_PLAN, _plan_from_public, lambda value: value.document.project())
_PROFILE: PublicAdapter[ProfileSummary] = PublicAdapter(
    PROFILE_SUMMARY, _profile_from_public, lambda value: value.document.project()
)
_SUPPLY: PublicAdapter[MeasuredSupply] = PublicAdapter(
    MEASURED_SUPPLY, _supply_from_public, lambda value: value.document.project()
)
_CASE: PublicAdapter[SimCase] = PublicAdapter(
    SIM_CASE,
    _sim_case_from_public,
    lambda value: {
        "hardware": value.hardware.project(),
        "model": value.model.project(),
        "parallelism": value.parallelism.project(),
        "workload": value.workload.project(),
        "runtime": value.runtime.project(),
    },
)
_OBSERVATION: PublicAdapter[BenchObservation] = PublicAdapter(
    BENCH_OBSERVATION, _observation_from_public, lambda value: value.document.project()
)
_FABRIC: PublicAdapter[FabricProfile] = PublicAdapter(FABRIC_PROFILE, _fabric_from_public, lambda value: value.document.project())
_BUILDERS: PublicAdapter[BenchBuilders] = PublicAdapter(
    BENCH_BUILDERS, _builders_from_public, lambda value: value.document.project()
)

read_model_structure, write_model_structure = _MODEL.read, _MODEL.write
read_bench_plan, write_bench_plan = _PLAN.read, _PLAN.write
read_profile_summary, write_profile_summary = _PROFILE.read, _PROFILE.write
read_measured_supply, write_measured_supply = _SUPPLY.read, _SUPPLY.write
read_sim_case, write_sim_case = _CASE.read, _CASE.write
write_bench_observation = _OBSERVATION.write


def read_bench_observation(
    data: bytes, *, index: ObservationIndex | None = None
) -> BenchObservation:
    observation = _OBSERVATION.read(data)
    if observation.env_fingerprint_id is None:
        return observation
    if index is None:
        raise CodecError("$.env_fingerprint_id", "observation_index_required")
    environments = index.environments.project()
    keys = index.canonical_keys.project()
    if observation.env_fingerprint_id not in environments:
        raise CodecError("$.env_fingerprint_id", "unresolved_environment")
    if observation.canonical_key_digest not in keys:
        raise CodecError("$.canonical_key_digest", "unresolved_canonical_key")
    packet = observation.document.project()
    embedded = packet.get("env_fingerprint")
    if embedded is not None and embedded != environments[observation.env_fingerprint_id]:
        raise CodecError("$.env_fingerprint", "embedded_environment_mismatch")
    return observation


read_fabric_profile, write_fabric_profile = _FABRIC.read, _FABRIC.write
read_bench_builders, write_bench_builders = _BUILDERS.read, _BUILDERS.write
