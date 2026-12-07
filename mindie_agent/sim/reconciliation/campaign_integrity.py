# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Bench campaign provenance, conservation, observation schemas, and clock qualification."""

import hashlib
import ipaddress
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import TypeGuard, TypeVar
from urllib.parse import unquote, urlsplit

from mindie_agent.contracts.reconciliation import P90, percentile
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.ir.origin_receipt import ReceiptScope
from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.observations.captures import json_items, stream_jsonl
from mindie_agent.sim.observations.comparison import apply_capture_observed_clock
from mindie_agent.sim.schema.bench_matrix import (
    BENCH_CAMPAIGN_V1_SCHEMA,
    BenchJson,
    BenchPlanV2,
    CampaignCaseRecord,
    CampaignManifest,
    HardwareNominalSpec,
    OperatorMatrixManifest,
    assert_no_forbidden_prediction_keys,
    canonical_sha256,
    compute_campaign_sha256,
    compute_case_raw_sha256,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import normalize_json_object

from .contracts import (
    CampaignIntegrityError,
    CounterfactualDeltaVerdict,
    FiveBucketShareParity,
    Law5BenchmarkVerdict,
    Law5TolerancePolicy,
    Law5VerdictStatus,
    TopologyRankVerdict,
)

OBSERVATION_SCHEMAS = frozenset({"mindie-bench-observation/1", "mindie-bench-observation/2"})


def observation_schema(row: Mapping[str, JsonValue]) -> JsonValue | None:
    return row.get("schema") or row.get("schema_version")


def normalize_observation_row_us(row: Mapping[str, JsonValue], *, expected_boundary: str) -> float | None:
    schema = observation_schema(row)
    if (not isinstance(schema, str) or schema not in OBSERVATION_SCHEMAS
        or row.get("qualified") is not True or row.get("validated") is False
        or row.get("record_type") not in (None, "observation") or row.get("status") not in (None, "ok")
        or row.get("timing_mode") in (None, "", "host_fallback")
        or row.get("timer_source") == "perf_counter_host_fallback"
        or row.get("boundary") != expected_boundary):
        return None
    return observation_duration_us(row)


def observation_duration_us(row: Mapping[str, JsonValue]) -> float | None:
    """Convert the two published timing fields for an already admitted row."""
    ms = row.get("duration_ms")
    value = row.get("duration_us") if ms is None else ms
    if not (type(value) is float or type(value) is int):
        return None
    duration = float(value) * (1000.0 if ms is not None else 1.0)
    return duration if isfinite(duration) and duration > 0 else None


MIN_POSITIVE = 0.0
MIN_QUALIFIED_CLOCK_RATIO = 0.90
MAX_QUALIFIED_CLOCK_RATIO = 1.15


def _positive_clock_from_dict(entry: BenchJson | None) -> float | None:
    if not isinstance(entry, Mapping):
        return None
    for key in ("cur_freq_mhz", "observed_clock_mhz", "aicore_freq_mhz", "observed_aicore_freq_mhz"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            mhz = float(value)
            if isfinite(mhz) and mhz > MIN_POSITIVE:
                return mhz
    return None


def extract_observed_clock_mhz(
    doc: Mapping[str, BenchJson], fallback_mhz: float | None = None,
) -> float | None:
    """Extract capture-recorded AICore frequency (MHz), falling back if unavailable."""
    for key in ("clock_start", "clock_end", "clock", "version_fingerprint"):
        if (val := _positive_clock_from_dict(doc.get(key))) is not None:
            return val
    top = _positive_clock_from_dict(doc)
    if top is not None:
        return top
    ops_clks = doc.get("clocks_by_op")
    if isinstance(ops_clks, Mapping):
        for op_clocks in ops_clks.values():
            if isinstance(op_clocks, Mapping):
                for sub in ("start", "end"):
                    if (val := _positive_clock_from_dict(op_clocks.get(sub))) is not None:
                        return val
    ranks = doc.get("rank_to_die_map")
    if isinstance(ranks, Sequence):
        for rank in ranks:
            if isinstance(rank, Mapping) and (val := _positive_clock_from_dict(rank.get("clock"))) is not None:
                return val
    return fallback_mhz


def apply_sku_observed_clock(
    case_dict: Mapping[str, JsonValue], observed_mhz: float | None,
) -> JsonObject:
    """Scale core-clock-coupled machine peaks/rates to the observed board clock."""
    if observed_mhz is None or not isfinite(observed_mhz) or observed_mhz <= MIN_POSITIVE:
        return dict(case_dict)
    return normalize_json_object(apply_capture_observed_clock(case_dict, {"observed_clock_mhz": observed_mhz}))


def nominal_spec_for_sku(sku: str) -> HardwareNominalSpec:
    """Load strictly un-derated public datasheet ``HardwareNominalSpec`` from ``ascend.json``."""
    profile = ascend_profiles().get(sku)
    if profile is None:
        raise CampaignIntegrityError(f"unknown_sku_for_nominal_spec:{sku}")
    return HardwareNominalSpec.from_ascend_profile(sku, profile)


def verify_clock_in_band(
    sku: str,
    observed_clock_mhz: float,
    *,
    nominal_spec: HardwareNominalSpec | None = None,
    min_ratio: float = MIN_QUALIFIED_CLOCK_RATIO,
    max_ratio: float = MAX_QUALIFIED_CLOCK_RATIO,
) -> float:
    """Reject thermally throttled or out-of-band AICore frequencies from qualified hits."""
    spec = nominal_spec or nominal_spec_for_sku(sku)
    if not isfinite(observed_clock_mhz) or observed_clock_mhz <= MIN_POSITIVE:
        raise CampaignIntegrityError(f"invalid_observed_clock_mhz:{observed_clock_mhz!r}")
    ratio = observed_clock_mhz / spec.nominal_clock_mhz
    if ratio < min_ratio:
        raise CampaignIntegrityError(
            f"clock_thermally_throttled:{sku}:observed={observed_clock_mhz}MHz:nominal={spec.nominal_clock_mhz}MHz"
        )
    if ratio > max_ratio:
        raise CampaignIntegrityError(
            f"clock_out_of_band:{sku}:observed={observed_clock_mhz}MHz:nominal={spec.nominal_clock_mhz}MHz"
        )
    return ratio


SENSITIVE_KEYS = frozenset({
    "host", "host_name", "hostname", "host_ip", "ip", "ip_address",
    "device_node", "device_path", "container", "container_id", "container_name",
    "image", "image_id", "image_locator", "ssh", "ssh_destination",
    "checkpoint", "checkpoint_path", "checkpoint_location",
})
HOME_MARKERS = ("$HOME", "${HOME}", "~/", "/home/", "/Users/", "/root/", "/Volumes/", "/mnt/", "\\Users\\")
DEVICE_MARKERS = ("/dev/davinci", "/dev/davinci_manager", "/dev/devmm_svm")
REGISTRY_MARKERS = ("docker" + ".io/", "swr" + ".cn-", "quay" + ".io/")
DIGEST_MARKER = "@sha" + "256:"
IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
IPV6_RE = re.compile(r"(?<![\w:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:.])")
CAPTURE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

VERSION_DOTTED_KEYS = frozenset({
    "cann_version",
    "driver_version",
    "torch_version",
    "torch_npu_version",
    "triton_version",
    "profiler_version",
    "env_fingerprint_id",
    "cann_packages",
    "custom_op_libs",
})

IPV4_OCTET_MAX = 255
IPV6_ADDR_VERSION = 6

class PacketError(ValueError):
    """A receipt, condition, or provenance fact that cannot be exported safely."""

def _ip_violation(text: str, path: str, *, allow_version_dotted: bool) -> str | None:
    skip_v4 = allow_version_dotted and "://" not in text and "/" not in text and ":" not in text
    if not skip_v4:
        for ipv4 in IPV4_RE.finditer(text):
            if all(0 <= int(part) <= IPV4_OCTET_MAX for part in ipv4.group().split(".")):
                return f"private_provenance_ipv4:{path}"
    for match in (candidate.group() for candidate in IPV6_RE.finditer(text)):
        try:
            address = ipaddress.ip_address(match)
        except ValueError:
            continue
        if address.version == IPV6_ADDR_VERSION:
            return f"private_provenance_ipv6:{path}"
    return None


def _uri_violation(text: str, path: str) -> str | None:
    if "://" not in text:
        return None
    parsed = urlsplit(text)
    if parsed.scheme != "capture":
        return f"provenance_requires_capture_uri:{path}:{parsed.scheme}"
    if (not parsed.netloc or not CAPTURE_ID_RE.match(parsed.netloc)
            or IPV4_RE.search(parsed.netloc) or ":" in parsed.netloc):
        return f"capture_uri_requires_opaque_id:{path}"
    return None


def _string_violation(text: str, path: str, *, allow_version_dotted: bool = False) -> str | None:
    cur = text
    while (nxt := unquote(cur)) != cur:
        cur = nxt
    lowered, raw = cur.lower(), text.lower()
    for marker in HOME_MARKERS:
        if marker in cur or marker in text:
            return f"private_provenance_home_path:{path}:{marker}"
    if cur == "/root" or cur.startswith("/root/"):
        return f"private_provenance_home_path:{path}:/root"
    for marker in DEVICE_MARKERS:
        if marker in cur or marker in text:
            return f"private_provenance_device_node:{path}:{marker}"
    if DIGEST_MARKER in lowered or DIGEST_MARKER in raw:
        return f"private_provenance_image_digest:{path}"
    for marker in REGISTRY_MARKERS:
        if marker in lowered or marker in raw:
            return f"private_provenance_registry:{path}:{marker}"
    return _ip_violation(cur, path, allow_version_dotted=allow_version_dotted) or _uri_violation(cur, path)


_ProvenanceValue = (JsonNull | None | str | int | float | bool
                    | Mapping[str, "_ProvenanceValue"] | Sequence["_ProvenanceValue"])
_ProvenanceInput = TypeVar("_ProvenanceInput", bound=_ProvenanceValue)


def _provenance_array(value: _ProvenanceValue) -> TypeGuard[Sequence[_ProvenanceValue]]:
    return isinstance(value, (list, tuple))


def _provenance_violation(value: _ProvenanceValue, path: str, *, allow_version_dotted: bool) -> str | None:
    if isinstance(value, str):
        return _string_violation(value, path, allow_version_dotted=allow_version_dotted)
    if isinstance(value, Mapping):
        for key, item in value.items():
            if reason := _string_violation(key, f"{path}.<key>"):
                return reason
            low = key.lower()
            if low in SENSITIVE_KEYS and item not in (None, JsonNull.NULL, "", {}, []):
                return f"private_provenance_sensitive_key:{path}.{key}"
            child_allow = allow_version_dotted or low in VERSION_DOTTED_KEYS
            if reason := _provenance_violation(item, f"{path}.{key}", allow_version_dotted=child_allow):
                return reason
    elif _provenance_array(value):
        for index, item in enumerate(value):
            if reason := _provenance_violation(item, f"{path}[{index}]", allow_version_dotted=allow_version_dotted):
                return reason
    return None


def assert_public_provenance(
    value: _ProvenanceInput, path: str = "$", *, allow_version_dotted: bool = False,
) -> _ProvenanceInput:
    """Recursively reject private paths, hosts, devices, and image locators."""
    if reason := _provenance_violation(value, path, allow_version_dotted=allow_version_dotted):
        raise PacketError(reason)
    return value


def is_public_provenance(value: _ProvenanceValue) -> bool:
    return _provenance_violation(value, "$", allow_version_dotted=False) is None


_CAPTURE_URI = re.compile(r"capture://[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*/([a-f0-9]{64})")


def capture_digest(uri: str) -> str:
    match = _CAPTURE_URI.fullmatch(uri)
    if match is None:
        raise ValueError(f"invalid sanitized capture URI {uri!r}")
    return match[1]


def require_disjoint(fit_capture_uris: Sequence[str], eval_capture_uris: Sequence[str]) -> None:
    overlap = {capture_digest(uri) for uri in fit_capture_uris} & {capture_digest(uri) for uri in eval_capture_uris}
    if overlap:
        raise ValueError(f"fit_evaluation_lineage_overlap: {', '.join(sorted(overlap))}")


DIGEST_PREFIX_LEN = 16

MAX_DIFF_PREVIEW = 5

SHARD_DURATION_TOL_US = 1e-3

US_PER_MS = 1000.0

MAX_CAMPAIGN_JSON_BYTES = 50 * 1024 * 1024

SHARD_HASH_CHUNK_BYTES = 1024 * 1024

SUPPORTED_CAMPAIGN_SCHEMAS: frozenset[str] = frozenset({
    BENCH_CAMPAIGN_V1_SCHEMA,
    "mindie-bench-campaign/2",
    "mindie-bench-campaign/3",
    "mindie-campaign-store/3",
})

SUPPORTED_CAMPAIGN_STORE_VERSIONS: frozenset[str] = frozenset({
    "1", "2", "3", "v1", "v2", "v3", "campaign_store_v2", "campaign_store_v3",
})

def _resolve_contained_path(base_dir: Path, rel_path: str) -> Path:
    """Resolve a shard/observations path strictly inside ``base_dir`` (no traversal)."""
    rel = Path(rel_path)
    if not str(rel_path).strip() or rel.is_absolute():
        raise CampaignIntegrityError(f"shard_path_escapes_campaign_dir:{rel_path}")
    root = base_dir.resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        raise CampaignIntegrityError(f"shard_path_escapes_campaign_dir:{rel_path}")
    return target

def _stream_verify_shard(
    path: Path,
    update_combined_hash: Callable[[bytes], None] | None = None,
) -> tuple[str, int, dict[tuple[str, str, str], list[float]]]:
    """Stream-hash one JSONL shard line-by-line and index ``(case_id, digest, acq_uid)`` timings."""
    file_hasher = hashlib.sha256()
    line_count = 0
    case_durations: dict[tuple[str, str, str], list[float]] = {}
    def hash_line(raw_line: bytes) -> None:
        file_hasher.update(raw_line)
        if update_combined_hash is not None:
            update_combined_hash(raw_line)

    try:
        for rec in stream_jsonl(path, on_line=hash_line):
            line_count += 1
            cid = str(rec.get("case_id") or "")
            dg = str(rec.get("canonical_key_digest") or "")
            acq = str(rec.get("acquisition_uid") or "")
            if cid and dg and acq:
                durs = case_durations.setdefault((cid, dg, acq), [])
                dur_ms = rec.get("duration_ms")
                if isinstance(dur_ms, (int, float)) and not isinstance(dur_ms, bool):
                    val_ms = float(dur_ms)
                    if math.isfinite(val_ms) and val_ms > MIN_POSITIVE:
                        durs.append(val_ms * US_PER_MS)
    except ModelingError as exc:
        raise CampaignIntegrityError(f"shard_jsonl_invalid:{path.name}:{exc}") from exc
    return file_hasher.hexdigest(), line_count, case_durations

def _check_shard_case_bindings(
    manifest: CampaignManifest,
    shard_durations: Mapping[tuple[str, str, str], list[float]],
    present_run_ids: set[str],
    present_shard_paths: set[str],
) -> None:
    """Verify every measured ``ok`` case exists in its shard with consistent ``p50_us``."""
    for case in manifest.cases:
        if case.status != "ok":
            continue
        is_external_hit = (
            case.cache_status == "hit"
            and case.measured_in_run_id not in present_run_ids
            and case.run_shard not in present_shard_paths
        )
        if is_external_hit:
            if case.measured_in_run_id is None or not str(case.measured_in_run_id).strip():
                raise CampaignIntegrityError(f"cache_alias_missing_external_provenance:{case.case_id}")
            continue
        durs = shard_durations.get((case.case_id, case.canonical_key_digest, case.acquisition_uid))
        if not durs:
            raise CampaignIntegrityError(f"case_shard_record_missing:{case.case_id}:{case.acquisition_uid}")
        lo, hi = min(durs), max(durs)
        if case.p50_us < lo - SHARD_DURATION_TOL_US or case.p50_us > hi + SHARD_DURATION_TOL_US:
            raise CampaignIntegrityError(
                f"case_shard_p50_mismatch:{case.case_id}:p50={case.p50_us}:shard_range=[{lo},{hi}]"
            )

def _verify_campaign_shards(manifest: CampaignManifest, base_dir: Path) -> None:
    """Verify path containment, streaming SHA-256 seals, record counts, and case bindings."""
    shard_durations: dict[tuple[str, str, str], list[float]] = {}
    present_run_ids: set[str] = set()
    present_shard_paths: set[str] = set()
    if manifest.run_shards:
        combined = hashlib.sha256()
        for shard in manifest.run_shards:
            shard_path = _resolve_contained_path(base_dir, shard.path)
            if not shard_path.is_file():
                raise CampaignIntegrityError(f"missing_run_shard:{shard.path}")
            actual_sha, line_count, rec_map = _stream_verify_shard(shard_path, combined.update)
            if actual_sha != shard.observations_sha256:
                raise CampaignIntegrityError(
                    f"run_shard_sha256_mismatch:{shard.path}:"
                    f"{shard.observations_sha256[:DIGEST_PREFIX_LEN]}!={actual_sha[:DIGEST_PREFIX_LEN]}"
                )
            if line_count != shard.record_count:
                raise CampaignIntegrityError(
                    f"run_shard_record_count_mismatch:{shard.path}:declared={shard.record_count}:actual={line_count}"
                )
            present_run_ids.add(shard.run_id)
            present_shard_paths.add(shard.path)
            for key, vals in rec_map.items():
                shard_durations.setdefault(key, []).extend(vals)
        expected_obs_sha = (
            manifest.run_shards[0].observations_sha256
            if len(manifest.run_shards) == 1 else combined.hexdigest()
        )
        if manifest.observations_sha256 != expected_obs_sha:
            raise CampaignIntegrityError(
                f"observations_sha256_mismatch:{manifest.observations_sha256[:DIGEST_PREFIX_LEN]}!={expected_obs_sha[:DIGEST_PREFIX_LEN]}"
            )
        _check_shard_case_bindings(manifest, shard_durations, present_run_ids, present_shard_paths)
        return

    obs_path = _resolve_contained_path(base_dir, manifest.observations_jsonl)
    if not obs_path.is_file():
        raise CampaignIntegrityError(f"missing_observations_jsonl:{manifest.observations_jsonl}")
    actual_obs_sha, _, rec_map = _stream_verify_shard(obs_path)
    if actual_obs_sha != manifest.observations_sha256:
        raise CampaignIntegrityError(
            f"observations_sha256_mismatch:{manifest.observations_sha256[:DIGEST_PREFIX_LEN]}!={actual_obs_sha[:DIGEST_PREFIX_LEN]}"
        )
    present_shard_paths.add(manifest.observations_jsonl)
    _check_shard_case_bindings(manifest, rec_map, present_run_ids, present_shard_paths)

def _load_bounded_json(path: Path) -> JsonObject:
    if not path.is_file():
        raise FileNotFoundError(f"missing_json_file:{path}")
    if path.stat().st_size > MAX_CAMPAIGN_JSON_BYTES:
        raise CampaignIntegrityError(f"json_exceeds_50_mib:{path.name}")
    data, = json_items(path)
    if not isinstance(data, dict):
        raise CampaignIntegrityError(f"json_object_required:{path.name}")
    return normalize_json_object(data)

def verify_campaign_integrity(
    raw_campaign: Mapping[str, BenchJson],
    *,
    base_dir: Path | None = None,
    verify_case_raw_sha256: bool = True,
) -> CampaignManifest:
    """Verify anti-spoofing, public provenance, campaign/shard/raw SHA-256 seals."""
    try:
        assert_no_forbidden_prediction_keys(raw_campaign, "$")
    except ModelingError as exc:
        raise CampaignIntegrityError(str(exc)) from exc
    try:
        assert_public_provenance(raw_campaign, "$")
    except PacketError as exc:
        raise CampaignIntegrityError(str(exc)) from exc
    raw_schema = raw_campaign.get("schema")
    if not isinstance(raw_schema, str) or raw_schema not in SUPPORTED_CAMPAIGN_SCHEMAS:
        raise CampaignIntegrityError(f"campaign_schema_invalid:{raw_schema!r}")
    store_ver = raw_campaign.get("store_version")
    if store_ver not in (None, JsonNull.NULL) and str(store_ver).strip().lower() not in SUPPORTED_CAMPAIGN_STORE_VERSIONS:
        raise CampaignIntegrityError(f"campaign_store_version_invalid:{store_ver!r}")
    recorded_sha = str(raw_campaign.get("campaign_sha256") or "")
    expected_sha = compute_campaign_sha256(raw_campaign)
    if not recorded_sha or recorded_sha != expected_sha:
        raise CampaignIntegrityError(
            f"campaign_sha256_mismatch:{recorded_sha[:DIGEST_PREFIX_LEN]}!={expected_sha[:DIGEST_PREFIX_LEN]}"
        )
    try:
        if raw_schema == BENCH_CAMPAIGN_V1_SCHEMA:
            manifest = CampaignManifest.from_mapping(raw_campaign, verify_seal=True)
        else:
            normalized_campaign = dict(raw_campaign)
            normalized_campaign["schema"] = BENCH_CAMPAIGN_V1_SCHEMA
            manifest = CampaignManifest.from_mapping(normalized_campaign, verify_seal=False)
    except ModelingError as exc:
        raise CampaignIntegrityError(str(exc)) from exc

    if verify_case_raw_sha256:
        raw_cases = raw_campaign.get("cases", [])
        if not isinstance(raw_cases, Sequence) or isinstance(raw_cases, str):
            raise CampaignIntegrityError("campaign_cases_array_required")
        for raw_case in raw_cases:
            if not isinstance(raw_case, Mapping):
                raise CampaignIntegrityError("campaign_case_mapping_required")
            stored_raw_sha = str(raw_case.get("raw_sha256") or "")
            calc_raw_sha = compute_case_raw_sha256(raw_case)
            if stored_raw_sha != calc_raw_sha:
                raise CampaignIntegrityError(
                    f"case_raw_sha256_mismatch:{raw_case.get('case_id')}:"
                    f"{stored_raw_sha[:DIGEST_PREFIX_LEN]}!={calc_raw_sha[:DIGEST_PREFIX_LEN]}"
                )

    if base_dir is not None:
        _verify_campaign_shards(manifest, base_dir)
    return manifest

def _manifest_items(manifest: Mapping[str, BenchJson], field: str) -> Sequence[BenchJson]:
    value = manifest.get(field)
    return value if isinstance(value, Sequence) and not isinstance(value, str) else ()


def _collect_training_manifest_sets(
    training_manifest: Mapping[str, BenchJson],
    train_digests: set[str],
    train_geoms: set[str],
) -> None:
    for item in _manifest_items(training_manifest, "canonical_key_digests"):
        if item:
            train_digests.add(str(item))
    for item in _manifest_items(training_manifest, "geometry_keys"):
        if item:
            train_geoms.add(str(item))
    for item in _manifest_items(training_manifest, "cases"):
        if not isinstance(item, Mapping):
            continue
        sp = item.get("split")
        if sp is not None and str(sp) not in {"train", "anchor"}:
            continue
        dg = str(item.get("canonical_key_digest") or "")
        gk = str(item.get("geometry_key") or "")
        if dg:
            train_digests.add(dg)
        if gk:
            train_geoms.add(gk)

def verify_training_manifest_independence(
    manifest: CampaignManifest,
    training_manifest: Mapping[str, BenchJson] | None = None,
) -> None:
    """Enforce intra-campaign and cross-plan ``training_manifest_sha256`` heldout disjointness."""
    train_digests: set[str] = set()
    train_geoms: set[str] = set()
    heldout_digests: set[str] = set()
    heldout_geoms: set[str] = set()
    for case in manifest.cases:
        if case.split == "train":
            train_digests.add(case.canonical_key_digest)
            if case.geometry_key:
                train_geoms.add(case.geometry_key)
        elif case.split == "heldout":
            heldout_digests.add(case.canonical_key_digest)
            if case.geometry_key:
                heldout_geoms.add(case.geometry_key)
    for blk in manifest.blocked_cases:
        sp = str(blk.get("split") or "")
        dg = str(blk.get("canonical_key_digest") or "")
        gk = str(blk.get("geometry_key") or "")
        if sp == "train":
            if dg:
                train_digests.add(dg)
            if gk:
                train_geoms.add(gk)
        elif sp == "heldout":
            if dg:
                heldout_digests.add(dg)
            if gk:
                heldout_geoms.add(gk)

    if manifest.training_manifest_sha256.present and training_manifest is None and (heldout_digests or heldout_geoms):
        raise CampaignIntegrityError("training_manifest_required_for_heldout_verification")

    if training_manifest is not None:
        tm_sha = canonical_sha256(training_manifest)
        if manifest.training_manifest_sha256.present and manifest.training_manifest_sha256.value != tm_sha:
            raise CampaignIntegrityError(
                f"training_manifest_sha256_mismatch:{manifest.training_manifest_sha256.value[:DIGEST_PREFIX_LEN]}!={tm_sha[:DIGEST_PREFIX_LEN]}"
            )
        _collect_training_manifest_sets(training_manifest, train_digests, train_geoms)

    digest_overlap = sorted(train_digests & heldout_digests)
    if digest_overlap:
        raise CampaignIntegrityError(f"train_heldout_digest_overlap:{digest_overlap[:MAX_DIFF_PREVIEW]}")
    geom_overlap = sorted(train_geoms & heldout_geoms)
    if geom_overlap:
        raise CampaignIntegrityError(f"train_heldout_geometry_overlap:{geom_overlap[:MAX_DIFF_PREVIEW]}")

def _source_field(source: CampaignCaseRecord | Mapping[str, BenchJson], field_name: str) -> str:
    if isinstance(source, CampaignCaseRecord):
        values = {
            "acquisition_uid": source.acquisition_uid, "cache_status": source.cache_status,
            "raw_sha256": source.raw_sha256, "case_id": source.case_id,
            "canonical_key_digest": source.canonical_key_digest, "boundary": source.boundary,
            "measured_in_run_id": source.measured_in_run_id,
        }
        return str(values[field_name] or "").strip()
    return str(source.get(field_name, "") or "").strip()

def resolve_cache_alias_source(
    alias_case: CampaignCaseRecord,
    sealed_sources: Mapping[str, CampaignCaseRecord | Mapping[str, BenchJson]],
) -> CampaignCaseRecord | Mapping[str, BenchJson]:
    """Strictly resolve a ``cache_status == 'hit'`` record to its sealed source acquisition."""
    extra = alias_case.extra_fields or {}
    source_acq = str(
        extra.get("source_acquisition_uid")
        or extra.get("cache_source_acquisition_uid")
        or extra.get("cache_alias_target")
        or alias_case.acquisition_uid
        or ""
    ).strip()
    if not source_acq:
        raise CampaignIntegrityError(f"cache_alias_missing_source_acquisition:{alias_case.case_id}")

    decl_src_cid = str(extra.get("source_case_id") or extra.get("cache_source_case_id") or "").strip()
    if decl_src_cid and decl_src_cid != alias_case.case_id:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_case_id:{alias_case.case_id}:source={decl_src_cid}"
        )
    decl_src_dg = str(extra.get("source_canonical_key_digest") or extra.get("cache_source_digest") or "").strip()
    if decl_src_dg and decl_src_dg != alias_case.canonical_key_digest:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_digest:{alias_case.case_id}:source={decl_src_dg}"
        )
    decl_src_sha = str(extra.get("source_raw_sha256") or "").strip()
    if decl_src_sha and decl_src_sha != alias_case.raw_sha256:
        raise CampaignIntegrityError(f"cache_alias_wrong_source_raw_sha256:{alias_case.case_id}")

    src = sealed_sources.get(source_acq)
    if src is None:
        raise CampaignIntegrityError(
            f"cache_alias_unresolved_source:{alias_case.case_id}:source_acq={source_acq}"
        )
    if _source_field(src, "cache_status").lower() == "hit":
        raise CampaignIntegrityError(
            f"cache_alias_chained_hit_forbidden:{alias_case.case_id}:source_acq={source_acq}"
        )
    if isinstance(src, Mapping):
        stored_sha = _source_field(src, "raw_sha256")
        calc_sha = compute_case_raw_sha256(src)
        if not stored_sha or stored_sha != calc_sha:
            raise CampaignIntegrityError(
                f"cache_alias_source_raw_sha256_mismatch:{alias_case.case_id}:source_acq={source_acq}"
            )
    src_cid = _source_field(src, "case_id")
    if src_cid != alias_case.case_id:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_case_id:{alias_case.case_id}:source={src_cid}"
        )
    src_dg = _source_field(src, "canonical_key_digest")
    if src_dg != alias_case.canonical_key_digest:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_digest:{alias_case.case_id}:source={src_dg}"
        )
    src_bnd = _source_field(src, "boundary")
    if src_bnd != alias_case.boundary:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_boundary:{alias_case.case_id}:expected={alias_case.boundary}:source={src_bnd}"
        )
    src_raw_sha = _source_field(src, "raw_sha256")
    if src_raw_sha != alias_case.raw_sha256:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_raw_sha256:{alias_case.case_id}:source_acq={source_acq}"
        )
    src_run_id = _source_field(src, "measured_in_run_id")
    if alias_case.measured_in_run_id and src_run_id and src_run_id != alias_case.measured_in_run_id:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_run_id:{alias_case.case_id}:"
            f"expected={alias_case.measured_in_run_id}:source={src_run_id}"
        )
    return src

def _verify_blocked_cache_alias(
    blk: Mapping[str, BenchJson],
    sealed_sources: Mapping[str, CampaignCaseRecord | Mapping[str, BenchJson]],
) -> None:
    cid = str(blk["case_id"]).strip() if "case_id" in blk else ""
    bnd = str(blk.get("boundary", "")).strip()
    source_acq = str(
        blk.get("source_acquisition_uid")
        or blk.get("cache_source_acquisition_uid")
        or blk.get("cache_alias_target")
        or blk.get("acquisition_uid")
        or ""
    ).strip()
    if not source_acq:
        raise CampaignIntegrityError(f"cache_alias_missing_source_acquisition:{cid}")
    src = sealed_sources.get(source_acq)
    if src is None:
        raise CampaignIntegrityError(f"cache_alias_unresolved_source:{cid}:source_acq={source_acq}")
    if _source_field(src, "cache_status").lower() == "hit":
        raise CampaignIntegrityError(f"cache_alias_chained_hit_forbidden:{cid}:source_acq={source_acq}")
    if _source_field(src, "case_id") != cid:
        raise CampaignIntegrityError(f"cache_alias_wrong_source_case_id:{cid}:source={_source_field(src, 'case_id')}")
    if bnd and _source_field(src, "boundary") and _source_field(src, "boundary") != bnd:
        raise CampaignIntegrityError(
            f"cache_alias_wrong_source_boundary:{cid}:expected={bnd}:source={_source_field(src, 'boundary')}"
        )

def verify_plan_and_occurrence_conservation(
    manifest: CampaignManifest,
    plan: BenchPlanV2,
    *,
    matrix: OperatorMatrixManifest | None = None,
    source_acquisitions: Mapping[str, CampaignCaseRecord | Mapping[str, BenchJson]] | None = None,
) -> dict[str, int]:
    """Verify ``plan_sha256``, exact planned case multiset, sealed cache aliases, and ``OpOccurrence`` conservation."""
    plan.verify_seal()
    if manifest.plan_sha256 != plan.plan_sha256:
        raise CampaignIntegrityError(
            f"plan_sha256_mismatch:campaign={manifest.plan_sha256[:DIGEST_PREFIX_LEN]}:plan={plan.plan_sha256[:DIGEST_PREFIX_LEN]}"
        )
    expected_by_cbs: Counter[tuple[str, str, str]] = Counter()
    expected_full: Counter[tuple[str, str, str, str]] = Counter()
    for pcase in plan.cases:
        expected_by_cbs[(pcase.case_id, pcase.boundary, pcase.split)] += 1
        expected_full[(pcase.acquisition_uid, pcase.case_id, pcase.boundary, pcase.split)] += 1

    sealed_sources: dict[str, CampaignCaseRecord | Mapping[str, BenchJson]] = {}
    if source_acquisitions is not None:
        for uid, src in source_acquisitions.items():
            key = str(uid or _source_field(src, "acquisition_uid")).strip()
            if key:
                sealed_sources[key] = src
    for rec in manifest.cases:
        if rec.cache_status != "hit":
            sealed_sources[rec.acquisition_uid] = rec
    for blk in manifest.blocked_cases:
        if str(blk.get("cache_status", "")) != "hit":
            blk_acq = str(blk.get("acquisition_uid", "")).strip()
            if blk_acq:
                sealed_sources.setdefault(blk_acq, blk)

    actual_by_cbs: Counter[tuple[str, str, str]] = Counter()
    actual_non_hit_full: Counter[tuple[str, str, str, str]] = Counter()
    has_cache_hits = False
    verified_aliases = 0
    for rec in manifest.cases:
        actual_by_cbs[(rec.case_id, rec.boundary, rec.split)] += 1
        if rec.cache_status == "hit":
            has_cache_hits = True
            resolve_cache_alias_source(rec, sealed_sources)
            verified_aliases += 1
        else:
            actual_non_hit_full[(rec.acquisition_uid, rec.case_id, rec.boundary, rec.split)] += 1
    for blk in manifest.blocked_cases:
        cid = str(blk["case_id"]) if "case_id" in blk else ""
        bnd = str(blk.get("boundary", ""))
        sp = str(blk.get("split", ""))
        acq = str(blk.get("acquisition_uid", ""))
        blk_status = str(blk.get("status", "")).strip().lower()
        if sp == "abi_rejection" and (blk.get("abi_rejected") is False or blk_status == "failed"):
            raise CampaignIntegrityError(f"abi_rejection_unexpected_pass:{cid}")
        actual_by_cbs[(cid, bnd, sp)] += 1
        if str(blk.get("cache_status", "")) == "hit":
            has_cache_hits = True
            _verify_blocked_cache_alias(blk, sealed_sources)
            verified_aliases += 1
        else:
            actual_non_hit_full[(acq, cid, bnd, sp)] += 1
    for diag in manifest.worker_diagnostics:
        cid = str(diag["case_id"]) if "case_id" in diag else ""
        bnd = str(diag.get("boundary", ""))
        sp = str(diag.get("split", ""))
        acq = str(diag.get("acquisition_uid", ""))
        actual_by_cbs[(cid, bnd, sp)] += 1
        actual_non_hit_full[(acq, cid, bnd, sp)] += 1

    if actual_by_cbs != expected_by_cbs:
        missing = list((expected_by_cbs - actual_by_cbs).elements())[:MAX_DIFF_PREVIEW]
        extra = list((actual_by_cbs - expected_by_cbs).elements())[:MAX_DIFF_PREVIEW]
        raise CampaignIntegrityError(f"planned_case_multiset_mismatch:missing={missing}:extra={extra}")
    if not has_cache_hits and actual_non_hit_full != expected_full:
        missing_full = list((expected_full - actual_non_hit_full).elements())[:MAX_DIFF_PREVIEW]
        extra_full = list((actual_non_hit_full - expected_full).elements())[:MAX_DIFF_PREVIEW]
        raise CampaignIntegrityError(f"planned_case_multiset_mismatch:missing={missing_full}:extra={extra_full}")
    if has_cache_hits:
        extra_non_hit = list((actual_non_hit_full - expected_full).elements())[:MAX_DIFF_PREVIEW]
        if extra_non_hit:
            raise CampaignIntegrityError(f"planned_case_multiset_mismatch:extra_measured={extra_non_hit}")

    occ_checked = 0
    if matrix is not None:
        if matrix.plan_sha256.present and matrix.plan_sha256.value != plan.plan_sha256:
            raise CampaignIntegrityError("matrix_plan_sha256_mismatch")
        plan_occ: Counter[tuple[str, str, str, str, int, int, Slot[int], str]] = Counter()
        for cid, entries in plan.reverse_index.items():
            for entry in entries:
                plan_occ[(str(cid), *entry.occurrence_key())] += entry.occurrence_count
        matrix_occ: Counter[tuple[str, str, str, str, int, int, Slot[int], str]] = Counter()
        for row in matrix.rows:
            matrix_occ[(row.bench_case_id, *row.occurrence_key())] += row.occurrence_count
        if plan_occ != matrix_occ:
            missing_occ = list((plan_occ - matrix_occ).elements())[:MAX_DIFF_PREVIEW]
            extra_occ = list((matrix_occ - plan_occ).elements())[:MAX_DIFF_PREVIEW]
            raise CampaignIntegrityError(
                f"occurrence_multiset_mismatch:missing={missing_occ}:extra={extra_occ}"
            )
        occ_checked = sum(plan_occ.values())

    return {
        "planned_cases": sum(expected_by_cbs.values()),
        "reconciled_cases": sum(actual_by_cbs.values()),
        "verified_occurrences": occ_checked,
        "verified_cache_aliases": verified_aliases,
    }


def _within(value: float, limit: float) -> bool:
    return value <= limit or isclose(value, limit, rel_tol=1e-12)


def _grade_effective_apes(
    benchmark_id: str,
    scope: ReceiptScope,
    policy: Law5TolerancePolicy,
    effective: Sequence[float],
    *,
    share_parity: FiveBucketShareParity | None = None,
    counterfactual_deltas: tuple[CounterfactualDeltaVerdict, ...] = (),
    topology_rank: TopologyRankVerdict | None = None,
) -> Law5BenchmarkVerdict:
    median_pct = percentile(effective, 0.5)
    p90_pct = percentile(effective, P90)
    statuses = [item.status for item in (share_parity, *counterfactual_deltas, topology_rank) if item is not None]
    if median_pct is None or p90_pct is None:
        statuses.append("insufficient_evidence")
    elif not (_within(median_pct, policy.median_ape_pct) and _within(p90_pct, policy.p90_ape_pct)):
        statuses.append("fail")
    status: Law5VerdictStatus = "pass"
    if "fail" in statuses:
        status = "fail"
    elif "insufficient_evidence" in statuses:
        status = "insufficient_evidence"
    return Law5BenchmarkVerdict(
        benchmark_id, scope, policy, len(effective), median_pct, p90_pct, status,
        share_parity, counterfactual_deltas, topology_rank,
        mape_pct=fsum(effective) / len(effective) if effective else None,
    )
