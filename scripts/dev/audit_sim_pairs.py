# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Coordinator-only recheck of one same-stack Decode A/B against indexed captures.

Use PYTHONPATH=. and supply an oracle export, a pool root, two capture IDs,
and the additional-config switch spelling. Only the forward clock is ranked.
Secondary knob changes disqualify a pair from single-switch conclusions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS
from mindie_agent.sim.schema.json_wire import parse_json, plain_json_value
from mindie_agent.sim.spec import CompositionReceipt, SimulationSpec, from_launch
from scripts.dev.audit_sim_truth_pool import Row, read_pool

_TIER = "TIMING_AND_STRUCTURAL_CERTIFIED"
_INDEX = "TRUTH_POOL_INDEX_LOCKED.json"
_EXTENDED = "TRUTH_POOL_INDEX.json"
_FIXED = (
    "model_key", "hw_sku", "cann_version", "stack_pin", "release_track", "vllm_ascend_git_sha",
    "effective_bs_per_dp", "decode_context", "is_mtp", "image_track", "rank", "rank_source",
)
_CAPTURE = (
    "host_alias", "image_digest", "devices", "driver_version", "vllm_ascend_git_sha", "model", "quant", "kv_dtype",
    "schema", "scaling", "weights_mode", "speculative", "speculative_config", "cudagraph_mode", "enable_force_eplb",
)
_AUXILIARY = ("deploy_offload", "graph_fusion")
_GIT_SHA = re.compile(r"[0-9a-f]{7,40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _object(value: object) -> Row:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError("expected an object")
    return value


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected an array")
    return value


def _number(value: object) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError("missing or invalid positive duration")
    return float(value)


def _load(path: Path) -> Row:
    return _object(plain_json_value(parse_json(path.read_text(encoding="utf-8"))))


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _diff(a: Row, b: Row) -> list[str]:
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or a[k] != b[k])


def _git_sha(value: object) -> str:
    if not isinstance(value, str) or _GIT_SHA.fullmatch(value) is None:
        raise ValueError("invalid vllm_ascend_git_sha")
    return value


def _config_sha256(folder: Path, hashes: Row, meta: Row, row: Row, entry: Row) -> str | None:
    if "config.json" not in hashes and (folder / "config.json").exists():
        raise ValueError("model config.json is not bound")
    digests: set[str] = set()
    for value in (
        hashes.get("config.json"),
        meta.get("config_sha256"),
        meta.get("model_config_sha256"),
        row.get("config_sha256"),
        entry.get("config_sha256"),
    ):
        if value is None:
            continue
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError("invalid config_sha256")
        digests.add(value)
    if len(digests) > 1:
        raise ValueError("config_sha256 mismatch across capture artifacts")
    return next(iter(digests), None)


def _arguments(meta: Row) -> Row:
    argv = _array(meta["serve_argv"])
    if (argv[:2] != ["vllm", "serve"] or len(argv) < 4
            or argv != _object(meta["effective_runtime_config"])["serve_argv"]):
        raise ValueError("ambiguous serving arguments")
    # Slots 0..2 are the executable, serve and a per-run staging directory.
    # Model, quantization, layer scaling and weights mode are verified separately.
    result: dict[str, object] = {}
    index = 3
    while index < len(argv):
        flag = argv[index]
        index += 1
        if not isinstance(flag, str) or not flag.startswith("--") or flag in result:
            raise ValueError("duplicate or malformed flag")
        value: object = True
        if index < len(argv) and isinstance(item := argv[index], str) and not item.startswith("--"):
            index += 1
            value = plain_json_value(parse_json(item)) if item.startswith("{") else item
        if flag == "--profiler-config":
            value = {k: v for k, v in _object(value).items() if k != "torch_profiler_dir"}
        if flag not in {"--port", "--host", "--served-model-name", "--data-parallel-rpc-port"}:
            result[flag] = value
    flat: dict[str, object] = {}
    for key, value in result.items():
        if isinstance(value, dict):
            for k, v in value.items():
                flat[f"{key}.{k}"] = v
        else:
            flat[key] = value
    return flat


def _environment(meta: Row) -> Row:
    """Ignore per-job rendezvous addresses while retaining the port capacity."""
    env = dict(_object(_object(meta["effective_runtime_config"])["env"]))
    if "HCCL_IF_BASE_PORT" in env:
        port = int(str(env["HCCL_IF_BASE_PORT"]))
        if not 0 < port < 65536:
            raise ValueError("invalid HCCL base port")
        env["HCCL_IF_BASE_PORT"] = "allocated"
    if "HCCL_NPU_SOCKET_PORT_RANGE" in env:
        start, end = map(int, str(env["HCCL_NPU_SOCKET_PORT_RANGE"]).split("-"))
        if not 0 < start <= end < 65536:
            raise ValueError("invalid HCCL port range")
        env["HCCL_NPU_SOCKET_PORT_RANGE"] = end - start + 1
    return env


@dataclass(frozen=True, slots=True)
class VerifiedForward:
    """A rank-checked clock. This alone does not prove matching interventions."""

    meta: Row
    signature: str
    by_rank: dict[str, tuple[float, ...]]
    counts: dict[str, Counter[str]]
    layer_sources: dict[str, str]
    verified_layer_count: int
    aclgraph_mode_verified: str
    config_sha256: str | None


@dataclass(frozen=True, slots=True)
class Capture(VerifiedForward):
    identity: Row
    args: Row
    spec: SimulationSpec
    launch_receipt: CompositionReceipt


def _complete_moe_steps(ops: Sequence[str], rank: Row, layers: int) -> bool:
    """Independently verify each step when the generic backbone parser has no anchors."""
    starts = [i for i, name in enumerate(ops) if name == "_combine_sampled_and_draft_tokens_kernel"]
    windows = _array(rank["per_window_compact"])
    if (not starts or len(starts) != rank["windows_count"] or len(windows) != len(starts)
            or layers < 1 or layers != rank["ts_layer_count"] or rank["ts_complete_forwards"] != 0):
        return False
    for index, (start, end) in enumerate(zip(starts, [*starts[1:], len(ops)], strict=True)):
        window = _object(windows[index])
        if window["wi"] != index or window["bb_layers"] != 0 or window["is_prefill"] is not False:
            return False
        markers = ("MoeGatingTopK", "MoeDistributeDispatchV2", "GroupedMatmulSwigluQuant",
                   "GroupedMatmul", "MoeDistributeCombineV2")
        observed = tuple(name for name in ops[start:end] if name in markers)
        if observed != markers * layers:
            return False
    return True


def _rank_windows(rank: Row, ops: Sequence[str], layers: int) -> tuple[tuple[float, ...], str]:
    selected = _array(rank["steady_windows_used"])
    if not selected or len(set(selected)) != len(selected) or rank["rank_axis6_pass"] is not True:
        raise ValueError("invalid steady window selection")
    spans: dict[object, float] = {}
    source = "backbone"
    for item in _array(rank["per_window_compact"]):
        window = _object(item)
        key = window["wi"]
        if key not in selected:
            continue
        if key in spans or window["is_prefill"] is not False:
            raise ValueError("incomplete, prefill or duplicate steady window")
        if window["bb_complete"] is not True and source == "backbone":
            if not _complete_moe_steps(ops, rank, layers):
                raise ValueError("steady window is missing a complete backbone or routed MoE chain")
            source = "raw_routed_moe_chains"
        spans[key] = _number(window["fwd_span_us"])
    result = tuple(spans[k] for k in selected)
    if not math.isclose(median(result), _number(rank["steady_fwd_span_median_us"]), abs_tol=0.001):
        raise ValueError("steady window and receipt medians disagree")
    return result, source


def verify_forward(root: Path, entry: Row, row: Row) -> VerifiedForward:
    """Verify the sealed receipt, raw CSVs, steady windows and oracle forward clock."""
    key = str(entry["pool_entry_id"])
    if Path(key).name != key or key in {"", ".", ".."}:
        raise ValueError("invalid entry ID")
    folder = root / "by_tier" / _TIER / key
    receipt = dict(_load(folder / "qa_admission_receipt.json"))
    signature = receipt.pop("signature_sha256")
    encoded = json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if signature != entry["receipt_signature_sha256"] or hashlib.sha256(encoded.encode()).hexdigest() != signature:
        raise ValueError(f"receipt does not match the selected index for {key}")
    if (row["tier"] != "TS" or row["status"] != "PASS" or row["pool_entry_id"] != key
            or row["hw_sku"] not in STAGE_E_ACTIVE_SKUS
            or any(r["pool_entry_id"] != key or r["admission_tier"] != _TIER
                   or r["eligible_for_timing_calibration"] is not True for r in (entry, receipt))):
        raise ValueError(f"ineligible capture {key}")
    hashes = _object(receipt["source_file_sha256"])
    for name, expected in hashes.items():
        if Path(name).name != name or _digest(folder / name) != expected:
            raise ValueError(f"capture file integrity mismatch for {key}")
    if "capture_meta.json" not in hashes:
        raise ValueError("capture metadata is not bound")
    meta = _load(folder / "capture_meta.json")
    meta_sha, row_sha = _git_sha(meta["vllm_ascend_git_sha"]), _git_sha(row["vllm_ascend_git_sha"])
    config_sha256 = _config_sha256(folder, hashes, meta, row, entry)
    if (meta["case_id"] != receipt["case_id"] or meta["runner_rc"] != 0 or meta["witness_verified"] is not True
            or meta["provenance_verified"] is not True or meta["cann_version"] != row["cann_version"]
            or not meta_sha.startswith(row_sha)
            or any(row[k] != entry[k] for k in ("model_key", "hw_sku"))):
        raise ValueError(f"oracle and capture identities differ for {key}")
    stats = _object(receipt["timing_stats"])
    aggregate = _object(stats["aggregate"])
    ranks = _object(stats["per_rank"])
    if aggregate["all_ranks_pass"] is not True or len(ranks) != aggregate["rank_count"] or not ranks:
        raise ValueError("rank selection mismatch")
    samples: dict[str, tuple[float, ...]] = {}
    counts: dict[str, Counter[str]] = {}
    sources: dict[str, str] = {}
    layers = receipt["verified_layer_count"]
    if type(layers) is not int or layers != entry["verified_layer_count"] or layers != _object(row["options"])["layers"]:
        raise ValueError("different layer count")
    for index in range(len(ranks)):
        rank = f"rank{index}"
        record = _object(ranks[rank])
        filename = f"kernel_details_{rank}.csv" if index else "kernel_details.csv"
        if filename not in hashes:
            raise ValueError(f"missing raw profile digest for {rank}")
        with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if header is None or "Type" not in header:
                raise KeyError("Type")
            type_idx = header.index("Type")
            ops = tuple(r[type_idx] for r in reader if len(r) > type_idx)
        counts[rank] = Counter(ops)
        samples[rank], sources[rank] = _rank_windows(record, ops, layers)
        if counts[rank].total() != record["row_count"]:
            raise ValueError(f"raw capture length mismatch for {rank}")
    measured = _number(_object(row["timing"])["obs_fwd_ms"])
    if not math.isclose(measured * 1000, median(median(v) for v in samples.values()), abs_tol=0.1):
        raise ValueError("oracle forward clock does not match steady rank medians")
    graph_mode = receipt["aclgraph_mode_verified"]
    if not isinstance(graph_mode, str) or not graph_mode.strip():
        raise ValueError("missing capture mode")
    return VerifiedForward(meta, str(signature), samples, counts, sources, layers, graph_mode, config_sha256)


def _capture(root: Path, entry: Row, row: Row) -> Capture:
    evidence = verify_forward(root, entry, row)
    meta = evidence.meta
    cfg = _object(meta["effective_runtime_config"])
    identity = {k: meta[k] for k in _CAPTURE}
    identity.update({k: meta[k] for k in _AUXILIARY if k in meta})
    identity.update({k: cfg[k] for k in ("parallel", "workload")})
    meta_sizes, cfg_sizes = meta.get("cudagraph_capture_sizes"), cfg.get("cudagraph_capture_sizes")
    if meta_sizes is not None and cfg_sizes is not None and meta_sizes != cfg_sizes:
        raise ValueError("capture metadata and runtime cudagraph_capture_sizes disagree")
    sizes = cfg_sizes if meta_sizes is None else meta_sizes
    if sizes is not None:
        identity["cudagraph_capture_sizes"] = _array(sizes)
    identity["env"] = _environment(meta)
    identity.update(
        verified_layer_count=evidence.verified_layer_count,
        aclgraph_mode_verified=evidence.aclgraph_mode_verified,
        config_sha256=evidence.config_sha256,
    )
    launch_spec, launch_receipt = from_launch(
        meta,
        hardware=str(row["hw_sku"]),
        overrides={"model": str(row["model_key"])},
        admission_tier="structural_probe",
    )
    return Capture(
        meta, evidence.signature, evidence.by_rank, evidence.counts, evidence.layer_sources,
        evidence.verified_layer_count, evidence.aclgraph_mode_verified, evidence.config_sha256,
        identity, _arguments(meta), launch_spec, launch_receipt,
    )


def _gain(before: float, after: float) -> float:
    return (before - after) * 100 / before


def audit_pair(
    oracle: Path, root: Path, before: str, after: str, switch: str, *, extended_index: bool = False,
) -> Row:
    pool = read_pool(oracle)
    a, b = pool[before], pool[after]
    changed = [k for k in _FIXED if a[k] != b[k]]
    options_a, options_b = _object(a["options"]), _object(b["options"])
    if changed or _diff(options_a, options_b) != [switch]:
        raise ValueError(f"not a controlled simulator switch: {changed}, {_diff(options_a, options_b)}")
    selected_index = _EXTENDED if extended_index else _INDEX
    index = _load(root / selected_index)
    selected = [_object(item) for item in _array(index["timing_and_structural_certified"])
                if _object(item)["pool_entry_id"] in {before, after}]
    if len(selected) != 2:
        raise ValueError("two distinct indexed captures required")
    found = {str(item["pool_entry_id"]): item for item in selected}
    left, right = _capture(root, found[before], a), _capture(root, found[after], b)
    changed = _diff(left.identity, right.identity)
    if changed or left.counts.keys() != right.counts.keys():
        raise ValueError(f"capture environment differs: {changed}")
    flag = "--additional-config." + ("finegrained_tp_config" if switch == "scoped_tp_config" else switch)
    knobs = _diff(left.args, right.args)
    if flag not in knobs:
        raise ValueError("requested intervention is absent from real arguments")
    for options, captured in ((options_a, left.args), (options_b, right.args)):
        if (switch in options) != (flag in captured) or options.get(switch) != captured.get(flag):
            raise ValueError("simulator option differs from the actual serving configuration")
    val_a, val_b = options_a.get(switch), options_b.get(switch)
    subfields = (
        _diff(_object({} if val_a is None else val_a), _object({} if val_b is None else val_b))
        if isinstance(val_a, dict) or isinstance(val_b, dict)
        else []
    )
    extra = [k for k in knobs if k != flag]
    clocks = [_object(r["timing"]) for r in (a, b)]
    if clocks[0]["quant_group"] != clocks[1]["quant_group"]:
        raise ValueError("different runtime quantization groups")
    obs = [_number(t["obs_fwd_ms"]) for t in clocks]
    sim = [_number(t["sim_fwd_ms"]) for t in clocks]
    observed, predicted = _gain(*obs), _gain(*sim)
    structural = [_object(r["structural_v2"]) for r in (a, b)]
    ranks = {}
    for key, first in left.by_rank.items():
        second = right.by_rank[key]
        delta = right.counts[key].copy()
        delta.subtract(left.counts[key])
        ranks[key] = {
            "layer_evidence": [left.layer_sources[key], right.layer_sources[key]],
            "steady_windows": [len(first), len(second)], "fwd_us": [median(first), median(second)],
            "gain_pct": _gain(median(first), median(second)),
            "whole_capture_type_delta_including_prefill": {k: v for k, v in sorted(delta.items()) if v},
        }
    return {
        "schema": "mindie.sim.capture_pair/1", "captures": [before, after],
        "receipt_sha256": [left.signature, right.signature], "oracle_sha256": _digest(oracle),
        "launch_spec_digests": [left.spec.spec_digest, right.spec.spec_digest],
        "index": selected_index, "index_sha256": _digest(root / selected_index), "switch": switch,
        "match": "secondary_changes" if extra else "joint_change" if len(subfields) > 1 else "single_declared_switch",
        "changed_together": subfields,
        "auxiliary_metadata_unreported": sorted(set(_AUXILIARY) - left.identity.keys()),
        "additional_differences": extra, "cli_changes": {
            k: [left.args.get(k), right.args.get(k)] for k in knobs
        },
        "configuration": {k: a[k] for k in _FIXED}, "weights": left.meta["weights_mode"],
        "parallel": left.identity["parallel"], "workload": left.identity["workload"],
        "scaling": left.meta["scaling"], "by_rank": ranks,
        "observed_fwd_ms": obs, "predicted_fwd_ms": sim, "observed_gain_pct": observed,
        "predicted_gain_pct": predicted, "gain_error_pp": predicted - observed,
        "same_direction": observed * predicted > 0, "single_switch_evidence": not extra and len(subfields) <= 1,
        "observed_launches": [v["observed_launches"] for v in structural],
        "predicted_launches": [v["predicted_launches"] for v in structural],
    }


class _CliArgs(argparse.Namespace):
    oracle: Path
    pool: Path
    before: str
    after: str
    switch: str
    extended_index: bool
    require_single_switch: bool


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--switch", required=True)
    parser.add_argument("--extended-index", action="store_true", help="use the full index, including later waves")
    parser.add_argument("--require-single-switch", action="store_true")
    args = parser.parse_args(argv, namespace=_CliArgs())
    try:
        result = audit_pair(
            args.oracle, args.pool, args.before, args.after, args.switch, extended_index=args.extended_index,
        )
    except (ValueError, KeyError, TypeError, OSError, EOFError, csv.Error) as exc:
        print(f"invalid capture pair: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return int(not result["same_direction"] or (args.require_single_switch and not result["single_switch_evidence"]))


if __name__ == "__main__":
    raise SystemExit(main())
