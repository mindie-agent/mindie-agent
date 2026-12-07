# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read archived capture declarations without exporting launch paths or logs."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TextIO, TypeVar

from mindie_agent.contracts.capture_evidence import (
    BatchDeclaration,
    CanonicalCaptureMode,
    CaptureEvidence,
    CaptureModeProvenance,
    CaptureReference,
    DvfsEvidence,
    LaunchDeclaration,
    ObservedClockSample,
    ObservedRequest,
    RankDeclaration,
    RequestBatch,
    positive_clock_mhz,
)
from mindie_agent.contracts.capture_evidence import (
    canonicalize_capture_mode as _canonicalize_capture_mode,
)
from mindie_agent.core.io import sha256_file_with_size

from ._dfx_trace import record_degraded
from .errors import ProfilerSchemaError

_METADATA = ("capture_meta.json", "capture_manifest.json")
_RANK_DIRECTORY = re.compile(r"(?:.*_)?(?:rank|device)[_-]?\d+(?:_.*)?", re.IGNORECASE)
_NUMBERED_CSV = re.compile(r"kernel_details_rank(\d+)\.csv(?:\.gz)?", re.IGNORECASE)
_MAX_METADATA_BYTES = 32 * 1024 * 1024
_SAFE_LABEL = re.compile(r"[\w .+:-]{1,160}", re.ASCII)
_RELEASE_RECEIPT = "npu_smi_release_receipt.json"
_CLOCK_FIELDS = ("cur_freq_mhz", "observed_clock_mhz", "aicore_freq_mhz", "observed_aicore_freq_mhz")
T = TypeVar("T")


_KERNEL_CSV = re.compile(r"kernel_details[^/]*\.csv(?:\.gz)?", re.IGNORECASE)
_STANDARD_KERNEL_CSVS = ("kernel_details.csv", "kernel_details.csv.gz")


def is_kernel_csv(name: str) -> bool:
    return _KERNEL_CSV.fullmatch(name) is not None


def kernel_csv_candidates(directory: Path) -> list[Path]:
    """List kernel exports in selection order, including arm-specific filenames."""
    found = (path for path in directory.glob("kernel_details*.csv*")
             if is_kernel_csv(path.name) and path.is_file())

    def order(path: Path) -> tuple[int, int, str]:
        rank = numbered_csv_rank(path)
        if path.name.lower() in _STANDARD_KERNEL_CSVS:
            return 0, _STANDARD_KERNEL_CSVS.index(path.name.lower()), path.name
        if rank is not None:
            return 1, rank, path.name
        return 2, 0, path.name

    return sorted(found, key=order)


def numbered_csv_rank(path: Path) -> int | None:
    match = _NUMBERED_CSV.fullmatch(path.name)
    return int(match[1]) if match else None


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ProfilerSchemaError(f"{field}: expected a JSON object")
    return value


def _array(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ProfilerSchemaError(f"{field}: expected a JSON array")
    return value


def _read_object(path: Path) -> tuple[dict[str, object], CaptureReference]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_METADATA_BYTES + 1)
        if len(raw) > _MAX_METADATA_BYTES:
            raise ProfilerSchemaError(f"{path.name}: capture metadata exceeds the byte limit")
        value = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ProfilerSchemaError(f"{path.name}: invalid capture metadata JSON") from exc
    if path.name == "capture_manifest.json" and isinstance(value, list):
        value = {"kernel_csvs": value}
    return _object(value, path.name), CaptureReference(path.name, hashlib.sha256(raw).hexdigest(), len(raw))


def _label(value: object) -> str | None:
    return value if isinstance(value, str) and _SAFE_LABEL.fullmatch(value) else None


def _int(value: object, field: str, minimum: int = 0) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < minimum:
        raise ProfilerSchemaError(f"{field}: expected an integer >= {minimum}")
    return value


def _ints(value: object, field: str) -> tuple[int, ...]:
    if value is None:
        return ()
    items = _array(value, field)
    integers = []
    for item in items:
        if type(item) is not int or item < 0:
            raise ProfilerSchemaError(f"{field}: expected non-negative integers")
        integers.append(item)
    return tuple(integers)


def _metric(value: object, field: str) -> float | None:
    if value is None:
        return None
    if (type(value) is not int and type(value) is not float) or not math.isfinite(value) or value < 0:
        raise ProfilerSchemaError(f"{field}: expected a finite non-negative number")
    return float(value)


def _image_size(value: object) -> int | None:
    if isinstance(value, str) and (square := re.fullmatch(r"([1-9][0-9]*)x\1", value)):
        value = int(square[1])
    return _int(value, "image_size")


def _digest(value: object) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


def _flag(argv: list[str], option: str) -> str | None:
    for index, arg in enumerate(argv):
        if arg.startswith(option + "="):
            return arg.split("=", 1)[1]
        if arg == option:
            if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                raise ProfilerSchemaError(f"{option}: missing saved value")
            return argv[index + 1]
    return None


def _flag_int(argv: list[str], option: str) -> int | None:
    value = _flag(argv, option)
    if value is None:
        return None
    if not value.isdecimal() or int(value) == 0:
        raise ProfilerSchemaError(f"{option}: expected a positive saved value")
    return int(value)


def _flag_object(argv: list[str], option: str) -> dict[str, object]:
    value = _flag(argv, option)
    if value is None:
        return {}
    try:
        return _object(json.loads(value), option)
    except json.JSONDecodeError as exc:
        raise ProfilerSchemaError(f"{option}: invalid saved JSON") from exc


def _toggle(argv: list[str], option: str) -> bool | None:
    if option in argv and "--no-" + option[2:] in argv:
        raise ProfilerSchemaError(f"{option}: conflicting saved flags")
    if option in argv:
        return True
    return False if "--no-" + option[2:] in argv else None


def _boolean(value: object, field: str) -> bool | None:
    if value is not None and type(value) is not bool:
        raise ProfilerSchemaError(f"{field}: expected a Boolean")
    return value


def _agreed(left: T | None, right: T | None, field: str) -> T | None:
    if left is not None and right is not None and left != right:
        raise ProfilerSchemaError(f"{field}: capture declarations disagree")
    return left if left is not None else right


def _graph_mode(value: object) -> str | None:
    mode = _label(value)
    if mode is None:
        return None
    aliases = {"none": "eager", "full_decode_only": "full_decode", "decode_only_graph_capture": "full_decode"}
    return aliases.get(mode.lower(), mode.lower())


def _launch(doc: Mapping[str, object], argv: list[str], checkpoint: object) -> LaunchDeclaration:
    parallel = _object(doc.get("parallel_strategy", doc.get("parallel", {})), "parallel_strategy")
    features = _object(doc.get("features", {}), "features")
    compilation = _flag_object(argv, "--compilation-config")
    additional = _flag_object(argv, "--additional-config")
    ascend = _object(additional.get("ascend_compilation_config", {}), "ascend_compilation_config")
    speculative = _flag_object(argv, "--speculative-config")
    xlite = _object(additional.get("xlite_graph_config", {}), "xlite_graph_config")
    saved_mode: str | None
    if _boolean(xlite.get("enabled"), "xlite_graph_config.enabled"):
        saved_mode = "xlite_graph"
    else:
        saved_mode = "eager" if "--enforce-eager" in argv else _graph_mode(compilation.get("cudagraph_mode"))
    ep = parallel.get("ep")
    quantization = _label(doc.get("quant"))
    if quantization is None and isinstance(checkpoint, str):
        recipe = re.search(r"(?<![a-z0-9])(w8a8c8|w8a8|w4a8)(?![a-z0-9])", Path(checkpoint).name.casefold())
        if recipe:
            quantization = recipe[1].upper()
    static = _boolean(ascend.get("enable_static_kernel"), "static kernel")
    superkernel = _boolean(ascend.get("enable_super_kernel"), "superkernel")
    declared_static = _boolean(features.get("static_kernel"), "features.static_kernel")
    declared_superkernel = _boolean(features.get("super_kernel"), "features.super_kernel")
    static = _agreed(static, declared_static, "static kernel")
    superkernel = _agreed(superkernel, declared_superkernel, "superkernel")
    return LaunchDeclaration(
        framework="vllm-ascend" if argv and "vllm" in Path(argv[0]).name else _label(doc.get("framework")),
        graph_mode=_agreed(_graph_mode(features.get("aclgraph_mode")), saved_mode, "graph mode"),
        tp=_agreed(_int(parallel.get("tp"), "tp", 1), _flag_int(argv, "--tensor-parallel-size"), "tp"),
        dp=_agreed(_int(parallel.get("dp"), "dp", 1), _flag_int(argv, "--data-parallel-size"), "dp"),
        pp=_agreed(_int(parallel.get("pp"), "pp", 1), _flag_int(argv, "--pipeline-parallel-size"), "pp"),
        ep=_int(parallel.get("ep_size", ep if type(ep) is int else None), "ep_size", 1),
        ep_enabled=ep if type(ep) is bool else _toggle(argv, "--enable-expert-parallel"),
        quantization=quantization or _label(_flag(argv, "--quantization")),
        kv_cache_dtype=_label(_flag(argv, "--kv-cache-dtype")),
        static_kernel=static,
        superkernel=superkernel,
        capture_sizes=_ints(compilation.get("cudagraph_capture_sizes"), "cudagraph_capture_sizes"),
        max_model_len=_flag_int(argv, "--max-model-len"),
        max_num_seqs=_flag_int(argv, "--max-num-seqs"),
        max_num_batched_tokens=_flag_int(argv, "--max-num-batched-tokens"),
        block_size=_flag_int(argv, "--block-size"),
        chunked_prefill=_toggle(argv, "--enable-chunked-prefill"),
        prefix_caching=_toggle(argv, "--enable-prefix-caching"),
        speculative_config_sha256=(
            hashlib.sha256(json.dumps(speculative, sort_keys=True).encode()).hexdigest() if speculative else None
        ),
    )


def _requests(raw: object) -> tuple[ObservedRequest, ...]:
    requests = []
    for value in _array(raw, "profiled requests"):
        item = _object(value, "profiled request")
        if item.get("usage") is None:
            continue
        usage = _object(item["usage"], "usage")
        requests.append(ObservedRequest(
            _int(usage.get("prompt_tokens"), "prompt_tokens"),
            _int(usage.get("completion_tokens"), "completion_tokens"),
            _metric(item.get("ttft_ms"), "ttft_ms"), _metric(item.get("tpot_ms"), "tpot_ms"),
            _metric(item.get("e2e_ms"), "e2e_ms"),
        ))
    return tuple(requests)


def _rank_declarations(doc: Mapping[str, object]) -> tuple[RankDeclaration, ...]:
    ranks: dict[str, RankDeclaration] = {}
    for key in ("kernel_csvs", "exported_rank_coordinates"):
        seen: set[str] = set()
        raw_entries = doc.get(key, doc.get("copied_csvs", []) if key == "kernel_csvs" else [])
        entries: object = raw_entries
        if isinstance(raw_entries, dict):
            if "file" in raw_entries or "relative_path" in raw_entries:
                entries = [raw_entries]
            else:
                entries = [
                    value if isinstance(value, str) else {"file": name, **_object(value, key)}
                    for name, value in raw_entries.items()
                ]
        for value in _array(entries, key):
            row: dict[str, object] = {"file": value} if isinstance(value, str) else _object(value, key)
            filename = row.get("file") or row.get("relative_path")
            if not isinstance(filename, str) or not filename or "\\" in filename:
                raise ProfilerSchemaError(f"{key}: expected a capture-local path")
            relative = PurePosixPath(filename)
            if relative.is_absolute() or PureWindowsPath(filename).drive or ".." in relative.parts or not relative.name:
                raise ProfilerSchemaError(f"{key}: expected a capture-local path")
            name = relative.as_posix()
            if name in seen:
                raise ProfilerSchemaError(f"{key}: duplicate rank file {name}")
            seen.add(name)
            prior = ranks.get(name, RankDeclaration(name))
            physical = _ints(row.get("physical_device_ids"), "physical_device_ids")
            ranks[name] = RankDeclaration(
                name, _agreed(prior.devices or None, physical or None, f"{name}.devices") or (),
                _agreed(prior.replica, _int(row.get("dp"), "dp"), f"{name}.dp"),
                _agreed(prior.local_rank, _int(row.get("tp"), "tp"), f"{name}.tp"),
                _agreed(prior.sha256, _digest(row.get("sha256") or row.get("source_sha256")), f"{name}.sha256"),
                relative_path=name,
            )
    return tuple(ranks.values())


def capture_root(path: Path) -> Path:
    """Locate the owning capture for a file or rank export."""
    directory = path if path.is_dir() else path.parent
    ancestors = (directory, *tuple(directory.parents)[:5])
    for parent in ancestors:
        if any((parent / name).is_file() for name in _METADATA):
            return parent
        if parent.name == "raw":
            return parent.parent
    for parent in ancestors:
        if _RANK_DIRECTORY.fullmatch(parent.name):
            owner = parent.parent
            if owner.name.casefold() in {"profile", "profiles"}:
                return owner.parent
            return owner
    return directory


def capture_reference(path: Path, root: Path) -> CaptureReference:
    digest, size = sha256_file_with_size(path)
    relative = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    return CaptureReference(relative, digest, size)


def _capture_documents(root: Path) -> list[tuple[dict[str, object], CaptureReference]]:
    return [_read_object(root / name) for name in reversed(_METADATA) if (root / name).is_file()]


def read_capture_metadata(root: Path) -> dict[str, object]:
    """Read the merged capture declarations, with capture_meta.json taking precedence."""
    return {key: value for doc, _ in _capture_documents(root) for key, value in doc.items()}


def _saved_argv(value: object) -> list[str]:
    args = []
    for arg in _array(value, "serve_argv"):
        if not isinstance(arg, str):
            raise ProfilerSchemaError("serve_argv: expected strings")
        args.append(arg)
    return args


def canonicalize_capture_mode(raw: str | None) -> CanonicalCaptureMode | None:
    """Normalize vendor capture flags and legacy profiler reports."""
    if raw is not None and raw.strip().upper() == "FULL_DECODE_ONLY":
        return "decode_only_graph_capture"
    return _canonicalize_capture_mode(raw)


def capture_mode_from_metadata(
    doc: Mapping[str, object], *, argv: list[str] | None = None,
) -> CaptureModeProvenance:
    if argv is None:
        result = _object(doc.get("result", {}), "result")
        raw_argv = doc.get("serve_argv", result.get("serve_argv", result.get("argv")))
        if raw_argv is None:
            raw_argv = doc.get("argv", doc.get("launch_argv", []))
        argv = _saved_argv(raw_argv)

    additional = _flag_object(argv, "--additional-config")
    for value in (doc.get("xlite_graph_config"), additional.get("xlite_graph_config")):
        if isinstance(value, Mapping) and value.get("enabled") is True:
            return CaptureModeProvenance("xlite_graph", source="xlite_graph_config.enabled")

    features = _object(doc.get("features", {}), "features")
    unknown = CaptureModeProvenance("unobserved")
    for value, source in (
        (features.get("aclgraph_mode"), "features.aclgraph_mode"),
        (doc.get("capture_mode"), "capture_mode"),
        (doc.get("aclgraph_mode"), "aclgraph_mode"),
        (doc.get("mode"), "mode"),
    ):
        raw = _label(value)
        mode = canonicalize_capture_mode(raw)
        if mode is not None:
            return CaptureModeProvenance(mode, raw, source)
        if raw is not None and unknown.raw_mode is None:
            unknown = CaptureModeProvenance("unobserved", raw, source)

    if "--enforce-eager" in argv:
        return CaptureModeProvenance("eager", "--enforce-eager", "--enforce-eager")
    compilation = _flag_object(argv, "--compilation-config")
    raw = _label(compilation.get("cudagraph_mode"))
    if raw is not None:
        mode = canonicalize_capture_mode(raw)
        return CaptureModeProvenance(
            mode if mode is not None else "unobserved", raw, "--compilation-config.cudagraph_mode",
        )
    return unknown


def capture_meta_dvfs(doc: Mapping[str, object]) -> DvfsEvidence | None:
    """Read only recorded MHz from capture metadata."""
    mhz = positive_clock_mhz(doc.get("observed_aicore_freq_mhz"))
    for key in ("clock_start", "clock_end"):
        if mhz is not None:
            break
        clock = doc.get(key)
        if isinstance(clock, Mapping):
            mhz = next(
                (value for field in _CLOCK_FIELDS if (value := positive_clock_mhz(clock.get(field))) is not None),
                None,
            )
        else:
            mhz = positive_clock_mhz(clock)
    if mhz is None:
        return None
    return DvfsEvidence(
        "observed", mhz, "capture_meta", (ObservedClockSample(0, mhz, source="capture_meta"),),
    )


def _legacy_clock(raw: object) -> int | None:
    if type(raw) is float and positive_clock_mhz(raw) is not None:
        return int(raw) if raw.is_integer() else None
    return _int(raw, "clock")


def _release_receipt_path(root: Path, declared: object) -> str | None:
    for name in (declared, _RELEASE_RECEIPT):
        if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
            continue
        relative = PurePosixPath(name)
        if relative.is_absolute() or PureWindowsPath(name).drive or ".." in relative.parts or not relative.name:
            continue
        try:
            candidate = (root / relative).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                return relative.as_posix()
        except RuntimeError:
            record_degraded("capture_release_receipt_invalid_path")
            continue
    return None


def read_capture_evidence(path: str | Path) -> CaptureEvidence:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise ProfilerSchemaError(f"{source.name}: capture source does not exist")
    root = capture_root(source)
    documents = _capture_documents(root)
    if not documents:
        return CaptureEvidence(
            root, None, capture_mode=CaptureModeProvenance("unobserved"),
            release_receipt_path=_release_receipt_path(root, None),
        )
    doc = {key: value for document, _ in documents for key, value in document.items()}
    result = _object(doc.get("result", {}), "result")
    argv = _saved_argv(doc.get("serve_argv", result.get("serve_argv", result.get("argv", []))))
    config_path = root / "config.json"
    config, config_ref = _read_object(config_path) if config_path.is_file() else ({}, None)
    config_source = _object(doc.get("config_source", {}), "config_source")
    model_config_sha256 = config_ref.sha256 if config_ref else _digest(
        result.get("model_config_sha256") or config_source.get("staged_config_sha256")
    )
    launch_model = _flag(argv, "--model")
    if (launch_model is None and len(argv) > 2 and Path(argv[0]).name == "vllm"
            and argv[1] == "serve" and not argv[2].startswith("-")):
        launch_model = argv[2]
    checkpoint = doc.get("model_path") or config_source.get("path") or launch_model
    checkpoint_identity = (
        hashlib.sha256(checkpoint.encode()).hexdigest() if isinstance(checkpoint, str) else None
    )
    batches = []
    if "profiled_requests" in doc:
        raw = _array(doc["profiled_requests"], "profiled_requests")
        batches.append(RequestBatch(len(raw), _requests(raw)))
    for profile in _array(result.get("profiled", []), "result.profiled"):
        profile_row = _object(profile, "result.profiled entry")
        raw = _array(profile_row.get("results"), "result.profiled.results")
        concurrency = _int(profile_row.get("concurrency"), "concurrency", 1)
        if concurrency is None:
            raise ProfilerSchemaError("result.profiled: missing concurrency")
        batches.append(RequestBatch(concurrency, _requests(raw)))
    batch_profile = _object(doc.get("batch_profile", {}), "batch_profile")
    batch = BatchDeclaration(
        _label(batch_profile.get("mode")), _ints(batch_profile.get("prompt_lengths"), "prompt_lengths"),
        _int(batch_profile.get("max_tokens"), "max_tokens"),
        _int(batch_profile.get("shared_prefix_tokens"), "shared_prefix_tokens"),
        _int(batch_profile.get("prefix_hit_requests"), "prefix_hit_requests"),
        _image_size(batch_profile.get("image_size")),
    ) if batch_profile else None
    logs = _array(doc.get("error_lines", []), "error_lines")
    errors = (str(doc.get("error", "")), *map(str, logs))
    references = tuple(reference for _, reference in documents)
    if config_ref is not None:
        references += (config_ref,)
    return CaptureEvidence(
        root=root, capture_id=_label(doc.get("capture_id")),
        model=_label(doc.get("model")) or (_label(Path(launch_model).name) if launch_model else None),
        model_type=_label(config.get("model_type")), model_config_sha256=model_config_sha256,
        checkpoint_identity=checkpoint_identity,
        weights_mode=_label(doc.get("weights_mode") or doc.get("weight_init")),
        quantization_recipe_sha256=_digest(result.get("quant_model_description_sha256")),
        quantization_initialization="dummy_c8_scales" if result.get("dummy_c8_scales") else None,
        sku=_label(doc.get("hardware_sku") or doc.get("sku")),
        cann_version=_label(doc.get("cann_version")), clock_mhz=_legacy_clock(doc.get("observed_aicore_freq_mhz")),
        elapsed_s=_metric(doc.get("elapsed_s", doc.get("wall_s")), "elapsed"),
        phase=_label(doc.get("phase") or _object(doc.get("features", {}), "features").get("phase")),
        devices=_ints(doc.get("devices"), "devices"), ranks=_rank_declarations({**result, **doc}),
        launch=_launch(doc, argv, checkpoint), batch=batch, requests=tuple(batches), references=references,
        confirmed_stream_exhaustion=any(re.search(
            r"(?<!\d)207008(?!\d)|insufficient_stream_resources|stream resources are insufficient",
            error, re.IGNORECASE,
        ) for error in errors),
        driver_version=_label(doc.get("driver_version")),
        dvfs=capture_meta_dvfs(doc),
        capture_mode=capture_mode_from_metadata(doc, argv=argv or None),
        pipe_utilization_present=_boolean(doc.get("pipe_utilization_present"), "pipe_utilization_present"),
        release_receipt_path=_release_receipt_path(root, doc.get("release_receipt_path")),
    )


def open_capture_csv(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def csv_device(path: Path) -> int | None:
    """Read the first recorded device identity without scanning a full capture."""
    with open_capture_csv(path) as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        columns = [i for i, name in enumerate(header) if name.lower().replace("_", "").replace(" ", "") == "deviceid"]
        if columns:
            index, = columns
            for row in reader:
                if len(row) > index and row[index].strip().isdecimal():
                    return int(row[index])
    return None


def bind_rank_file(path: Path, evidence: CaptureEvidence) -> tuple[int | None, RankDeclaration | None]:
    resolved_root = evidence.root.resolve()
    resolved_path = path.resolve()
    relative = (
        resolved_path.relative_to(resolved_root).as_posix()
        if resolved_path.is_relative_to(resolved_root) else path.name
    )
    declarations = [(PurePosixPath(row.relative_path or row.filename).as_posix(), row) for row in evidence.ranks]
    matches = [row for name, row in declarations if name == relative]
    if not matches:
        matches = [row for name, row in declarations if "/" not in name and name == path.name]
    if len(matches) > 1:
        raise ProfilerSchemaError(f"{path.name}: ambiguous rank declaration match")
    declaration = matches[0] if matches else None
    device = csv_device(path)
    if declaration is not None:
        if declaration.devices and device not in declaration.devices:
            raise ProfilerSchemaError(f"{path.name}: CSV device disagrees with capture declaration")
        if declaration.sha256 is not None and sha256_file_with_size(path)[0] != declaration.sha256:
            raise ProfilerSchemaError(f"{path.name}: CSV digest disagrees with capture declaration")
    if (declaration is None or not declaration.devices) and (
        device is not None and evidence.devices and device not in evidence.devices
    ):
        raise ProfilerSchemaError(f"{path.name}: CSV device is outside the declared device set")
    return device, declaration


def auxiliary_input(path: Path) -> str | None:
    """Identify Ascend exports that cannot supply a kernel observation."""
    name = path.name.lower()
    if name == "communication.json":
        return "communication sidecar; pass the capture root to profiler comm"
    if name == "communication_matrix.json":
        return "sampled communication matrix; pass the capture root to profiler comm"
    if name.endswith((".csv", ".csv.gz")) and numbered_csv_rank(path) is None:
        with open_capture_csv(path) as stream:
            columns = {re.sub(r"[^a-z0-9]", "", cell.casefold()) for cell in next(csv.reader(stream), [])}
        if not columns.intersection({"starttimeus", "starttimens", "startus"}) and (
            any("bandwidth" in key or key in {"bwgbps", "gbps"} for key in columns)
            or re.search(r"(?:bandwidth|(?:^|_)bw(?:_|\.)|communication_statistic)", name)
        ):
            return "bandwidth summary CSV; pass the rank kernel CSV or capture root"
    if "pipe" in name and name.endswith((".json", ".json.gz")):
        return "pipe timeline; pass a kernel CSV, profiler DB, or native device trace"
    return None
