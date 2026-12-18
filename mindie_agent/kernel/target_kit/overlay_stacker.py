# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engine-agnostic zero-invasion symlink-shadow overlay stacker and runtime hit receipt."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import uuid
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

OVERLAY_MANIFEST_SCHEMA = "mindie.overlay-manifest/1"
HIT_RECEIPT_SCHEMA = "mindie.kernel-hit-receipt/1"
DEFAULT_RECEIPT_ENV_VAR = "MINDIE_KERNEL_RECEIPT_PATH"
DEFAULT_RUN_ID_ENV_VAR = "MINDIE_KERNEL_RUN_ID"
DEFAULT_WORKER_RANK_ENV_VAR = "MINDIE_KERNEL_WORKER_RANK"
DEFAULT_OVERLAY_SHA_ENV_VAR = "MINDIE_OVERLAY_SHA256"
SAFE_ROLLBACK_COMMAND = 'export PYTHONPATH="${MINDIE_PREV_PYTHONPATH:-}"'

HitPhase = Literal["runtime_exec", "graph_capture"]
_VALID_HIT_PHASES: frozenset[str] = frozenset({"runtime_exec", "graph_capture"})

_LAYER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_PKG_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_ENV_FLAG_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
_MAX_TRACKED_SHAPES = 64


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_relpath(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw or "\\" in raw:
        raise ValueError(f"invalid relative overlay path: {raw!r}")
    pure = PurePosixPath(raw)
    if pure.is_absolute():
        raise ValueError(f"patched file path must be relative to package root: {raw!r}")
    parts = [part for part in pure.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"patched file path escapes package root: {raw!r}")
    return "/".join(parts)


def default_layer_env_flag(layer_id: str) -> str:
    """Derive canonical MINDIE_OVERLAY_<ID> env toggle from a layer_id."""
    if not _LAYER_ID_RE.fullmatch(layer_id):
        raise ValueError(f"invalid overlay layer_id: {layer_id!r}")
    token = re.sub(r"[^A-Za-z0-9]+", "_", layer_id).strip("_").upper()
    if not token:
        raise ValueError(f"cannot derive env toggle from layer_id: {layer_id!r}")
    return f"MINDIE_OVERLAY_{token}"


@dataclass(frozen=True, slots=True)
class OverlayLayerSpec:
    """Declarative specification for one orthogonal kernel injection overlay layer."""

    layer_id: str
    package_name: str
    source_root: Path
    patched_files: dict[str, Path]
    env_flag: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.layer_id, str) or not _LAYER_ID_RE.fullmatch(self.layer_id):
            raise ValueError(f"invalid overlay layer_id: {self.layer_id!r}")
        if not isinstance(self.package_name, str) or not _PKG_NAME_RE.fullmatch(self.package_name):
            raise ValueError(f"invalid target package_name: {self.package_name!r}")
        if not isinstance(self.source_root, Path):
            raise ValueError("source_root must be a pathlib.Path")
        if not isinstance(self.patched_files, dict) or not self.patched_files:
            raise ValueError(f"layer '{self.layer_id}' must declare at least one patched file")
        for rel, src in self.patched_files.items():
            _normalize_relpath(rel)
            if not isinstance(src, Path):
                raise ValueError(f"patched_files[{rel!r}] must be a pathlib.Path")
        if self.env_flag is not None and not _ENV_FLAG_RE.fullmatch(self.env_flag):
            raise ValueError(f"invalid env_flag name: {self.env_flag!r}")

    @property
    def resolved_env_flag(self) -> str:
        return self.env_flag if self.env_flag is not None else default_layer_env_flag(self.layer_id)


@dataclass(frozen=True, slots=True)
class OverlayComposition:
    """Immutable receipt describing a constructed symlink-shadow overlay tree."""

    overlay_root: Path
    pythonpath_entry: str
    layers: tuple[str, ...]
    file_hashes: dict[str, str]
    manifest_path: Path
    overlay_sha256: str = ""

    @property
    def rollback_command(self) -> str:
        return SAFE_ROLLBACK_COMMAND

    @property
    def activation_command(self) -> str:
        return (
            'export MINDIE_PREV_PYTHONPATH="${PYTHONPATH:-}" && '
            f'export PYTHONPATH="{self.pythonpath_entry}${{PYTHONPATH:+:$PYTHONPATH}}"'
        )


def _compute_overlay_sha256(
    package_name: str,
    file_hashes: dict[str, str],
    layer_records: list[dict[str, Any]],
) -> str:
    canonical = json.dumps(
        {
            "schema": OVERLAY_MANIFEST_SCHEMA,
            "package_name": package_name,
            "file_hashes": file_hashes,
            "layers": [
                {
                    "layer_id": rec["layer_id"],
                    "env_flag": rec["env_flag"],
                    "patched_files": {
                        rel: info["sha256"] for rel, info in sorted(rec["patched_files"].items())
                    },
                }
                for rec in layer_records
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _require_overlay_ownership(out_dir: Path) -> None:
    """Verify `out_dir` carries an existing MindIE overlay manifest before `--force` removal."""
    manifest = out_dir / "overlay_manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError(
            f"refusing force overwrite of non-empty directory without toolkit ownership marker "
            f"({manifest.name} with schema={OVERLAY_MANIFEST_SCHEMA!r}): {out_dir}"
        )
    try:
        raw = json.loads(manifest.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"refusing force overwrite of {out_dir}: unreadable {manifest.name}: {exc}"
        ) from exc
    if not isinstance(raw, dict) or raw.get("schema") != OVERLAY_MANIFEST_SCHEMA:
        raise ValueError(
            f"refusing force overwrite of {out_dir}: {manifest.name} does not carry "
            f"schema={OVERLAY_MANIFEST_SCHEMA!r}"
        )


def _resolve_patched_source(layer: OverlayLayerSpec, raw_src: Path) -> Path:
    candidate = raw_src if raw_src.is_absolute() else (layer.source_root / raw_src)
    resolved = candidate.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"patched source for layer '{layer.layer_id}' is not a regular file: {candidate}")
    return resolved


def _populate_symlink_shadow(
    base_dir: Path,
    dst_dir: Path,
    patch_tree: dict[str, Any],
) -> None:
    """Mirror base_dir into dst_dir using symlinks for untouched entries and copies for patched files."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    base_entries = {entry.name: entry for entry in base_dir.iterdir()} if base_dir.is_dir() else {}

    for name, base_entry in sorted(base_entries.items()):
        if name == "__pycache__":
            continue
        dst_entry = dst_dir / name
        if name not in patch_tree:
            os.symlink(base_entry, dst_entry)
            continue
        node = patch_tree[name]
        if isinstance(node, Path):
            shutil.copy2(node, dst_entry)
        else:
            if not base_entry.is_dir():
                raise ValueError(
                    f"cannot descend through non-directory base entry '{base_entry}' for patched subtree"
                )
            _populate_symlink_shadow(base_entry, dst_entry, node)

    for name, node in sorted(patch_tree.items()):
        if name in base_entries:
            continue
        dst_entry = dst_dir / name
        if isinstance(node, Path):
            shutil.copy2(node, dst_entry)
        else:
            _populate_symlink_shadow(base_dir / name, dst_entry, node)


def _insert_patch_node(tree: dict[str, Any], parts: tuple[str, ...], source_file: Path) -> None:
    cursor = tree
    for part in parts[:-1]:
        existing = cursor.get(part)
        if isinstance(existing, Path):
            raise ValueError(f"path conflict between patched file and patched directory at '{part}'")
        if existing is None:
            existing = {}
            cursor[part] = existing
        cursor = existing
    leaf = parts[-1]
    if leaf in cursor:
        raise ValueError(f"path conflict between patched file and patched directory at '{leaf}'")
    cursor[leaf] = source_file


def _relpath_to_module(package_name: str, rel_posix: str) -> tuple[str | None, bool]:
    """Map a package-relative .py path to its dotted Python module name and is_package flag."""
    if not rel_posix.endswith(".py"):
        return None, False
    parts = PurePosixPath(rel_posix).parts
    if parts[-1] == "__init__.py":
        mod_parts = (package_name, *parts[:-1])
        return ".".join(mod_parts), True
    stem = parts[-1][:-3]
    if not stem:
        return None, False
    mod_parts = (package_name, *parts[:-1], stem)
    return ".".join(mod_parts), False


def _render_sitecustomize(
    package_name: str,
    base_package_dir: Path,
    overlay_root: Path,
    manifest_path: Path,
    overlay_sha256: str,
    layer_records: list[dict[str, Any]],
) -> str:
    """Render a zero-dependency stdlib-only sitecustomize.py supporting per-layer env toggles."""
    config_payload = {
        "schema": OVERLAY_MANIFEST_SCHEMA,
        "package_name": package_name,
        "base_package_dir": str(base_package_dir),
        "overlay_root": str(overlay_root),
        "manifest_path": str(manifest_path),
        "overlay_sha256": overlay_sha256,
        "layers": layer_records,
    }
    config_json = json.dumps(config_payload, indent=2, sort_keys=True)
    return (
        "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        "# MindIE is licensed under Mulan PSL v2.\n"
        "# Generated by mindie_agent.kernel.target_kit.overlay_stacker.\n"
        f"# Rollback: {SAFE_ROLLBACK_COMMAND}\n"
        "from __future__ import annotations\n"
        "\n"
        "import atexit\n"
        "import importlib.abc\n"
        "import importlib.util\n"
        "import json\n"
        "import os\n"
        "import re\n"
        "import sys\n"
        "import tempfile\n"
        "import threading\n"
        "import uuid\n"
        "from datetime import datetime, timezone\n"
        "from pathlib import Path\n"
        "\n"
        f"MINDIE_OVERLAY_CONFIG = json.loads({config_json!r})\n"
        "MINDIE_OVERLAY_MANIFEST = MINDIE_OVERLAY_CONFIG['manifest_path']\n"
        "MINDIE_OVERLAY_SHA256 = MINDIE_OVERLAY_CONFIG['overlay_sha256']\n"
        "\n"
        "\n"
        "def _parse_toggle(env_flag: str) -> bool:\n"
        "    raw = os.environ.get(env_flag)\n"
        "    if raw is None or raw == '':\n"
        "        return True\n"
        "    if raw == '1':\n"
        "        return True\n"
        "    if raw == '0':\n"
        "        return False\n"
        "    raise ValueError(f\"invalid overlay toggle {env_flag}={raw!r}; expected '0' or '1'\")\n"
        "\n"
        "\n"
        "def _parse_worker_rank() -> tuple[int, bool]:\n"
        "    for key in ('MINDIE_KERNEL_WORKER_RANK', 'RANK'):\n"
        "        raw = os.environ.get(key)\n"
        "        if raw is not None and raw.strip() != '':\n"
        "            val = raw.strip()\n"
        "            if not val.isdecimal():\n"
        "                raise ValueError(f'invalid worker rank {key}={raw!r}; expected non-negative integer')\n"
        "            return int(val), True\n"
        "    return 0, False\n"
        "\n"
        "\n"
        "class _DisabledLayerBypassFinder(importlib.abc.MetaPathFinder):\n"
        "    \"\"\"Bypass overlay copies for disabled layers while preserving overlay __path__ for nested patches.\"\"\"\n"
        "\n"
        "    def __init__(self, disabled_modules: dict[str, tuple[str | None, str | None, bool]]) -> None:\n"
        "        self._disabled = disabled_modules\n"
        "\n"
        "    def find_spec(self, fullname: str, path=None, target=None):\n"
        "        entry = self._disabled.get(fullname)\n"
        "        if entry is None:\n"
        "            return None\n"
        "        base_file, overlay_pkg_dir, is_pkg = entry\n"
        "        if base_file is None or not os.path.isfile(base_file):\n"
        "            raise ModuleNotFoundError(\n"
        "                f\"module {fullname!r} belongs to a disabled overlay layer and has no base file\"\n"
        "            )\n"
        "        if is_pkg:\n"
        "            search_locs: list[str] = []\n"
        "            if overlay_pkg_dir and os.path.isdir(overlay_pkg_dir):\n"
        "                search_locs.append(overlay_pkg_dir)\n"
        "            base_pkg_dir = os.path.dirname(base_file)\n"
        "            if base_pkg_dir not in search_locs:\n"
        "                search_locs.append(base_pkg_dir)\n"
        "        else:\n"
        "            search_locs = None\n"
        "        return importlib.util.spec_from_file_location(\n"
        "            fullname, base_file, submodule_search_locations=search_locs\n"
        "        )\n"
        "\n"
        "\n"
        "def _activate_overlay_toggles() -> tuple[tuple[str, ...], tuple[str, ...]]:\n"
        "    active: list[str] = []\n"
        "    disabled: list[str] = []\n"
        "    disabled_modules: dict[str, tuple[str | None, str | None, bool]] = {}\n"
        "    base_dir = Path(MINDIE_OVERLAY_CONFIG['base_package_dir'])\n"
        "    overlay_pkg_root = Path(MINDIE_OVERLAY_CONFIG['overlay_root']) / MINDIE_OVERLAY_CONFIG['package_name']\n"
        "    for layer in MINDIE_OVERLAY_CONFIG['layers']:\n"
        "        enabled = _parse_toggle(layer['env_flag'])\n"
        "        if enabled:\n"
        "            active.append(layer['layer_id'])\n"
        "        else:\n"
        "            disabled.append(layer['layer_id'])\n"
        "            for mod_info in layer['modules']:\n"
        "                relpath = mod_info['relpath']\n"
        "                base_path = str(base_dir / relpath) if mod_info['base_exists'] else None\n"
        "                is_pkg = bool(mod_info['is_package'])\n"
        "                overlay_dir = str((overlay_pkg_root / relpath).parent) if is_pkg else None\n"
        "                disabled_modules[mod_info['module']] = (base_path, overlay_dir, is_pkg)\n"
        "    _parse_worker_rank()\n"
        "    if disabled_modules:\n"
        "        sys.meta_path.insert(0, _DisabledLayerBypassFinder(disabled_modules))\n"
        "    return tuple(active), tuple(disabled)\n"
        "\n"
        "\n"
        "try:\n"
        "    MINDIE_OVERLAY_ACTIVE_LAYERS, MINDIE_OVERLAY_DISABLED_LAYERS = _activate_overlay_toggles()\n"
        "except ValueError as _mindie_toggle_exc:\n"
        "    sys.stderr.write(f'[mindie-overlay] ERROR: {_mindie_toggle_exc}\\n')\n"
        "    sys.stderr.flush()\n"
        "    raise SystemExit(2) from None\n"
        "\n"
        "\n"
        "_HIT_LOCK = threading.Lock()\n"
        "_HIT_STATE: dict[str, dict[str, object]] = {}\n"
        "_MINDIE_TRACKER_FLUSHED_PATHS: set[str] = set()\n"
        "_DEFAULT_RUN_ID = os.environ.get('MINDIE_KERNEL_RUN_ID', '').strip() or f'run-{os.getpid()}-{uuid.uuid4().hex[:12]}'\n"
        "\n"
        "\n"
        "def _resolve_receipt_output_path(raw_target: str, run_id: str, worker_rank: int, per_rank: bool) -> Path:\n"
        "    is_dir = raw_target.endswith(('/', os.sep)) or Path(raw_target).is_dir()\n"
        "    if is_dir:\n"
        "        safe_run = re.sub(r'[^A-Za-z0-9_.-]+', '_', run_id).strip('_')[:64] or 'run'\n"
        "        return Path(raw_target) / f'receipt_{safe_run}_rank{worker_rank}.json'\n"
        "    base = Path(raw_target)\n"
        "    if per_rank:\n"
        "        if base.stem.endswith(f'.rank{worker_rank}'):\n"
        "            return base\n"
        "        return base.with_name(f'{base.stem}.rank{worker_rank}{base.suffix or \".json\"}')\n"
        "    return base\n"
        "\n"
        "\n"
        "def record_kernel_hit(\n"
        "    kernel_id: str,\n"
        "    *,\n"
        "    shape: tuple[int, ...] = (),\n"
        "    backend: str = 'direct_elf',\n"
        "    phase: str | None = None,\n"
        "    in_graph_capture: bool | None = None,\n"
        ") -> int:\n"
        "    if phase is not None and phase not in ('runtime_exec', 'graph_capture'):\n"
        "        raise ValueError(f'unsupported hit phase {phase!r}')\n"
        "    if in_graph_capture is not None and not isinstance(in_graph_capture, bool):\n"
        "        raise ValueError('in_graph_capture must be a bool or None')\n"
        "    if phase is not None and in_graph_capture is not None:\n"
        "        expected = 'graph_capture' if in_graph_capture else 'runtime_exec'\n"
        "        if phase != expected:\n"
        "            raise ValueError(f'conflicting phase={phase!r} and in_graph_capture={in_graph_capture!r}')\n"
        "    effective_phase = phase if phase is not None else ('graph_capture' if in_graph_capture else 'runtime_exec')\n"
        "    now = datetime.now(timezone.utc).isoformat(timespec='milliseconds')\n"
        "    norm_shape = [int(d) for d in shape]\n"
        "    with _HIT_LOCK:\n"
        "        row = _HIT_STATE.get(kernel_id)\n"
        "        if row is None:\n"
        "            row = {\n"
        "                'hits': 0,\n"
        "                'backends': [],\n"
        "                'shapes': [],\n"
        "                'phases': [],\n"
        "                'runtime_exec_hits': 0,\n"
        "                'graph_capture_hits': 0,\n"
        "                'eager_hits': 0,\n"
        "                'first_ts_utc': now,\n"
        "                'last_ts_utc': now,\n"
        "            }\n"
        "            _HIT_STATE[kernel_id] = row\n"
        "        row['hits'] = int(row['hits']) + 1\n"
        "        if backend not in row['backends']:\n"
        "            row['backends'].append(backend)\n"
        "        if norm_shape not in row['shapes'] and len(row['shapes']) < 64:\n"
        "            row['shapes'].append(norm_shape)\n"
        "        if effective_phase not in row['phases']:\n"
        "            row['phases'].append(effective_phase)\n"
        "        if effective_phase == 'graph_capture':\n"
        "            row['graph_capture_hits'] = int(row['graph_capture_hits']) + 1\n"
        "        else:\n"
        "            row['runtime_exec_hits'] = int(row['runtime_exec_hits']) + 1\n"
        "            row['eager_hits'] = int(row['eager_hits']) + 1\n"
        "        row['last_ts_utc'] = now\n"
        "        return int(row['hits'])\n"
        "\n"
        "\n"
        "def flush_kernel_hits(path: str | Path | None = None) -> Path | None:\n"
        "    raw_target = str(path).strip() if path is not None else os.environ.get('MINDIE_KERNEL_RECEIPT_PATH', '').strip()\n"
        "    if not raw_target:\n"
        "        return None\n"
        "    run_id = os.environ.get('MINDIE_KERNEL_RUN_ID', '').strip() or _DEFAULT_RUN_ID\n"
        "    worker_rank, per_rank = _parse_worker_rank()\n"
        "    out_path = _resolve_receipt_output_path(raw_target, run_id, worker_rank, per_rank)\n"
        "    with _HIT_LOCK:\n"
        "        if not _HIT_STATE and str(out_path.resolve()) in _MINDIE_TRACKER_FLUSHED_PATHS:\n"
        "            return out_path\n"
        "        kernels = {k: dict(v) for k, v in sorted(_HIT_STATE.items())}\n"
        "    out_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    total_hits = sum(int(v['hits']) for v in kernels.values())\n"
        "    total_runtime = sum(int(v['runtime_exec_hits']) for v in kernels.values())\n"
        "    payload = {\n"
        "        'schema': 'mindie.kernel-hit-receipt/1',\n"
        "        'run_id': run_id,\n"
        "        'overlay_sha256': MINDIE_OVERLAY_SHA256,\n"
        "        'worker_rank': worker_rank,\n"
        "        'pid': os.getpid(),\n"
        "        'written_at_utc': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),\n"
        "        'status': 'completed_with_hits' if total_hits > 0 else 'completed_zero_hits',\n"
        "        'total_hits': total_hits,\n"
        "        'total_runtime_exec_hits': total_runtime,\n"
        "        'kernels': kernels,\n"
        "    }\n"
        "    fd, tmp_name = tempfile.mkstemp(prefix='.receipt-', suffix='.json', dir=str(out_path.parent))\n"
        "    try:\n"
        "        with os.fdopen(fd, 'w', encoding='utf-8') as handle:\n"
        "            json.dump(payload, handle, indent=2, sort_keys=True)\n"
        "            handle.write('\\n')\n"
        "        os.replace(tmp_name, out_path)\n"
        "    except BaseException:\n"
        "        if os.path.exists(tmp_name):\n"
        "            os.unlink(tmp_name)\n"
        "        raise\n"
        "    return out_path\n"
        "\n"
        "\n"
        "def _flush_sitecustomize_hits() -> None:\n"
        "    try:\n"
        "        flush_kernel_hits()\n"
        "    except TimeoutError:\n"
        "        raise\n"
        "    except (OSError, ValueError) as exc:\n"
        "        sys.stderr.write(f'[mindie-overlay] warning: failed to flush hit receipt: {exc}\\n')\n"
        "\n"
        "\n"
        "atexit.register(_flush_sitecustomize_hits)\n"
    )


def build_symlink_overlay(
    base_package_dir: Path,
    layers: Sequence[OverlayLayerSpec],
    out_dir: Path,
    *,
    force: bool = False,
) -> OverlayComposition:
    """Compose orthogonal kernel overlay layers into a non-invasive symlink-shadow tree."""
    if not isinstance(base_package_dir, Path) or not isinstance(out_dir, Path):
        raise ValueError("base_package_dir and out_dir must be pathlib.Path instances")
    if out_dir.is_symlink():
        raise ValueError(f"out_dir must not be a symlink: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"out_dir exists and is not a directory: {out_dir}")
    if not base_package_dir.is_dir():
        raise FileNotFoundError(f"base_package_dir does not exist or is not a directory: {base_package_dir}")
    if not layers:
        raise ValueError("at least one OverlayLayerSpec is required")

    resolved_base = base_package_dir.resolve(strict=True)
    resolved_out = out_dir.resolve()
    if (
        resolved_out == resolved_base
        or resolved_base.is_relative_to(resolved_out)
        or resolved_out.is_relative_to(resolved_base)
    ):
        raise ValueError("out_dir must not equal, enclose, or reside inside base_package_dir")

    package_names = {layer.package_name for layer in layers}
    if len(package_names) != 1:
        raise ValueError(
            f"all overlay layers must target the same package_name; got {sorted(package_names)}"
        )
    package_name = next(iter(package_names))

    seen_layer_ids: set[str] = set()
    seen_env_flags: dict[str, str] = {}
    owner_by_relpath: dict[str, str] = {}
    resolved_patches: dict[str, tuple[str, Path]] = {}
    patch_tree: dict[str, Any] = {}
    layer_records: list[dict[str, Any]] = []

    for layer in layers:
        if layer.layer_id in seen_layer_ids:
            raise ValueError(f"duplicate overlay layer_id: '{layer.layer_id}'")
        seen_layer_ids.add(layer.layer_id)
        flag = layer.resolved_env_flag
        if flag in seen_env_flags:
            raise ValueError(
                f"env_flag collision '{flag}' between layers '{seen_env_flags[flag]}' and '{layer.layer_id}'"
            )
        seen_env_flags[flag] = layer.layer_id

        layer_files: dict[str, dict[str, Any]] = {}
        layer_modules: list[dict[str, Any]] = []
        for raw_rel, raw_src in sorted(layer.patched_files.items()):
            rel_posix = _normalize_relpath(raw_rel)
            if rel_posix in owner_by_relpath:
                existing_owner = owner_by_relpath[rel_posix]
                raise ValueError(
                    f"Overlay layer conflict on '{rel_posix}': "
                    f"patched by both '{existing_owner}' and '{layer.layer_id}'"
                )
            src_file = _resolve_patched_source(layer, raw_src)
            if src_file.is_relative_to(resolved_out):
                raise ValueError(
                    f"patched source '{src_file}' for layer '{layer.layer_id}' lies inside out_dir '{resolved_out}'"
                )
            owner_by_relpath[rel_posix] = layer.layer_id
            resolved_patches[rel_posix] = (layer.layer_id, src_file)
            _insert_patch_node(patch_tree, PurePosixPath(rel_posix).parts, src_file)

            src_sha = _sha256_file(src_file)
            base_candidate = resolved_base / rel_posix
            base_exists = base_candidate.is_file()
            layer_files[rel_posix] = {
                "source_path": str(src_file),
                "sha256": src_sha,
                "base_exists": base_exists,
                "base_sha256": _sha256_file(base_candidate) if base_exists else None,
            }
            mod_name, is_pkg = _relpath_to_module(package_name, rel_posix)
            if mod_name is not None:
                layer_modules.append({
                    "module": mod_name,
                    "relpath": rel_posix,
                    "is_package": is_pkg,
                    "base_exists": base_exists,
                })

        layer_records.append({
            "layer_id": layer.layer_id,
            "package_name": layer.package_name,
            "env_flag": flag,
            "description": layer.description,
            "patched_files": layer_files,
            "modules": layer_modules,
        })

    if resolved_out.exists() and any(resolved_out.iterdir()):
        if not force:
            raise FileExistsError(
                f"overlay output directory already exists and is non-empty: {resolved_out} "
                "(pass force=True to rebuild)"
            )
        _require_overlay_ownership(resolved_out)
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)

    pkg_dst = resolved_out / package_name
    _populate_symlink_shadow(resolved_base, pkg_dst, patch_tree)

    file_hashes: dict[str, str] = {}
    for rel_posix in sorted(resolved_patches):
        copied = pkg_dst / rel_posix
        if not copied.is_file() or copied.is_symlink():
            raise RuntimeError(f"expected real copied patched file at {copied}")
        file_hashes[rel_posix] = _sha256_file(copied)

    overlay_sha256 = _compute_overlay_sha256(package_name, file_hashes, layer_records)
    manifest_path = resolved_out / "overlay_manifest.json"
    sitecustomize_path = resolved_out / "sitecustomize.py"
    sitecustomize_source = _render_sitecustomize(
        package_name=package_name,
        base_package_dir=resolved_base,
        overlay_root=resolved_out,
        manifest_path=manifest_path,
        overlay_sha256=overlay_sha256,
        layer_records=layer_records,
    )
    sitecustomize_path.write_text(sitecustomize_source, encoding="utf-8")

    composition = OverlayComposition(
        overlay_root=resolved_out,
        pythonpath_entry=str(resolved_out),
        layers=tuple(layer.layer_id for layer in layers),
        file_hashes=file_hashes,
        manifest_path=manifest_path,
        overlay_sha256=overlay_sha256,
    )
    manifest = {
        "schema": OVERLAY_MANIFEST_SCHEMA,
        "created_at_utc": _utc_now_iso(),
        "package_name": package_name,
        "base_package_dir": str(resolved_base),
        "overlay_root": str(resolved_out),
        "overlay_sha256": overlay_sha256,
        "pythonpath_entry": str(resolved_out),
        "activation_command": composition.activation_command,
        "rollback_command": composition.rollback_command,
        "sitecustomize_sha256": _sha256_file(sitecustomize_path),
        "layers": layer_records,
        "file_hashes": file_hashes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return composition


@dataclass(frozen=True, slots=True)
class KernelHitRecord:
    """Aggregated runtime dispatch evidence for a single kernel_id."""

    kernel_id: str
    hits: int
    backends: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    graph_capture_hits: int
    eager_hits: int
    first_ts_utc: str
    last_ts_utc: str
    runtime_exec_hits: int = 0


@dataclass(frozen=True, slots=True)
class HitReceiptVerification:
    """Structured pass/fail verdict catching silent fallback of custom kernels."""

    passed: bool
    receipt_path: Path
    required_kernels: tuple[str, ...]
    min_hits: int
    observed_hits: dict[str, int]
    missing_kernels: tuple[str, ...]
    under_threshold_kernels: dict[str, int]
    error: str | None = None
    observed_capture_hits: dict[str, int] = field(default_factory=dict)
    observed_ranks: tuple[int, ...] = ()
    missing_ranks: tuple[int, ...] = ()
    per_rank_hits: dict[int, dict[str, int]] = field(default_factory=dict)
    run_id: str | None = None
    overlay_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "receipt_path": str(self.receipt_path),
            "required_kernels": list(self.required_kernels),
            "min_hits": self.min_hits,
            "observed_hits": dict(self.observed_hits),
            "observed_capture_hits": dict(self.observed_capture_hits),
            "missing_kernels": list(self.missing_kernels),
            "under_threshold_kernels": dict(self.under_threshold_kernels),
            "observed_ranks": list(self.observed_ranks),
            "missing_ranks": list(self.missing_ranks),
            "per_rank_hits": {str(rank): dict(hits) for rank, hits in sorted(self.per_rank_hits.items())},
            "run_id": self.run_id,
            "overlay_sha256": self.overlay_sha256,
            "error": self.error,
        }


def _parse_rank_from_env() -> tuple[int, bool]:
    for key in (DEFAULT_WORKER_RANK_ENV_VAR, "RANK"):
        raw = os.environ.get(key)
        if raw is not None and raw.strip() != "":
            val = raw.strip()
            if not val.isdecimal():
                raise ValueError(f"invalid worker rank {key}={raw!r}; expected non-negative integer")
            return int(val), True
    return 0, False


def _detect_loaded_overlay_sha256() -> str | None:
    env_val = os.environ.get(DEFAULT_OVERLAY_SHA_ENV_VAR, "").strip()
    if env_val:
        return env_val
    site_mod = sys.modules.get("sitecustomize")
    if site_mod is not None:
        val = site_mod.__dict__.get("MINDIE_OVERLAY_SHA256")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _resolve_rank_receipt_path(raw_target: Path | str, run_id: str, worker_rank: int, per_rank: bool) -> Path:
    if isinstance(raw_target, Path):
        is_dir = raw_target.is_dir()
        base = raw_target
    else:
        is_dir = raw_target.endswith(("/", os.sep)) or Path(raw_target).is_dir()
        base = Path(raw_target)
    if is_dir:
        safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_")[:64] or "run"
        return base / f"receipt_{safe_run}_rank{worker_rank}.json"
    if per_rank:
        if base.stem.endswith(f".rank{worker_rank}"):
            return base
        return base.with_name(f"{base.stem}.rank{worker_rank}{base.suffix or '.json'}")
    return base


class KernelHitTracker:
    """Lightweight thread-safe runtime execution receipt recorder with run/overlay/rank binding."""

    def __init__(
        self,
        *,
        receipt_path: Path | str | None = None,
        register_atexit: bool = True,
        env_var: str = DEFAULT_RECEIPT_ENV_VAR,
        run_id: str | None = None,
        overlay_sha256: str | None = None,
        worker_rank: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        self._receipt_path: Path | str | None = receipt_path
        self._env_var = env_var
        self._pid = os.getpid()

        if run_id is not None:
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError("run_id must be a non-empty string or None")
            self._run_id = run_id.strip()
        else:
            env_run_id = os.environ.get(DEFAULT_RUN_ID_ENV_VAR, "").strip()
            self._run_id = env_run_id or f"run-{self._pid}-{uuid.uuid4().hex[:12]}"

        if overlay_sha256 is not None:
            if not isinstance(overlay_sha256, str) or not overlay_sha256.strip():
                raise ValueError("overlay_sha256 must be a non-empty string or None")
            self._overlay_sha256: str | None = overlay_sha256.strip()
        else:
            self._overlay_sha256 = _detect_loaded_overlay_sha256()

        if worker_rank is not None:
            if type(worker_rank) is not int or worker_rank < 0:
                raise ValueError("worker_rank must be a non-negative integer")
            self._worker_rank = worker_rank
            self._per_rank_file = True
        else:
            self._worker_rank, self._per_rank_file = _parse_rank_from_env()

        if register_atexit:
            ref = weakref.ref(self)
            atexit.register(_atexit_flush_ref, ref)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def overlay_sha256(self) -> str | None:
        return self._overlay_sha256

    @property
    def worker_rank(self) -> int:
        return self._worker_rank

    def record(
        self,
        kernel_id: str,
        *,
        shape: tuple[int, ...] = (),
        backend: str = "direct_elf",
        phase: HitPhase | None = None,
        in_graph_capture: bool | None = None,
    ) -> int:
        """Record one kernel dispatch event and return the cumulative hit count."""
        if not isinstance(kernel_id, str) or not kernel_id.strip():
            raise ValueError("kernel_id must be a non-empty string")
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError("backend must be a non-empty string")
        if phase is not None and phase not in _VALID_HIT_PHASES:
            raise ValueError(f"unsupported hit phase {phase!r}; expected one of {sorted(_VALID_HIT_PHASES)}")
        if in_graph_capture is not None and not isinstance(in_graph_capture, bool):
            raise ValueError("in_graph_capture must be a bool or None")
        if phase is not None and in_graph_capture is not None:
            expected_phase = "graph_capture" if in_graph_capture else "runtime_exec"
            if phase != expected_phase:
                raise ValueError(f"conflicting phase={phase!r} and in_graph_capture={in_graph_capture!r}")

        effective_phase: HitPhase = (
            phase
            if phase is not None
            else ("graph_capture" if in_graph_capture else "runtime_exec")
        )
        norm_shape = tuple(int(dim) for dim in shape)
        now = _utc_now_iso()
        with self._lock:
            row = self._records.get(kernel_id)
            if row is None:
                row = {
                    "hits": 0,
                    "backends": [],
                    "shapes": [],
                    "phases": [],
                    "runtime_exec_hits": 0,
                    "graph_capture_hits": 0,
                    "eager_hits": 0,
                    "first_ts_utc": now,
                    "last_ts_utc": now,
                }
                self._records[kernel_id] = row
            row["hits"] += 1
            if backend not in row["backends"]:
                row["backends"].append(backend)
            shape_list = list(norm_shape)
            if shape_list not in row["shapes"] and len(row["shapes"]) < _MAX_TRACKED_SHAPES:
                row["shapes"].append(shape_list)
            if effective_phase not in row["phases"]:
                row["phases"].append(effective_phase)
            if effective_phase == "graph_capture":
                row["graph_capture_hits"] += 1
            else:
                row["runtime_exec_hits"] += 1
                row["eager_hits"] += 1
            row["last_ts_utc"] = now
            return int(row["hits"])

    def get_record(self, kernel_id: str) -> KernelHitRecord | None:
        with self._lock:
            row = self._records.get(kernel_id)
            if row is None:
                return None
            return KernelHitRecord(
                kernel_id=kernel_id,
                hits=int(row["hits"]),
                backends=tuple(row["backends"]),
                shapes=tuple(tuple(s) for s in row["shapes"]),
                graph_capture_hits=int(row["graph_capture_hits"]),
                eager_hits=int(row["eager_hits"]),
                first_ts_utc=str(row["first_ts_utc"]),
                last_ts_utc=str(row["last_ts_utc"]),
                runtime_exec_hits=int(row["runtime_exec_hits"]),
            )

    def total_hits(self) -> int:
        with self._lock:
            return sum(int(row["hits"]) for row in self._records.values())

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def snapshot(self) -> dict[str, Any]:
        kernels: dict[str, dict[str, object]] = {}
        total_hits = 0
        total_runtime = 0
        with self._lock:
            for kid, row in sorted(self._records.items()):
                hits_val = int(row["hits"])
                runtime_val = int(row["runtime_exec_hits"])
                total_hits += hits_val
                total_runtime += runtime_val
                kernels[kid] = {
                    "hits": hits_val,
                    "backends": list(row["backends"]),
                    "shapes": [list(s) for s in row["shapes"]],
                    "phases": list(row["phases"]),
                    "runtime_exec_hits": runtime_val,
                    "graph_capture_hits": int(row["graph_capture_hits"]),
                    "eager_hits": int(row["eager_hits"]),
                    "first_ts_utc": str(row["first_ts_utc"]),
                    "last_ts_utc": str(row["last_ts_utc"]),
                }
        return {
            "schema": HIT_RECEIPT_SCHEMA,
            "run_id": self._run_id,
            "overlay_sha256": self._overlay_sha256,
            "worker_rank": self._worker_rank,
            "pid": self._pid,
            "written_at_utc": _utc_now_iso(),
            "status": "completed_with_hits" if total_hits > 0 else "completed_zero_hits",
            "total_hits": total_hits,
            "total_runtime_exec_hits": total_runtime,
            "kernels": kernels,
        }

    def _resolve_target_path(self, explicit: Path | str | None) -> Path | None:
        raw_target: Path | str | None
        if explicit is not None:
            raw_target = explicit
        elif self._receipt_path is not None:
            raw_target = self._receipt_path
        else:
            env_val = os.environ.get(self._env_var, "").strip()
            raw_target = env_val if env_val else None
        if raw_target is None:
            return None
        return _resolve_rank_receipt_path(raw_target, self._run_id, self._worker_rank, self._per_rank_file)

    def write_receipt(self, path: Path | str | None = None) -> Path:
        """Atomically serialize runtime hit counters (including zero-hit completion receipts) to JSON."""
        target = self._resolve_target_path(path)
        if target is None:
            raise ValueError(
                f"receipt path not provided and {self._env_var} environment variable is unset"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.snapshot()
        fd, tmp_name = tempfile.mkstemp(prefix=".receipt-", suffix=".json", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        site_mod = sys.modules.get("sitecustomize")
        if site_mod is not None:
            flushed = site_mod.__dict__.get("_MINDIE_TRACKER_FLUSHED_PATHS")
            if isinstance(flushed, set):
                flushed.add(str(target.resolve()))
        return target

    def flush(self, path: Path | str | None = None) -> Path | None:
        """Flush receipt to disk (including explicit zero-hit completion receipt) if a target is configured."""
        target = self._resolve_target_path(path)
        if target is None:
            return None
        return self.write_receipt(path)

    def _flush_on_exit(self) -> None:
        target = self._resolve_target_path(None)
        if target is None:
            return
        try:
            self.write_receipt(None)
        except TimeoutError:
            raise
        except OSError as exc:
            sys.stderr.write(f"[mindie-kernel-tracker] warning: failed to flush receipt to {target}: {exc}\n")


def _atexit_flush_ref(ref: weakref.ReferenceType[KernelHitTracker]) -> None:
    tracker = ref()
    if tracker is not None:
        tracker._flush_on_exit()


_DEFAULT_TRACKER_LOCK = threading.Lock()
_DEFAULT_TRACKER: KernelHitTracker | None = None


def get_default_tracker() -> KernelHitTracker:
    """Return the process-wide default KernelHitTracker (lazily created with atexit flush)."""
    global _DEFAULT_TRACKER
    with _DEFAULT_TRACKER_LOCK:
        if _DEFAULT_TRACKER is None:
            _DEFAULT_TRACKER = KernelHitTracker(register_atexit=True)
        return _DEFAULT_TRACKER


def _parse_receipt_file(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"invalid hit receipt JSON ({path.name}): {exc}"
    if not isinstance(raw, dict) or raw.get("schema") != HIT_RECEIPT_SCHEMA:
        actual = raw.get("schema") if isinstance(raw, dict) else type(raw).__name__
        return None, f"unexpected hit receipt schema ({path.name}): {actual}"
    if not isinstance(raw.get("kernels"), dict):
        return None, f"hit receipt missing 'kernels' mapping ({path.name})"
    rank_val = raw.get("worker_rank", 0)
    if type(rank_val) is not int or rank_val < 0:
        return None, f"invalid worker_rank in hit receipt ({path.name}): {rank_val!r}"
    return raw, None


def _collect_receipt_files(
    resolved: Path,
    *,
    expected_ranks: tuple[int, ...] | None,
) -> tuple[list[Path], str | None]:
    if resolved.is_dir():
        files = sorted(p for p in resolved.glob("*.json") if p.is_file())
        if not files:
            return [], f"no hit receipt JSON files found in directory: {resolved}"
        return files, None
    if expected_ranks is not None:
        suffix = resolved.suffix or ".json"
        rank_files = [resolved.with_name(f"{resolved.stem}.rank{r}{suffix}") for r in expected_ranks]
        existing_rank_files = [p for p in rank_files if p.is_file()]
        if existing_rank_files:
            return existing_rank_files, None
        if resolved.is_file():
            return [resolved], None
        return [], f"hit receipt file not found: {resolved}"
    if resolved.is_file():
        return [resolved], None
    suffix = resolved.suffix or ".json"
    sibling_rank_files = sorted(
        p for p in resolved.parent.glob(f"{resolved.stem}.rank*{suffix}") if p.is_file()
    )
    if sibling_rank_files:
        return sibling_rank_files, None
    return [], f"hit receipt file not found: {resolved}"


def verify_hit_receipt(
    receipt_path: Path,
    required_kernels: Sequence[str],
    *,
    min_hits: int = 1,
    expected_run_id: str | None = None,
    expected_overlay_sha256: str | None = None,
    expected_ranks: Sequence[int] | None = None,
    require_runtime_exec: bool = True,
) -> HitReceiptVerification:
    """Verify every required kernel executed in runtime_exec phase across all expected ranks."""
    req = tuple(required_kernels)
    if not req or any(not isinstance(k, str) or not k.strip() for k in req):
        raise ValueError("required_kernels must be a non-empty sequence of non-empty kernel IDs")
    if len(set(req)) != len(req):
        raise ValueError("required_kernels contains duplicate kernel IDs")
    if type(min_hits) is not int or min_hits < 1:
        raise ValueError("min_hits must be a positive integer")
    norm_ranks: tuple[int, ...] | None = None
    if expected_ranks is not None:
        norm_ranks = tuple(expected_ranks)
        if not norm_ranks or any(type(r) is not int or r < 0 for r in norm_ranks):
            raise ValueError("expected_ranks must be a non-empty sequence of non-negative integers")
        if len(set(norm_ranks)) != len(norm_ranks):
            raise ValueError("expected_ranks contains duplicate rank IDs")

    resolved = Path(receipt_path)
    files, collect_err = _collect_receipt_files(resolved, expected_ranks=norm_ranks)
    if collect_err is not None:
        return HitReceiptVerification(
            passed=False,
            receipt_path=resolved,
            required_kernels=req,
            min_hits=min_hits,
            observed_hits={},
            missing_kernels=req,
            under_threshold_kernels={},
            missing_ranks=norm_ranks or (),
            error=collect_err,
        )

    parsed_docs: list[tuple[Path, dict[str, Any]]] = []
    for file_path in files:
        doc, parse_err = _parse_receipt_file(file_path)
        if parse_err is not None or doc is None:
            return HitReceiptVerification(
                passed=False,
                receipt_path=resolved,
                required_kernels=req,
                min_hits=min_hits,
                observed_hits={},
                missing_kernels=req,
                under_threshold_kernels={},
                missing_ranks=norm_ranks or (),
                error=parse_err or f"failed to parse receipt {file_path}",
            )
        parsed_docs.append((file_path, doc))

    if resolved.is_dir() and expected_run_id is not None:
        matching_docs = [(p, d) for p, d in parsed_docs if d.get("run_id") == expected_run_id]
        if not matching_docs:
            return HitReceiptVerification(
                passed=False,
                receipt_path=resolved,
                required_kernels=req,
                min_hits=min_hits,
                observed_hits={},
                missing_kernels=req,
                under_threshold_kernels={},
                missing_ranks=norm_ranks or (),
                error=f"no hit receipt in {resolved} matched expected_run_id={expected_run_id!r}",
            )
        parsed_docs = matching_docs

    mismatch_errors: list[str] = []
    per_rank_qualifying: dict[int, dict[str, int]] = {}
    per_rank_capture: dict[int, dict[str, int]] = {}
    seen_run_ids: set[str] = set()
    seen_overlay_shas: set[str] = set()

    for file_path, doc in parsed_docs:
        doc_run_id = doc.get("run_id")
        doc_sha = doc.get("overlay_sha256")
        if isinstance(doc_run_id, str) and doc_run_id:
            seen_run_ids.add(doc_run_id)
        if isinstance(doc_sha, str) and doc_sha:
            seen_overlay_shas.add(doc_sha)

        if expected_run_id is not None and doc_run_id != expected_run_id:
            mismatch_errors.append(
                f"run_id mismatch in {file_path.name}: expected {expected_run_id!r}, got {doc_run_id!r}"
            )
        if expected_overlay_sha256 is not None and doc_sha != expected_overlay_sha256:
            mismatch_errors.append(
                f"overlay_sha256 mismatch in {file_path.name}: expected {expected_overlay_sha256!r}, got {doc_sha!r}"
            )

        rank = int(doc.get("worker_rank", 0))
        if rank in per_rank_qualifying:
            mismatch_errors.append(f"duplicate receipt for worker_rank={rank} ({file_path.name})")
            continue

        rank_qual: dict[str, int] = {}
        rank_cap: dict[str, int] = {}
        kernels_blob = doc["kernels"]
        for kid, entry in kernels_blob.items():
            if not isinstance(kid, str) or not isinstance(entry, dict):
                continue
            raw_runtime = entry.get("runtime_exec_hits")
            raw_eager = entry.get("eager_hits")
            raw_cap = entry.get("graph_capture_hits")
            raw_total = entry.get("hits")

            runtime_hits = (
                int(raw_runtime)
                if type(raw_runtime) is int
                else (int(raw_eager) if type(raw_eager) is int else 0)
            )
            cap_hits = int(raw_cap) if type(raw_cap) is int else 0
            total_hits = int(raw_total) if type(raw_total) is int else (runtime_hits + cap_hits)
            rank_qual[kid] = runtime_hits if require_runtime_exec else total_hits
            rank_cap[kid] = cap_hits
        per_rank_qualifying[rank] = rank_qual
        per_rank_capture[rank] = rank_cap

    observed_ranks = tuple(sorted(per_rank_qualifying))
    missing_ranks = (
        tuple(r for r in norm_ranks if r not in per_rank_qualifying)
        if norm_ranks is not None
        else ()
    )
    checked_ranks = norm_ranks if norm_ranks is not None else observed_ranks

    all_kernel_ids = sorted({kid for hits_map in per_rank_qualifying.values() for kid in hits_map})
    observed_hits = {
        kid: sum(per_rank_qualifying[r].get(kid, 0) for r in observed_ranks)
        for kid in all_kernel_ids
    }
    observed_capture_hits = {
        kid: sum(per_rank_capture[r].get(kid, 0) for r in observed_ranks)
        for kid in sorted({kid for cap_map in per_rank_capture.values() for kid in cap_map})
    }

    missing: list[str] = []
    under_threshold: dict[str, int] = {}
    capture_only: dict[str, int] = {}
    rank_deficits: list[str] = []

    for kid in req:
        rank_counts = [per_rank_qualifying.get(r, {}).get(kid, 0) for r in checked_ranks]
        min_rank_count = min(rank_counts) if rank_counts else 0
        total_count = observed_hits.get(kid, 0)
        cap_count = observed_capture_hits.get(kid, 0)
        if total_count <= 0:
            missing.append(kid)
            if require_runtime_exec and cap_count > 0:
                capture_only[kid] = cap_count
        elif min_rank_count < min_hits:
            under_threshold[kid] = min_rank_count
            failing = [
                f"rank{r}={per_rank_qualifying.get(r, {}).get(kid, 0)}<{min_hits}"
                for r in checked_ranks
                if per_rank_qualifying.get(r, {}).get(kid, 0) < min_hits
            ]
            if failing:
                rank_deficits.append(f"{kid}({', '.join(failing)})")

    if len(seen_run_ids) > 1 and expected_run_id is None:
        mismatch_errors.append(f"mixed run_ids across rank receipts: {sorted(seen_run_ids)}")
    if len(seen_overlay_shas) > 1 and expected_overlay_sha256 is None:
        mismatch_errors.append(f"mixed overlay_sha256 across rank receipts: {sorted(seen_overlay_shas)}")

    passed = not mismatch_errors and not missing_ranks and not missing and not under_threshold
    error: str | None = None
    if not passed:
        parts: list[str] = list(mismatch_errors)
        if missing_ranks:
            parts.append(f"missing expected worker ranks: {list(missing_ranks)}")
        if capture_only:
            cap_detail = ", ".join(f"{k}(graph_capture_hits={v}, runtime_exec_hits=0)" for k, v in capture_only.items())
            parts.append(f"capture-only hits do not satisfy runtime execution proof: {cap_detail}")
        non_capture_missing = [k for k in missing if k not in capture_only]
        if non_capture_missing:
            parts.append(f"missing kernels (0 runtime_exec hits): {', '.join(non_capture_missing)}")
        if under_threshold:
            detail = ", ".join(rank_deficits) if rank_deficits else ", ".join(
                f"{k}={v}<{min_hits}" for k, v in under_threshold.items()
            )
            parts.append(f"below min_hits: {detail}")
        error = "; ".join(parts)

    resolved_run_id = next(iter(seen_run_ids)) if len(seen_run_ids) == 1 else None
    resolved_sha = next(iter(seen_overlay_shas)) if len(seen_overlay_shas) == 1 else None

    return HitReceiptVerification(
        passed=passed,
        receipt_path=resolved,
        required_kernels=req,
        min_hits=min_hits,
        observed_hits=observed_hits,
        missing_kernels=tuple(missing),
        under_threshold_kernels=under_threshold,
        error=error,
        observed_capture_hits=observed_capture_hits,
        observed_ranks=observed_ranks,
        missing_ranks=missing_ranks,
        per_rank_hits=per_rank_qualifying,
        run_id=resolved_run_id,
        overlay_sha256=resolved_sha,
    )


__all__ = (
    "DEFAULT_OVERLAY_SHA_ENV_VAR",
    "DEFAULT_RECEIPT_ENV_VAR",
    "DEFAULT_RUN_ID_ENV_VAR",
    "DEFAULT_WORKER_RANK_ENV_VAR",
    "HIT_RECEIPT_SCHEMA",
    "OVERLAY_MANIFEST_SCHEMA",
    "SAFE_ROLLBACK_COMMAND",
    "HitPhase",
    "HitReceiptVerification",
    "KernelHitRecord",
    "KernelHitTracker",
    "OverlayComposition",
    "OverlayLayerSpec",
    "build_symlink_overlay",
    "default_layer_env_flag",
    "get_default_tracker",
    "verify_hit_receipt",
)
