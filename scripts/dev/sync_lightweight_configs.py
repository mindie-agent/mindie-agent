#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate and synchronize local lightweight Hugging Face config snapshots."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import is_supported_effective_quant_class
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.catalog.checkpoint_reader import (
    MAX_CONFIG_FILE_BYTES,
    quant_spec_from_checkpoint_map,
    read_checkpoint_quant_map,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.model_validation import stage_e_quant_class
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import decode_json_object
from mindie_agent.sim.schema.stack_contracts import compute_model_checkpoint_fingerprint


def sync_lightweight_configs(source: Path, dest: Path, *, dry_run: bool = False) -> dict[str, object]:
    """Validate the exact bytes before publication, using a weights-free snapshot."""
    if source.is_file() and source.name != "config.json":
        raise ValueError("--source must be a directory or config.json")
    root = source.parent if source.is_file() else source
    names = ["config.json"]
    quant_file = "quantize_config.json"
    if (root / quant_file).exists():
        names.append(quant_file)
    elif (dest / quant_file).exists():
        raise ValueError("destination contains a quantize_config.json absent from the source")
    files: dict[str, bytes] = {}
    for name in names:
        path = root / name
        if not path.is_file() or path.stat().st_size > MAX_CONFIG_FILE_BYTES:
            raise ValueError(f"missing, non-regular or oversized snapshot file: {path}")
        payload = path.read_bytes()
        if len(payload) > MAX_CONFIG_FILE_BYTES or not decode_json_object(payload.decode("utf-8")):
            raise ValueError(f"empty or oversized snapshot file: {path}")
        files[name] = payload

    config = decode_json_object(files["config.json"].decode("utf-8"))
    model = build_model_spec(root.name, config)
    with TemporaryDirectory() as workspace:
        staged = Path(workspace)
        for name, payload in files.items():
            (staged / name).write_bytes(payload)
        checkpoint: CheckpointQuantMap = read_hf_quantization_config(config, checkpoint_id=root.name)
        if quant_file in files:
            standalone = read_checkpoint_quant_map(staged / quant_file, base_config=config)
            # Validate any inline declaration independently and reject conflicting quantization.
            if checkpoint.provenance.source_format != "unquantized_native" and (
                checkpoint.rules != standalone.rules or checkpoint.cache_rule != standalone.cache_rule
                or checkpoint.ignored_modules != standalone.ignored_modules
            ):
                raise ValueError("standalone and inline quantization disagree")
            checkpoint = standalone
    quant = quant_spec_from_checkpoint_map(checkpoint, base_config=config)
    effective = stage_e_quant_class(replace(model, quant=Slot.of(quant), quantization=quant.name))
    if not is_supported_effective_quant_class(effective):
        raise ValueError(f"unsupported effective quantization: {effective}")
    if not dry_run:
        for name, payload in files.items():
            atomic_write_bytes(dest / name, payload)
    return {
        "ok": True, "dry_run": dry_run, "files": sorted(files), "effective_quant_class": effective,
        "model_checkpoint_fingerprint": compute_model_checkpoint_fingerprint(model),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = sync_lightweight_configs(args.source, args.dest, dry_run=args.dry_run)
    except TimeoutError as exc:
        report = {"ok": False, "error": str(exc)}
    except (OSError, TypeError, ValueError, KeyError, ModelingError) as exc:
        report = {"ok": False, "error": str(exc)}
    if args.json or not report["ok"]:
        print(json.dumps(report, indent=2))
    else:
        print(f"Validated {report['files']} for {args.dest} (dry run={args.dry_run}).")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
