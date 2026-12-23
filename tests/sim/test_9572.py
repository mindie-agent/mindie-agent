# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline regression checks for the Ascend950DT_9572 profile and its own L0 data."""

import csv
import json
import unittest
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import mindie_agent.sim as sim
from mindie_agent.contracts import ascend_identity
from mindie_agent.sim.backends.abi_registry import equivalent_skus_for_arch
from mindie_agent.sim.backends.ascend import resolve_ascend_sku
from mindie_agent.sim.calibration.primitive_fitter import (
    FIT_CAPTURE_SCHEMA,
    decode_fit_capture,
    fit_primitives,
)
from mindie_agent.sim.catalog.hardware_family import normalize_hw_family
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.primitives import loader
from mindie_agent.sim.primitives.sealer import SKU_DEFAULT_FILES, summarize_samples_with_reason
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec.requests import DenoiseRequest

_SKU = "Ascend950DT_9572"
_REFERENCE = "Ascend950DT_9582"
_FILE = "arch35_a5_950dt_9572.json"
_CAPTURE = Path(__file__).parent / "fixtures" / "ascend950dt_9572"


class TestAscend950DT9572(unittest.TestCase):
    def test_identity_and_architecture(self) -> None:
        for name in (_SKU, "950dt_9572", "9572"):
            with self.subTest(name=name):
                self.assertEqual(ascend_identity.resolve_ascend_sku(name), (_SKU, None))
                self.assertEqual(ascend_identity.detect_chip_family(name), "A5")
                self.assertEqual(resolve_ascend_sku(name)[0], _SKU)
                self.assertEqual(normalize_hw_family(name), "a5")
        self.assertEqual(resolve_ascend_sku("950dt")[0], _REFERENCE)
        self.assertIn(_SKU.lower(), equivalent_skus_for_arch("A5"))
        self.assertNotIn(_SKU.lower(), equivalent_skus_for_arch("A3"))
        with self.assertRaisesRegex(ModelingError, "unknown_hardware_sku"):
            resolve_ascend_sku("Ascend950DT_9572_unknown")

    def test_verified_table_matches_probe(self) -> None:
        table = loader.load_primitives(_SKU)
        entry = loader.load_manifest()["tables"][_SKU]
        self.assertEqual(entry["file"], _FILE)
        self.assertEqual(SKU_DEFAULT_FILES[_SKU], _FILE)
        self.assertEqual(table.envelope_sha256, entry["envelope_sha256"])
        self.assertEqual(table.sku, _SKU)
        self.assertEqual(table.arch_preset, "npu_arch_3510")
        self.assertEqual(table.cann_version, "9.2.1")
        self.assertEqual(table.provenance.silicon_fingerprint.to_dict(), {
            "aic_count": 28, "aiv_count": 56, "hbm_gib": 96, "l2_bytes": 128 * 1024**2,
            "ub_bytes": 248 * 1024, "l1_bytes": 512 * 1024,
            "l0a_bytes": 64 * 1024, "l0b_bytes": 64 * 1024, "l0c_bytes": 256 * 1024,
            "calibration_clock_mhz": 1650,
        })
        with self.assertRaisesRegex(ModelingError, "primitive_table_sku_mismatch"):
            loader.validate_table_sku_compatibility(loader.load_primitives(_REFERENCE), _SKU)

    def test_measured_rates_and_scope(self) -> None:
        table = loader.load_primitives(_SKU, require_calibrated=True)
        cube = table.cell("P06_mmad")
        for dtype in ("bf16", "fp16", "fp32", "hf32", "int8", "fp8_e4m3", "fp8_e5m2"):
            with self.subTest(dtype=dtype):
                rate = cube.band("cube_only_rate", mode=Slot.of(dtype))
                self.assertGreater(rate.p50.value, 0)
                self.assertEqual(rate.n_samples, 24)
        for dtype in ("hifloat8", "mxfp4", "mxfp8"):
            self.assertEqual(cube.mode_status(Slot.of(dtype)), "unmeasured")
        fabric = table.cell("P18_hccl_collective_band")
        tier = Slot.of("d2d_intra_node")
        self.assertGreater(fabric.band("link_bytes_per_s", mode=tier).p50.value, 0)
        self.assertGreater(fabric.band("startup_ns", mode=tier).p50.value, 0)
        peer = table.cell("P19_direct_peer_window")
        self.assertEqual(peer.band("peer_bytes_per_s").n_samples, 24)
        self.assertEqual(peer.band("status_sync_ns").n_samples, 24)

    def test_refit_from_capture(self) -> None:
        table = loader.load_primitives(_SKU)
        source = table.to_envelope_dict()["provenance"]
        data = (_CAPTURE / "samples.json").read_bytes()
        digest = sha256(data).hexdigest()
        self.assertEqual(source["sample_file_sha256"], [digest])
        self.assertEqual(source["capture_uri"].rsplit("/", 1)[1], digest)
        series, fabric = [], []
        for row in json.loads(data):
            if "tier" in row:
                fabric.append(row)
            else:
                values = row.pop("values")
                self.assertEqual(len(values), 24)
                series.extend(dict(row, value=value) for value in values)
        capture = decode_fit_capture({
            "schema_version": FIT_CAPTURE_SCHEMA,
            "environment": {
                "sku": _SKU, "cann_version": table.cann_version,
                "driver_version": source["driver_version"],
                "env_fingerprint_id": source["env_fingerprint_id"],
                "calibration_clock_mhz": source["silicon_fingerprint"]["calibration_clock_mhz"],
            },
            "source_sha256": digest, "capture_uri": source["capture_uri"],
            "primitives": series, "fabric": fabric,
        })
        fit = fit_primitives((capture,), campaign_id=table.provenance.campaign_id)
        self.assertEqual(len(fit.fabric), 1)
        self.assertEqual(fit.fabric[0].sample_count, 6 * 24)
        replay = fit.table.to_envelope_dict()["provenance"]
        self.assertEqual(replay["packaged_prior_bands"], [])
        self.assertEqual(replay["fitted_metrics"], source["fitted_metrics"])
        self.assertEqual(len(replay["fitted_metrics"]), 45)
        for key in replay["fitted_metrics"]:
            primitive, *scope, metric = key.split(".")
            mode = Slot.of(scope[0]) if scope else EMPTY_SLOT
            with self.subTest(metric=key):
                self.assertEqual(fit.table.cell(primitive).band(metric, mode=mode),
                                 table.cell(primitive).band(metric, mode=mode))

    def test_graph_replay_slope(self) -> None:
        params = loader.load_primitives(_SKU).cell("P15_rts_stars").parameters
        data = (_CAPTURE / "issue.csv").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), params["replay_evidence"]["source_sha256"])
        # Device-time difference of eight replays of 512 and 128 tasks.
        slopes = [float(ns) / int(count) for kind, count, ns, *_ in csv.reader(data.decode().splitlines())
                  if kind == "graph"]
        self.assertEqual(len(slopes), 24)
        band, status = summarize_samples_with_reason(slopes, certified_bound=0, bound_kind="latency_lower")
        self.assertEqual(status, "calibrated")
        self.assertEqual(band["p50"], params["aclgraph_replay_issue_ns"])

    def test_allgather_holdout(self) -> None:
        tier = Slot.of("d2d_intra_node")
        fabric = loader.load_primitives(_SKU).cell("P18_hccl_collective_band")
        bandwidth = fabric.band("link_bytes_per_s", mode=tier).p50.value
        startup = fabric.band("startup_ns", mode=tier).p50.value
        observations: dict[int, list[float]] = defaultdict(list)
        with (_CAPTURE / "allgather_holdout.csv").open(encoding="utf-8") as stream:
            for kind, size, count, elapsed_ns in csv.reader(stream):
                self.assertEqual((kind, int(count)), ("gather2", 12))
                observations[int(size)].append(float(elapsed_ns) / int(count))
        training = {row["wire_bytes"] for row in json.loads((_CAPTURE / "samples.json").read_bytes())
                    if "tier" in row}
        self.assertEqual(training, {1 << power for power in range(20, 26)})
        self.assertEqual(set(observations), {3 << power for power in range(19, 24)})
        self.assertTrue(training.isdisjoint(observations))
        for size, times in observations.items():
            with self.subTest(size=size):
                self.assertEqual(len(times), 24)
                predicted_ns = startup + size * 1e9 / bandwidth
                self.assertLess(abs(predicted_ns / median(times) - 1), 0.02)

    def test_changed_table_rejected(self) -> None:
        source = loader.default_primitives_dir()
        with TemporaryDirectory() as target:
            root = Path(target)
            for name in ("manifest.json", _FILE):
                (root / name).write_bytes((source / name).read_bytes())
            directory = Slot.of(root)
            self.assertEqual(loader.load_primitives(_SKU, primitives_dir=directory).sku, _SKU)
            with (root / _FILE).open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ModelingError, "primitive_member_sha256_mismatch"):
                loader.load_primitives(_SKU, primitives_dir=directory)

    def test_native_hardware_binding(self) -> None:
        hw = resolve_hardware_env("9572")
        self.assertEqual(hw.canonical_sku, _SKU)
        self.assertEqual(hw.primitive_binding.sku_id, _SKU)
        self.assertEqual(hw.primitive_binding.mode, "bundled")
        self.assertEqual(hw.soc_arch, "A5")
        self.assertEqual(hw.arch_preset, "npu_arch_3510")
        self.assertEqual(hw.die_count_per_node, 8)
        self.assertEqual(hw.installed_hbm_bytes, 96 * 1024**3)
        self.assertEqual(hw.aicpu_count, 7)
        self.assertEqual(hw.observed_clock.value.observed_clock_mhz, 1650)
        microarch = hw.microarch.value
        self.assertEqual((microarch.aic_count, microarch.aiv_count), (28, 56))
        self.assertEqual(microarch.l2_bytes, 128 * 1024**2)
        self.assertFalse(hw.tilelang_calibration.present)

    def test_denoise_resolution_preserves_calibration_scope(self) -> None:
        spec = sim.SimulationSpec(
            model="hunyuan-video-dit", hardware=sim.HardwareTarget(sku="9572"),
        )
        scenario = sim.resolve_scenario(spec)
        step = sim.resolve_step(scenario, DenoiseRequest(latent_tokens=256, total_steps=20))
        self.assertEqual(step.phase, "denoise")
        self.assertEqual(step.active_tokens, 256)
        self.assertIn("dit_denoise_step", step.active_mechanisms)
        self.assertEqual(scenario.hardware.sku, _SKU)
        table = loader.load_primitives(_SKU)
        self.assertEqual(step.table_sha256, table.envelope_sha256)
        status = scenario.receipt.calibration_status
        self.assertEqual(status.sku, _SKU)
        self.assertEqual(status.total_primitives, 20)
        count = sum(cell.status == "calibrated" for cell in table.primitives.values())
        self.assertEqual(status.calibrated_primitives, count)
        self.assertEqual(status.calibrated, table.provenance.calibrated)
        self.assertEqual(count, status.total_primitives)
        self.assertTrue(status.calibrated)
        self.assertEqual(status.badge, "calibrated")
        self.assertEqual(loader.load_primitives(_SKU, require_calibrated=True).sku, _SKU)


if __name__ == "__main__":
    unittest.main()
