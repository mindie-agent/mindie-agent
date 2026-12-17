# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Round trips of the production producer envelopes and checked-in silicon evidence."""

import json
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from mindie_agent.contracts import wire
from mindie_agent.contracts.codec import CodecError
from mindie_agent.contracts.vocabulary import AGENT_DIRECTIVE, ONBOARDING_TARGETS, SSOT_OWNER_REPO
from mindie_agent.core.json_stream import iter_records
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.analyze.segment import load_steps_file
from mindie_agent.profiler.bench.fabric_probe import build_fabric_probe_plan
from mindie_agent.profiler.bench.fabric_probe_fit import fit_calibrated_fabric_profile
from mindie_agent.profiler.bench.operators import export_builder_catalog
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import export_sim_case
from mindie_agent.sim.frontend import build_logical_graph
from mindie_agent.sim.prediction.structure_graph import build_structure_graph
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.structure.export import project_structure

TESTS = Path(__file__).resolve().parents[1]
CAPTURES = TESTS / "profiler/fixtures"


@pytest.fixture()
def campaign():
    return json.loads((TESTS / "sim/fixtures/bench_matrix/v2_contract_golden.json").read_bytes())


def roundtrip(read, write, producer):
    body = read(wire.canonical_bytes(producer))
    assert json.loads(write(body)) == producer
    return body


def _export_clean_model_structure() -> dict[str, object]:
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4, dp=1, ep=1),
        opt=OptimizationSpec(quant="bf16"),
        workload=WorkloadSpec(prompt_tokens=64, output_tokens=4, concurrency=1),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    step = resolve_step(scenario, PrefillRequest(bs=1, prompt_len=4, prefix_len=0))
    built = build_logical_graph(step)
    case = built.deployment.as_case()
    graphs = {0: dict(built.nodes_by_rank)[0]}
    raw = build_structure_graph(
        graphs,
        model=case.model.to_dict(),
        execution={
            "phase": "prefill",
            "tokens": 4,
            "context": 0,
            "sequences": 1,
            "scope": "model",
            "software": {
                "parallel": case.runtime.parallel.to_dict(),
                "kv_block_size": case.runtime.kv_block_size,
            },
        },
        kernels=case.runtime.kernels,
        resource_graphs=graphs,
    )
    return project_structure(raw)


def test_model_structure_from_real_sim_export():
    producer = _export_clean_model_structure()
    structure = roundtrip(wire.read_model_structure, wire.write_model_structure, producer)
    assert len(structure.nodes) == len(producer["nodes"])
    assert structure.nodes[0].project()["op_id"] == producer["nodes"][0]["op_id"]


def test_bench_plan_pinned_a5_campaign(campaign):
    producer = campaign["bench_plan_v2"]
    plan = roundtrip(wire.read_bench_plan, wire.write_bench_plan, producer)
    assert plan.cases[0].canonical_key_digest == "a9cdeca563731ad4"
    assert plan.cases[0].acquisition_uid == "acq-0001"


def test_bench_plan_rejects_non_string_case_id(campaign):
    plan = campaign["bench_plan_v2"]
    producer = {**plan, "cases": [{**plan["cases"][0], "case_id": 123}]}
    del producer["plan_sha256"]
    with pytest.raises(CodecError, match=r"\$\.case_id"):
        wire.read_bench_plan(wire.canonical_bytes(producer))


@pytest.mark.parametrize("invalid_object", [None, [], "invalid"])
def test_wire_readers_report_malformed_optional_objects(invalid_object):
    profile = {
        "schema_version": wire.PROFILE_SUMMARY.identity,
        "scene": invalid_object,
        "window_accounting": [{"step": 1}],
        "top_hotspot_kernels": [],
    }
    with pytest.raises(CodecError, match=r"\$\.scene"):
        wire.read_profile_summary(wire.canonical_bytes(profile))

    supply = {
        "schema_version": wire.MEASURED_SUPPLY.identity,
        "status": "unknown",
        "source": invalid_object,
    }
    with pytest.raises(CodecError, match=r"\$\.source"):
        wire.read_measured_supply(wire.canonical_bytes(supply))


def test_onboarding_targets_are_current_repository_files():
    assert SSOT_OWNER_REPO == "mindie-agent"
    assert "mindie_agent/sim/" in AGENT_DIRECTIVE
    for target in ONBOARDING_TARGETS:
        assert target.startswith("mindie_agent/sim/")
        assert (TESTS.parent / target).is_file()


def test_profile_summary_from_real_db():
    capture = CAPTURES / "structure_module"
    report = analyze_profile(
        capture / "capture.db",
        windows=load_steps_file(capture / "steps.json"),
        source="db",
        top_n=3,
        hash_sources=True,
    )
    producer = {
        key: report[key]
        for key in (
            "schema_version",
            "source_identity",
            "scene",
            "step_accounting",
            "semantic_block_breakdown",
            "top_hotspot_kernels",
            "window_accounting",
            "findings",
        )
    }
    summary = roundtrip(wire.read_profile_summary, wire.write_profile_summary, producer)
    assert summary.windows[0].project()["step"] == 1
    assert summary.windows[0].project()["source"]["kind"] == "db"
    assert summary.windows[0].project()["clock_coverage"]["window_start_mapped_ns"] is None


def test_measured_supply_from_a5_pmu_capture():
    capture = CAPTURES / "r64_qbmm_dual_load/kernel_details.csv"
    report = analyze_profile(
        capture, full_range=True, source="csv", top_n=2, aic_count=32, hash_sources=True
    )
    events = report["enrichment"]["pmu_observations"]["bound_events"]
    producer = next(
        row["measured_supply"] for row in events if row["measured_supply"]["status"] == "measured"
    )
    supply = roundtrip(wire.read_measured_supply, wire.write_measured_supply, producer)
    assert supply.rate_flops_per_s > 0
    assert producer["not_end_to_end_kernel_latency"] is True
    alias = {**producer, "schema_version": "measured-supply/1"}
    assert wire.write_measured_supply(
        wire.read_measured_supply(wire.canonical_bytes(alias))
    ) == wire.canonical_bytes(producer)


@use_sim_export_services(_sim_export_services())
def test_five_key_sim_case_a3_placement():
    exported = export_sim_case(
        {
            "hardware": "a3-8p",
            "graph_mode": "eager",
            "model_name": "custom-inline",
            "model_config": {
                "model_type": "qwen3",
                "torch_dtype": "bfloat16",
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_hidden_layers": 2,
                "intermediate_size": 3072,
                "vocab_size": 1024,
            },
            "parallelism": {"tp": 4, "dp": 2, "ep": 1, "pp": 1, "cp": 1, "pcp": 1},
            "workload": {
                "batch_size": 2, "seq_len": 128, "decode_steps": 8,
                "phase": "decode", "prefix_len": 0,
            },
            "runtime": {
                "max_num_seqs": 4,
                "max_num_batched_tokens": 512,
                "max_model_len": 4096,
                "kv_block_size": 128,
                "enable_chunked_prefill": False,
            },
        }
    )
    runtime = exported["runtime"]
    producer = {
        "hardware": {
            key: exported["machine"][key] for key in ("architecture", "sku", "num_devices")
        },
        "model": exported["model"],
        "parallelism": runtime["parallel"],
        "workload": exported["workload"],
        "runtime": {
            key: runtime[key]
            for key in (
                "max_num_seqs",
                "max_num_batched_tokens",
                "max_model_len",
                "kv_block_size",
                "enable_chunked_prefill",
                "profiler_provenance",
            )
        },
    }
    case = roundtrip(wire.read_sim_case, wire.write_sim_case, producer)
    assert case.parallelism.project()["tp"] == runtime["parallel"]["tp"] == 4
    assert case.runtime.project()["profiler_provenance"]["no_forward_latency_leakage"]


def test_bench_observation_pinned_a5_campaign(campaign):
    rows = campaign["observations_v2"]
    index = wire.seal_observation_index(
        (campaign["env_fingerprint"],),
        tuple(row["canonical_key"] for row in campaign["bench_plan_v2"]["cases"]),
    )
    data = b"\n".join(map(wire.canonical_bytes, rows)) + b"\n"
    for producer, row in zip(rows, iter_records(BytesIO(data)), strict=True):
        observation = wire.read_bench_observation(row, index=index)
        assert json.loads(wire.write_bench_observation(observation)) == producer
        assert observation.env_fingerprint_id == campaign["env_fingerprint"]["env_fingerprint_id"]
        assert observation.acquisition_uid == producer["acquisition_uid"]


def test_fabric_profile_routes_and_missing_tier():
    sizes = (4096, 65536, 4194304)
    plan = build_fabric_probe_plan(
        placement="a3_superpod_2x4", sizes=list(sizes), ops=["all_reduce"], warmup=1, iterations=2
    )
    tiers = [
        tier
        for tier in plan["tiers"]
        if tier["route"] in {"intra_package_sio", "inter_node_superpod_2x4"}
    ]
    samples = [
        {
            "tier": tier["tier"],
            "op": "all_reduce",
            "bytes": size,
            "latency_us": 5 * (1 + tier["hops"]) + 0.2 * size / 1000 / tier["rails"],
            "group_size": len(tier["ranks"]),
            "group_ranks": tier["ranks"],
            "rank": rank,
            "validated": True,
            "protocol": tier["protocol"],
            "repeat_index": 0,
            "timing_mode": "eager",
        }
        for tier in tiers
        for size in sizes
        for rank in tier["ranks"]
    ]
    producer = fit_calibrated_fabric_profile(plan, samples)
    fabric = roundtrip(wire.read_fabric_profile, wire.write_fabric_profile, producer)
    assert fabric.tiers is not None
    assert producer["route_models"]["all_reduce"]["beta_ns_per_byte"] == pytest.approx(0.2)


def test_builder_catalog_from_actual_registry():
    producer = export_builder_catalog()
    registry = roundtrip(wire.read_bench_builders, wire.write_bench_builders, producer)
    assert "tensor_slice" in registry.builder_ids
    assert "fp16" not in producer["builders_by_id"]["vector_pack_indices"]["supported_dtypes"]


def test_bench_plan_rejects_changed_body_and_stale_dtype(campaign):
    plan = campaign["bench_plan_v2"]
    plan["cases"][0]["nodes"][0]["dtype"] = "fp32"
    with pytest.raises(CodecError, match="public_plan_seal_mismatch"):
        wire.read_bench_plan(wire.canonical_bytes(plan))
    del plan["plan_sha256"]
    with pytest.raises(CodecError, match="effective_key_mismatch"):
        wire.read_bench_plan(wire.canonical_bytes(plan))


def test_blind_rejects_timing_even_if_the_plan_is_sealed():
    plan = {"schema": wire.BENCH_PLAN.identity, "cases": [{"metadata": {"reference_eval": 4.0}}]}
    plan["plan_sha256"] = sha256(wire.canonical_bytes(plan)).hexdigest()
    with pytest.raises(CodecError, match="blind_prediction_field"):
        wire.read_bench_plan(wire.canonical_bytes(plan), blind=True)


def test_public_duplicate_key_and_simulated_clock_rejected():
    with pytest.raises(CodecError, match="duplicate_key"):
        wire.read_bench_builders(b'{"schema":"mindie-bench-builders/1","builders":{"x":1,"x":2}}')
    with pytest.raises(CodecError, match="simulated_clock_domain_forbidden"):
        wire.read_bench_observation(
            wire.canonical_bytes({"schema": wire.BENCH_OBSERVATION.identity, "simulated": True})
        )


def test_root_package_lazy_and_engine_imports_without_src():
    repo = TESTS.parent
    program = """
import pathlib
import sys
import mindie_agent
assert '/src/' not in mindie_agent.__file__
assert all(pathlib.Path(p).name != 'src' for p in sys.path)
assert not {'mindie_agent.sim', 'mindie_agent.profiler', 'torch', 'torch_npu'} & sys.modules.keys()
import mindie_agent.cli
import mindie_agent.contracts
import mindie_agent.profiler
import mindie_agent.sim
assert mindie_agent.sim.__version__ == '0.9.20'
assert not {'mindie_sim', 'mindie_profiler', 'torch', 'torch_npu'} & sys.modules.keys()
"""
    result = run_owned(
        ProcessSpec(
            (sys.executable, "-c", program),
            Deadline.from_timeout(30),
            cwd=repo,
            env_overrides=(("PYTHONPATH", str(repo)),),
        )
    )
    assert result.exit_code == 0, result.stderr


def test_model_structure_legacy_carriers_require_explicit_migration():
    current = _export_clean_model_structure()
    archived = dict(current)
    archived["layers"] = archived.pop("nodes")
    archived["cohorts"] = archived.pop("subgraphs")
    with pytest.raises(CodecError, match=r"\$\.layers"):
        wire.read_model_structure(wire.canonical_bytes(archived))
    assert json.loads(wire.write_model_structure(
        wire.migrate_legacy_model_structure(wire.canonical_bytes(archived))
    )) == current
    mixed = {**current, "cohorts": archived["cohorts"]}
    with pytest.raises(CodecError, match=r"\$\.cohorts"):
        wire.read_model_structure(wire.canonical_bytes(mixed))


def test_v1_bench_plan_is_archival_even_with_a_valid_seal(campaign):
    plan = campaign["bench_plan_v2"]
    case = plan["cases"][0]
    archived = {
        "schema": "mindie-bench-subgraph-plan/1",
        "plan_id": plan["plan_id"],
        "cases": [{"case_id": case["case_id"], "nodes": case["nodes"]}],
    }
    archived["plan_sha256"] = sha256(wire.canonical_bytes(archived)).hexdigest()
    raw = wire.canonical_bytes(archived)
    for blind in (False, True):
        with pytest.raises(CodecError, match="unknown_public_schema"):
            wire.read_bench_plan(raw, blind=blind)
    assert wire.read_archived_bench_plan(raw).project() == archived


@pytest.mark.parametrize(("fault", "path", "code"), [
    ("null", ".canonical_key.timed_nodes", "public_object_list_required"),
    ("short", ".canonical_key.timed_nodes", "timed_node_cardinality_mismatch"),
    ("long", ".canonical_key.timed_nodes", "timed_node_cardinality_mismatch"),
    ("malformed", ".canonical_key.timed_nodes[1]", "canonical_key_fields"),
    ("mismatch", ".nodes[1].dtype", "effective_key_mismatch"),
])
def test_sealed_multinode_plan_checks_each_node_key(campaign, fault, path, code):
    plan = campaign["bench_plan_v2"]
    first, second = plan["cases"][:2]
    nodes = [first["nodes"][0], {**second["nodes"][0], "node_id": "n1"}]
    timed = [first["canonical_key"], second["canonical_key"]]
    effective_key = {**first["canonical_key"], "kind": "subgraph", "timed_nodes": timed}
    case = {**first, "kind": "subgraph", "nodes": nodes, "canonical_key": effective_key}
    plan["cases"] = [case]
    del plan["plan_sha256"]

    def seal_plan():
        case_digest = sha256(wire.canonical_bytes(effective_key)).hexdigest()[:16]
        case.update(canonical_key_digest=case_digest, case_id=f"k2-{case_digest}")
        return wire.canonical_bytes({**plan, "plan_sha256": sha256(wire.canonical_bytes(plan)).hexdigest()})

    accepted = wire.read_bench_plan(seal_plan())
    assert [node.project()["node_id"] for node in accepted.cases[0].nodes] == ["n0", "n1"]
    if fault == "null":
        effective_key["timed_nodes"] = None
    elif fault == "short":
        timed.pop()
    elif fault == "long":
        timed.append(timed[0])
    elif fault == "malformed":
        timed[1] = {"dtypes": {}}
    else:
        nodes[1]["dtype"] = "invalid_dtype"
    with pytest.raises(CodecError) as rejected:
        wire.read_bench_plan(seal_plan())
    assert (rejected.value.path, rejected.value.code) == (f"$.cases[0]{path}", code)
