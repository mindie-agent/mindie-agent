# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only structural metadata, native records and explicit binding evidence.

[Role]
  Exercise structure consumers and measured event mapping with Mapping carriers.
[Invariants]
  Native records and explicit evidence are retained without changing caller data.
[Timeouts & Locks]
  Protocol deadlines propagate by exact instance identity; no waits or locks.
[Side-Effect Policy]
  In-memory metadata only; no device access or publication.
"""

from dataclasses import replace

import pytest
from mapping_fixtures import CARRIERS, Deadline, ReadOnly
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.structure_mapping import (
    StructureMapper,
    _seal_digest,
    read_metadata,
)
from mindie_agent.profiler.analyze.structure_subgraphs import StructureTargetError, StructureTargets
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sources.events import (
    Event,
    Observation,
    ProfilerUsageError,
    QueryStats,
    SourceRef,
    Window,
)
from test_public_mapping_parity import _fingerprint, _freeze


def _structure():
    structure = {"schema_version": "mindie-model-structure/1",
                 "nodes": [{"node_id": "n", "replica": "0", "stage": "0",
                            "phase": "decode", "layer": 0}], "subgraphs": []}
    structure["graph_id"] = _seal_digest(structure)
    structure["native_calls"] = [{"node_id": "n", "call_id": "native-call",
                                  "api": {"entry": "PagedAttention"},
                                  "kernels": [{"name": "paged_kernel"}],
                                  "observed_aliases": [{"compute_name": "observed_kernel"}]}]
    return structure


def _bindings(structure, event_id="event"):
    return {"schema_version": "mindie-profile-bindings/1",
            "graph_id": structure["graph_id"],
            "events": [{"event_id": event_id, "node_ids": ["n"],
                        "evidence": {"source": "capture"}}]}


def _event(locator=None):
    return Event(rank_id="0", rank_index=0, name="measured", op_type="PagedAttention",
                 task_type="compute", core="AI_CORE", stream_id="0", task_id="1",
                 device_id="0", start_ns=10, end_ns=30, source_kind="csv", table="kernels",
                 locator={} if locator is None else locator)


@pytest.mark.parametrize("carrier", CARRIERS)
def test_structural_records_and_measured_mapping(carrier):
    locator = _freeze({"layout": "kernel_details", "metadata": {"line": 1}}, carrier)
    prior_locator = _fingerprint(locator)
    event = _event(locator)
    assert type(event.locator) is dict and event.locator is not locator
    assert event.locator == {"layout": "kernel_details", "metadata": {"line": 1}}
    assert _fingerprint(locator) == prior_locator
    source = SourceRef("0", 0, "csv", "capture.csv", "capture.csv", None, 0, "1", "test")
    observation = Observation(
        rank_id="0",
        rank_index=0,
        window=Window(0, 100),
        accounting={},
        events=[event],
        source=source,
        stats=QueryStats("0", "w0"),
    )
    structure = _structure()
    bindings = _bindings(structure, event.event_id)
    payload, evidence = _freeze(structure, carrier), _freeze(bindings, carrier)
    before = _fingerprint([payload, evidence])[1]
    mapper = StructureMapper(payload, bindings=evidence)
    assert mapper.target_index.native_bindings["n"]["call_id"] == "native-call"
    assert mapper.target_index.native_call_kernels["paged_kernel"] == ["n"]
    assert "observed_kernel" in mapper.target_index.native_call_alias_names
    result = mapper.finish([mapper.map_window(observation)])
    control = StructureMapper(structure, bindings=bindings)
    assert result == control.finish([control.map_window(observation)])
    assert result["status"] == "mapped" and result["event_window_count"] == 1
    assert result["windows"][0]["bound_busy_union_ns"] == 20
    assert not result["unused_explicit_event_ids"]
    assert _fingerprint([payload, evidence])[1] == before


@pytest.mark.parametrize("carrier", CARRIERS)
def test_direct_structure_targets_mapping(carrier):
    structure = _structure()
    nodes = {row["node_id"]: row for row in structure["nodes"]}
    payload = _freeze([nodes, [], structure["native_calls"]], carrier)
    before = _fingerprint(payload)
    targets = StructureTargets(*payload)
    details = targets.describe_implementation("PagedAttention", ["n"])
    assert details["native_call"]["kernels"] == ["paged_kernel"]
    assert details["native_call"]["call_id"] == "native-call"
    assert _fingerprint(payload) == before


@pytest.mark.parametrize("route", ("metadata", "bindings", "native_calls", "event_locator"))
@pytest.mark.parametrize("site", ("len", "iter", "getitem"))
@pytest.mark.parametrize("error_type", (TimeoutError, Deadline, TypeError))
def test_structure_callback_errors(route, site, error_type, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sentinel = error_type("structure callback")
    reached = []

    class Fault(ReadOnly):
        def hit(self, callback):
            if callback == site:
                reached.append(callback)
                raise sentinel

        def __len__(self):
            self.hit("len")
            return super().__len__()

        def __iter__(self):
            self.hit("iter")
            return super().__iter__()

        def __getitem__(self, key):
            self.hit("getitem")
            return super().__getitem__(key)

    structure = _structure()
    if route == "metadata":
        def call():
            return read_metadata(Fault(structure), "mindie-model-structure/1")
    elif route == "bindings":
        def call():
            return StructureMapper(structure, bindings=Fault(_bindings(structure)))
    elif route == "event_locator":
        def call():
            return _event(Fault({"layout": "captured"}))
    else:
        nodes = {row["node_id"]: row for row in structure["nodes"]}

        def call():
            return StructureTargets(nodes, [], [Fault(structure["native_calls"][0])])
    if issubclass(error_type, TimeoutError):
        with pytest.raises(TimeoutError) as caught:
            call()
        assert caught.value is sentinel
    elif route == "native_calls":
        with pytest.raises(StructureTargetError) as caught:
            call()
        assert caught.value.__cause__ is sentinel
    else:
        with pytest.raises(ProfilerUsageError):
            call()
    assert reached == [site]
    assert not list(tmp_path.iterdir())


def test_structure_regeneration_never_implicitly_downgrades_shipping():
    services = _sim_export_services()
    case = services.compose_case(
        "qwen3-32b", hardware="a3", tp=1, layers=1, prompt_tokens=16, output_tokens=2,
    )
    with pytest.raises(ValueError, match="five_tuple_not_certified:.*exact_cann_patch_required"):
        services.export_structure(case, phase="decode", tokens=1, context=16)

    probe_case = services.compose_case(
        "qwen3-32b", hardware="a3", tp=1, layers=1, prompt_tokens=16, output_tokens=2,
        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    with pytest.raises(ValueError, match="stage_e_certified_request_conflicts_with_probe_case"):
        services.export_structure(
            probe_case, phase="decode", tokens=1, context=16,
            admission_mode=SimulationAdmissionMode.CERTIFIED_SHIPPING,
        )


def test_logical_structure_has_no_execution_receipt_or_cohort_price():
    services = _sim_export_services()
    case = services.compose_case(
        "qwen3-32b", hardware="a3", tp=1, layers=1, prompt_tokens=16, output_tokens=2,
        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    logical = services.export_structure(case, phase="decode", tokens=1, context=16, expand_calls=False)
    assert logical["execution"]["expand_calls"] is False
    assert {node["boundary"] for node in logical["nodes"]} == {"semantic"}
    assert "realized_execution_sha256" not in logical
    physical = services.export_structure(case, phase="decode", tokens=1, context=16, expand_calls=True)
    assert physical["spec_digest"] == logical["spec_digest"]
    assert physical["graph_id"] != logical["graph_id"]
    assert physical["realized_execution_sha256"]
    assert {node["boundary"] for node in physical["nodes"]} == {"kernel"}
    with pytest.raises(ValueError, match="cohort_comparison_requires_expanded_calls"):
        services.compare_cohorts(case, {
            "schema_version": "mindie-profile-structure-mapping/1",
            "graph_id": logical["graph_id"], "declared_execution": logical["execution"], "windows": [],
        })


def test_draft_prepare_ingress_runs_cohort_comparison_and_surfaces_modeling_bugs():
    from mindie_agent.profiler.analyze.sim_structure_ingress import (
        _export_structure,
        apply_structure_ingress,
    )

    services = _sim_export_services()
    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = services.compose_case(
        "deepseek-v3.2", hardware="a3", tp=8, ep=8, prompt_tokens=64, output_tokens=4,
        layers=4, spec_method="mtp", mtp_proposal_tokens=1, admission_mode=probe,
    )
    exported = services.export_structure(
        case, phase="prefill", tokens=4, context=0, sequences=1,
        scope="model", draft_prepare=True, admission_mode=probe,
    )
    assert exported["execution"]["draft_prepare"] is True
    draft_nodes = [n for n in exported["nodes"] if str(n["op_id"]).startswith("draft_prefill.")]
    assert draft_nodes
    target_draft, = (n for n in draft_nodes if n["op_id"] == "draft_prefill.s0.l0.norm1")
    assert target_draft["contract"] == ["rmsnorm", [4, 7168], "bf16", True]
    assert target_draft["operator"]["local_shape"] == [4, 7168]
    rows, hidden = target_draft["contract"][1]
    event = Event(
        rank_id="0", rank_index=0, name="RmsNorm",
        op_type="RmsNorm",
        task_type="compute", core="AI_CORE", stream_id="0", task_id="7",
        device_id="0", start_ns=100, end_ns=900, source_kind="csv", table="kernels",
        input_shapes=f"{rows},{hidden};{hidden}",
        input_dtypes="BF16;BF16",
        input_formats="ND;ND",
        output_shapes=f"{rows},{hidden}",
        output_dtypes="BF16",
        output_formats="ND",
        locator={"layout": "kernel_details"},
    )
    source = SourceRef("0", 0, "csv", "capture.csv", "capture.csv", None, 0, "1", "test")
    observation = Observation(
        rank_id="0",
        rank_index=0,
        window=Window(0, 2000),
        accounting={},
        events=[event],
        source=source,
        stats=QueryStats("0", "w0"),
    )
    bindings = {
        "schema_version": "mindie-profile-bindings/1",
        "graph_id": exported["graph_id"],
        "events": [{
            "event_id": event.event_id,
            "node_ids": [target_draft["node_id"]],
            "evidence": {"source": "capture"},
        }],
    }
    graph_summary = {
        "schema": "mindie-sim.graph/1",
        "graph_scope": "model",
        "tokens_per_sequence": 4,
        "sequences_per_replica": 1,
        "draft_prepare": True,
        "duration_ms": 0.42,
    }
    report = {}
    with use_sim_export_services(services):
        apply_structure_ingress(
            report, [observation], structure=graph_summary, sim_case=case,
            phase="prefill", context=0, bindings=bindings,
        )
    assert report["structure_ingress"]["draft_prepare"] is True
    assert report["structure_ingress"]["generated_structure"] is True
    cohorts_cmp = report["sim_cohort_comparison"]
    assert cohorts_cmp["schema_version"] == "mindie-sim.cohort-comparison/1"
    assert cohorts_cmp["declared_execution"]["draft_prepare"] is True
    cohort = cohorts_cmp["windows"][0]["cohorts"][0]
    assert cohort["status"] == "compared", cohort.get("reason")
    assert cohort["prediction"]["per_call_ms"] > 0
    assert cohort["prediction"]["representative_target_id"] == target_draft["node_id"]
    assert cohorts_cmp["law5"]["failed_predictions"] == 0
    assert cohorts_cmp["graph_id"] == exported["graph_id"]
    assert cohort["prediction"]["per_call_ms"] * 1_000_000 == pytest.approx(cohort["predicted_per_call_us"] * 1000)
    assert cohort["observed_per_call_us"] == pytest.approx((event.end_ns - event.start_ns) / 1000)
    mapping = report["structure_mapping"]
    with pytest.raises(ValueError, match="cohort_case_graph_id_mismatch"):
        services.compare_cohorts(case, {**mapping, "graph_id": "sha256:" + "0" * 64})
    changed = {**mapping["declared_execution"], "tokens": rows + 1}
    with pytest.raises(ValueError, match="cohort_case_graph_id_mismatch"):
        services.compare_cohorts(case, {**mapping, "declared_execution": changed})

    def broken_draft_export(case_doc, **kwargs):
        raise ValueError("matrix_geometry_invalid:draft_prefill.context_kv0.qkv_a:256,0,7168")

    with (
        use_sim_export_services(replace(services, export_structure=broken_draft_export)),
        pytest.raises(ValueError, match="matrix_geometry_invalid"),
    ):
        _export_structure(case, {
            "phase": "prefill", "tokens": 4, "context": 0, "sequences": 1,
            "scope": "model", "draft_prepare": True,
        })

