# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""The step plan, launch ceiling, lifetimes and state ownership precede execution."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    UINT64_MAX,
    Acceptance,
    Access,
    Bucket,
    Buffer,
    BuildMode,
    Capability,
    Capacity,
    CoverageDenominators,
    GraphBinding,
    IOView,
    MatchStatus,
    Memory,
    ParameterABI,
    Port,
    RegionSpec,
    ResourcePlan,
    Role,
    Selector,
    StateAccess,
    StateCommit,
    StepBinding,
    Storage,
    SyncKind,
    SyncUse,
    VariantSpec,
    Verdict,
    WeightTransform,
)
from mindie_agent.contracts.reconciliation import (
    ExpectedHardwareProfile,
    ExpectedRegionSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ObservedKernelRecord,
    RaggedRowGeometryWitness,
)
from mindie_agent.kernel.api import (
    byte_range,
    check_capacity,
    check_regions,
    check_sync,
    count_launches,
    eligibility,
    verdicts,
)

from .records import ABI, SOURCE, artifact, digest

REGION = RegionSpec(
    ExpectedRegionSpec("gdn", "attention", 0, 3, ("project", "recur", "out")), Role.MAIN, "decode",
    (Port("x", Access.READ, "hidden", "bf16", "ND"), Port("y", Access.WRITE, "projected", "bf16", "ND"),
     Port("ssm", Access.READ_WRITE, "recurrent", "bf16", "ND")),
    "fp32", ("bf16_after_project",), (StateCommit("ssm", "recur"),), 3,
)
SHAPE = RaggedRowGeometryWitness(
    ("r0", "r1"), 2, 3, "bucket-8", ("r1", None, "r0"), (0, 2, 3, 6), (7, 0, 13),
    (True, False, False, True, True, True, False, False), (3, 1), 4,
)
SLOT = StateAccess(Storage.SLOT, "ssm", 1 << 19, "r0", 3, Access.READ_WRITE, 0, 1, 4)
STEP = StepBinding(
    SHAPE, tuple(IOView(p.name, 1, 64, 0, (8, 4), (8, 2), 2, p.access, p.dtype, p.layout) for p in REGION.ports),
    (SLOT,), Acceptance.DRAFT_COUNT, (2, 0), "producer", "input-ready",
)
GRAPH = GraphBinding(
    artifact().artifact_sha256, Role.MAIN, "decode", 8, "raw", 0, (("x", 1), ("y", 1), ("ssm", 1)), 11,
    Selector((Bucket(1, 96, "small"), Bucket(97, 192, "medium")), "baseline", "raw"),
)
VARIANT = VariantSpec(
    "small", (REGION.expected.op_ids,), ("probe",), Capability.SUPPORTED, ABI, (),
    (Buffer("work", Memory.UB, 64, 16, 1, 0, 1),), (),
)
CAPS = tuple(Capacity(m, 4096, 16, 64, 128, 32, 16) for m in Memory)


def test_region_partition_and_state_boundaries():
    plan = ExpectedStepPlan(SOURCE, SOURCE, "body", 0, ExpectedHardwareProfile("test", SOURCE),
                            ExpectedStepSummary(1.0), (), (REGION.expected,), phase="decode")
    assert check_regions(plan, (REGION,)) == 3
    nested = replace(REGION, expected=replace(REGION.expected, region_id="inner", op_ids=("recur",)))
    with pytest.raises(ValueError, match="double-counted"):
        check_regions(replace(plan, regions=(REGION.expected, nested.expected)), (REGION, nested))
    with pytest.raises(ValueError, match="output"):
        replace(REGION, ports=(REGION.ports[0], REGION.ports[-1]))
    with pytest.raises(ValueError, match="outside"):
        replace(REGION, effects=(StateCommit("ssm", "later"),))
    with pytest.raises(ValueError):
        replace(REGION, effects=())
    assert "precision" in RegionSpec.__slots__ and hash(REGION) == hash(replace(REGION))


def test_geometry_acceptance_shared_pages_and_exclusive_commits():
    assert (STEP.B, STEP.N, STEP.P, STEP.valid_rows) == (2, 4, 8, (0, 3, 4, 5))
    assert replace(STEP, acceptance=Acceptance.VALID_LENGTH, accepted=(3, 1)).accepted == (3, 1)
    for counts in ((2,), (3, 0), (0, 1)):
        with pytest.raises(ValueError):
            replace(STEP, accepted=counts)
    with pytest.raises(ValueError, match="outside"):
        replace(STEP, acceptance=Acceptance.VALID_LENGTH, accepted=(3, 0))
    read = StateAccess(Storage.PAGE, "kv", 123, "r0", 2, Access.READ, 0, None, None)
    assert len(replace(STEP, state=(read, replace(read, request="r1"))).state) == 2
    with pytest.raises(ValueError, match="non-exclusive"):
        replace(STEP, state=(SLOT, replace(SLOT, request="r1")))
    with pytest.raises(ValueError, match="version"):
        replace(STEP, state=(read, replace(read, request="r1", version=3)))
    with pytest.raises(ValueError, match="read-only"):
        replace(read, commit_at=1, next_version=3)
    with pytest.raises(ValueError, match="before last read"):
        replace(SLOT, read_at=SLOT.commit_at)
    with pytest.raises(ValueError, match="stale"):
        replace(SLOT, next_version=SLOT.version)


def test_selector_exhaustive_and_graph_hot_fallback():
    assert [GRAPH.selector.select(p) for p in (0, 96, 97, 192, 193, UINT64_MAX)] == [
        "baseline", "small", "medium", "medium", "baseline", "baseline",
    ]
    with pytest.raises(ValueError, match="overlapping"):
        replace(GRAPH.selector, buckets=(Bucket(0, 96, "s"), Bucket(96, 100, "m")))

    compiled = artifact()

    def check(variant=VARIANT, build=compiled, step=STEP, graph=GRAPH, caps=CAPS, layouts=("raw",)):
        return eligibility(REGION, variant, build, step, graph, caps, layouts,
                           active_graph_generation=11, concurrent_slot=0)

    assert check().supported
    for decision in [
        check(replace(VARIANT, capability=Capability.UNKNOWN)),
        check(replace(VARIANT, capability=Capability.UNSUPPORTED)),
        check(graph=replace(GRAPH, graph_generation=10)),
        check(graph=replace(GRAPH, concurrent_slot=1)),
        check(graph=replace(GRAPH, role=Role.DRAFT)),
        check(graph=replace(GRAPH, artifact_sha256=artifact(18).artifact_sha256)),
        check(graph=replace(GRAPH, address_generations=(("x", 1),))),
        check(build=replace(artifact(), mode=BuildMode.SANITIZER)),
        check(caps=tuple(replace(c, size=256) for c in CAPS)),
    ]:
        assert not decision.supported and decision.implementation == "baseline"
    with pytest.raises(ValueError, match="baseline layout"):
        check(layouts=("packed",))
    with pytest.raises(ValueError, match="write set"):
        check(step=replace(STEP, state=()))
    with pytest.raises(ValueError, match="state commit"):
        check(step=replace(STEP, state=(replace(SLOT, commit_at=3),)))
    with pytest.raises(ValueError, match="storage width"):
        replace(STEP.views[0], dtype="fp32")
    for view in (replace(STEP.views[0], dtype="fp16"), replace(STEP.views[0], layout="NZ")):
        with pytest.raises(ValueError, match="dtype, layout"):
            check(step=replace(STEP, views=(view, *STEP.views[1:])))
    transformed = replace(VARIANT, transforms=(WeightTransform(SOURCE, "raw", "packed", "1", 1),))
    assert not check(variant=transformed, layouts=("raw", "packed")).supported
    assert check(variant=transformed, layouts=("raw", "packed"), graph=replace(GRAPH, weight_layout="packed")).supported
    with pytest.raises(ValueError, match="five"):
        check(caps=CAPS[:2])
    with pytest.raises(ValueError, match="split"):
        check(replace(VARIANT, split=(("project", "out"),)))
    with pytest.raises(ValueError, match="budget"):
        eligibility(replace(REGION, launch_budget=1),
                    replace(VARIANT, split=(("project",), ("recur", "out")), entries=("probe", "probe")),
                    artifact(), STEP, GRAPH, CAPS, ("raw",), active_graph_generation=11, concurrent_slot=0)


def test_framed_parameter_abi_and_transform_history():
    changed = replace(ABI, fields=(replace(ABI.fields[0], name="new_input"), *ABI.fields[1:]))
    assert ABI.digest != changed.digest
    for fields in ((ABI.fields[1], ABI.fields[0]), (ABI.fields[0], ABI.fields[0])):
        with pytest.raises(ValueError):
            ParameterABI(fields, 24, 8)
    with pytest.raises(ValueError):
        replace(ABI.fields[-1], offset=12)
    transform = WeightTransform(SOURCE, "raw", "packed", "v1", 1)
    transform.check_source(SOURCE, "raw", 0)
    for previous in ((SOURCE, "packed", 1), (SOURCE, "raw", 1), (digest(b"other"), "raw", 0)):
        with pytest.raises(ValueError):
            transform.check_source(*previous)
    with pytest.raises(ValueError, match="double"):
        replace(transform, bias_count=2)
    with pytest.raises(ValueError, match="duplicate"):
        replace(VARIANT, transforms=(transform, transform))
    plan = ResourcePlan(replace(VARIANT, transforms=(transform,)), CAPS)
    assert KERNEL_CODEC.loads(KERNEL_CODEC.dumps(plan)) == plan


def test_itemized_concurrent_capacity_alignment_and_lifetimes():
    cap = Capacity(Memory.UB, 400, 8, 16, 32, 8, 32)
    first = Buffer("first", Memory.UB, 63, 16, 2, 0, 2, tail_bytes=2, bank_padding=16)
    second = Buffer("second", Memory.UB, 96, 16, 2, 1, 3)
    peak, = check_capacity((first, second), (cap,))
    assert (peak.required, peak.at, peak.fits) == (448, 1, False)
    assert peak.live[0].alignment_padding == 15 and peak.live[0].total == 192
    assert check_capacity((first, replace(second, first=2)), (cap,))[0].required == 256
    with pytest.raises(ValueError, match="uint64"):
        check_capacity((), (replace(cap, compiler_reserve=UINT64_MAX),))
    with pytest.raises(ValueError, match="uint64"):
        check_capacity((replace(first, size=UINT64_MAX),), (cap,))
    with pytest.raises(ValueError, match="missing capacity"):
        check_capacity((replace(first, memory=Memory.L0C),), (cap,))


def test_64bit_address_range_and_write_stride():
    assert byte_range(1 << 18, 1 << 16, 2, 1 << 35) == (1 << 34, (1 << 34)+2)
    for args in ((1 << 62, 4, 1, UINT64_MAX), (UINT64_MAX, 1, 1, UINT64_MAX), (-1, 2, 8, 16)):
        with pytest.raises(ValueError):
            byte_range(*args)
    with pytest.raises(ValueError, match="uint64"):
        replace(STEP.views[0], shape=(1 << 62,), strides_bytes=(16,), allocation_bytes=UINT64_MAX)
    with pytest.raises(ValueError, match="overlapping"):
        replace(STEP.views[1], strides_bytes=(0, 2))
    with pytest.raises(ValueError, match="64-bit"):
        replace(STEP, geometry=replace(SHAPE, contexts=(7, 0, 1 << 64)))
    packed = replace(STEP.views[0], dtype="fp4_e2m1", element_bytes=1, strides_bytes=(4, 1))
    assert packed.element_bytes == 1
    with pytest.raises(ValueError, match="storage width"):
        replace(packed, dtype="uint64")


def test_event_mutex_and_barrier_lifetimes_are_separate():
    use = SyncUse(SyncKind.PIPE_EVENT, 7, "writer", ("reader", "consumer"), 0, 3)
    check_sync((use, replace(use, kind=SyncKind.BUFFER_MUTEX), replace(use, kind=SyncKind.BARRIER),
                replace(use, first=3, release=4)))
    for kind, limit in ((SyncKind.PIPE_EVENT, 8), (SyncKind.BUFFER_MUTEX, 32)):
        with pytest.raises(ValueError):
            replace(use, kind=kind, index=limit)
    with pytest.raises(ValueError, match="reused"):
        check_sync((use, replace(use, first=2, release=5)))


def test_launch_budget_and_distinct_denominators():
    spec = replace(REGION, launch_budget=1)
    aic = ObservedKernelRecord("probe", "MIX", "AIC", 33, 1, region_id="gdn", capture_window_id="w",
                               stream_id=1, task_id=2, event_gen=3, device_id=0, parent_edge_id="mix")
    pair = (aic, replace(aic, core_type="AIV"))
    assert count_launches(spec, pair).launches == 1
    assert count_launches(spec, (aic,)).status is MatchStatus.AMBIGUOUS
    assert count_launches(spec, ()).launches is None
    assert count_launches(spec, (*pair, replace(aic, core_type="MIX"))).status is MatchStatus.EXCESS
    result = verdicts((Capability.SUPPORTED, Capability.UNKNOWN), (MatchStatus.MATCHED, MatchStatus.FALLBACK))
    assert result.structure is Verdict.PASS and result.quality is Verdict.UNCOLLECTED
    assert result.coverage_denominators == CoverageDenominators(1, 1, 2)
    for status, verdict in ((MatchStatus.TOOL_UNAVAILABLE, Verdict.TOOL_UNAVAILABLE),
                            (MatchStatus.DUPLICATE, Verdict.FAIL), (MatchStatus.UNCOLLECTED, Verdict.UNCOLLECTED)):
        assert verdicts((Capability.SUPPORTED,), (status,)).structure is verdict
