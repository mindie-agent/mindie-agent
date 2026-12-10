# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S0 contract tests for live ABI revisions and sealed cross-slice evidence."""

from dataclasses import FrozenInstanceError, replace
from typing import get_args

import pytest
from mindie_agent.contracts.reconciliation import RaggedRowGeometryWitness, RawSignedInterval
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.abi_registry import (
    SOC_ARCHS,
    abi_registry_version,
    default_abi_registry,
    default_sku_for_arch,
    parse_abi_snapshot,
    register_abi_snapshot,
    registered_soc_archs,
    replace_abi_snapshot,
    unregister_abi_snapshot,
)
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot, resolve_abi_registry
from mindie_agent.sim.hub.evaluator import evaluate_physical_plan
from mindie_agent.sim.ir.abi_derivation import SuperKernelRegionSpec as AbiSuperKernelRegionSpec
from mindie_agent.sim.ir.bindings import (
    AdapterGenerationId,
    ComputeEngineId,
    ModelingError,
    SocArchId,
    StoragePoolId,
    canonical_json_value,
)
from mindie_agent.sim.ir.logical_graph import ElimWitness, SuperKernelRegionSpec
from mindie_agent.sim.ir.stack_protocol import AdapterEventIdentity, ForceEplbSourceDescriptor
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.ir.window_lag import (
    BounceBufferLease,
    CommitDisposition,
    LogicalRegionTransfer,
    MemoryPoolTier,
    OneHopDirectDma,
    PcieRootComplexPort,
    PhysicalTransferRefinement,
    TransferOffloadSemantics,
    TransferPlaneKind,
    TwoHopHostStaged,
)
from mindie_agent.sim.optimization.contracts import ElimWitness as OptimizationElimWitness
from mindie_agent.sim.prediction.capacity.contracts import HBM, HOST_DRAM, SSD_NVME, MemoryPolicy
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot, SocArch
from mindie_agent.sim.schema.bench_matrix import BenchEnvFingerprint
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.subgraphs import SuperKernelRegionSpec as SchemaSuperKernelRegionSpec

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_ARCH = "A6-TEST"


@pytest.mark.parametrize("domain", (SocArchId, StoragePoolId, ComputeEngineId, AdapterGenerationId))
def test_extensible_ids_reject_invalid_tokens(domain):
    identifier = domain("future-v4:engine_1")
    assert identifier.value == "future-v4:engine_1"
    assert identifier != SocArchId("future-v4:engine_1") or domain is SocArchId
    for invalid in ("", " ", "a b", "a\n", "a?", 17, None):
        with pytest.raises(ModelingError, match="invalid_domain_id"):
            domain(invalid)
    with pytest.raises(FrozenInstanceError):
        identifier.value = "changed"


def test_architecture_alias_is_open():
    assert get_args(SocArch) != ("A2", "A3", "A5")


def _catalog(name: str, sku: str) -> AbiCatalogSnapshot:
    selected = default_abi_registry().snapshot_for("A2", "9.3")
    source = next(entry for entry in selected.entries if entry.upstream_track == "merged")
    entry = replace(source, device_arch=_ARCH, abi_id=name, symbol_or_kernel=name, entry_id=f"{name}-row")
    return AbiCatalogSnapshot.create(
        _ARCH, sku, selected.catalog.stack_or_cann_version, (entry,), schema_version=selected.catalog.schema_version,
    )


def _bench_environment(arch: str, sku: str) -> BenchEnvFingerprint:
    return BenchEnvFingerprint.create(
        sku=sku, soc_arch=arch, hw_geometry={}, driver_version="test", cann_version="9.3",
        cann_innerversion="test", cann_packages={}, torch_version="test", torch_npu_version="test",
        va_commit="test", triton_version="test", custom_op_libs={}, profiler_version="test", timing_protocol_id="test",
    )


def test_fourth_arch_lifecycle_and_sealed_catalog_replay():
    initial = registered_soc_archs()
    version = abi_registry_version()
    first = _catalog("extension_add", "extension-sku")
    second = _catalog("extension_add_v2", "extension-sku-v2")
    assert _ARCH not in initial
    with pytest.raises(ModelingError, match="abi_registry_arch_not_loaded"):
        load_cann_abi_snapshot(_ARCH)

    try:
        assert register_abi_snapshot(first) == version + 1
        assert registered_soc_archs() == tuple(sorted((*initial, _ARCH)))
        assert _ARCH not in SOC_ARCHS
        with pytest.raises(ModelingError, match="abi_registry_arch_already_registered"):
            register_abi_snapshot(first)
        assert abi_registry_version() == version + 1

        sealed_registry = resolve_abi_registry()
        assert sealed_registry.lookup("extension_add", _ARCH) == first.entries
        snapshot = load_cann_abi_snapshot(_ARCH)
        snapshot_payload = canonical_json_value(snapshot)
        assert "extension_add" in snapshot.available_symbols
        assert snapshot.manifest_sha256 == first.payload_sha256
        assert _bench_environment(_ARCH.lower(), default_sku_for_arch(_ARCH)).soc_arch == _ARCH
        env = _bench_environment(_ARCH, first.sku_id)
        assert BenchEnvFingerprint.from_mapping(env.to_dict()).env_fingerprint_id == env.env_fingerprint_id

        corrupt = replace(second, payload_sha256=first.payload_sha256)
        with pytest.raises(ModelingError, match="abi_catalog_sha256_mismatch"):
            replace_abi_snapshot(corrupt)
        assert abi_registry_version() == version + 1
        assert load_cann_abi_snapshot(_ARCH) is snapshot

        assert replace_abi_snapshot(second) == version + 2
        assert default_sku_for_arch(_ARCH) == second.sku_id
        assert not resolve_abi_registry().lookup("extension_add", _ARCH)
        current = load_cann_abi_snapshot(_ARCH)
        assert current is load_cann_abi_snapshot(_ARCH)
        assert current.manifest_sha256 == second.payload_sha256
        assert "extension_add_v2" in current.available_symbols and "extension_add" not in current.available_symbols

        assert unregister_abi_snapshot(_ARCH.lower()) == version + 3
        assert registered_soc_archs() == initial
        with pytest.raises(ModelingError, match="abi_registry_arch_not_loaded"):
            load_cann_abi_snapshot(_ARCH)
        assert parse_abi_snapshot(first.to_dict()) == sealed_registry.get_snapshot(_ARCH)
        assert sealed_registry.snapshot_for(_ARCH, "9.3").entries == first.entries
        assert canonical_json_value(snapshot) == snapshot_payload
        assert BenchEnvFingerprint.from_mapping(env.to_dict()).soc_arch == _ARCH
    finally:
        if _ARCH in registered_soc_archs():
            unregister_abi_snapshot(_ARCH)


def test_sealed_physical_plan_replays_across_registry_revisions():
    case = compose_case("qwen3-32b", "Ascend950DT_9582", options={"admission_mode": _PROBE, "layers": 1, "quant": "bf16"})
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, sequences=1, scope="model")
    catalog = _catalog("extension_add", "extension-sku")
    updated = _catalog("extension_add_v2", "extension-sku-v2")
    try:
        register_abi_snapshot(catalog)
        _, _, _, plan = compile_origin_step(case, request)
        compiled_receipt = evaluate_physical_plan(plan)
        replace_abi_snapshot(updated)
        unregister_abi_snapshot(_ARCH)
        replay = evaluate_physical_plan(replace(plan), reuse_replay=False)
        assert replay.receipt_sha256 == compiled_receipt.receipt_sha256
    finally:
        if _ARCH in registered_soc_archs():
            unregister_abi_snapshot(_ARCH)


@pytest.mark.parametrize(("widths", "offsets"), (((2, 2), (0, 2, 4)), ((1, 3), (0, 1, 4))))
def test_ragged_geometry_binds_widths_and_launch_padding(widths, offsets):
    witness = RaggedRowGeometryWitness(
        ("req0", "req1"), 2, 3, "decode-bucket", ("req0", None, "req1"),
        (offsets[0], offsets[1], offsets[1] + 1, offsets[2] + 1), (128, 0, 255),
        (True,) * widths[0] + (False,) + (True,) * widths[1] + (False,), widths, 2,
    )
    assert witness.launch_padding == 1
    with pytest.raises(ValueError, match="ragged_row_width_mask_mismatch"):
        replace(witness, live_widths=widths[::-1] if widths[0] != widths[1] else (1, 3))
    with pytest.raises(ValueError, match="ragged_row_padding_mismatch"):
        replace(witness, padding=0)
    with pytest.raises(ValueError, match="ragged_row_invalid_owners"):
        replace(witness, row_owners=("req0", None, "req0"))


@pytest.mark.parametrize("interval", (
    RawSignedInterval(0, -1, 0), RawSignedInterval(0, 1, 7), RawSignedInterval(0, 1, -1),
))
def test_raw_signed_interval_rejects_bad_values_before_decode(interval):
    with pytest.raises(ValueError, match="raw_interval_invalid_"):
        interval.validate()
    with pytest.raises(ValueError, match="raw_interval_invalid_"):
        interval.decode()


def test_signed_interval_keeps_exact_endpoints_and_owner():
    interval = RawSignedInterval(2, 5, 5)
    interval.validate()
    assert interval.decode() == (2, 5, 5)


def test_four_tier_policy_reuses_physical_transfer_contracts():
    assert get_args(CommitDisposition) == ("activeCommit", "retireTree")
    root_port = PcieRootComplexPort("socket0:rc0", "dma0")
    with pytest.raises(ModelingError, match="invalid_domain_id"):
        PcieRootComplexPort("", "dma0")
    cxl = StoragePoolId("CXL_POOL")
    host = StoragePoolId("numa0:host")
    bounce = BounceBufferLease(MemoryPoolTier.HOST_DRAM, 1, 4, Slot.of(host))
    policy = MemoryPolicy(storage_pools=(HBM, host, SSD_NVME, cxl), bounce_buffer_leases=(bounce,))
    assert MemoryPolicy().storage_pools == (HBM, HOST_DRAM, SSD_NVME)
    assert policy.bounce_buffer_leases == (bounce,)
    transfer = LogicalRegionTransfer(TransferPlaneKind.KV_CACHE, cxl, HBM, 4, 0, 0)
    direct = OneHopDirectDma(
        payload_bytes=4, root_complex_port=Slot.of(root_port), endpoint_read_bytes=Slot.of(4),
        endpoint_write_bytes=Slot.of(4),
    )
    staged = TwoHopHostStaged(
        bounce_lease=bounce, payload_bytes=4, stage1_root_complex_port=Slot.of(root_port),
        stage2_root_complex_port=Slot.of(root_port), endpoint_read_bytes=Slot.of(8), endpoint_write_bytes=Slot.of(8),
    )
    for refinement in (direct, staged):
        assert isinstance(refinement, PhysicalTransferRefinement)
        assert TransferOffloadSemantics(
            logical_transfer=transfer, physical_refinement=Slot.of(refinement),
        ).physical_refinement.value is refinement
    assert direct.host_ddr_read_bytes == direct.host_ddr_write_bytes == 0
    assert staged.host_ddr_read_bytes == staged.host_ddr_write_bytes == 4
    assert replace(direct, attempt_id=Slot.of("retry1"), committed=False, failed_bytes=4).failed_bytes == 4
    with pytest.raises(ModelingError, match="transfer_attempt_failed_bytes_mismatch"):
        replace(direct, committed=False, failed_bytes=5)


def test_elimination_and_superkernel_use_canonical_contracts():
    assert OptimizationElimWitness is ElimWitness
    assert AbiSuperKernelRegionSpec is SchemaSuperKernelRegionSpec is SuperKernelRegionSpec
    witness = ElimWitness("tx41", "scratchpad:0", 1, 3, 4, 8, version=7)
    region = SuperKernelRegionSpec("sk1", ((0, "mm"), (0, "norm")), "compiler-rev", "sk_mm_norm", (witness,))
    assert region.eliminations == (witness,)
    with pytest.raises(ModelingError, match="elim_witness_lifetime_or_capacity_invalid"):
        replace(witness, capacity_bytes=3)
    with pytest.raises(ModelingError, match="elim_witness_lifetime_or_capacity_invalid"):
        replace(witness, life_hi=0)
    with pytest.raises(ModelingError, match="superkernel_duplicate_elimination"):
        replace(region, eliminations=(witness, witness))
    with pytest.raises(ModelingError, match="superkernel_dcci_off_requires_compiler_receipt"):
        replace(region, dcci_after_kernel_end=Slot.of(()))
    assert replace(region, dcci_after_kernel_end=Slot.of(()), compiler_receipt_sha256=Slot.of("0" * 64))


def test_adapter_generation_and_force_eplb_source_records():
    event = AdapterEventIdentity("adapter", AdapterGenerationId("g1"), "0" * 64, "req", "key", "slot", 0, 7)
    assert event != replace(event, generation_id=AdapterGenerationId("g2"))
    source = ForceEplbSourceDescriptor(0, 4, 3, 2, "mc2", 2, 4)
    with pytest.raises(ModelingError, match="force_eplb_source_invalid_geometry"):
        replace(source, routing_width=0)
