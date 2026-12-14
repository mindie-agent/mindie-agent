# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import fields, replace
from struct import unpack

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import memory_ledger
from mindie_agent.sim.ir.bindings import (
    CANONICAL_WIRE_VERSION,
    L2AccessIdentity,
    L2AccessKind,
    L2OperandRole,
    ModelingError,
    PipeRateContract,
    PortName,
    ResourceKey,
    canonical_json_value,
    canonical_sha256,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ActiveCoreDoubleBufferSpec,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    ResourceWorkTerms,
    ShippingTilingSpec,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import engine, mechanism, tensors, topology, transactions
from mindie_agent.sim.prediction.runtime import engine as runtime_engine
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay
from mindie_agent.sim.schema.json_wire import decode_json_object, encode_json

pytestmark = pytest.mark.tier0

_IDENTITY = L2AccessIdentity(0, PortName("query"), "kv-page", 64, 192, 2, "kv_cache")
_FIXPIPE = ResourceKey("fixpipe")
_NOMINAL_FIXPIPE = 6758.4e9


def _wire_fields(record):
    wire = canonical_json_value(record)
    decoded = decode_json_object(encode_json(wire))
    assert decoded == wire
    cls = type(record)
    assert decoded["$type"] == f"{cls.__module__}.{cls.__qualname__}"
    values = dict(decoded["fields"])
    assert values == {field.name: canonical_json_value(getattr(record, field.name)) for field in fields(record)}
    return values


@pytest.mark.parametrize(("field", "invalid"), [
    ("die", -1), ("die", True), ("port_name", "query"), ("port_name", ResourceKey("query")),
    ("alloc", ""), ("alloc", 1), ("range_lo", -1), ("range_lo", 193), ("range_lo", 0.0),
    ("range_hi", True), ("range_hi", 64.0), ("version", -1), ("version", True),
    ("operand_role", "unknown"), ("access_kind", "copy"),
])
def test_l2_identity_validation(field, invalid):
    with pytest.raises(ModelingError, match="invalid_l2_"):
        replace(_IDENTITY, **{field: invalid})


def test_l2_identity_wire_bijection_and_reexports():
    assert memory_ledger.L2AccessIdentity is L2AccessIdentity
    assert memory_ledger.L2OperandRole is L2OperandRole
    assert memory_ledger.L2AccessKind is L2AccessKind
    assert CANONICAL_WIRE_VERSION == "sim.canonical_wire/2"
    assert _IDENTITY.l2_key_tuple == (0, "kv-page", 64, 192, 2)
    assert _IDENTITY.byte_span == 128
    assert replace(_IDENTITY, range_hi=64).byte_span == 0

    encoded = _wire_fields(_IDENTITY)
    encoded["port_name"] = PortName(**dict(encoded["port_name"]["fields"]))
    assert L2AccessIdentity(**encoded) == _IDENTITY

    for field, different in (
        ("die", 1), ("port_name", PortName("key")), ("alloc", "kv-page2"), ("range_lo", 96),
        ("range_hi", 256), ("version", 3), ("operand_role", "activation"), ("access_kind", "write"),
    ):
        other = replace(_IDENTITY, **{field: different})
        assert canonical_json_value(other) != canonical_json_value(_IDENTITY)
        assert canonical_sha256(other) != canonical_sha256(_IDENTITY)
    assert replace(_IDENTITY, port_name=PortName("alias")).l2_key_tuple == _IDENTITY.l2_key_tuple


def test_directional_hbm_access_defaults_and_explicit_identity():
    base = DirectionalHbmAccess(0, "read", 128, 128, 0, 128, 64, 128.0, "mte2_aiv", False, True)
    assert base.operand_port == base.access_identity == EMPTY_SLOT
    fields_without_identity = _wire_fields(base)
    assert fields_without_identity["operand_port"] == fields_without_identity["access_identity"] == {"$slot": False}

    with_port = replace(base, operand_port=Slot.of(_IDENTITY.port_name))
    bound = replace(with_port, access_identity=Slot.of(_IDENTITY))
    bound_fields = _wire_fields(bound)
    assert bound_fields["operand_port"] == {"$slot": True, "v": canonical_json_value(_IDENTITY.port_name)}
    assert bound_fields["access_identity"] == {"$slot": True, "v": canonical_json_value(_IDENTITY)}
    assert len({canonical_sha256(record) for record in (base, with_port, bound)}) == 3


@pytest.mark.parametrize(("field", "invalid"), [
    ("pipe", "fixpipe"), ("pipe", PortName("fixpipe")), ("replay_rate", 0.0), ("replay_rate", float("nan")),
    ("replay_rate", 3.0), ("physical_upper_rate", float("inf")), ("physical_upper_rate", -1.0),
    ("physical_upper_rate", 0.0), ("upper_evidence_ref", ""), ("upper_evidence_ref", 42),
    ("scope", "per_die"),
])
def test_pipe_rate_contract_validation(field, invalid):
    contract = PipeRateContract(_FIXPIPE, 1.0, 2.0, "sku:fixture:fixpipe")
    with pytest.raises(ModelingError):
        replace(contract, **{field: invalid})


@pytest.fixture(scope="module")
def hardware():
    return resolve_hardware_env("Ascend950DT_9582")


def test_microarch_seals_scoped_pipe_rates(hardware):
    arch = hardware.microarch.value
    contract = arch.pipe_rate_contract("fixpipe").value
    assert contract == PipeRateContract(
        _FIXPIPE, _NOMINAL_FIXPIPE / arch.aic_count, _NOMINAL_FIXPIPE / arch.aic_count,
        "sku:Ascend950DT_9582:fixpipe", "per_aic",
    )
    _wire_fields(contract)
    assert arch.chip_physical_upper_rate("fixpipe") == _NOMINAL_FIXPIPE
    assert arch.chip_physical_upper_rate("fixpipe", active_units=Slot.of(2)) == 2 * contract.physical_upper_rate
    assert not arch.pipe_rate_contract("missing").present
    assert not hardware.pipe_rate_contract("missing").present
    with pytest.raises(ModelingError, match="duplicate_pipe_rate_contract"):
        replace(arch, pipe_rate_contracts=(*arch.pipe_rate_contracts, contract))


def test_bundled_overlay_uses_fixpipe_output_and_preserves_physical_upper(hardware):
    rates = dict(hardware.rate_overlay.value.rates)
    aic = hardware.microarch.value.aic_count
    assert rates["fixpipe"] == rates["fixpipe_out"] == (
        hardware.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value * aic
    )
    assert rates["fixpipe_in"] == hardware.primitive_band(
        "P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic",
    ).value * aic
    assert rates["fixpipe"] < _NOMINAL_FIXPIPE < rates["fixpipe_in"]
    assert hardware.chip_physical_upper_rate("fixpipe") == _NOMINAL_FIXPIPE
    assert hardware.pipe_rate_contract("fixpipe").value == PipeRateContract(
        _FIXPIPE, rates["fixpipe"], _NOMINAL_FIXPIPE, "sku:Ascend950DT_9582:fixpipe",
    )


def test_explicit_overlay_above_nominal_retains_upper_evidence(hardware):
    original = hardware.rate_overlay.value
    rate = dict(original.rates)["fixpipe_in"]
    overlay = CalibratedRateOverlay(
        original.sku, original.cann_version, original.envelope_sha256, (("fixpipe", rate),),
    )
    env = replace(hardware, rate_overlay=Slot.of(overlay))
    assert rate > _NOMINAL_FIXPIPE
    assert env.chip_physical_upper_rate("fixpipe") == rate
    assert env.pipe_rate_contract("fixpipe").value == PipeRateContract(
        _FIXPIPE, rate, rate, f"overlay:{overlay.sku}:{overlay.cann_version}:{overlay.envelope_sha256}:fixpipe",
    )


@pytest.mark.parametrize("overlay_rate", (50e9, _NOMINAL_FIXPIPE))
def test_calibrated_replay_at_or_below_sku_rate_keeps_sku_evidence(hardware, overlay_rate):
    overlay = CalibratedRateOverlay(hardware.canonical_sku, "fixture", "spec", (("fixpipe", overlay_rate),))
    env = replace(hardware, rate_overlay=Slot.of(overlay))
    assert env.chip_physical_upper_rate("fixpipe") == _NOMINAL_FIXPIPE
    assert env.pipe_rate_contract("fixpipe").value == PipeRateContract(
        _FIXPIPE, overlay_rate, _NOMINAL_FIXPIPE, "sku:Ascend950DT_9582:fixpipe",
    )


def test_pipe_rate_query_honors_replaced_entries(hardware):
    arch = hardware.microarch.value
    rates = tuple(replace(row, rate_per_s=5530e9) if row.pipe == _FIXPIPE else row for row in arch.pipe_rate_entries)
    scopes = tuple(replace(row, scope="chip_total") if row.pipe == _FIXPIPE else row for row in arch.pipe_rate_scope_entries)
    overridden = replace(arch, pipe_rate_entries=rates, pipe_rate_scope_entries=scopes)
    overlay = CalibratedRateOverlay(hardware.canonical_sku, "fixture", "spec", (("fixpipe", 50e9),))
    env = replace(hardware, microarch=Slot.of(overridden), rate_overlay=Slot.of(overlay))
    assert overridden.pipe_rate_contract("fixpipe") == arch.pipe_rate_contract("fixpipe")
    assert overridden.chip_physical_upper_rate("fixpipe") == env.chip_physical_upper_rate("fixpipe") == 5530e9
    assert env.pipe_rate_contract("fixpipe").value.replay_rate == 50e9
    assert replace(arch, pipe_rate_entries=rates).chip_physical_upper_rate("fixpipe") == 5530e9 * arch.aic_count
    assert replace(arch, pipe_rate_scope_entries=scopes).chip_physical_upper_rate("fixpipe") == (
        arch.pipe_rate_contract("fixpipe").value.replay_rate
    )

    legacy = replace(hardware, microarch=Slot.of(replace(overridden, pipe_rate_contracts=())), rate_overlay=EMPTY_SLOT)
    assert legacy.pipe_rate_contract("fixpipe").value == PipeRateContract(
        _FIXPIPE, 5530e9, 5530e9, "microarch_pipe_rate",
    )


def test_underclocked_fixpipe_preserves_nominal_upper_supply(hardware):
    clock = hardware.observed_clock.value.nominal_clock_mhz
    env = resolve_hardware_env(hardware.canonical_sku, observed_aicore_freq_mhz=Slot.of(clock / 2))
    arch = env.microarch.value
    contract = arch.pipe_rate_contract("fixpipe").value
    assert contract.replay_rate * 2 == contract.physical_upper_rate
    assert arch.chip_pipe_rate("fixpipe") == _NOMINAL_FIXPIPE / 2
    assert env.chip_physical_upper_rate("fixpipe") == _NOMINAL_FIXPIPE
    assert env.pipe_rate_contract("fixpipe").value.replay_rate < _NOMINAL_FIXPIPE
    active = env.pipe_rate_contract("fixpipe", active_units=Slot.of(2)).value
    assert active.replay_rate == 2 * contract.replay_rate
    assert active.physical_upper_rate == 2 * contract.physical_upper_rate


_TILING = ShippingTilingSpec(128, 256, 64, 2, 8, 2, "ND", "NZ", "sku:fixture:gemm")
_BUFFER = ActiveCoreDoubleBufferSpec(8, 32, 2, 4, 3, 100e9, 80e9, 12.5)


@pytest.mark.parametrize(("field", "invalid"), [
    ("tile_m", 0), ("tile_n", -1), ("tile_k", 1.5), ("split_k", False), ("active_cores", 0), ("swizzle_m", 0),
    ("layout_a", ""), ("layout_b", None), ("evidence_ref", 123),
])
def test_shipping_tiling_validation(field, invalid):
    with pytest.raises(ModelingError, match="invalid_shipping_tiling"):
        replace(_TILING, **{field: invalid})


@pytest.mark.parametrize(("field", "invalid"), [
    ("active_cores", 0), ("active_cores", 33), ("total_cores", 0), ("total_cores", 32.0),
    ("buffer_slots", False), ("k_steps_per_tile", 0), ("tile_waves", 0),
    ("dram_read_cap_bytes_per_s", float("inf")), ("mte_read_cap_bytes_per_s", -1.0),
    ("first_miss_rtt_ns", float("nan")),
])
def test_active_core_double_buffer_validation(field, invalid):
    with pytest.raises(ModelingError, match="invalid_active_core_double_buffer"):
        replace(_BUFFER, **{field: invalid})


def test_leaf_tiling_wire_round_trip():
    assert ShippingTilingSpec(**_wire_fields(_TILING)) == _TILING
    encoded = _wire_fields(_BUFFER)
    for field in ("dram_read_cap_bytes_per_s", "mte_read_cap_bytes_per_s", "first_miss_rtt_ns"):
        encoded[field], = unpack(">d", bytes.fromhex(encoded[field]["$f64"][2:]))
    assert ActiveCoreDoubleBufferSpec(**encoded) == _BUFFER
    assert ActiveCoreDoubleBufferSpec(1, 1).dram_read_cap_bytes_per_s == 0.0

    key = (0, 0, 0, "gemm")
    lineage = CaptureAndCalibrationLineage(
        key, ("gemm",), "linear", "gemm", "", "AIC",
        CaptureEligibility(True, "aclgraph_full", "device_kernel"), TheoreticalLowerBound(0, 0, 0),
    )
    base = LeafExecutionProgram(key, "linear", "gemm", "dag", ResourceWorkTerms(),
                                lineage, StreamOverlapContract(0, "compute"))
    assert base.shipping_tiling == base.double_buffer == EMPTY_SLOT
    with_tiling = replace(base, shipping_tiling=Slot.of(_TILING))
    bound = replace(with_tiling, double_buffer=Slot.of(_BUFFER))
    program_fields = _wire_fields(bound)
    assert program_fields["shipping_tiling"] == {"$slot": True, "v": canonical_json_value(_TILING)}
    assert program_fields["double_buffer"] == {"$slot": True, "v": canonical_json_value(_BUFFER)}
    assert len({program.program_sha256 for program in (base, with_tiling, bound)}) == 3


def test_prediction_value_modules_smoke():
    assert mechanism.Geometry(1, buffers={"l2": 1024}).raw_l2_bytes == 1024
    assert tensors._promote_dtypes(("fp16", "bf16")) == "fp32"
    assert tuple(topology.chunk_sizes(10, 4)) == (4, 4, 2)
    assert engine.Engine is runtime_engine.Engine
    assert engine.Resource is runtime_engine.Resource
    assert engine.Event is runtime_engine.Event

    simulator = engine.Engine((engine.Resource("issue", 1.0), engine.Resource("memory", 4.0)))
    ready = simulator.submit("ready")
    store = transactions.QueuedStore(1, 2, 8, 4, 0, 1, "issue", 1.0, "memory", 8, 2, 1.0)
    done = store.start(simulator, "store", ready)
    simulator.advance()
    assert isinstance(done, engine.Event) and done.done
    assert simulator.serviced == {"issue": 2.0, "memory": 8.0}
