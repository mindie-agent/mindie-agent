# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit MXFP4-to-FP8 weight supply from the retained grouped SiTU source.

[Role] Execute the AIV weight-producer segment on the common resource Engine.
[Invariants] Integer group rows select banks; tensor capacity never means work.
  Each rolling source output tile reads its own FP4 bank slice, widens in UB,
  then publishes FP8 to L1. L1 writes are MTE3 work, not HBM writes. This is a
  subprogram, not a complete grouped matrix/SiTU call or a vendor timing fit.
[Timeouts & Locks] Lazy panels, two resident L1 slots; O(experts + owners).
[Side-Effect Policy] Build immutable programs; no capture, I/O or device access.
"""
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan, PlannedRecipe, Work
from mindie_agent.sim.prediction.ownership import read_role
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, PipelineProgram, Stage, RecipeBook
from mindie_agent.sim.prediction.runtime.tile_solver import LiveBufferSpec, check_live_buffers
from mindie_agent.sim.prediction.operators.grouped_moe.gmmsq_quant_typed import (
    CLASSES as GMMSQ_CLASSES,
    inventory as gmmsq_inventory,
)
from .mxfp4_geometry import MX_SCALE_GROUP, MX_SCALE_GROUP_PAIR

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCE_REFS: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="csrc/moe/grouped_matmul_situ_quant/op_host/grouped_matmul_situ_quant_tiling.cpp",
        source_sha256="c7b5f964966744cf65b48e2d1c8c88377f6c151b5752d528865e7b0ba2007e76",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="gmm/grouped_matmul_swiglu_quant_v2/op_kernel/arch35/weight_quant_basic_block/gmmsq_weight_quant_vcv_basic_block.h",
        source_sha256="f5f482267ac8347fc6b4bc1805d2fe27fc299fdb3d6b1d3c337a6b14b5e65a24",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="gmm/grouped_matmul_swiglu_quant_v2/op_kernel/arch35/weight_quant_basic_block/gmmsq_weight_quant_vec_compute.h",
        source_sha256="84ea65cc99d9076d71b9f1d161ed1463de7f6e7016583802fcc9dfc46f6c1c28",
    ),
)

OUTPUT_TILE_ALIGNMENT = 64
DUAL_ROLE_MIN_ROWS = 34
WIDE_OUTPUT_HALF_TILE = 128
NARROW_OUTPUT_HALF_TILE = 64
WIDE_OUTPUT_K_TILE = 256
NARROW_OUTPUT_K_TILE = 512
WIDEN_PACKED_GROUP_BYTES = 256
GMMSQ_GROUPS_PER_CALLBACK = 64
GROUP_LIST_SCAN_PASSES = 3

RECIPE = "mxfp4_grouped_weight_supply"
SOURCE = {
    "archive": "gmmsituquant-latest-0916/gmmsituquant-latest-overlay.zip",
    "archive_sha256": "fd5ded62862cabd7b686feceadcd8f39b692bdbb1989eb93c72eea29f4fc11da",
    "base_revision": "75f52c1d7df8df8548d854a01b64935727a70e88",
    "scope": "independent_overlay; capture_binary_identity_unknown",
    "files": (
        "op_host/grouped_matmul_situ_quant_tiling.cpp:113-146",
        "op_kernel/gmsq_vcv_controller.h:128-171,214-333",
        "op_kernel/vendor/gmsq2/gmmsq_weight_quant_vec_compute.h:245-399",
        "op_kernel/vendor/gmsq2/gmmsq_quant_mx_vf.h:340-383",
    ),
}
UB_BYTES = 64 * 1024 + 128 * 1024 + 3 * 64 * 64 * 2 + 64 * 64 + 3 * 1024 * 2
L1_WEIGHT_BYTES = 2 * 256 * 256
# gmmsq_weight_quant_vcv_basic_block.h:128,301 places slot 1 at fixed L1
# offset 512 KiB - 64 KiB = 458,752 B, requiring a full 512 KiB L1 span.
L1_FIXED_SLOT_SPAN_BYTES = 512 * 1024


def output_half_tile(output_width: int) -> int:
    """Canonical SiTU MXFP4 N/2 tile width (grouped_matmul_situ_quant_tiling.cpp:115-125)."""
    return (WIDE_OUTPUT_HALF_TILE if output_width % WIDE_OUTPUT_HALF_TILE == 0
            else NARROW_OUTPUT_HALF_TILE)


@dataclass(frozen=True)
class Config:
    k: int
    output_width: int
    group_rows: tuple[int, ...]
    allocated_rows: int
    group_list_type: int = 1

    def __post_init__(self):
        if (type(self.k) is not int or self.k <= 0 or self.k % MX_SCALE_GROUP_PAIR
                or type(self.output_width) is not int or self.output_width <= 0
                or self.output_width % OUTPUT_TILE_ALIGNMENT):
            raise ModelingError("mxfp4_supply_requires_source_k64_output64_geometry")
        if (not self.group_rows or any(type(x) is not int or x < 0 for x in self.group_rows)
                or type(self.allocated_rows) is not int
                or self.allocated_rows < sum(self.group_rows)):
            raise ModelingError("mxfp4_supply_requires_valid_integer_rows_within_capacity")
        # The dual-role source branch has different AIV ownership and relays.
        # This first producer segment covers its actual interleaved Decode path.
        if max(self.group_rows) >= DUAL_ROLE_MIN_ROWS:
            raise ModelingError("mxfp4_supply_dual_role_or_multiple_m_tiles_not_implemented")
        if self.group_list_type not in (0, 1):
            raise ModelingError("mxfp4_supply_group_list_type_must_be_count_or_cumulative")

    @property
    def half_tile(self):
        return output_half_tile(self.output_width)

    @property
    def k_tile(self):
        return WIDE_OUTPUT_K_TILE if self.half_tile == WIDE_OUTPUT_HALF_TILE else NARROW_OUTPUT_K_TILE

    @property
    def active(self):
        return sum(x > 0 for x in self.group_rows)


def tiles(config, owner, aic_count):
    """Rolling source grid across active experts; zero banks consume no tile."""
    start = 0
    ntiles = config.output_width // config.half_tile
    for expert, rows in enumerate(config.group_rows):
        if not rows:
            continue
        for tile in range((owner - start) % aic_count, ntiles, aic_count):
            yield expert, rows, tile * config.half_tile
        start += ntiles


def panels(config, owner, aic_count):
    for expert, rows, column in tiles(config, owner, aic_count):
        for offset in range(0, config.k, config.k_tile):
            yield expert, rows, column, offset


def widen_panel_work(packed_bytes: int):
    """Unconditional WeightAntiQuantComputeNzNk VF invocation (gmmsq_weight_quant_vec_compute.h:343-384).

    Even when kRealSize == 0, AntiQuantProcessNzMxA8W4 is entered once and executes
    its CreateMask + 3 DuplicateU8 prologue with zero body iterations.
    """
    groups = packed_bytes // WIDEN_PACKED_GROUP_BYTES
    vf_groups = max(1, (groups + GMMSQ_GROUPS_PER_CALLBACK - 1) // GMMSQ_GROUPS_PER_CALLBACK)
    inv, counts = gmmsq_inventory(groups, vf_groups)
    return inv.capacity_work(GMMSQ_CLASSES), counts, inv


def half_work(config, k_offset, sub, read):
    k = min(config.k_tile // 2, max(0, config.k - k_offset - sub * config.k_tile // 2))
    elements = k * 2 * config.half_tile
    packed = elements // 2
    # Canonical typed U8 widening inventory (gmmsq_quant_mx_vf.h:344-379).
    typed, _, _ = widen_panel_work(packed)
    return typed + Work(resources={"hbm": packed, read: packed, "mte3": elements})


def _tile_widen_totals(config):
    tile_widen = Work()
    raw_alu_lanes = raw_shuffle_lanes = vf_groups = 0
    for offset in range(0, config.k, config.k_tile):
        for sub in (0, 1):
            k = min(config.k_tile // 2, max(0, config.k - offset - sub * config.k_tile // 2))
            packed = k * config.half_tile
            typed, counts, _ = widen_panel_work(packed)
            tile_widen += typed
            raw_alu_lanes += counts.raw_alu_lanes
            raw_shuffle_lanes += counts.raw_shuffle_lanes
            vf_groups += counts.vf_groups
    return tile_widen, raw_alu_lanes, raw_shuffle_lanes, vf_groups


def ledger(config, aic_count):
    count = config.active * config.output_width // config.half_tile
    elements = config.active * 2 * config.output_width * config.k
    tile_widen, raw_alu, raw_shuffle, vf_groups = _tile_widen_totals(config)
    widen_work = tile_widen.scaled(count) if count else Work()
    # Both MaxGroupL1M and Process read the group-list on every AIC/AIV.
    loads_per_scan = len(config.group_rows) if config.group_list_type == 1 else 2 * len(config.group_rows) - 1
    return {"valid_rows": sum(config.group_rows), "allocated_rows": config.allocated_rows,
            "active_banks": config.active, "declared_banks": len(config.group_rows),
            "source_output_tiles": count, "packed_weight_read_bytes": elements // 2,
            "expanded_l1_write_bytes": elements,
            "widen_register_work": dict(widen_work.resources),
            "unpriced_typed_lanes": {
                "reg_alu_lanes": raw_alu * count,
                "reg_shuffle_lanes": raw_shuffle * count,
                "vf_groups": vf_groups * count,
                "boundary": "raw opcode lanes; no physical shared port",
            },
            "scalar_group_list_loads": 2 * loads_per_scan * GROUP_LIST_SCAN_PASSES * aic_count,
            "scalar_load_latency_and_cache_policy": "unpriced; not presumed uncached HBM",
            "owner_tile_counts": [sum(1 for _ in tiles(config, i, aic_count)) for i in range(aic_count)],
            "missing_complete_call_phases": ["A/scales GM-to-L1", "MX scale-aware FP8 Cube and MTE1",
                                             "Fixpipe FP32 relay", "SiTU/MXQuant output",
                                             "cross-basic-block epilogue overlap"],
            "supply_consumer_boundary": "L1 publish retired; Cube consumer backpressure not included"}


def build(op, geometry: Geometry):
    raw = dict(op.metadata)["mxfp4_weight_supply"]
    config = Config(**{**raw, "group_rows": tuple(raw["group_rows"])})
    aic = geometry.compute_units
    aiv = geometry.resource_units.get("vector", 0)
    if aiv != 2 * aic:
        raise ModelingError("mxfp4_supply_requires_source_one_aic_two_aiv_ownership")
    check_live_buffers(
        (
            LiveBufferSpec("mxfp4_supply_ub", "ub", UB_BYTES, 0, 1, owner_kind="aiv"),
            LiveBufferSpec("mxfp4_supply_l1_span", "l1", L1_FIXED_SLOT_SPAN_BYTES, 0, 1, owner_kind="aic"),
        ),
        geometry,
        family=RECIPE,
    )
    read = read_role(geometry.resource_units, aiv=0)
    if read != "mte2_aiv" or "mte3" not in geometry.resource_units:
        raise ModelingError("mxfp4_supply_requires_split_aiv_read_and_write_pipes")
    details = ledger(config, aic)
    total = Work(resources={
        "hbm": details["packed_weight_read_bytes"],
        read: details["packed_weight_read_bytes"],
        "mte3": details["expanded_l1_write_bytes"],
        **details["widen_register_work"],
    })

    def owner_program(context, owner):
        sequence = tuple(panels(config, owner, aic))
        count = details["owner_tile_counts"][owner] * ((config.k + config.k_tile - 1) // config.k_tile)
        allocations = (
            context.allocate(f"weight_l1_{owner}", "l1", L1_WEIGHT_BYTES, (owner,)),
            *(context.allocate(f"weight_ub_{owner}_{s}", "ub", UB_BYTES, (2 * owner + s,)) for s in (0, 1)))

        def tile(index):
            *_, offset = sequence[index]
            stages = []
            for sub in (0, 1):
                res = half_work(config, offset, sub, read).resources
                widen_res = {k: v for k, v in res.items() if k not in {"hbm", read, "mte3"}}
                read_place = context.owned(2 * owner + sub, aiv, (read,))
                widen_place = context.owned(2 * owner + sub, aiv, tuple(widen_res))
                pub_place = context.owned(2 * owner + sub, aiv, ("mte3",))
                stages.extend((
                    Stage(f"read{sub}", context.bind(Work(resources={"hbm": res["hbm"], read: res[read]})),
                          placement=read_place),
                    Stage(f"widen{sub}", context.bind(Work(resources=widen_res)),
                          after=(f"read{sub}",), placement=widen_place),
                    Stage(f"publish{sub}", context.bind(Work(resources={"mte3": res["mte3"]})),
                          after=(f"widen{sub}",), placement=pub_place),
                ))
            return stages

        return KernelProgram((
            Stage("reserve", acquire=allocations),
            Stage("supply", after=("reserve",), program=PipelineProgram(count, 2, tile)),
            Stage("release", after=("supply",), free=allocations),
        ))

    def program(context):
        return ParallelProgram(tuple(owner_program(context, owner) for owner, count
                                     in enumerate(details["owner_tile_counts"]) if count))

    return OperatorPlan(total, program, {"coverage": "source_weight_supply_subprogram",
                                       "mxfp4_supply": details, "source": SOURCE})


def make_op(config, *, op_id="mxfp4_supply", deps=()):
    shape = (sum(config.group_rows), 2 * config.output_width, config.k)
    return OpSpec(op_id=op_id, family="mxfp4_weight_supply", recipe=RECIPE,
                  phase="decode", dtype="fp8_e4m3", source_boundary="subprogram",
                  stage=0, layer=-1, requests=(), semantic_shape=shape,
                  local_shape=shape, padded_shape=shape, launch_shape=shape,
                  deps=tuple(deps), metadata=(("mxfp4_weight_supply", dict(config.__dict__)),
                                            ("invocation_class", "source_internal_segment")),
                  coverage="source_weight_supply_only")


def config_from_group(declaration, members, *, allocated_rows=None):
    """Extract an independently declared integer workload, never capture M."""
    view = declaration.get("tensor_view", {})
    if (declaration.get("role") != "grouped_gate_up_situ_quant"
            or (view.get("input_dtype"), view.get("weight_dtype"), view.get("output_dtype"))
            != ("fp8_e4m3", "mxfp4", "fp8_e4m3")
            or view.get("weight_scale_group_size") != MX_SCALE_GROUP
            or view.get("input_scale_dtype") != "fp8_e8m0"
            or view.get("output_scale_dtype") != "fp8_e8m0"):
        raise ModelingError("mxfp4_supply_requires_source_fp8_mxfp4_situ_contract")
    gates = [op for op in members if op.family == "grouped_gemm"]
    if len(gates) != 1:
        raise ModelingError("mxfp4_supply_requires_one_grouped_gate")
    gate = gates[0]
    rows = dict(gate.metadata).get("matrix_group_rows")
    if not isinstance(rows, (list, tuple)):
        raise ModelingError("mxfp4_supply_requires_declared_integer_group_rows")
    m, n, k = gate.local_shape
    if sum(rows) != m:
        raise ModelingError("mxfp4_supply_group_rows_disagree_with_gate")
    return Config(k, n // 2, tuple(rows), m if allocated_rows is None else allocated_rows)


def recipe_book():
    from mindie_agent.sim.prediction.operators.recipe_book import build_recipe_book
    return build_recipe_book(recipes={RECIPE: PlannedRecipe(build)})
