# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite arch35 full-load INT32 dequant/SwiGLU/INT8 source program.

[Role] Keep allocated host geometry distinct from valid expert row counts.
[Invariants] Host capacity selects the group/core branch, never extra tensor
  work. Owned groups retain scale reads and finite UB queue dependencies. The
  common Engine prices typed registers and explicitly declared scalar service;
  missing scalar rates remain visible as unpriced source counts.
[Timeouts & Locks] O(experts * AIVs) schedules; two live UB tiles per owner.
[Side-Effect Policy] Pure source plans, without measurements, I/O or rates.
"""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.prediction.instructions import InstructionClass, InstructionCount, InstructionInventory, PrimitiveInventory
from mindie_agent.sim.prediction.mechanism import OperatorPlan, Work
from mindie_agent.sim.prediction.ownership import unit_group

_MAX_FULL_LOAD_WIDTH = 5120
_INPUT_WIDTH_ALIGNMENT = 8
_QUEUE_ALIGNMENT_BYTES = 32
_SPECIAL_MAX_GROUP_ROWS = 16
_SPECIAL_MIN_GROUPS = 32
_FP32_BYTES = 4
_INT32_BYTES = 4
_GROUP_DESCRIPTOR_BYTES = 8
_FIXED_SCALE_SCRATCH_BYTES_PER_COLUMN = 12
_INVENTORY_CACHE_SIZE = 256
_FP32_REGISTER_LANES = 64
_FP32_REGISTER_BYTES = _FP32_REGISTER_LANES * _FP32_BYTES
_DEQUANT_MULS_PER_BLOCK = 5
_REDUCTION_MASKS = 3
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, PipelineProgram, Stage

SOURCE = {
    'repository': 'https://gitcode.com/cann/ops-nn',
    'revision': '955f8b33985b6d72989ebff341bb9c2c564a51bc',
    'host': 'quant/dequant_swiglu_quant/op_host/dequant_swiglu_quant_tiling_arch35.cpp:756-768,939-1022',
    'host_sha256': '0ff6b530a54192ff335c38abe10c019abc32ae8b96560be981de56b74738e278',
    'kernel': 'quant/dequant_swiglu_quant/op_kernel/arch35/dequant_swiglu_quant.h:196-223,240-843',
    'kernel_sha256': '3bf3fedad839383cee0e644dd3e07c0313e7abe9246092eb4ba3b1c3e997add0',
    'domain': 'INT32_FP32_row_column_scales_INT8_no_bias_no_smooth_swiglu0_full_load',
    'identity': 'retained_source_conditional_not_capture_binary_dispatch_proof',
}

CLASSES = {
    'Mask': InstructionClass(1), 'Load': InstructionClass(1, 1, ub_read=True),
    'LoadBRC': InstructionClass(1, 1, ub_read=True),
    'Store': InstructionClass(2, ub_write=True),
    **{name: InstructionClass(1, 1, 'reg_alu_lanes') for name in (
        'Cast32', 'Cast64', 'Mul', 'Muls', 'Adds', 'Abs', 'Max', 'Duplicate')},
    'Exp': InstructionClass(1, 1, 'reg_special_lanes'),
    'Div': InstructionClass(1, 1, 'reg_special_lanes'),
    'ReduceMax': InstructionClass(2, 1, 'reg_reduce_lanes'),
}


def ceildiv(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Config:
    rows: tuple[int, ...]
    width: int
    capacity: int
    aivs: int
    ub: int

    def __post_init__(self):
        if (not self.rows or any(type(n) is not int or n < 0 for n in self.rows)
                or type(self.width) is not int or not 1 <= self.width <= _MAX_FULL_LOAD_WIDTH
                or type(self.capacity) is not int or self.capacity < max(1, sum(self.rows))
                or self.aivs < 1):
            raise ModelingError('arch35_dequant_requires_integral_rows_capacity_and_full_load_width')
        if self.tile_rows < 1:
            raise ModelingError('arch35_dequant_full_load_does_not_fit_ub')

    @property
    def aligned_width(self):
        return ceildiv(self.width, _INPUT_WIDTH_ALIGNMENT) * _INPUT_WIDTH_ALIGNMENT

    @property
    def row_storage(self):
        # Two x/row-scale slots, two INT8 slots, one scale and one FP32 tmp.
        x_bytes = 2 * self.aligned_width * _INT32_BYTES
        output_bytes = ceildiv(self.width, _QUEUE_ALIGNMENT_BYTES) * _QUEUE_ALIGNMENT_BYTES
        return (2 * (x_bytes + _QUEUE_ALIGNMENT_BYTES) + 2 * output_bytes
                + _QUEUE_ALIGNMENT_BYTES + _FP32_BYTES * self.aligned_width)

    @property
    def tile_rows(self):
        scratch = _FIXED_SCALE_SCRATCH_BYTES_PER_COLUMN * self.aligned_width
        return min(self.capacity, (self.ub - 1024 - scratch) // self.row_storage)

    @property
    def special(self):
        # group_index is the caller's one-dimensional INT64 counts tensor.
        return len(self.rows) >= _SPECIAL_MIN_GROUPS and self.capacity // len(self.rows) <= _SPECIAL_MAX_GROUP_ROWS

    @property
    def blocks(self):
        return min(self.aivs, self.capacity if self.special else ceildiv(self.capacity, self.tile_rows))

    @property
    def storage(self):
        return _FIXED_SCALE_SCRATCH_BYTES_PER_COLUMN*self.aligned_width + self.tile_rows*self.row_storage


def assignments(cfg, owner):
    """Actual source groups/rows; no expert payload is read for a zero bank."""
    result = []
    cursor = owner
    for group, rows in enumerate(cfg.rows):
        if cfg.special:
            if group != cursor:
                continue
            cursor += cfg.blocks
            if not rows:
                continue
            count = rows
        else:
            count = max(0, min(ceildiv(rows, cfg.blocks), rows - owner*ceildiv(rows, cfg.blocks)))
        if count:
            result.append((group, count))
    return tuple(result)


@lru_cache(maxsize=_INVENTORY_CACHE_SIZE)
def inventories(rows, width):
    """Three source vector scopes, with exact masks/calls and UB payloads."""
    blocks = ceildiv(width, _FP32_REGISTER_LANES)
    def c(calls=0, lanes=0, read=0, write=0):
        return InstructionCount(calls, lanes, read, write)
    dequant = InstructionInventory({
        'Mask': c(blocks),
        'Load': c(2*blocks + 2*rows*blocks, (2*blocks+2*rows*blocks)*_FP32_REGISTER_LANES,
                  (2*blocks+2*rows*blocks)*_FP32_REGISTER_BYTES),
        'LoadBRC': c(rows*blocks, rows*blocks*_FP32_REGISTER_LANES, rows*blocks*_FP32_BYTES),
        'Cast32': c(2*rows*blocks, 2*rows*width),
        'Mul': c(_DEQUANT_MULS_PER_BLOCK*rows*blocks, _DEQUANT_MULS_PER_BLOCK*rows*width),
        'Muls': c(rows*blocks, rows*width), 'Adds': c(rows*blocks, rows*width),
        'Exp': c(rows*blocks, rows*width), 'Div': c(rows*blocks, rows*width),
        'Store': c(rows*blocks, rows*width, write=_FP32_BYTES*rows*width),
    })
    reduction = InstructionInventory({
        'Mask': c(_REDUCTION_MASKS), 'Duplicate': c(rows+1, _FP32_REGISTER_LANES*(rows+1)),
        'Load': c(rows*blocks, rows*blocks*_FP32_REGISTER_LANES, rows*blocks*_FP32_REGISTER_BYTES),
        'Abs': c(rows*blocks, rows*width), 'Max': c(rows*blocks, rows*width),
        'ReduceMax': c(rows, _FP32_REGISTER_LANES*rows), 'Div': c(rows, _FP32_REGISTER_LANES*rows),
        'Store': c(rows, rows, write=_FP32_BYTES*rows),
    })
    quant = InstructionInventory({
        'Mask': c(1+rows*blocks),
        'LoadBRC': c(rows, rows*_FP32_REGISTER_LANES, rows*_FP32_BYTES),
        'Load': c(rows*blocks, rows*blocks*_FP32_REGISTER_LANES, rows*blocks*_FP32_REGISTER_BYTES),
        'Div': c(rows*blocks, rows*width),
        'Cast32': c(rows*blocks, rows*width),
        'Cast64': c(2*rows*blocks, 2*rows*width),
        'Store': c(rows*blocks, rows*width, write=rows*width),
    })
    return dequant, reduction, quant


def capacity(inventory):
    result = inventory.capacity_work(CLASSES)
    # Retained Reg table: INT32->FP32 and FP32->INT16 are 32 lanes/cycle;
    # FP32 ALU and INT16->FP16->INT8 are 64. Keep raw lane counts above.
    casts = inventory.counts.get('Cast32', InstructionCount()).active_lanes
    return result + Work(resources={'reg_alu_lanes': casts})


def tiles(cfg, schedule):
    ends, count = [], 0
    for _, rows in schedule:
        count += ceildiv(rows, cfg.tile_rows)
        ends.append(count)
    def at(index):
        group = bisect_right(ends, index)
        offset = (index - (ends[group-1] if group else 0))*cfg.tile_rows
        scans=schedule[group][0]-(schedule[group-1][0] if group else -1)
        return min(cfg.tile_rows, schedule[group][1]-offset), offset == 0, scans
    return count, at


def build(op, geometry):
    declared = dict(op.metadata)['grouped_dequant']
    cfg = Config(tuple(declared['expert_rows']), declared['width'], declared['input_capacity_rows'],
                 geometry.resource_units.get('vector', geometry.compute_units), geometry.buffers.get('ub', 0))
    if op.local_shape != (sum(cfg.rows), cfg.width):
        raise ModelingError('arch35_dequant_valid_shape_disagrees_with_groups')
    schedules = tuple(assignments(cfg, owner) for owner in range(cfg.blocks))
    primitives=PrimitiveInventory({'scalar_gm_access':cfg.blocks*len(cfg.rows)})
    scalar_work,_=primitives.partition(geometry.resource_units)
    price_scalar=bool(scalar_work.resources)
    work = Work(resources={'hbm': cfg.blocks*len(cfg.rows)*_GROUP_DESCRIPTOR_BYTES})
    work += scalar_work
    inventory = InstructionInventory({})
    weight_reads = 0
    for schedule in schedules:
        weight_reads += len(schedule)*(2 * _FP32_BYTES)*cfg.width
        for _, rows in schedule:
            full, tail = divmod(rows, cfg.tile_rows)
            for n, repeat in ((cfg.tile_rows, full), (tail, bool(tail))):
                if repeat:
                    for inv in inventories(n, cfg.width):
                        inventory += inv.scaled(repeat)
                        work += capacity(inv).scaled(repeat)
    reads = sum(cfg.rows)*((2 * _INT32_BYTES)*cfg.width+_FP32_BYTES) + weight_reads
    writes = sum(cfg.rows)*(cfg.width+_FP32_BYTES)
    work += Work(resources={'hbm': reads+writes, 'mte2_aiv': reads, 'mte3': writes})

    def program(context):
        roles = tuple(work.resources.keys() - {'hbm'})
        def owner_program(owner, schedule):
            placement = context.owned(owner, cfg.aivs, roles)
            allocations = (context.allocate('source_ub', 'ub', cfg.storage,
                unit_group(owner, cfg.aivs, context.pool_units.get('ub', cfg.aivs))),)
            count, at = tiles(cfg, schedule)
            def tile(index):
                rows, first, scans = at(index)
                invs = inventories(rows, cfg.width)
                def transfer(pipe, amount):
                    return context.bind(Work(resources={'hbm': amount, pipe: amount}))
                descriptor=()
                if price_scalar and first:
                    descriptor=(Stage('group_descriptor',context.bind(Work(resources={
                        'hbm':scans*_GROUP_DESCRIPTOR_BYTES,'scalar_gm_access':scans})),
                        previous=('quantize','read'),placement=placement),)
                result=(
                    Stage('group_scale', transfer('mte2_aiv', (2 * _FP32_BYTES)*cfg.width if first else 0),
                          after=('group_descriptor',) if descriptor else (),
                          previous=('quantize', 'read') if first else (), placement=placement),
                    Stage('read', transfer('mte2_aiv', rows*((2 * _INT32_BYTES)*cfg.width+_FP32_BYTES)),
                          after=('group_scale',), placement=placement),
                    Stage('dequant_swiglu', context.bind(capacity(invs[0])), after=('read',),
                          previous=('quantize', 'scale_write'), placement=placement),
                    Stage('reduce', context.bind(capacity(invs[1])), after=('dequant_swiglu',), placement=placement),
                    Stage('scale_write', transfer('mte3', _FP32_BYTES*rows), after=('reduce',),
                          previous=('output_write',), placement=placement),
                    Stage('quantize', context.bind(capacity(invs[2])), after=('reduce',), placement=placement),
                    Stage('output_write', transfer('mte3', rows*cfg.width),
                          after=('quantize', 'scale_write'), placement=placement),
                )
                trailing=len(cfg.rows)-schedule[-1][0]-1 if schedule else 0
                tail=()
                if price_scalar and index==count-1 and trailing:
                    tail=(Stage('trailing_descriptors',context.bind(Work(resources={
                        'hbm':trailing*_GROUP_DESCRIPTOR_BYTES,'scalar_gm_access':trailing})),
                        after=('quantize','read'),placement=placement),)
                return (*descriptor,*result,*tail)
            descriptor_work=Work(resources={'hbm':len(cfg.rows)*_GROUP_DESCRIPTOR_BYTES})
            if price_scalar:
                # Preserve source scan order around actual group processing.
                # An idle owner still visits every descriptor; active owners
                # scan skipped/zero groups before their next data group.
                descriptor_work=(Work(resources={'hbm':len(cfg.rows)*_GROUP_DESCRIPTOR_BYTES,
                    'scalar_gm_access':len(cfg.rows)}) if not schedule else Work())
            return KernelProgram((
                Stage('reserve', acquire=allocations),
                # GetValue is a scalar GM access, not MTE2 DMA. Its payload is
                # retained, but absent scalar instruction rate is not invented.
                Stage('descriptors', context.bind(descriptor_work),after=('reserve',),
                    placement=placement if price_scalar else {}),
                Stage('tiles', after=('descriptors',), program=PipelineProgram(count, 2, tile)),
                Stage('release', after=('tiles',), free=allocations),
            ))
        return ParallelProgram(tuple(owner_program(owner, schedule) for owner, schedule in enumerate(schedules)))
    return OperatorPlan(work, program, metadata={
        'source_execution_domain': 'arch35_AIV_full_load',
        'grouped_dequant_schedule': {
            'kind': 'arch35_full_load', 'source': SOURCE,
            'input_capacity_rows': cfg.capacity, 'valid_rows': sum(cfg.rows),
            'host_special_group_cut': cfg.special, 'launched_aiv': cfg.blocks,
            'physical_aiv': cfg.aivs, 'ub_tile_rows': cfg.tile_rows,
            'ub_bytes_per_launched_owner': cfg.storage,
            'rows_per_owner': tuple(sum(n for _, n in schedule) for schedule in schedules),
            'groups_per_owner': tuple(len(schedule) for schedule in schedules),
            'weight_scale_read_bytes': weight_reads,
            'scalar_group_index_getvalue_calls': cfg.blocks*len(cfg.rows),
            'scalar_service': 'declared_owner_service_source_group_order' if price_scalar
                              else 'payload_only_issue_latency_not_declared',
            'primitive_services':primitives.to_dict(geometry.resource_units),
            'primitive_count_boundary':'INT64_GlobalTensor_scalar_index_source_calls_not_ISA',
            'register_inventory': inventory.to_dict(),
            'limits': ('capacity_branch_is_explicit_not_inferred_from_valid_rows',
                       'source_queue_capacity_dependencies_not_compiler_instruction_latency',
                       'undeclared_scalar_service_remains_unpriced',
                       'multi_ub_tile_scale_queue_lifetime_is_conservative_resident'),
        },
    })
