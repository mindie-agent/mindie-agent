# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-selected overlapping MXA8W4 producer compilation.

[Role] Bind source dependency rings to existing typed resources and compact IR.
[Invariants] Reuses panel_work/panel_parts; no new bytes, rates or duration fit.
  Only explicit dynamic_buffer4 selects this plan. Compact interior contention
  is fluid, while finite nominal dependencies and first/final phases remain.
[Timeouts & Locks] Bounded periodic descriptors and source ring state; no I/O.
[Side-Effect Policy] Pure source IR plus existing bounded nominal Engine control.
"""
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.prediction.operators.matrix.refill_steady import _duration, producer_duration
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.schema.datapath import SourceRef

from .mxfp4_pipeline import Dependencies, pipeline_cycle

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCE_REFS: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="gmm/grouped_matmul/op_kernel/arch35/weight_quant_basic_block/weight_quant_basic_block.h",
        source_sha256="0751980abfbea9c3dbf0a414509d51cbb22c20e4d1db535c9c7999518c959d08",
    ),
)


def producer_program(panel, slots):
    # A one-panel producer has no resident earlier L1/L0 content. Zero-work
    # consumers expose its completion without borrowing real operand work.
    first = replace(panel, micros=((Stage('operand'),Stage('cube')),))
    state, stages = Dependencies('input', slots), []
    def emit(name, stage, deps):
        stages.append(replace(stage, name=name,
                              after=tuple(dict.fromkeys(d for d in deps if d != 'input'))))
        return name
    state.advance(first, emit)
    return KernelProgram(tuple(stages))


def compact_source(context, pattern, repeats, tail, *, slots, shared_clients):
    active = pattern if repeats else ()
    first, last = (active or tail)[0], (tail or active)[-1]
    prologue = producer_program(first, slots)
    final = last.micros[-1][1]
    nominal = replace(context, rates={key:value/shared_clients.get(key,1)
                                     for key,value in context.rates.items()})
    durations = lambda p: p.mapped(lambda stage:_duration(nominal,stage))
    cycle = pipeline_cycle(tuple(map(durations,active)),repeats,
                           tail=tuple(map(durations,tail)),slots=slots)
    work, owners = {}, {}
    for count, panels in ((repeats,active),(1,tail)):
        for panel in panels:
            stages = (*(() if panel.activation is None else (panel.activation,)),
                      *(() if panel.activation_scale is None else (panel.activation_scale,)),
                      *(s for vector in panel.vectors for s in vector),
                      *(s for pair in panel.micros for s in pair))
            for stage in stages:
                for key,value in stage.work.items():
                    work[key]=work.get(key,0)+count*value
                for key,units in stage.placement.items():
                    owners.setdefault(key,set()).update(units)
    for stage in (*prologue.stages, final):
        for key,value in stage.work.items():
            work[key]-=value
    work={key:value for key,value in work.items() if value>0}
    placement={key:tuple(sorted(units)) for key,units in owners.items() if key in work}
    interior=Stage('steady',work,placement=placement,coupled=True)
    span=max(_duration(context,interior),cycle.span_ms-
             producer_duration(nominal,prologue.stages)-_duration(context,final))
    return KernelProgram((Stage('load',program=prologue),
        Stage('steady',work,after=('load',),placement=placement,coupled=True,
              caps={key:value/span for key,value in work.items()} if span else {}),
        replace(final,name='cube',after=('steady',))))
