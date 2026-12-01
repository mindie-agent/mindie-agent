# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MXFP8 grouped gate/up with FP32 Cube-to-Vector and local SwiGLU/MX.

[Role] Execute the declared CGMCT mixed AIC/AIV gate/up source boundary.
[Invariants] Two matrix products feed separate UB tensors, never a BF16 GM
  intermediate. Both fixed AIV row partitions complete before owner reuse.
  Integer bank rows and explicit L1 K determine work; measurements are absent.
[Timeouts & Locks] O(output tiles) metadata and finite per-owner buffers.
[Side-Effect Policy] Ordinary Engine programs only; no I/O, device or locks.
"""
from collections import Counter
from dataclasses import dataclass
from math import ceil
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.prediction.mechanism import OperatorPlan, Work
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, PipelineProgram, Stage
from mindie_agent.sim.prediction.operators.matrix.refill import RefillPipeline
from mindie_agent.sim.prediction.operators.matrix.refill_steady import compact_refill
FP32_BYTES = 4
from .mxfp8_grouped import (
    ASWT_M_WINDOW_TILES, CUBE_MN_FRACTAL, GROUP_LIST_ENTRY_BYTES, MX_SCALE_GROUP,
    MX_SCALE_GROUP_PAIR, N_TILE_ALIGNMENT, N_TILE_COLUMNS, Mapping, align,
    fp8_subtile_dims, panel_work,
)

TARGET_BACKEND: Literal["ascend"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="gmm/common/cgmct/kernel/kernel_gmm_swiglu_mxquant.h",
        source_sha256="799f7caf064cb129177529d70210bc8cbc94e2d314bc08cb6b13924b2f13c54e",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="gmm/common/cgmct/block/block_mmad_mx.h",
        source_sha256="5916126d45f67f593e796391d6c275cfaf7921a0c9655f5017da37a8b32f881c",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="gmm/common/cgmct/tile/copy_out/copy_out_split_m_with_params.h",
        source_sha256="07f2903270f5a86522fc7a4c5c6e38aeeb01110ab70fddc01bfa594b6e7593c0",
    ),
)

OUTPUT_N_ALIGNMENT = MX_SCALE_GROUP_PAIR
L1_K_GRANULE = 128
FUSED_M_TILE_ROWS = 128
FUSED_K_TILE_DEPTH = 128
MX_QUANT_VECTOR_LANES = 256
SWIGLU_OPS_PER_OUTPUT = 6
MX_SCALE_OPS_PER_GROUP = 13
MX_QUANT_OPS_PER_LANE = 6
UB_EPILOGUE_TILE_ELEMENTS = 64 * N_TILE_COLUMNS
UB_EPILOGUE_SCALE_ELEMENTS = UB_EPILOGUE_TILE_ELEMENTS // MX_SCALE_GROUP
UB_SCALE_ROW_BYTES = 32
GROUP_LIST_READER_COUNT = 1 + 2

PROFILE = RECIPE = 'ascend_mxfp8_grouped_swiglu_quant'
ROLE = 'grouped_gate_up_activation_quant'
SOURCE = {
    'repository': 'https://gitcode.com/cann/ops-transformer',
    'revision': 'a3925fd49cd256ad478d2faf983bf2961b8ae2c8',
    'kernel': 'gmm/common/cgmct/kernel/kernel_gmm_swiglu_mxquant.h',
    'epilogue': 'gmm/common/cgmct/epilogue/block_epilogue_swiglu_mx_quant.h',
    'matrix_api': 'gmm/common/cgmct/block/block_quant_with_tile_mmad_multi_block.h',
    'sha256': {'kernel':'a5e7f842809cbc3d526ed68ab06ad83ffd4508ee13e48326684f03f19b9d1815',
               'epilogue':'50d67ce6942a43fa37f40c9c47f28c1df7276d96210fd39fe11fd0c4db3b14f5',
               'matrix_api':'f5acb01f3f81189c90b40e640f55ebe894a87983911f5a2661f61b70632e16d1'},
    'domain': 'CGMCT MX E4M3/NZ, AIC-to-AIV FP32, no bias, nontransposed A/B',
    'capture_binary_identity': 'not_established',
}


@dataclass(frozen=True)
class Config:
    rows: tuple
    width: int
    k: int
    l1_k: int
    compact: bool = True


def owner_tiles(rows, width, tile, cores):
    """The fused caller uses a fixed base M and rolling ASWT, no tail split."""
    owners, cursor = [[] for _ in range(cores)], 0
    for bank, rows_in_bank in enumerate(rows):
        if not rows_in_bank:
            continue
        nm, nn = ceil(rows_in_bank/tile.m), ceil(width/tile.n)
        window = min(ASWT_M_WINDOW_TILES, nm)
        last = nm//window-1
        for wi in range(last+1):
            for ni in range(nn):
                ni = nn-1-ni if wi % 2 else ni
                for mi in range(wi*window, nm if wi == last else (wi+1)*window):
                    owners[cursor % cores].append((bank, min(tile.m, rows_in_bank-mi*tile.m),
                        min(tile.n, width-ni*tile.n), mi*tile.m, ni*tile.n))
                    cursor += 1
    return tuple(tuple(items) for items in owners)


def vector_work(rows, width):
    """Source scalar lane inventory; register ports/issue cycles are not inferred."""
    valid = rows*width
    lanes = rows * align(width, OUTPUT_N_ALIGNMENT)
    groups = lanes // MX_SCALE_GROUP
    # SwiGLU: neg, exp, add, div, mul, BF16 cast. MX: exponent AND,
    # paired/reduced max (2*lanes-groups), 13 scale expressions/group;
    # conversion multiply/casts/pack-adds follows the unmasked 256-lane loop.
    quant_lanes = align(lanes, MX_QUANT_VECTOR_LANES)
    operations = (SWIGLU_OPS_PER_OUTPUT * valid + 2 * lanes - groups
                  + MX_SCALE_OPS_PER_GROUP * groups + MX_QUANT_OPS_PER_LANE * quant_lanes)
    writes = rows * (width + 2 * ceil(width / OUTPUT_N_ALIGNMENT))
    return Work(resources={'vector': operations}), Work(resources={'hbm': writes, 'mte3': writes})


def matrix_work(
    m, n, k, tile, *, subtile_m=CUBE_MN_FRACTAL, subtile_n=CUBE_MN_FRACTAL, subtile_k=MX_SCALE_GROUP_PAIR,
):
    total = Work(resources={'fixpipe': FP32_BYTES * align(m, 2) * n})
    for start in range(0,k,tile.l1_k):
        load, steps = panel_work(
            m, n, min(tile.l1_k, k - start), tile.k,
            subtile_m=subtile_m, subtile_n=subtile_n, subtile_k=subtile_k,
        )
        total += load
        for operand, compute in steps:
            total += operand+compute
    return total


def build(op, geometry):
    raw = dict(op.metadata)['mxfp8_swiglu_config']
    cfg = Config(tuple(raw['rows']), raw['width'],raw['k'],raw['l1_k'],raw.get('compact',True))
    if (not cfg.rows or any(type(x) is not int or x < 0 for x in cfg.rows)
            or not sum(cfg.rows) or cfg.width < OUTPUT_N_ALIGNMENT
            or cfg.width % OUTPUT_N_ALIGNMENT or cfg.k % MX_SCALE_GROUP_PAIR
            or cfg.l1_k < L1_K_GRANULE or cfg.l1_k % L1_K_GRANULE):
        raise ModelingError('mxfp8_swiglu_requires_integer_rows_N64_K64_declared_L1K128')
    cores = geometry.compute_units
    for role in ('mte1','mte2_aic','fixpipe','vector','mte3'):
        expected = cores*(2 if role in {'vector','mte3'} else 1)
        if geometry.resource_units.get(role) != expected:
            raise ModelingError('mxfp8_swiglu_requires_paired_AIC_AIV_pipes:'+role)
    bm = align(min(sum(cfg.rows), FUSED_M_TILE_ROWS), CUBE_MN_FRACTAL)
    bn = align(min(2 * cfg.width, N_TILE_COLUMNS), N_TILE_ALIGNMENT)
    bk = FUSED_K_TILE_DEPTH
    l0c_slots = 2 if 2 * bm * bn * FP32_BYTES <= geometry.buffers['l0c'] else 1
    tile = Mapping(bm, bn, bk, min(cfg.l1_k, align(cfg.k, bk)), l0c_slots)
    # Two 64x256 FP32 inputs + FP8 output/scale + BF16 SwiGLU + two
    # uint16 exponent/scale temporaries + per-row 32-byte scale layout.
    ub = (2 * UB_EPILOGUE_TILE_ELEMENTS * FP32_BYTES
          + UB_EPILOGUE_TILE_ELEMENTS + UB_EPILOGUE_SCALE_ELEMENTS
          + UB_EPILOGUE_TILE_ELEMENTS * 2 + 2 * UB_EPILOGUE_SCALE_ELEMENTS * 2
          + (bm // 2) * UB_SCALE_ROW_BYTES)
    buffers = {**tile.buffers,'ub':ub}
    for pool,size in buffers.items():
        if (size > geometry.buffers.get(pool,0)
                or geometry.buffer_units.get(pool) != cores*(2 if pool == 'ub' else 1)):
            raise ModelingError('mxfp8_swiglu_buffer_capacity_or_owners:'+pool)
    owners=owner_tiles(cfg.rows,cfg.width,tile,cores)
    subtile_m, subtile_n, subtile_k = fp8_subtile_dims(geometry)
    # Each AIC and its two AIVs executes the bank loop and reads int64 group_list.
    scalar=Work(resources={'hbm':len(cfg.rows)*GROUP_LIST_ENTRY_BYTES*GROUP_LIST_READER_COUNT})
    total=scalar.scaled(cores)
    for (m,n),count in Counter((item[1],item[2]) for jobs in owners for item in jobs).items():
        work=matrix_work(
            m, n, cfg.k, tile,
            subtile_m=subtile_m, subtile_n=subtile_n, subtile_k=subtile_k,
        ).scaled(2)
        for rows in ((m+1)//2,m//2):
            if rows:
                vector,write=vector_work(rows,n);work += vector+write
        total += work.scaled(count)

    def lower(ctx):
        active=sum(bool(items) for items in owners)
        def owner(owner_id,items):
            def stage(name,work,*,aiv=None,**kwargs):
                roles=set(work.resources)-{'hbm'}|({'cube'} if work.matrix else set())
                placement=ctx.owned(owner_id,cores,roles)
                if aiv is not None:
                    for role in roles & {'vector','mte3'}:
                        placement[ctx.resource_names[role]]=(aiv,)
                return Stage(name,ctx.bind(work),placement=placement,**kwargs)
            def matrix(m,n):
                count,tail=divmod(cfg.k,tile.l1_k)
                def parts(kd):
                    load,steps=panel_work(
                        m, n, kd, tile.k,
                        subtile_m=subtile_m, subtile_n=subtile_n, subtile_k=subtile_k,
                    )
                    return (stage('load',load),),tuple((stage('operand',a),stage('cube',b,after=('operand',))) for a,b in steps)
                full=(parts(tile.l1_k),) if count else ()
                last=(parts(tail),) if tail else ()
                if cfg.compact:
                    program=compact_refill(ctx,full,count,last,shared_clients={ctx.resource_names['hbm']:active})
                else:
                    def panel(i):
                        loads,steps=parts(tail if tail and i == count else tile.l1_k)
                        return loads[0],iter((pair,index+1 == len(steps)) for index,pair in enumerate(steps)),()
                    program=RefillPipeline(count+bool(tail),2,2,panel)
                return KernelProgram((Stage('K',program=program),
                    stage('fp32_to_ub',Work(resources={'fixpipe':FP32_BYTES*align(m,2)*n}),after=('K',))))
            def output(index):
                _,m,n,_,_=items[index]
                vec=[]
                for part,rows in enumerate(((m+1)//2,m//2)):
                    if rows:
                        work,write=vector_work(rows,n)
                        vec.append(KernelProgram((stage('swiglu_mx',work,aiv=2*owner_id+part),
                            stage('output',write,aiv=2*owner_id+part,after=('swiglu_mx',)))))
                return (Stage('left',program=matrix(m,n)),
                        Stage('right',after=('left',),program=matrix(m,n)),
                        Stage('epilogue',after=('right',),program=ParallelProgram(tuple(vec))))
            allocations=tuple(ctx.allocate(f'owner{owner_id}:{pool}',pool,size,
                (2*owner_id,2*owner_id+1) if pool=='ub' else (owner_id,))
                for pool,size in buffers.items()) if items else ()
            return KernelProgram((stage('metadata',scalar,acquire=allocations),
                Stage('outputs',after=('metadata',),program=PipelineProgram(len(items),1,output)),
                Stage('release',after=('outputs',),free=allocations)))
        return ParallelProgram(tuple(owner(i,items) for i,items in enumerate(owners)))
    return OperatorPlan(total,lower,{'implementation':PROFILE,'source':SOURCE,
        'logical_flops': 4 * sum(cfg.rows) * cfg.width * cfg.k,
        'issued_cube_flops': total.matrix.get('fp8_e4m3', 0),
        'source_execution_domain':'cube_vector','source_output_tiles':sum(map(len,owners)),
        'active_aic_owners':sum(bool(items) for items in owners),'buffers_per_owner':buffers,
        'matrix_base_tile':(bm,bn,bk),'l1_k':tile.l1_k,
        'intermediate':'two_FP32_UB_tensors; no_HBM_workspace',
        'tiling_basis':'source_base_M128_cap/N256/K128; explicit_L1_K',
        'limitations':['capture_binary_and_host_L1_K_not_established',
                      'matrix_API_K_refill_uses_shared_MX_NZ_source_abstraction',
                      'compact_K_interior_is_fluid_contention_approximation',
                      'cross_output_tiles_serial; PIPE_FIX_wait_broadened_to_whole_next_tile',
                      'scalar_group_list_latency_and_cross_core_flag_latency_unmodeled',
                      'vector_lane_inventory_not_register_issue_model']})
