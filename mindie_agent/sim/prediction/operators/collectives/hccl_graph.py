# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit native or analytic expansion on the ordinary collective caller DAG.

[Role] Compose declared local phases and physical peer transport on one Engine.
[Invariants] Each original collective is one invocation, never one per phase.
  Local HBM and link traffic have different owners; both are counted once.
  Selecting a source template is explicit, not inferred from a model or SKU.
  Analytic compositions carry distinct coverage and never native identity.
[Timeouts & Locks] O(operators * ranks squared) metadata, no I/O or locks.
[Side-Effect Policy] Returns new ops/recipes without changing caller declarations.
"""
from dataclasses import replace
import math
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from .hccl_contracts import select
from mindie_agent.sim.prediction.operators.collectives import hccl_aicpu, hccl_aiv, hccl_aiv_gather, hccl_ccu, hccl_ccu_two_die, hccl_analytic_hierarchy
from mindie_agent.sim.prediction.collectives import PairwiseCollective
from mindie_agent.sim.prediction.collectives.transport import DEFAULT_MAX_PHYSICAL_CHUNKS, chunk_count
from mindie_agent.sim.prediction.mechanism import PlannedRecipe, Work
from mindie_agent.sim.prediction.topology import TransportOptions
from .hccl_signals import RemoteNotify, RECIPE as SIGNAL

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="hicann/hccl",
        revision="c2d6790464654ccf58aca39448de4b65fdc7b184",
        relative_path="src/ops/op_common/selector/selector_engine.cc",
        source_sha256="ce4cf99321229acfe759eebfd12c591d2ab87203e5c78ff6c7bfe8f73f2de2a9",
    ),
    SourceRef(
        repository="hicann/hccl",
        revision="c2d6790464654ccf58aca39448de4b65fdc7b184",
        relative_path="src/ops/op_common/op_common.cc",
        source_sha256="09adbab9512711e0e7882b098b60b6f3c6a1c3be30da835868427248bc8e354a",
    ),
)

NETWORK = 'hccl_source_peer_exchange'
# HCCL reduction op dtype eligibility (op_common.cc CheckDataType: no FP8/sub-byte/uint8/bool SUM).
_HCCL_REDUCE_SUPPORTED_DTYPES = frozenset({
    'int8', 'int16', 'int32', 'int64',
    'fp16', 'float16', 'bf16', 'bfloat16', 'fp32', 'float32',
})


def _exact_dtype_bytes(dtype_name: str) -> int:
    width = float(dtype_bytes(dtype_name))
    if not width.is_integer() or width <= 0:
        raise ModelingError(f'hccl_caller_requires_integer_dtype_bytes:{dtype_name}')
    return int(width)


class SourceMeshPeers(PairwiseCollective):
    algorithm = 'direct_peer'

    def plan_options(self, op):
        selection = dict(op.metadata)['hccl_selection']
        meta = dict(op.metadata)
        result = {'max_inflight_per_rank': selection['ranks'] - 1}
        # max_loop_bytes is a loop-capacity bound, not a per-peer message
        # chunk.  Chunk/credit fields are only used when the native caller
        # declares them explicitly; absent values stay unknowns.
        for source, target in (
            ('transport_chunk_bytes', 'chunk_bytes'),
            ('transport_hop_startup_us', 'hop_startup_us'),
            ('transport_receive_capacity_bytes_per_peer',
             'receive_capacity_bytes_per_peer'),
            ('transport_rail_id', 'rail_id'),
        ):
            if meta.get(source) is not None:
                result[target] = meta[source]
        if 'transport_max_physical_chunks' in meta:
            result['max_physical_chunks'] = meta['transport_max_physical_chunks']
        return result

    def resolve_transport(self, op):
        return TransportOptions.from_mapping(self.plan_options(op))

    def accounting_description(self, accounting):
        result = accounting.to_dict()
        serial = result.pop('setup_ms')
        return {**result, 'setup_ms': 0.0, 'unused_serial_round_estimate_ms': serial,
                'latency_model': (
                    'source_peer_channels; optional_declared_chunk_pipeline'),
                'unknowns': {
                    'receive_capacity_bytes_per_peer': (
                        'declared_only_when_explicit_on_the_network_call'),
                    'protocol_startup_us': (
                        'declared_only_when_explicit_on_the_network_call'),
                }}


def recipes(kernels):
    if not kernels.get('hccl') and not kernels.get('analytic_hierarchy'):
        return {}
    return {hccl_aicpu.RECIPE: PlannedRecipe(hccl_aicpu.build),
            hccl_aiv.RECIPE: PlannedRecipe(hccl_aiv.build),
            hccl_aiv_gather.RECIPE: PlannedRecipe(hccl_aiv_gather.build),
            hccl_ccu.RECIPE: PlannedRecipe(hccl_ccu.build),
            hccl_ccu_two_die.RECIPE: PlannedRecipe(hccl_ccu_two_die.build),
            hccl_analytic_hierarchy.RECIPE: PlannedRecipe(hccl_analytic_hierarchy.build),
            NETWORK: SourceMeshPeers(path_model='store_forward'), SIGNAL: RemoteNotify()}


def lower(ops, runtime, source_dtype):
    """[Cohesive-Pipeline] Lower one HCCL collective op into its physical phase DAG."""
    bindings = runtime.kernels.get('hccl',{})
    analytic = runtime.kernels.get('analytic_hierarchy', {})
    observed_any = any(dict(op.metadata).get('hccl_observed_call') for op in ops)
    if not bindings and not analytic and not observed_any:
        return ops
    if set(bindings)-{'allreduce','allgather','reduce_scatter'}:
        raise ModelingError('hccl_caller_supports_allreduce_allgather_reduce_scatter')
    if set(analytic) - {'allreduce'}:
        raise ModelingError('analytic_hierarchy_caller_supports_allreduce')
    result = []
    for original in ops:
        meta = dict(original.metadata)
        # A signed observed HCCL packet supplies the API/tensor/raw identity and
        # native observed name, but not a source-selected detailed variant.  It
        # stays a boundary-only call: the detailed phase/template decomposition
        # is left explicitly unpaired and no observed duration enters work.
        observed = meta.get('hccl_observed_call')
        if isinstance(observed, dict):
            from mindie_agent.sim.prediction.native_binding import declare_native_call
            result.append(declare_native_call(original, **observed))
            continue
        axis = meta.get('group_axis','tp')
        raw = bindings.get(original.family)
        analytic_raw = analytic.get(original.family)
        source_selected = raw is not None and axis in raw.get('axes', ['tp'])
        is_analytic = analytic_raw is not None and axis in analytic_raw.get('axes', ['tp'])
        if source_selected and is_analytic:
            raise ModelingError('collective_cannot_select_both_native_and_analytic_hierarchy')
        if is_analytic:
            raw = analytic_raw
        if (not source_selected and not is_analytic or 'hccl_source_group' in meta
                or 'analytic_hierarchy_group' in meta):
            result.append(original)
            continue
        if original.source_boundary or meta.get('device_kernel_group'):
            raise ModelingError('hccl_cannot_replace_another_native_kernel_boundary')
        if axis not in {'tp','pcp','etp'}:
            raise ModelingError('hccl_source_caller_requires_uniform_intra_replica_group')
        parallel = runtime.parallel
        r = parallel.tp if axis == "tp" else parallel.pcp if axis == "pcp" else parallel.etp
        if r < 2:
            result.append(original)
            continue
        factors = {'allreduce':2*(r-1)/r,'allgather':r-1,'reduce_scatter':(r-1)/r}
        n = original.link_bytes / factors[original.family]
        if not math.isclose(n,round(n),rel_tol=0,abs_tol=1e-6):
            raise ModelingError('hccl_caller_requires_integer_input_payload')
        options = {k:v for k,v in raw.items() if k != 'axes'}
        effective_dtype = str(original.dtype or source_dtype or '').strip().lower()
        if (not is_analytic
                and original.family in {'allreduce', 'reduce_scatter'}
                and effective_dtype
                and effective_dtype not in _HCCL_REDUCE_SUPPORTED_DTYPES):
            raise ModelingError(
                f'hccl_reduction_dtype_unsupported:{original.family}:{effective_dtype}'
            )
        op_dtype_width = _exact_dtype_bytes(original.dtype) if original.dtype else None
        if 'dtype_bytes' in options:
            if op_dtype_width is not None and options['dtype_bytes'] != op_dtype_width:
                raise ModelingError(
                    f'hccl_dtype_bytes_mismatch:{original.dtype}({op_dtype_width})!={options["dtype_bytes"]}'
                )
        else:
            options['dtype_bytes'] = (
                op_dtype_width if op_dtype_width is not None else _exact_dtype_bytes(source_dtype)
            )
        selector = hccl_analytic_hierarchy.select if is_analytic else select
        selection = selector(options,collective=original.family,ranks=r,payload_bytes=round(n))
        modules = {'AIV': hccl_aiv, 'AICPU_TS': hccl_aicpu,
                   'CCU_MS': hccl_ccu, 'CCU_SCHED': hccl_ccu,
                   'ANALYTIC': hccl_analytic_hierarchy}
        if selection.expansion not in modules:
            raise ModelingError('hccl_source_expansion_not_implemented:' + selection.expansion)
        module = modules[selection.expansion]
        if selection.expansion == 'AIV' and selection.collective == 'allgather':
            module = hccl_aiv_gather
        if selection.template == hccl_ccu_two_die.TEMPLATE:
            module = hccl_ccu_two_die
        if selection.expansion == 'AIV' and selection.block_limit is None:
            raise ModelingError('hccl_aiv_caller_requires_explicit_block_limit')
        plan = (module.contract(selection,selection.block_limit)
                if selection.expansion == 'AIV' else module.contract(selection))
        group = original.op_id+('.analytic_hierarchy' if is_analytic else '.hccl')
        entry = group+'.entry'
        ids = {p.name:group+'.'+p.name for p in plan.phases}
        netids = {p.name:ids[p.name]+'.network' for p in plan.phases if p.exchange or p.signals}
        kernel = ('ANALYTIC_HIERARCHY_allreduce' if is_analytic else
                  f'HCCL_{selection.expansion}_{selection.collective}_{selection.template}')
        common = {**meta,('analytic_hierarchy_group' if is_analytic else 'hccl_source_group'):group,
                  'hccl_selection':selection.to_dict(),
                  'local_work_scope':'representative_rank0; transport_covers_full_group',
                  **({} if is_analytic else {'native_kind':kernel}), 'implementation':kernel,
                  'invocation_class':('analytic_collective' if is_analytic else
                                      'vector' if selection.expansion == 'AIV' else
                                      'ccu' if selection.expansion.startswith('CCU_') else 'aicpu'),
                  'coverage':('explicit_analytic_three_level_mesh_composition' if is_analytic else
                              'explicit_source_template_with_whole_phase_peer_barriers')}
        if selection.expansion == 'AIV' and selection.template == 'mesh_twoshot':
            # The pinned split puts extra elements in early consumer slices.
            # Rank zero has the largest local receive/reduce shard; transport
            # retains the exact unequal rows instead of repeating that shard.
            common['local_rank_model'] = 'rank0_largest_integer_shard'
        # Logical entry/exit share the original stream. Independent physical
        # phase streams allow source branches to overlap without host relaunch.
        def info(is_entry=False,is_exit=False):
            result = {'id':group,'entry':is_entry,'exit':is_exit,'kernel':kernel}
            if is_entry and selection.expansion == 'AIV':
                result['buffers'] = [{
                    'id': hccl_aiv.GROUP_BUFFER, 'pool': 'ub',
                    'bytes': hccl_aiv.UB_RESIDENCY,
                    'units': list(range(plan.thread_count)),
                }]
            return result
        def op(name,deps,metadata,**changes):
            return Work().apply(replace(original,op_id=name,deps=tuple(deps),
                metadata=tuple({**common,**metadata}.items()),**changes))
        result.append(op(entry,original.deps,{'device_kernel_group':info(True)},
                         family='hccl_boundary',recipe='hccl_entry',source_boundary=''))
        for phase in plan.phases:
            deps = tuple(x for parent in phase.after for x in
                         (ids[parent],*((netids[parent],) if parent in netids else ()))) or (entry,)
            # Local-only phases have no native peer direction.  Keep exchange
            # and signal directions from the source plan; never export the
            # dataclass default "send" for a copy/sync/reduce phase.
            native_direction = (phase.native_direction
                                if phase.exchange or phase.signals else "local")
            result.append(op(ids[phase.name],deps,{
                'device_kernel_group':info(),
                'hccl_phase':{'selection':selection.to_dict(),'rank':0,
                              'phase':phase.name,
                              'native_direction':native_direction,
                              **({'rail_id':phase.rail_id}
                                 if phase.rail_id is not None else {})},
                **({'invocation_class':'vector'} if selection.expansion == 'AIV' else {}),
            },family='hccl_local',recipe=module.RECIPE,source_boundary='kernel',
                stream=ids[phase.name]))
            if phase.exchange:
                network_meta = {**common,'device_kernel_group':info(),
                    'collective':'alltoallv','collective_id':netids[phase.name],
                    'steps':r-1,'peer_volume_basis':'group_mean',
                    'peer_traffic':{'kind':'matrix','payload_bytes':phase.exchange},
                    **({'transport_rail_id':phase.rail_id}
                       if phase.rail_id is not None else {})}
                is_aiv_ub_read = (
                    (module is hccl_aiv_gather
                     and (phase.name == 'gather' or phase.name.startswith('gather_copy_')))
                    or (module is hccl_aiv
                        and phase.name.startswith(('get_remote_lane_', 'gather_output_lane_')))
                )
                if is_aiv_ub_read and network_meta.get('transport_chunk_bytes') is None:
                    max_cell = max(max(row) for row in phase.exchange)
                    if max_cell > hccl_aiv.UB_BATCH:
                        network_meta['transport_chunk_bytes'] = hccl_aiv.UB_BATCH
                        needed = chunk_count(float(max_cell), hccl_aiv.UB_BATCH)
                        if ('transport_max_physical_chunks' not in network_meta
                                and needed > DEFAULT_MAX_PHYSICAL_CHUNKS):
                            network_meta['transport_max_physical_chunks'] = needed
                network_meta.pop('reverse_of_collective',None)
                wire = Work(resources={'link':sum(map(sum, phase.exchange))/r})
                result.append(wire.apply(replace(original,op_id=netids[phase.name],deps=deps,
                    family='alltoallv',recipe=NETWORK,source_boundary='',
                    stream=netids[phase.name],metadata=tuple(network_meta.items()))))
            elif phase.signals:
                signal_matrix = [[0] * r for _ in range(r)]
                for src, dst in phase.signals:
                    signal_matrix[src][dst] += selection.signal_bytes or 0
                signal_meta = {**common, 'device_kernel_group':info(),
                    'collective':'alltoallv', 'collective_id':netids[phase.name],
                    'steps':r-1, 'peer_volume_basis':'group_mean',
                    'peer_traffic':{'kind':'matrix','payload_bytes':signal_matrix},
                    'hccl_remote_signal':{
                        'endpoints':phase.signals, 'bytes':selection.signal_bytes,
                        'wire_coverage':('propagation_only_unknown_frame' if selection.signal_bytes is None
                                         else 'explicit_declared_signal_frame')},
                }
                signal_meta.pop('reverse_of_collective', None)
                wire = Work(resources={'link':sum(map(sum,signal_matrix))/r})
                result.append(wire.apply(replace(original, op_id=netids[phase.name], deps=deps,
                    family='hccl_signal', recipe=SIGNAL, source_boundary='',
                    stream=netids[phase.name], metadata=tuple(signal_meta.items()))))
        consumed = {p for phase in plan.phases for p in phase.after}
        tails = tuple(x for phase in plan.phases if phase.name not in consumed
                      for x in (ids[phase.name],*((netids[phase.name],) if phase.name in netids else ())))
        result.append(op(original.op_id,tails,{'device_kernel_group':info(False,True)},
                         family='hccl_boundary',recipe='hccl_exit',source_boundary=''))
    return result
