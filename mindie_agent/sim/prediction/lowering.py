# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Small graph construction helpers for semantic extensions.

[Role] Build typed operators with one common placement and quantization context.
[Invariants] Helpers preserve work, dependencies and units.
[Timeouts & Locks] Pure, bounded by the generated graph.
[Side-Effect Policy] Appends only to a caller-owned list.
"""
from functools import cached_property

from mindie_agent.sim.catalog.ops import gemm_op, vector_op, comm_op, cache_store_op
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.catalog.quant import projection_quant



class Builder:
    def __init__(self, prefix, plan, stage, views, model, mode):
        self.prefix, self.plan, self.model = prefix, plan, model
        self.common = dict(stage=stage, layer=plan.index,
                           requests=tuple(v.request_id for v in views), phase=mode)
        self.ops = []

    @cached_property
    def quant(self):
        # Vector-only callback builders have no model matrix representation.
        # Resolve per-layer projection precision only when a matrix needs it.
        return projection_quant(self.model.quant, self.plan)

    def add(self, op):
        self.ops.append(op)
        return op.op_id

    def matrix(self, name, deps, m, n, k, category="mla", **kwargs):
        return self.add(gemm_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), m=m, n=n, k=k,
            quant=self.quant, category=category, recipe=name,
            family=kwargs.pop("family", "gemm"), **self.common, **kwargs,
        ))

    def vector(self, name, deps, elements, operations, **kwargs):
        return self.add(vector_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), elements=elements,
            ops_per_element=operations, dtype=kwargs.pop("dtype", self.model.activation_dtype),
            recipe=name, family=kwargs.pop("family", "elementwise"), **self.common, **kwargs,
        ))

    def store(self, name, deps, rows, row_bytes, dtype):
        return self.add(cache_store_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), rows=rows,
            row_bytes=row_bytes, dtype=dtype, kind=name, recipe=name, **self.common,
        ))

    def communicate(self, name, deps, volume, family, axis="tp", *, dtype=None, shape=None, **metadata):
        from dataclasses import replace
        op = comm_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), link_bytes=volume,
            family=family, recipe=name, shape=(tuple(shape) if shape is not None else (volume,)),
            metadata=tuple(sorted({"group_axis": axis, **metadata}.items())), **self.common,
        )
        return self.add(replace(op, dtype=str(dtype or self.model.activation_dtype)))

    def work(self, name, deps, shape, *, flops=0, matrix_flops=(), vector=0,
             read=0, write=0, hbm_read=None, family="attention", dtype=None,
             recipe=None, metadata=()):
        # ``read`` is the operand-fetch service (MTE2).  ``hbm_read`` overrides
        # the external HBM component when one physical working set feeds many
        # private tile refills; it never changes the fetch service or output.
        hbm = read if hbm_read is None else hbm_read
        return self.add(OpSpec(
            op_id=self.prefix + "." + name, deps=tuple(deps), recipe=recipe or name, family=family,
            semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
            flops=flops, matrix_flops=tuple(matrix_flops), vector_ops=vector,
            hbm_bytes=hbm + write,
            mte2_bytes=read, mte3_bytes=write, dtype=dtype or self.model.compute_dtype,
            metadata=tuple(metadata), **self.common,
        ))
