# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Partitioned accumulator publication and vector output on existing resources.

[Role] Compose a declared matrix-to-vector handoff, scale reads and final stores.
[Invariants] Padded publication bytes are distinct from useful output bytes.
  Empty vector partitions consume no service. Each active partition owns its
  buffer and copy/vector pipes; a sibling cannot lend its idle throughput.
[Timeouts & Locks] O(partitions * output_slots) live state, no I/O or locks.
[Side-Effect Policy] Builds programs for the caller's ordinary causal Engine.
"""
from dataclasses import dataclass
import math
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.prediction.mechanism import Work
from mindie_agent.sim.prediction.ownership import read_role
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, PipelineProgram, Stage

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_OPS_TRANSFORMER_REV = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        "cann/ops-transformer", _OPS_TRANSFORMER_REV,
        "gmm/grouped_matmul/op_kernel/grouped_matmul_kernel.h",
        "b5d4e80ce395887f5d95db83e5f36b6f13edf170208c9a7cf0f927858b0c1025",
    ),
)

FP32_BYTES = 4

DEFAULT_OUTPUT_CHUNKS = 4
DEFAULT_OUTPUT_BUFFER_ALIGNMENT = 32


def align(value, granule):
    return math.ceil(value / granule) * granule


def _output_element_bytes(op, total_rows: int, n: int) -> float:
    """Resolve output element width without silently truncating non-BF16 outputs."""
    metadata = dict(op.metadata)
    output_format = metadata.get("output_format")
    if output_format:
        return float(dtype_bytes(output_format))
    abi = getattr(op, "precision_abi", None)
    abi_output = getattr(abi, "output_dtype", "") if abi is not None else ""
    if abi_output:
        return float(dtype_bytes(abi_output))
    if getattr(op, "mte3_bytes", 0) > 0 and total_rows > 0 and n > 0:
        return float(op.mte3_bytes) / float(total_rows * n)
    if getattr(op, "dtype", ""):
        return float(dtype_bytes(op.dtype))
    return float(dtype_bytes("bf16"))


@dataclass(frozen=True)
class PartitionedMatrixOutput:
    """A declared physical path, independent of any matrix dispatch selector."""

    transfer_role: str
    partitions: int
    publication_row_alignment: int
    column_alignment: int
    accumulator_width: int = FP32_BYTES
    output_chunks: int = DEFAULT_OUTPUT_CHUNKS
    output_slots: int = 2
    buffer_alignment: int = DEFAULT_OUTPUT_BUFFER_ALIGNMENT
    pool: str = "ub"

    def _require_l0c_to_ub(self, context):
        """Reject direct L0C->UB Fixpipe publication on hardware lacking that datapath."""
        if context.physical_role(self.transfer_role) != "fixpipe" or self.pool != "ub":
            return
        datapath = getattr(context, "datapath", None)
        if datapath is not None:
            if not bool(getattr(datapath, "has_l0c_to_ub", False)):
                raise ModelingError("matrix_output_l0c_to_ub_unsupported")
            return
        arch = getattr(context, "compute_arch", None)
        if arch is not None:
            paths = getattr(arch, "paths", ()) or ()
            if paths and not any(
                getattr(path, "source", "") == "l0c" and getattr(path, "target", "") == "ub"
                for path in paths
            ):
                raise ModelingError("matrix_output_l0c_to_ub_unsupported")

    def allocations(self, context, core, buffer_shape, epilogue):
        """Keep declared per-owner buffers resident across the whole invocation."""
        if min(self.partitions, self.publication_row_alignment, self.column_alignment,
               self.accumulator_width, self.output_chunks, self.output_slots,
               self.buffer_alignment) < 1:
            raise ModelingError("matrix_output_geometry_must_be_positive")
        self._require_l0c_to_ub(context)
        if self.pool not in context.pool_names:
            raise ModelingError(f"matrix_output_pool_required:{self.pool}")
        total_rows, n, _ = context.op.local_shape[-3:]
        groups = int(dict(context.op.metadata).get("matrix_groups", 1))
        owners = context.core_count * self.partitions
        if context.resource_units.get("vector", context.core_count) != owners:
            raise ModelingError("matrix_output_vector_partition_topology_mismatch")
        if context.pool_units.get(self.pool, context.core_count) != owners:
            raise ModelingError("matrix_output_buffer_partition_topology_mismatch")
        role = read_role(context.resource_names, aiv=0)
        for required in (role, "mte3", context.physical_role(self.transfer_role)):
            if required not in context.resource_names:
                raise ModelingError(f"matrix_output_resource_required:{required}")
        width = _output_element_bytes(context.op, total_rows, n)
        resident_rows = math.ceil(buffer_shape[0] / self.partitions)
        resident_columns = align(buffer_shape[1], self.column_alignment)
        row_scale_width = epilogue.row_scale_bytes / total_rows
        column_scale_width = epilogue.column_scale_bytes / (groups * n)
        resident = (resident_rows * resident_columns * self.accumulator_width
                    + buffer_shape[1] * column_scale_width
                    + align(resident_rows * row_scale_width, self.buffer_alignment)
                    + self.output_slots * math.ceil(resident_rows / self.output_chunks)
                    * buffer_shape[1] * width)
        return tuple(context.allocate(
            f"partition{partition}", self.pool, resident,
            (core * self.partitions + partition,))
            for partition in range(self.partitions))

    def lower(self, context, *, core, rows, columns, buffer_shape, epilogue,
              reuse_inputs, reuse_weights):
        self._require_l0c_to_ub(context)
        total_rows, n, _ = context.op.local_shape[-3:]
        groups = int(dict(context.op.metadata).get("matrix_groups", 1))
        owners = context.core_count * self.partitions
        role = read_role(context.resource_names, aiv=0)
        width = _output_element_bytes(context.op, total_rows, n)
        per_partition = math.ceil(rows / self.partitions)
        row_scale_width = epilogue.row_scale_bytes / total_rows
        column_scale_width = epilogue.column_scale_bytes / (groups * n)
        programs = []
        for partition in range(self.partitions):
            owner = core * self.partitions + partition
            part_rows = max(0, min(per_partition, rows - partition * per_partition))
            if not part_rows:
                continue
            placement = context.owned(owner, owners, ("vector", role, "mte3"))
            row_copy = part_rows * row_scale_width
            column_copy = columns * column_scale_width
            fraction = part_rows * columns / (total_rows * n)
            scale_hbm = (
                epilogue.row_scale_bytes * fraction if reuse_inputs else row_copy
            ) + (
                epilogue.column_scale_bytes * fraction if reuse_weights else column_copy
            )
            chunk_count = min(self.output_chunks, part_rows)
            chunk_rows = math.ceil(part_rows / chunk_count)
            chunk_count = math.ceil(part_rows / chunk_rows)

            def chunk(index, *, part_rows=part_rows, chunk_rows=chunk_rows,
                      placement=placement):
                height = min(chunk_rows, part_rows - index * chunk_rows)
                output = height * columns * width
                return (
                    Stage("vector", context.bind(Work(resources={
                        "vector": epilogue.operations_per_output * height * columns})),
                          placement=placement),
                    Stage("store", context.bind(Work(resources={
                        "hbm": output, "mte3": output})), after=("vector",),
                          placement=placement),
                )

            programs.append(KernelProgram((
                Stage("scales", context.bind(Work(resources={
                    role: row_copy + column_copy, "hbm": scale_hbm})),
                      placement=placement),
                Stage("output", after=("scales",),
                      program=PipelineProgram(chunk_count, self.output_slots, chunk)),
            )))
        published = (align(rows, self.publication_row_alignment)
                     * columns * self.accumulator_width)
        return KernelProgram((
            Stage("publish", context.bind(Work(resources={self.transfer_role: published})),
                  placement=context.owned(core, context.core_count, (self.transfer_role,))),
            Stage("partitions", after=("publish",), program=ParallelProgram(tuple(programs))),
        ))
