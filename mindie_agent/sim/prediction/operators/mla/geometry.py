# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MLA operand geometry and physical transfer contracts.

[Role] Bind the projected sequence and cache planes to exact MLA access and stage records.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Final, Literal

from mindie_agent.sim.ir import DieMicroarchSpec
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeName,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams
from mindie_agent.sim.ir.op_enums import AccessDirection, OperandName
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    MlaOperandPorts,
    OperandParts,
    contiguous_mla_traffic,
    mla_operand_port,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_host_v2 import (
    MlaMxCache,
    mla_precision,
)
from mindie_agent.sim.schema.common import dtype_bytes

_FP32_BYTES: Final = int(dtype_bytes("fp32"))


_SOFTMAX_OPS_PER_SCORE: Final = 5


@dataclass(frozen=True, slots=True)
class _Geometry:
    spec: AttentionKernelSpec
    mla: MlaParams
    sequences: tuple[tuple[int, int], ...]
    heads: int
    rank: int
    arch: DieMicroarchSpec
    operands: MlaOperandPorts
    mx: MlaMxCache | None

    @property
    def sector(self) -> int:
        return self.arch.l2_sector_bytes

    @property
    def query_bytes(self) -> int:
        return ceil(self.spec.query_tokens * self.heads * self.qk_width * dtype_bytes(self.spec.query_dtype))

    @property
    def qk_width(self) -> int:
        return (self.mla.kv_lora_rank if self.mla.absorbed else self.mla.qk_nope_head_dim) + self.mla.qk_rope_head_dim

    @property
    def value_width(self) -> int:
        return self.mla.kv_lora_rank if self.mla.absorbed else self.mla.v_head_dim

    def transfers(
        self, direction: Literal["read", "write"], parts: OperandParts, *,
        hit: bool = False, pipe: PipeName | None = None,
    ) -> tuple[DirectionalHbmAccess, ...]:
        return contiguous_mla_traffic(self.rank, direction, parts, self.sector,
                                      pipe or ("mte2_aiv" if direction == AccessDirection.READ.value else "mte3"), cached=hit)

    def stage(self, name: str, *, read: int = 0, write: int = 0,
              accesses: tuple[DirectionalHbmAccess, ...] = (),
              cube: int = 0, vector: int = 0, fixpipe: int = 0,
              precision: ComputePrecision = "bf16", latency_ms: float = 0) -> LeafStageSpec:
        accesses = (*self.transfers("read", ((read, EMPTY_SLOT),)), *accesses,
                    *self.transfers("write", ((write, EMPTY_SLOT),)))
        work = ResourceWorkTerms(
            aic_flops=((precision, cube),) if cube else (),
            aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
            fixpipe_bytes=fixpipe,
            hbm_read_bytes=sum(a.dram_service_bytes for a in accesses if a.direction == AccessDirection.READ.value),
            hbm_write_bytes=sum(a.dram_service_bytes for a in accesses if a.direction == AccessDirection.WRITE.value),
        )
        return LeafStageSpec(name, work, hbm_accesses=accesses, latency_ms=latency_ms)

    def kv_projection(self, name: str, rows: int, precision: ComputePrecision) -> LeafStageSpec:
        width = self.heads * (self.mla.qk_nope_head_dim + self.mla.v_head_dim)
        elem = dtype_bytes(precision)
        total = ceil((rows + width) * self.mla.kv_lora_rank * elem)
        weight = ceil(width * self.mla.kv_lora_rank * elem)
        weight_port = mla_operand_port(self.operands.inputs, "weight_kv_b", "kv_b_weight", "weight")
        cache = self.operands.cache_parts(total - weight, 0) if name == OperandName.KV_B_CURRENT.value else ((total - weight, EMPTY_SLOT),)
        return self.stage(name, accesses=self.transfers("read", (*cache, (weight, weight_port))),
                          write=ceil(rows * width * elem), cube=2 * rows * width * self.mla.kv_lora_rank,
                          fixpipe=4 * rows * width, precision=precision)

    def attention(self, name: str, pairs: int, keys: int, precision: ComputePrecision, *, partial: bool,
                  query_hit: bool = False, queries: int | None = None, history: bool = False) -> LeafStageSpec:
        spec = self.spec
        row_bytes = (self.mla.kv_lora_rank + self.mla.qk_rope_head_dim) * dtype_bytes(spec.kv_dtype)
        if not self.mla.absorbed:
            row_bytes = (self.heads * (self.mla.qk_nope_head_dim + self.mla.v_head_dim)
                         + self.mla.qk_rope_head_dim) * dtype_bytes(spec.query_dtype)
        queries = spec.query_tokens if queries is None else queries
        q_bytes = ceil(queries * self.heads * self.qk_width * dtype_bytes(spec.query_dtype))
        scores = pairs * self.heads
        out = queries * self.heads * self.value_width
        lse = queries * self.heads * _FP32_BYTES if partial or spec.return_lse else 0
        conversion = (keys * (self.mla.kv_lora_rank + self.mla.qk_rope_head_dim)
                      if self.mla.absorbed and mla_precision(spec.kv_dtype) != precision else 0)
        query = self.operands.query_parts(q_bytes, ceil(queries * self.heads * self.mla.qk_rope_head_dim
                                               * dtype_bytes(spec.query_dtype)))
        kv_bytes = ceil(keys * row_bytes)
        kv_rope = ceil(keys * self.mla.qk_rope_head_dim * dtype_bytes(
            spec.kv_dtype if self.mla.absorbed else spec.query_dtype))
        if self.mla.absorbed:
            cache = self.operands.cache_parts(kv_bytes, kv_rope)
        else:
            # KV-B's expanded NoPE and value planes live in workspace.
            rope_port = EMPTY_SLOT if history else mla_operand_port(self.operands.inputs, "key_rope", "k_rope", "k_pe", "kr_cache")
            cache = ((kv_bytes - kv_rope, EMPTY_SLOT), (kv_rope, rope_port))
        payload = ceil(out * dtype_bytes(spec.output_dtype))
        output = ((payload + lse, EMPTY_SLOT),) if partial else self.operands.output_parts(payload, lse)
        if self.mx and self.mla.absorbed:
            page = spec.paged.value.page_size if spec.paged.present else 0
            spans = tuple(
                (kv - live, live, 1) for q, kv in self.sequences if q
                if (live := min(kv, spec.window_size + q - 1) if spec.window_size else kv)
            )
            cache_reads = self.mx.reads(spans, self.rank, self.arch, page)
            conversion = self.mx.dequant_ops(keys)
        else:
            cache_reads = self.transfers("read", cache if query_hit else (*cache, *query))
        accesses = (*cache_reads, *(self.transfers("read", query) if self.mx and self.mla.absorbed and not query_hit else ()),
                    *(self.transfers("read", query, hit=True) if query_hit else ()),
                    *self.transfers("write", output))
        return self.stage(name, accesses=accesses,
                          cube=2 * scores * (self.qk_width + self.value_width),
                          vector=_SOFTMAX_OPS_PER_SCORE * scores + conversion, fixpipe=_FP32_BYTES * (scores + out), precision=precision)
