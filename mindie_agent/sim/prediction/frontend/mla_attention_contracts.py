# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare shared MLA caller constants and source citations."""
from __future__ import annotations

from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_CP = SourceRef('', '', 'vllm_ascend.attention.context_parallel.dsa_cp', '')


_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP = SourceRef('', '', 'vllm_ascend.attention.context_parallel.dsa_v41_cp', '')


_CALLER_ATTENTION_INDEXER_KPOOL = SourceRef('', '', 'vllm_ascend.attention.indexer_kpool', '')


DEFAULT_INTERLEAVE = 128


DEFAULT_BLOCK_SIZE = 128


DEFAULT_QUERY_TILE = 128


MAX_GENERIC_OWNERS = 32


ROPE_OPS = 6


RMSNORM_OPS_PER_ELEM = 5


SOFTMAX_VECTOR_OPS_PER_PAIR = 5


GATE_APPLY_OPS_PER_ELEMENT = 5


FP32_BYTES = int(dtype_bytes("fp32"))


_GROUP_QUANT_OPS_PER_ELEMENT = 4
