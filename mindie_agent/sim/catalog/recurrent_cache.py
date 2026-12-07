# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recurrent cache dtypes and GDN prefill checkpoint workspace geometry."""
from __future__ import annotations

from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError, _normalize_dtype
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec


def _cache_dtype(requested: str, default: str) -> str:
    requested = requested.strip().lower()
    if requested in {"", "auto"}:
        return default
    dtype = _normalize_dtype(requested, "invalid_mamba_cache_dtype")
    dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype, dtype)
    if dtype not in {"bf16", "fp16", "fp32"}:
        raise ModelingError(f"invalid_mamba_cache_dtype:{requested}")
    return dtype


def resolve_recurrent_dtypes(
    plan: Slot[LayerPlan], *, mamba_cache_dtype: str, mamba_ssm_cache_dtype: str,
) -> tuple[str, str]:
    """Resolve the SSM and convolution representations independently."""
    conv = _cache_dtype(mamba_cache_dtype, plan.value.conv_state_dtype if plan.present else "bf16")
    default_ssm = plan.value.recurrent_state_dtype if plan.present else "fp32"
    ssm = _cache_dtype(mamba_ssm_cache_dtype, _cache_dtype(mamba_cache_dtype, default_ssm))
    return ssm, conv


def gdn_checkpoint_eligible(
    plan: LayerPlan, *, model_dtype: str, mamba_cache_mode: str, parallel: ParallelSpec,
    use_ubatching: bool, has_kv_transfer: bool, legacy_eagle_block_drop: bool,
) -> bool:
    return (
        plan.attention == "gdn"
        and model_dtype == "bf16"
        and mamba_cache_mode == "align"
        and parallel.pcp == 1
        and not (use_ubatching or has_kv_transfer or legacy_eagle_block_drop)
        and (plan.linear_key_head_dim or plan.linear_head_dim) == plan.linear_head_dim == 128
    )


def gdn_workspace_shape(plan: LayerPlan, parallel: ParallelSpec, max_num_seqs: int) -> tuple[int, int, int, int]:
    heads = plan.linear_value_heads or plan.linear_heads
    if heads <= 0 or heads % parallel.tp or max_num_seqs <= 0:
        raise ModelingError(f"invalid_gdn_checkpoint_workspace:{max_num_seqs}:{heads}:{parallel.tp}")
    return max_num_seqs, heads // parallel.tp, plan.linear_head_dim, plan.linear_key_head_dim or plan.linear_head_dim
