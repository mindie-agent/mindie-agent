# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve logical attention caller policies and host tiling identities."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.hardware import Hardware

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

    from .software_bindings import Selection

ARCH22 = "npu_arch_2201"
ARCH35 = "npu_arch_3510"
FIA_MIN_HEAD_DIM = 1
FIA_MAX_HEAD_DIM = 512
FIA_SUPPORTED_DTYPES = frozenset({"bf16", "fp16"})
FIA_WIDTH_BUCKETS = (64, 128, 192, 256, 512)


def normalize_fia_dtype(dtype: str) -> str:
    """Normalize a BF16/FP16 dtype alias for FIA host dispatch checks."""
    norm = str(dtype or "").strip().lower()
    match norm:
        case "bfloat16":
            return "bf16"
        case "float16":
            return "fp16"
        case _:
            return norm


def fia_host_tiling_key(
    arch_id: str,
    head_dim: int,
    v_head_dim: int,
    dtype: str,
    *,
    phase: str = "prefill",
    causal: bool = True,
) -> str | None:
    """Gate ``(width, dtype)`` on CANN FIA host dispatch and return its tiling key."""
    if arch_id not in {ARCH22, ARCH35}:
        return None
    norm_dtype = normalize_fia_dtype(dtype)
    if norm_dtype not in FIA_SUPPORTED_DTYPES:
        return None
    if (type(head_dim) is not int or type(v_head_dim) is not int
            or head_dim < FIA_MIN_HEAD_DIM or head_dim > FIA_MAX_HEAD_DIM
            or v_head_dim < FIA_MIN_HEAD_DIM or v_head_dim > FIA_MAX_HEAD_DIM):
        return None
    arch_tag = "arch22_fia" if arch_id == ARCH22 else "arch35_fia"
    phase_tag = "dec" if phase == "decode" else "pref"
    mask_tag = "causal" if causal else "full"
    k_bucket = next((f"d{lim}" for lim in FIA_WIDTH_BUCKETS if head_dim <= lim), f"d{head_dim}")
    v_bucket = next((f"d{lim}" for lim in FIA_WIDTH_BUCKETS if v_head_dim <= lim), f"d{v_head_dim}")
    return f"{arch_tag}_{phase_tag}_{mask_tag}_{k_bucket}_{v_bucket}_{norm_dtype}"


GBSA_METADATA_REUSE_ARCHS = frozenset({"A3", "A5", "DAV_3510", "NPU_ARCH_3510"})


def supports_gbsa_metadata_reuse(runtime: Software | None, machine: Hardware | None) -> bool:
    """Upstream ``hardware_profile.py:370,394,487``: A3 and A5 support reuse; A2 does not."""
    for candidate in (
        machine.arch_family if machine is not None else "",
        runtime.stack_context.target_arch if runtime is not None else "",
    ):
        text = str(candidate or "").strip().upper()
        if not text:
            continue
        if "A2" in text:
            return False
        return text in GBSA_METADATA_REUSE_ARCHS or any(tok in text for tok in ("A3", "A5", "3510", "950"))
    return False


def _machine_fia_arch_id(machine: Hardware | None) -> str:
    """Return canonical FIA arch id (ARCH22 or ARCH35) if all dies support FIA."""
    if machine is None:
        return ""

    dies = tuple(machine.dies or ())
    if not dies:
        return ""
    arch_family = str(machine.arch_family or "").strip().upper()
    resolved: set[str] = set()
    for die in dies:
        rates = dict(die.rates or ())
        if not (rates.keys() >= FIA_REQUIRED_COPY_PIPES):
            return ""
        ca = die.compute_arch
        preset = ca.preset.strip() if ca is not None else ""
        if preset in {ARCH35, "DAV_3510"}:
            aid = ARCH35
        elif preset in {ARCH22, "DAV_2201"}:
            aid = ARCH22
        elif arch_family == "A5":
            aid = ARCH35
        elif arch_family in {"A2", "A3"}:
            aid = ARCH22
        else:
            return ""
        paths = ca.paths if ca is not None else ()
        if paths:
            route_pairs = {(path.source, path.target) for path in paths}
            req_routes = ARCH22_FIA_ROUTES if aid == ARCH22 else ARCH35_FIA_ROUTES
            if not (req_routes <= route_pairs):
                return ""
        resolved.add(aid)
    return next(iter(resolved)) if len(resolved) == 1 else ""


def _dense_fia_prefill_tiling_key_logical(
    node: LogicalOpNode, views: Sequence[RequestView], *, mode: str, selected: Selection | None,
    user_pinned_attn: bool, eff_topk: int, eff_window: int, dense_win: int, eff_cp: int,
    width: int, v_width: int, model: ModelSpec | None, quant: QuantSpec | None,
    cacheless: bool, plan: LayerPlan, machine: Hardware | None,
    prefix_rebound: bool = False, has_explicit_prefill_recipe: bool = False,
) -> tuple[str, str] | None:
    """Return ``(tiling_key, norm_dtype)`` if ``node`` qualifies for dense FIA prefill (0 .recipe)."""
    if (
        mode != "prefill" or selected or user_pinned_attn
        or prefix_rebound or has_explicit_prefill_recipe
        or node.execution.lowering.native_kind.present
        or node.execution.attention.attention_contract.present
        or eff_topk > 0 or eff_window > 0 or dense_win > 0 or eff_cp != 1
    ):
        return None
    non_pad = tuple(v for v in views if not v.padding)
    if not non_pad or any(str(v.phase) != "prefill" for v in non_pad):
        return None
    arch_id = _machine_fia_arch_id(machine)
    if not arch_id:
        return None
    act_dtype = normalize_fia_dtype(model.activation_dtype if model is not None else "")
    comp_dtype = normalize_fia_dtype((model.compute_dtype if model is not None else "") or act_dtype)
    kv_dtype = act_dtype if cacheless else normalize_fia_dtype(quant.kv_dtype if quant is not None else "")
    if act_dtype not in FIA_SUPPORTED_DTYPES or comp_dtype != act_dtype or kv_dtype != act_dtype:
        return None
    tkey = fia_host_tiling_key(
        arch_id, int(width), int(v_width), act_dtype,
        phase="prefill", causal=not bool(plan.noncausal_attention),
    )
    return (tkey, act_dtype) if tkey is not None else None


FIA_REQUIRED_COPY_PIPES = frozenset({
    "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe", "vector", "hbm",
})


ARCH22_FIA_ROUTES = frozenset({("l0c", "gm"), ("gm", "ub"), ("ub", "gm"), ("gm", "l1")})


ARCH35_FIA_ROUTES = frozenset({("l0c", "ub"), ("ub", "l1")})


FIA_PREFILL_NATIVE_KIND = "FusedInferAttentionScore"
