# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve MLA preprocess mode against the supplied ABI registry."""
from __future__ import annotations

from typing import Literal, Protocol, TypeAlias

from mindie_agent.sim.prediction.frontend.mla_prolog_builders import (
    DEFAULT_PROLOG_HEADS,
    DEFAULT_PROLOG_HIDDEN,
    DEFAULT_QK_NOPE_DIM,
)
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import ABI_V3_NZ
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import (
    C8_BLOCK_SIZE,
    DEFAULT_KV_LORA_RANK,
    DEFAULT_QK_ROPE_DIM,
    MX_GROUP_SIZE,
    NATIVE_SUPPORTED_NOPE_DIMS,
    NATIVE_SUPPORTED_Q_LORA_RANKS,
)
from mindie_agent.sim.schema.abi import (
    AbiCatalogSnapshot,
    AbiQueryKey,
    AbiSupportVerdict,
    OperandLayout,
    OperandPortSig,
    SocArch,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import operator_choice


class MlaPrologAbiRegistry(Protocol):
    def verify(self, query: AbiQueryKey, /) -> AbiSupportVerdict: ...

    def get_snapshot(self, device_arch: str, /) -> AbiCatalogSnapshot: ...


MlaPreprocessMode: TypeAlias = Literal[
    "prolog_v3",
    "prolog_v3_learned_rope_tail",
    "mlapo",
    "strided_kv_adapter",
    "native_decomposed",
]


MLAPO_MAX_SUPPORTED_TOKENS = 1024


PROLOG_V3_SUPPORTED_INPUT_SIZES: frozenset[int] = frozenset({
    1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192,
})


_DECODE_MLAPO_PHASES = frozenset({"decode", "draft"})


_PROLOG_WEIGHT_UK_PORT = "weight_uk:bf16:ND:dense::none"


_PROLOG_BF16_TAIL_PORTS: tuple[str, ...] = (
    "rmsnorm_gamma_cq:bf16:ND:dense::none",
    "rmsnorm_gamma_ckv:bf16:ND:dense::none",
    "rope_sin:bf16:ND:dense::none",
    "rope_cos:bf16:ND:dense::none",
    "kv_cache_ref:bf16:ND:dense::none",
    "kr_cache_ref:bf16:ND:dense::none",
)


_PROLOG_BF16_PORTS: tuple[str, ...] = (
    "token_x:bf16:ND:dense::none",
    "weight_dq:bf16:FRACTAL_NZ:dense::none",
    "weight_uq_qr:bf16:FRACTAL_NZ:dense::none",
    _PROLOG_WEIGHT_UK_PORT,
    "weight_dkv_kr:bf16:FRACTAL_NZ:dense::none",
    *_PROLOG_BF16_TAIL_PORTS,
)


_PROLOG_INT8_PORTS: tuple[str, ...] = (
    "token_x:int8:ND:per_token_int8::fp32",
    "weight_dq:int8:FRACTAL_NZ:per_channel_int8::fp32",
    "weight_uq_qr:int8:FRACTAL_NZ:per_channel_int8::fp32",
    _PROLOG_WEIGHT_UK_PORT,
    "weight_dkv_kr:int8:FRACTAL_NZ:per_channel_int8::fp32",
    *_PROLOG_BF16_TAIL_PORTS,
)


_PROLOG_MXFP8_PORTS: tuple[str, ...] = (
    "token_x:fp8_e4m3fn:ND:mx_fp8:32:fp8_e8m0",
    "weight_dq:fp8_e4m3fn:FRACTAL_NZ:mx_fp8:32:fp8_e8m0",
    "weight_uq_qr:fp8_e4m3fn:FRACTAL_NZ:mx_fp8:32:fp8_e8m0",
    _PROLOG_WEIGHT_UK_PORT,
    "weight_dkv_kr:fp8_e4m3fn:FRACTAL_NZ:mx_fp8:32:fp8_e8m0",
    *_PROLOG_BF16_TAIL_PORTS,
)


_PROLOG_JOINT_DTYPE_TUPLES: dict[str, tuple[str, ...]] = {
    "bf16": _PROLOG_BF16_PORTS,
    "bfloat16": _PROLOG_BF16_PORTS,
    "int8": _PROLOG_INT8_PORTS,
    "w8a8": _PROLOG_INT8_PORTS,
    "w8a8_int8": _PROLOG_INT8_PORTS,
    "w8a8_dynamic": _PROLOG_INT8_PORTS,
    "mxfp8": _PROLOG_MXFP8_PORTS,
    "fp8": _PROLOG_MXFP8_PORTS,
    "fp8_e4m3": _PROLOG_MXFP8_PORTS,
    "fp8_e4m3fn": _PROLOG_MXFP8_PORTS,
}


_PROLOG_ALLOWED_ACT_DTYPES = frozenset({"bf16", "bfloat16"})


_SFA_INT8_PROLOG_QUANT_MODES = frozenset({"int8", "w8a8_int8", "w8a8_dynamic"})


_SFA_PROLOG_V3_QUANT_MODES = frozenset({
    "int8", "w8a8_int8", "w8a8_dynamic", "mxfp8", "fp8", "fp8_e4m3", "fp8_e4m3fn",
})


_SFA_STATIC_MLAPO_QUANT_MODES = frozenset({"w8a8"})


_PROLOG_ARCH_DEFAULT_SKU: dict[SocArch, str] = {
    "A2": "ascend910b2",
    "A3": "ascend910_9362",
    "A5": "ascend950dt_9582",
}


_PROLOG_JOINT_OUTPUT_TUPLES: dict[str, tuple[tuple[str, str], ...]] = {
    "bf16": (
        ("query_out", "bf16"),
        ("query_rope_out", "bf16"),
        ("query_norm_out", "bf16"),
        ("dequant_scale_q_norm_out", "fp32"),
    ),
    "int8": (
        ("query_out", "bf16"),
        ("query_rope_out", "bf16"),
        ("query_norm_out", "int8"),
        ("dequant_scale_q_norm_out", "fp32"),
    ),
    "mxfp8": (
        ("query_out", "bf16"),
        ("query_rope_out", "bf16"),
        ("query_norm_out", "fp8_e4m3fn"),
        ("dequant_scale_q_norm_out", "fp8_e8m0"),
    ),
}


def _parse_prolog_port(
    spec: str,
    *,
    num_tokens: int,
    hidden_size: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    num_q_heads: int,
    qk_nope_head_dim: int,
) -> OperandPortSig:
    parts = spec.split(":")
    name, dtype = parts[:2]
    layouts: tuple[OperandLayout, ...] = ("ND", "FRACTAL_NZ", "PA_BBND", "PA_NZ")
    layout = operator_choice(parts[2], layouts)
    quant_mode = parts[3] if len(parts) > 3 and parts[3] else "dense"
    group_shape = tuple(int(v) for v in parts[4].split("x") if v) if len(parts) > 4 and parts[4] else ()
    scale_dtype = parts[5] if len(parts) > 5 and parts[5] else "none"
    t = max(1, int(num_tokens))
    h = int(hidden_size)
    q_r = max(1, int(q_lora_rank))
    kv_r = max(1, int(kv_lora_rank))
    rope_d = max(1, int(qk_rope_head_dim))
    n_heads = max(1, int(num_q_heads) if int(num_q_heads) > 0 else DEFAULT_PROLOG_HEADS)
    nope_d = max(1, int(qk_nope_head_dim) if int(qk_nope_head_dim) > 0 else DEFAULT_QK_NOPE_DIM)
    q_out_w = n_heads * (nope_d + rope_d)
    kv_out_w = kv_r + rope_d
    shapes: dict[str, tuple[int, ...]] = {
        "token_x": (t, h),
        "weight_dq": (h, q_r),
        "weight_uq_qr": (q_r, q_out_w),
        "weight_uk": (n_heads, nope_d, kv_r),
        "weight_dkv_kr": (h, kv_out_w),
        "rmsnorm_gamma_cq": (q_r,),
        "rmsnorm_gamma_ckv": (kv_r,),
        "rope_sin": (t, rope_d),
        "rope_cos": (t, rope_d),
        "kv_cache_ref": (1, C8_BLOCK_SIZE, 1, kv_r),
        "kr_cache_ref": (1, C8_BLOCK_SIZE, 1, rope_d),
    }
    if name not in shapes:
        raise ModelingError(f"mla_prolog_unknown_port:{name}")
    shape = shapes[name]
    scale_shape: tuple[()] | tuple[int, int] = ()
    if quant_mode == "mx_fp8" and group_shape:
        grp = group_shape[0]
        mx_scales: dict[str, tuple[int, int]] = {
            "token_x": (t, max(1, h // grp)),
            "weight_dq": (q_r, max(1, h // grp)),
            "weight_uq_qr": (q_out_w, max(1, q_r // grp)),
            "weight_dkv_kr": (kv_out_w, max(1, h // grp)),
        }
        scale_shape = mx_scales.get(name, ())
    elif quant_mode == "per_token_int8" and name == "token_x":
        scale_shape = (t, 1)
    elif quant_mode == "per_channel_int8":
        ch_scales: dict[str, tuple[int, int]] = {
            "weight_dq": (1, q_r),
            "weight_uq_qr": (1, q_out_w),
            "weight_dkv_kr": (1, kv_out_w),
        }
        scale_shape = ch_scales.get(name, ())
    return OperandPortSig.create(
        role=name,
        dtype=dtype,
        layout=layout,
        transposed=False,
        shape=shape,
        quant_mode=quant_mode,
        group_shape=group_shape,
        scale_dtype=scale_dtype,
        scale_shape=scale_shape,
    )


def _prolog_v3_abi_available(
    reg: MlaPrologAbiRegistry,
    arch_norm: SocArch,
    wq_norm: str,
    joint_tuple: tuple[str, ...],
    *,
    num_tokens: int,
    input_size: int | None,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    num_q_heads: int,
    qk_nope_head_dim: int,
    is_sparse_sfa: bool,
    is_int8_kv: bool,
    dcp_size: int,
    pcp_size: int,
) -> bool:
    """Verify full 11-input ``aclnnMlaPrologV3WeightNz`` joint ABI via ``ProbedAbiRegistry.verify``."""
    hidden = int(input_size) if input_size is not None else DEFAULT_PROLOG_HIDDEN
    operands = tuple(
        _parse_prolog_port(
            spec,
            num_tokens=num_tokens,
            hidden_size=hidden,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            num_q_heads=num_q_heads,
            qk_nope_head_dim=qk_nope_head_dim,
        )
        for spec in joint_tuple
    )
    out_bucket = "mxfp8" if ("fp8" in wq_norm) else ("int8" if ("int8" in wq_norm or "w8a8" in wq_norm) else "bf16")
    t = max(1, int(num_tokens))
    n_heads = max(1, int(num_q_heads) if int(num_q_heads) > 0 else DEFAULT_PROLOG_HEADS)
    q_r = max(1, int(q_lora_rank))
    kv_r = max(1, int(kv_lora_rank))
    rope_d = max(1, int(qk_rope_head_dim))
    out_shapes: dict[str, tuple[int, ...]] = {
        "query_out": (t, n_heads, kv_r),
        "query_rope_out": (t, n_heads, rope_d),
        "query_norm_out": (t, q_r),
        "dequant_scale_q_norm_out": (
            (t, max(1, q_r // MX_GROUP_SIZE)) if out_bucket == "mxfp8" else (t, 1)
        ),
    }
    outputs = tuple(
        OperandPortSig.create(
            role=out_name,
            dtype=out_dtype,
            layout="ND",
            transposed=False,
            shape=out_shapes[out_name],
            quant_mode="dense" if out_dtype == "bf16" else ("mx_fp8" if "fp8" in out_dtype else "per_token_int8"),
            group_shape=(MX_GROUP_SIZE,) if "fp8" in out_dtype else (),
            scale_dtype="none",
            scale_shape=(),
        )
        for out_name, out_dtype in _PROLOG_JOINT_OUTPUT_TUPLES[out_bucket]
    )
    query = AbiQueryKey.create(
        soc_arch=arch_norm,
        sku_id=_PROLOG_ARCH_DEFAULT_SKU[arch_norm],
        abi_id=ABI_V3_NZ,
        graph_motif="mla_prolog",
        model_scope="target",
        draft_quant_mode="none",
        pr_track="shipping",
        operands=operands,
        outputs=outputs,
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="none",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=0,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=int(qk_rope_head_dim),
        mla_variant="latent_mqa" if is_sparse_sfa else "latent_mla",
        sfa_dcp_active=bool(is_sparse_sfa and int(dcp_size) > 1),
        pcp_size=int(pcp_size),
        kv_cache_dtype="int8" if is_int8_kv else "bf16",
        has_kpool_indexer=False,
        dcp_size=int(dcp_size),
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=reg.get_snapshot(arch_norm).stack_or_cann_version,
    )
    verdict = reg.verify(query)
    return verdict.status == "admitted_shipping"


def _prolog_v3_ready(
    *,
    arch_norm: str,
    wq_norm: str,
    num_tokens: int,
    input_size: int | None,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    num_q_heads: int,
    qk_nope_head_dim: int,
    is_sparse_sfa: bool,
    is_int8_kv: bool,
    dcp_size: int,
    pcp_size: int,
    registry: MlaPrologAbiRegistry | None,
) -> bool:
    if (registry is None
            or int(q_lora_rank) not in NATIVE_SUPPORTED_Q_LORA_RANKS
            or int(kv_lora_rank) != DEFAULT_KV_LORA_RANK
            or int(qk_rope_head_dim) != DEFAULT_QK_ROPE_DIM
            or (int(qk_nope_head_dim) > 0 and int(qk_nope_head_dim) not in NATIVE_SUPPORTED_NOPE_DIMS)
            or arch_norm not in _PROLOG_ARCH_DEFAULT_SKU):
        return False
    joint_tuple = _PROLOG_JOINT_DTYPE_TUPLES.get(wq_norm)
    if joint_tuple is None:
        return False
    return _prolog_v3_abi_available(
        registry,
        operator_choice(arch_norm, _PROLOG_ARCH_DEFAULT_SKU),
        wq_norm,
        joint_tuple,
        num_tokens=int(num_tokens),
        input_size=input_size,
        q_lora_rank=int(q_lora_rank),
        kv_lora_rank=int(kv_lora_rank),
        qk_rope_head_dim=int(qk_rope_head_dim),
        num_q_heads=int(num_q_heads),
        qk_nope_head_dim=int(qk_nope_head_dim),
        is_sparse_sfa=bool(is_sparse_sfa),
        is_int8_kv=bool(is_int8_kv),
        dcp_size=int(dcp_size),
        pcp_size=int(pcp_size),
    )


def resolve_mla_preprocess_mode(
    *,
    arch: str,
    phase: str,
    num_tokens: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    has_rope: bool = True,
    is_sparse_sfa: bool = False,
    is_kv_consumer: bool = False,
    dcp_size: int = 1,
    pcp_size: int = 1,
    enable_mlapo: bool = False,
    enable_mla_prolog: bool = True,
    qkv_a_gate_fused: bool = False,
    is_w4a8: bool = False,
    is_int8_kv: bool = False,
    has_kv_scale: bool = False,
    is_strided_kv_cache: bool = False,
    is_draft_model: bool = False,
    act_dtype: str = "bf16",
    weight_quant: str = "bf16",
    input_size: int | None = None,
    num_kv_heads: int = 1,
    num_q_heads: int = 0,
    qk_nope_head_dim: int = 0,
    registry: MlaPrologAbiRegistry | None = None,
) -> MlaPreprocessMode:
    """Exact 5-branch MLA preprocess selector (D1 §2.2 / M1; mla_v1.py & sfa_v1.py).

    Grounds ``MlaPrologV3`` admissibility in ``ProbedAbiRegistry.verify()`` and
    upstream BF16/input-width/quant/strided-cache contracts: FP16 stays
    ``native_decomposed``; sparse SFA routes dynamic quantized layers (and
    unquantized KV consumers) to ``prolog_v3`` across PCP/DCP and A3 static W8A8
    layers to ``mlapo`` up to ``MLAPO_MAX_SUPPORTED_TOKENS`` on any phase; dense
    MLA checks strided ``prolog_v3`` (non-PCP, DCP allowed, supported-width drafts
    included) before A5 draft ``strided_kv_adapter`` and non-strided decode
    ``mlapo`` (``enable_mlapo`` or FA-quant INT8 KV with scale).
    """
    arch_norm = str(arch or "").strip().upper()
    act_norm = str(act_dtype).strip().lower() if act_dtype is not None else ""
    if not act_norm:
        raise ModelingError("mla_preprocess_act_dtype_required")
    wq_norm = str(weight_quant).strip().lower() if weight_quant is not None else ""
    if not wq_norm:
        raise ModelingError("mla_preprocess_weight_quant_required")
    if (int(qk_rope_head_dim) <= 0
            or qkv_a_gate_fused or is_w4a8
            or int(q_lora_rank) <= 0 or int(kv_lora_rank) <= 0
            or act_norm not in _PROLOG_ALLOWED_ACT_DTYPES):
        return "native_decomposed"
    unsupported_input_width = (
        input_size is not None and int(input_size) not in PROLOG_V3_SUPPORTED_INPUT_SIZES
    )
    prolog_mode: MlaPreprocessMode = (
        "prolog_v3" if has_rope else "prolog_v3_learned_rope_tail"
    )
    if is_sparse_sfa:
        if is_int8_kv and not has_kv_scale:
            return "native_decomposed"
        # Upstream sfa_v1.py:1063-1074, 1109-1117, 2073-2127: dynamic quantized SFA
        # and unquantized non-C8 KV consumers use prolog_v3 across PCP/DCP; static
        # W8A8 uses mlapo up to MLAPO_MAX_SUPPORTED_TOKENS on any phase.
        prolog_eligible = (
            (wq_norm in _SFA_INT8_PROLOG_QUANT_MODES if is_int8_kv else wq_norm in _SFA_PROLOG_V3_QUANT_MODES)
            or (wq_norm in _PROLOG_ALLOWED_ACT_DTYPES and is_kv_consumer and not is_int8_kv)
        )
        if (prolog_eligible and enable_mla_prolog and not unsupported_input_width
                and (has_rope or pcp_size <= 1)
                and _prolog_v3_ready(
                    arch_norm=arch_norm, wq_norm=wq_norm, num_tokens=int(num_tokens),
                    input_size=input_size, q_lora_rank=int(q_lora_rank),
                    kv_lora_rank=int(kv_lora_rank), qk_rope_head_dim=int(qk_rope_head_dim),
                    num_q_heads=int(num_q_heads), qk_nope_head_dim=int(qk_nope_head_dim),
                    is_sparse_sfa=True, is_int8_kv=bool(is_int8_kv),
                    dcp_size=int(dcp_size), pcp_size=int(pcp_size), registry=registry,
                )):
            return prolog_mode
        if (has_rope and arch_norm == "A3" and wq_norm in _SFA_STATIC_MLAPO_QUANT_MODES and enable_mlapo
                and not is_int8_kv and not is_draft_model
                and qk_rope_head_dim == DEFAULT_QK_ROPE_DIM
                and 0 < int(num_tokens) <= MLAPO_MAX_SUPPORTED_TOKENS):
            return "mlapo"
        return "native_decomposed"

    # Dense MLA dispatch order (mla_v1.py:1921-1958, 3439-3495):
    # strided prolog_v3 (non-PCP, DCP allowed, drafts with supported width included)
    # -> A5 draft strided_kv_adapter -> non-strided decode mlapo (enable_mlapo or FA-quant).
    fa_quant_layer = bool(is_int8_kv and has_kv_scale)
    if (is_strided_kv_cache and enable_mla_prolog and not fa_quant_layer
            and not unsupported_input_width and int(pcp_size) <= 1
            and _prolog_v3_ready(
                arch_norm=arch_norm, wq_norm=wq_norm, num_tokens=int(num_tokens),
                input_size=input_size, q_lora_rank=int(q_lora_rank),
                kv_lora_rank=int(kv_lora_rank), qk_rope_head_dim=int(qk_rope_head_dim),
                num_q_heads=int(num_q_heads), qk_nope_head_dim=int(qk_nope_head_dim),
                is_sparse_sfa=False, is_int8_kv=bool(is_int8_kv),
                dcp_size=int(dcp_size), pcp_size=int(pcp_size), registry=registry,
            )):
        return prolog_mode
    if (is_draft_model and is_strided_kv_cache and arch_norm == "A5"
            and not fa_quant_layer and int(dcp_size) == 1 and int(pcp_size) == 1
            and int(num_kv_heads) == 1 and unsupported_input_width):
        return "strided_kv_adapter"
    if ((fa_quant_layer or (enable_mlapo and not is_draft_model))
            and not is_strided_kv_cache and int(pcp_size) <= 1
            and str(phase).strip().lower() in _DECODE_MLAPO_PHASES
            and 0 < int(num_tokens) <= MLAPO_MAX_SUPPORTED_TOKENS):
        return "mlapo"
    return "native_decomposed"
