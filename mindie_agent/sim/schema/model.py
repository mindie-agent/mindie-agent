# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model, request/workload, and SLO typed contracts.

[Role]
  Own Dense/GQA/MLA and Dense/MoE model semantics, request workloads and SLO
  records used by both predictive and normative paths.

[Invariants]
  * ``hidden_size`` is the residual width; Q/O projection width may differ.
  * KV heads are replicated when TP exceeds the KV-head count.
  * Expert routing distributions are explicit or uniform; quantized weights
    carry a declared weight dtype and explicit dequant work downstream.
  * Revision/source fields are metadata and do not alter semantics.

[Timeouts & Locks]
  Pure validation.  No I/O, locks or device probes.

[Side-Effect Policy]
  No filesystem, network or global mutation.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from mindie_agent.sim.schema.common import (
    ModelingError,
    _int,
    _mapping,
    _metadata,
    _positive_float,
    _unknown,
    dtype_bytes,
)
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    EngramSpec,
    QuantSpec,
    VisionSpec,
)
from mindie_agent.sim.schema.workload_validation import (
    _request_int,
    _validate_request,
    _validate_workload,
)


class _WorkloadRuntime(Protocol):
    @property
    def max_model_len(self) -> int: ...

    @property
    def max_num_batched_tokens(self) -> int: ...

    @property
    def max_num_input_tokens(self) -> int | None: ...

    @property
    def enable_chunked_prefill(self) -> bool: ...

@dataclass(frozen=True)
class MlaSpec:
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    # Optional DeepSeek-style fields; default 0 keeps catalog entries unchanged.
    o_lora_rank: int = 0
    o_groups: int = 0
    index_topk: int = 0
    index_head_dim: int = 0
    index_n_heads: int = 0
    compress_ratio: int = 0
    sliding_window: int = 0
    #: Declared NoPE geometry: ``qk_rope_head_dim`` is a learned positional
    #: tail that stays inside the KV cache row while no rotary operator runs.
    mla_use_nope: bool = False

    @classmethod
    def from_mapping(cls, value: Any) -> MlaSpec:
        raw = _mapping(value, "model.mla_invalid")
        allowed = {"q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
                   "qk_head_dim",
                   "o_lora_rank", "o_groups", "index_topk", "index_head_dim", "index_n_heads",
                   "compress_ratio", "sliding_window", "mla_use_nope"}
        _unknown(raw, allowed, "model.mla")
        result = cls(
            q_lora_rank=_int(raw.get("q_lora_rank") or 0, "model.mla.q_lora_rank_invalid", minimum=0),
            kv_lora_rank=_int(raw.get("kv_lora_rank", 0), "model.mla.kv_lora_rank_invalid", minimum=1),
            qk_nope_head_dim=_int(raw.get("qk_nope_head_dim", 0), "model.mla.qk_nope_invalid", minimum=1),
            qk_rope_head_dim=_int(raw.get("qk_rope_head_dim", 0), "model.mla.qk_rope_invalid", minimum=0),
            v_head_dim=_int(raw.get("v_head_dim", 0), "model.mla.v_head_dim_invalid", minimum=1),
            o_lora_rank=_int(raw.get("o_lora_rank", 0), "model.mla.o_lora_rank_invalid", minimum=0),
            o_groups=_int(raw.get("o_groups", 0), "model.mla.o_groups_invalid", minimum=0),
            index_topk=_int(raw.get("index_topk", 0), "model.mla.index_topk_invalid", minimum=0),
            index_head_dim=_int(raw.get("index_head_dim", 0), "model.mla.index_head_dim_invalid", minimum=0),
            index_n_heads=_int(raw.get("index_n_heads", 0), "model.mla.index_n_heads_invalid", minimum=0),
            compress_ratio=_int(raw.get("compress_ratio", 0), "model.mla.compress_ratio_invalid", minimum=0),
            sliding_window=_int(raw.get("sliding_window", 0), "model.mla.sliding_window_invalid", minimum=0),
            mla_use_nope=bool(raw.get("mla_use_nope", False)),
        )
        # ``to_dict`` emits the derived QK width for readers that consume the
        # exported representation.  It is not an independent input: if a
        # caller supplies it, it must agree with the two component widths.
        declared = raw.get("qk_head_dim")
        if declared is not None:
            declared_width = _int(declared, "model.mla.qk_head_dim_invalid", minimum=1)
            if declared_width != result.qk_head_dim:
                raise ModelingError(
                    f"model.mla.qk_head_dim_conflict:{declared_width}!={result.qk_head_dim}")
        return result

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def to_dict(self) -> dict[str, Any]:
        data = {key: getattr(self, key) for key in self.__dataclass_fields__}
        data["qk_head_dim"] = self.qk_head_dim
        return data

#: ``LayerPlan.indexer_type`` spelling -> canonical role (per_layer->full).
INDEXER_TYPE_ALIASES = {
    "": "none",
    "none": "none",
    "disabled": "none",
    "per_layer": "full",
    "per-layer": "full",
    "perlayer": "full",
    "full": "full",
    "shared": "shared",
    "c4": "c4",
}
INDEXER_TYPES = frozenset({"none", "c4", "full", "shared"})
Q_OUTPUT_GATE_KINDS = frozenset({"none", "elementwise", "headwise"})
DEFAULT_NORM_EPS = 1e-6
Q_GATE_PROJECTIONS = frozenset({"packed_q", "separate"})
HC_FINAL_COLLAPSE_MODES = frozenset({"learned", "mean", "none"})
GDN_LAYOUTS = frozenset({"standard", "interleaved"})
ACCOUNTING_SCOPES = frozenset({"text_backbone", "full_checkpoint"})

@dataclass(frozen=True)
class LayerPlan:
    index: int
    #: Declared attention mechanism (mha/gqa/mqa/mla/dsa/swa/csa/csa2/hca/gdn/kda).
    attention: str = "gqa"
    ffn: str = "dense"              # dense | moe
    compress_ratio: int = 0
    indexer: bool = False
    window: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    intermediate_size: int = 0
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    linear_heads: int = 0
    linear_head_dim: int = 0
    conv_kernel: int = 0
    state_bytes: float = 0.0
    mtp: bool = False
    # --- catalog-rich structural fields (defaults preserve generic callers) ---
    #: Declared layer schedule name (paper-aligned): ``mha``/``gqa``/``mqa``,
    #: ``mla``/``mla_dsa``, ``swa``/``csa``/``csa2``/``hca``, ``gdn``/``kda``.
    architecture: str = "gqa"
    indexer_type: str = "none"          # none | c4 | full | shared
    indexer_kind: str = ""              # "" | region_csa | qsa | lightning | msa
    candidate_filter: bool = False
    o_lora_rank: int = 0
    o_groups: int = 0
    mla_variant: str = "none"           # none | latent_mqa | latent_mla
    mla_output_gate: bool = False
    mla_qkv_a_gate_fused: bool = False
    #: Declared NoPE MLA layer.  ``qk_rope_head_dim`` may stay positive as a
    #: learned positional tail; it never selects a rotary operator then.
    mla_use_nope: bool = False
    #: Autoregressive MTP proposal steps reuse one TopK selection across the
    #: block while every step still writes its own KPool cache row.
    index_share_for_mtp_iteration: bool = False
    #: Declared Q output-gate shape.  ``None`` means the legacy boolean was
    #: supplied; ``__post_init__`` resolves it to a canonical kind.
    q_output_gate: bool = False
    q_output_gate_kind: str | None = None   # none | elementwise | headwise
    q_gate_projection: str = "packed_q"     # packed_q | separate
    noncausal_attention: bool = False
    expert_latent_size: int = 0
    expert_latent_norm_position: str = "pre"  # pre | post | none
    router_input_size: int = 0
    router_mode: str = "softmax"
    router_dtype: str = ""
    router_output_dtype: str = ""       # independent of operands and matrix compute
    router_precast_weight_copy: bool = False
    router_norm_topk: bool = False
    router_groups: int = 0
    router_group_topk: int = 0
    shared_intermediate_size: int = 0
    shared_expert_gate: bool = False
    linear_key_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_heads: int = 0
    packed_input_projection: bool = False
    gate_rank: int = 0               # zero keeps a direct hidden->gate projection
    projection_dtype: str = ""      # source default; explicit quant roles override
    conv_width: int = 0
    recurrent_state_elements: int = 0
    recurrent_state_dtype: str = "fp32"
    kda_gate_lower_bound: float | None = None
    conv_state_elements: int = 0
    conv_state_dtype: str = "bf16"
    kv_cache_elements: int = 0
    kv_owner_layer_id: int = -1
    owns_long_kv: bool = False
    index_k_owner_layer_id: int = -1
    owns_index_k: bool = False
    topk_owner_layer_id: int = -1
    owns_topk: bool = False
    owns_candidate_blocks: bool = False
    candidate_source_layer_id: int = -1
    index_source_layer_id: int = -1
    index_source_status: str = "exact"
    engram: bool = False
    hyper_connections: bool = False
    hc_mult: int = 0
    hc_sinkhorn_iters: int = 0
    hc_lowrank: int = 0
    hc_final_collapse: str = "learned"
    residual_block_size: int = 0
    native_layer_id: int = -1
    scope: str = "body"                 # body | mtp | dspark | standalone_draft
    cache_kind: str = "dense"           # dense | window_compressed
    compressor_kind: str = "none"      # none | weighted_pool | gated_ring
    compressor_width: int = 1
    compressor_state_rows: int = 0
    compressor_norm_dtype: str = "bf16"
    index_input: str = "hidden"         # hidden | compressed
    index_query_per_layer: bool = False
    index_heads: int = 0
    index_dim: int = 0
    index_topk: int = 0
    index_kpool: int = 1
    index_kpool_compress: bool = False
    index_kpool_always_select_tail: bool = False
    candidate_block_size: int = 1
    candidate_topk_blocks: int = 0
    qk_norm: bool = False
    ffn_activation: str = "silu"
    #: Declared clamp on the gated FFN operands (0 keeps the unclamped form).
    #: ``swigluoai`` is the sigmoid gate with alpha/beta; plain ``silu`` with a
    #: positive limit keeps alpha=1, beta=0 rather than becoming OAI.
    swiglu_limit: float = 0.0
    swiglu_shared_limit: float = 0.0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    activation_situ_beta: float = 1.0
    activation_situ_linear_beta: float | None = None
    #: Routed-weight scale applied after selection (1.0 keeps the raw weights).
    routed_scaling_factor: float = 1.0
    #: DeepSeek-style noaux_tc router: sigmoid scores, an FP32 correction bias,
    #: group score Top2, group TopK, mask and unbiased weight gather.
    router_noaux_tc: bool = False
    k_eq_v: bool = False
    kda_batch_chunk_norm: bool = False
    zero_expert_num: int = 0
    #: Structural norm/attention/linear-attention traits replacing model-name checks (AG014).
    has_sandwich_norm: bool = False
    norm_unit_offset: bool = False
    v_norm: bool = False
    gdn_layout: str = "standard"

    def __post_init__(self) -> None:
        # Normalise the declared indexer role once, so every downstream reader
        # (slot variant, builder variant, cache-row accounting) sees one
        # spelling.  Unknown roles fail loudly instead of being guessed.
        raw = str(self.indexer_type if self.indexer_type is not None else "").strip().lower()
        role = INDEXER_TYPE_ALIASES.get(raw)
        if role is None:
            raise ModelingError(f"layer_plan_indexer_type_unknown:{raw}")
        if role != self.indexer_type:
            object.__setattr__(self, "indexer_type", role)
        projection = str(self.q_gate_projection or "packed_q")
        if projection not in Q_GATE_PROJECTIONS:
            raise ModelingError(
                f"layer_plan_q_gate_projection_unknown:{projection}")
        kind = self.q_output_gate_kind
        if kind is None or (kind == "none" and self.q_output_gate):
            # Legacy boolean q_output_gate=True defaults to elementwise gating when
            # packed into q_proj (Qwen3-Next/3.5/3.6/3.8), and headwise when routed
            # to a separate g_proj (matching weight_layer_terms g_proj rows=heads).
            if self.q_output_gate:
                kind = "headwise" if projection == "separate" else "elementwise"
            else:
                kind = "none"
        if kind not in Q_OUTPUT_GATE_KINDS:
            raise ModelingError(f"layer_plan_q_output_gate_kind_unknown:{kind}")
        if kind == "none" and projection != "packed_q":
            raise ModelingError(
                "layer_plan_q_gate_projection_requires_gate")
        object.__setattr__(self, "q_output_gate_kind", kind)
        object.__setattr__(self, "q_gate_projection", projection)
        object.__setattr__(self, "q_output_gate", kind != "none")
        collapse = str(self.hc_final_collapse or "learned").strip().lower()
        if collapse not in HC_FINAL_COLLAPSE_MODES:
            raise ModelingError(f"layer_plan_hc_final_collapse_unknown:{collapse}")
        if collapse != self.hc_final_collapse:
            object.__setattr__(self, "hc_final_collapse", collapse)
        layout = str(self.gdn_layout or "standard").strip().lower()
        if layout not in GDN_LAYOUTS:
            raise ModelingError(f"layer_plan_gdn_layout_unknown:{layout}")
        if layout != self.gdn_layout:
            object.__setattr__(self, "gdn_layout", layout)

    def q_projection_width(self, local_heads: int, head_dim: int) -> int:
        width = local_heads * head_dim
        if self.q_gate_separate or self.q_output_gate_kind == "none":
            return width
        if self.q_output_gate_kind == "headwise":
            return width + local_heads
        v_dim = int(self.v_head_dim or head_dim)
        return width + local_heads * v_dim

    @property
    def q_gate_separate(self) -> bool:
        """True when the declared gate owns a separate g_proj matrix."""
        return bool(self.q_output_gate and self.q_gate_projection == "separate")

    @property
    def indexer_executes(self) -> bool:
        return bool(self.indexer)

    @property
    def mla_do_rope(self) -> bool:
        """One predicate for a declared rotary tail.

        A zero rope width has nothing to rotate; a declared NoPE checkpoint
        keeps its learned tail in the cache row but executes no rotary kernel.
        """
        return bool(self.qk_rope_head_dim > 0 and not self.mla_use_nope)

    @property
    def cache_row_elements(self) -> int:
        if self.kv_cache_elements:
            return int(self.kv_cache_elements)
        if self.attention == "mla":
            return int(self.kv_lora_rank + self.qk_rope_head_dim)
        # k_eq_v shares projection weights; post-norm/RoPE K and V cache
        # tensors remain distinct planes.
        return self.num_kv_heads * (self.head_dim + (self.v_head_dim or self.head_dim))

    @property
    def state_bytes_total(self) -> float:
        return float(self.recurrent_state_elements) * float(dtype_bytes(self.recurrent_state_dtype)) \
            + float(self.conv_state_elements) * float(dtype_bytes(self.conv_state_dtype))

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}

@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden_size: int
    num_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    attention: str = "gqa"
    ffn: str = "dense"
    num_kv_heads: int = 0
    activation_dtype: str = "bf16"
    weight_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    compute_dtype: str = "bf16"
    norm_eps: float = 1e-6
    quantization: str = "none"
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    expert_routing: tuple[float, ...] = ()
    expert_routing_source: str = "declared"
    mla: MlaSpec | None = None
    tie_word_embeddings: bool = False
    layer_plans: tuple[LayerPlan, ...] = ()
    state_bytes_per_request: float = 0.0
    catalog_facts: tuple[tuple[str, Any], ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()
    quant: QuantSpec | None = None
    vision: VisionSpec | None = None
    engram: EngramSpec | None = None
    auxiliary: AuxiliarySpec | None = None
    body_layers: int = 0
    #: ``text_backbone`` excludes undeclared multimodal towers; a
    #: ``full_checkpoint`` scope requires exact tower/projector declarations.
    accounting_scope: str = "text_backbone"
    zero_expert_num: int = 0

    def __post_init__(self) -> None:
        scope = str(self.accounting_scope or "text_backbone")
        if scope not in ACCOUNTING_SCOPES:
            raise ModelingError(f"model_accounting_scope_unknown:{scope}")
        if scope != self.accounting_scope:
            object.__setattr__(self, "accounting_scope", scope)

    @property
    def is_standalone_draft(self) -> bool:
        return bool(self.auxiliary is not None and self.auxiliary.standalone_draft)

    @property
    def has_optional_draft(self) -> bool:
        return bool(
            self.auxiliary is not None
            and not self.auxiliary.standalone_draft
            and (self.auxiliary.mtp is not None or self.auxiliary.dspark is not None)
        )

    @staticmethod
    def canonical_fields(value: Any) -> dict:
        raw = _mapping(value, "model_invalid")
        aliases = {
            "n_layers": "layers", "num_hidden_layers": "layers",
            "d_model": "hidden_size", "hidden_dim": "hidden_size",
            "n_heads": "num_heads", "num_attention_heads": "num_heads",
            "n_kv_heads": "num_kv_heads", "num_key_value_heads": "num_kv_heads",
            "d_head": "head_dim", "ffn_dim": "intermediate_size",
            "ffn_intermediate_size": "intermediate_size", "n_experts": "num_experts",
            "n_routed_experts": "num_experts", "num_experts_per_tok": "top_k",
            "moe_inter_dim": "moe_intermediate_size", "dtype": "activation_dtype",
            "attention_type": "attention", "ffn_type": "ffn",
            "rms_norm_eps": "norm_eps",
        }
        result = {}
        for key, item in raw.items():
            name = aliases.get(key, key)
            if name in result and result[name] != item:
                raise ModelingError(f"model_field_alias_conflict:{name}")
            result[name] = item
        return result

    @property
    def attention_label(self) -> str:
        return self.attention

    def to_dict(self):
        from dataclasses import asdict
        data = asdict(self)
        data["metadata"] = {key: deepcopy(value) for key, value in self.metadata}
        data["catalog_facts"] = {key: deepcopy(value) for key, value in self.catalog_facts}
        return data

@dataclass(frozen=True)
class SloSpec:
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    itl_ms: float | None = None
    e2e_ms: float | None = None

    @classmethod
    def from_mapping(cls, value: Any) -> SloSpec:
        if value is None:
            return cls()
        raw = _mapping(value, "slo_invalid")
        _unknown(raw, {"ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"}, "slo")
        result = cls(
            ttft_ms=_optional_positive(raw.get("ttft_ms"), "slo.ttft_invalid"),
            tpot_ms=_optional_positive(raw.get("tpot_ms"), "slo.tpot_invalid"),
            itl_ms=_optional_positive(raw.get("itl_ms"), "slo.itl_invalid"),
            e2e_ms=_optional_positive(raw.get("e2e_ms"), "slo.e2e_invalid"),
        )
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"ttft_ms": self.ttft_ms, "tpot_ms": self.tpot_ms, "itl_ms": self.itl_ms, "e2e_ms": self.e2e_ms}

def _optional_positive(value: Any, reason: str) -> float | None:
    if value is None:
        return None
    return _positive_float(value, reason)

@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    prefix_tokens: int = 0
    priority: int = 0
    text_prompt_tokens: int = 0
    media_tokens: int = 0
    media_encoded: bool = False
    # Closed-loop chain: request i+1 is released at request i's PREDICTED completion
    # plus ``gap_ms`` (never from a measured finish).  chain_id 0 = open loop.
    chain_id: int = 0
    gap_ms: float = 0.0
    #: Physical prefix-pool identity within this case/DP replica.  Request IDs
    #: are execution identities, never prefix-token identities.
    prefix_cache_key: str = ""

    def __post_init__(self) -> None:
        arrival, gap = _validate_request(self)
        object.__setattr__(self, "arrival_ms", arrival)
        object.__setattr__(self, "gap_ms", gap)

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> RequestSpec:
        raw = _mapping(value, f"workload.requests[{index}]_invalid")
        _unknown(raw, {"id", "request_id", "arrival_ms", "prompt_tokens", "prompt_len",
                       "text_tokens", "media_tokens", "media_encoded",
                       "output_tokens", "output_len", "prefix_tokens", "prefix_len", "priority",
                       "chain_id", "gap_ms", "text_prompt_tokens",
                       "prefix_cache_key"}, "workload.request")
        request_id = raw.get("request_id", raw.get("id", f"r{index}"))
        media_tokens = _request_int("media_tokens", raw.get("media_tokens", 0), reason="workload")
        for key, label, minimum in (
            ("prompt_tokens", "prompt_tokens", 1),
            ("prompt_len", "prompt_tokens", 1),
            ("text_prompt_tokens", "text_prompt_tokens", 0),
            ("text_tokens", "text_prompt_tokens", 0),
        ):
            if key in raw and raw[key] is None:
                _request_int(label, None, minimum=minimum, reason="workload")
        text = raw.get("text_prompt_tokens", raw.get("text_tokens"))
        total = raw.get("prompt_tokens", raw.get("prompt_len"))
        if text is None:
            prompt = _request_int("prompt_tokens", total, minimum=1, reason="workload")
            text_prompt = max(0, prompt - media_tokens)
        else:
            text_prompt = _request_int("text_prompt_tokens", text, reason="workload")
            prompt = text_prompt + media_tokens
            if total is not None and _request_int("prompt_tokens", total, minimum=1, reason="workload") != prompt:
                raise ModelingError("workload.text_media_prompt_mismatch")
        return cls(
            request_id=request_id,
            arrival_ms=raw.get("arrival_ms", 0.0), prompt_tokens=prompt,
            output_tokens=raw.get("output_tokens", raw.get("output_len")),
            prefix_tokens=raw.get("prefix_tokens", raw.get("prefix_len", 0)),
            priority=raw.get("priority", 0),
            text_prompt_tokens=text_prompt, media_tokens=media_tokens,
            media_encoded=raw.get("media_encoded", False),
            chain_id=raw.get("chain_id", 0), gap_ms=raw.get("gap_ms", 0.0),
            prefix_cache_key=raw.get("prefix_cache_key", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "arrival_ms": self.arrival_ms,
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "prefix_tokens": self.prefix_tokens, "priority": self.priority,
            # from_mapping computes prompt = text + media; emitting both a total and a
            # text count would double media on a round trip, so the canonical text
            # value is the non-media remainder.
            "text_prompt_tokens": self.prompt_tokens - self.media_tokens,
            "media_tokens": self.media_tokens,
            "media_encoded": self.media_encoded,
            "chain_id": self.chain_id,
            "gap_ms": self.gap_ms,
            "prefix_cache_key": self.prefix_cache_key,
        }

@dataclass(frozen=True)
class WorkloadSpec:
    requests: tuple[RequestSpec, ...]
    synthetic: bool = False
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        requests, metadata = _validate_workload(self, RequestSpec)
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "metadata", metadata)

    @classmethod
    def _pure_model_sentinel(cls) -> WorkloadSpec:
        """Represent absent workload geometry only for pure-model parsing."""
        sentinel = object.__new__(cls)
        object.__setattr__(sentinel, "requests", ())
        object.__setattr__(sentinel, "synthetic", False)
        object.__setattr__(sentinel, "metadata", ())
        return sentinel

    @classmethod
    def from_mapping(cls, value: Any) -> WorkloadSpec:
        raw = _mapping(value, "workload_invalid")
        _unknown(raw, {"requests", "num_requests", "prompt_tokens", "prompt_len", "output_tokens",
                       "output_len", "arrival_interval_ms", "prefix_tokens", "synthetic"}, "workload")
        if raw.get("requests") is not None:
            items = raw["requests"]
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or not items:
                raise ModelingError("workload.requests_invalid")
            requests = tuple(RequestSpec.from_mapping(item, i) for i, item in enumerate(items))
            synthetic = bool(raw.get("synthetic", False))
        else:
            count = _int(raw.get("num_requests"), "workload.num_requests_required", minimum=1)
            prompts = _lengths(raw.get("prompt_tokens", raw.get("prompt_len")), count, "workload.prompt_tokens_invalid")
            outputs = _lengths(raw.get("output_tokens", raw.get("output_len")), count, "workload.output_tokens_invalid")
            prefixes = _lengths(raw.get("prefix_tokens", 0), count, "workload.prefix_tokens_invalid", minimum=0)
            interval = _positive_float(raw.get("arrival_interval_ms", 0.0), "workload.arrival_interval_invalid", allow_zero=True)
            requests = tuple(
                RequestSpec(f"r{i}", i * interval, prompts[i], outputs[i], prefixes[i])
                for i in range(count)
            )
            synthetic = bool(raw.get("synthetic", True))
        return cls(requests=requests, synthetic=synthetic, metadata=_metadata(raw))

    def validate_model(self, model: ModelSpec, runtime: _WorkloadRuntime) -> None:
        for request in self.requests:
            total = request.prompt_tokens + request.output_tokens
            if total > runtime.max_model_len:
                raise ModelingError(
                    f"request_exceeds_max_model_len:{request.request_id}:{total}>{runtime.max_model_len}"
                )
            if request.prompt_tokens > runtime.max_model_len:
                raise ModelingError("request_prompt_exceeds_max_model_len")
            uncached = max(1, request.prompt_tokens - request.prefix_tokens)
            budget = min(runtime.max_num_batched_tokens, runtime.max_num_input_tokens or runtime.max_num_batched_tokens)
            if not runtime.enable_chunked_prefill and uncached > budget:
                raise ModelingError("prompt_exceeds_batch_budget_without_chunking")

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": [request.to_dict() for request in self.requests],
            "num_requests": len(self.requests),
            "synthetic": self.synthetic,
            "metadata": dict(self.metadata),
        }

def _lengths(value: Any, count: int, reason: str, *, minimum: int = 1) -> list[int]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != count:
            raise ModelingError(f"{reason}:length")
        return [_int(item, reason, minimum=minimum) for item in value]
    return [_int(value, reason, minimum=minimum)] * count

__all__ = ["LayerPlan", "MlaSpec", "ModelSpec", "SloSpec", "RequestSpec", "WorkloadSpec"]
