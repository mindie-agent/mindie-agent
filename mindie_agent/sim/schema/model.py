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

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.feature_plan import ModelDomainKind
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import (
    ModelingError,
    _int,
    _mapping,
    _positive_float,
    _unknown,
)
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    normalize_json,
    project_json,
)
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    EngramSpec,
    LayerPlan,
    LayerSequence,
    ModelCachePolicy,
    ModelCoverageReport,
    ModelLoweringHints,
    QuantSpec,
    VisionSpec,
)
from mindie_agent.sim.schema.workload_validation import (
    _request_int,
    _request_number,
    _sequence_snapshot,
    _validate_request,
    _validate_workload,
)


class _WorkloadRuntime(Protocol):
    @property
    def max_model_len(self) -> int: ...

    @property
    def max_num_batched_tokens(self) -> int: ...

    @property
    def max_num_input_tokens(self) -> Slot[int]: ...

    @property
    def enable_chunked_prefill(self) -> bool: ...

# The input grammars use these values for explicit execution modes.
_UNCOMPRESSED_CACHE = 0
_OPEN_LOOP_CHAIN = 0


@dataclass(frozen=True, slots=True)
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
    def from_mapping(cls, value: JsonValue) -> MlaSpec:
        raw = _mapping(normalize_json(value), "model.mla_invalid")
        allowed = {"q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
                   "qk_head_dim",
                   "o_lora_rank", "o_groups", "index_topk", "index_head_dim", "index_n_heads",
                   "compress_ratio", "sliding_window", "mla_use_nope"}
        _unknown(raw, allowed, "model.mla")
        declared_q_rank = raw.get("q_lora_rank", JsonNull.NULL)
        q_rank = 0 if declared_q_rank is JsonNull.NULL or not declared_q_rank else declared_q_rank
        result = cls(
            q_lora_rank=_int(q_rank, "model.mla.q_lora_rank_invalid", minimum=0),
            kv_lora_rank=_int(raw.get("kv_lora_rank", 0), "model.mla.kv_lora_rank_invalid", minimum=1),
            qk_nope_head_dim=_int(raw.get("qk_nope_head_dim", 0), "model.mla.qk_nope_invalid", minimum=1),
            qk_rope_head_dim=_int(raw.get("qk_rope_head_dim", 0), "model.mla.qk_rope_invalid", minimum=0),
            v_head_dim=_int(raw.get("v_head_dim", 0), "model.mla.v_head_dim_invalid", minimum=1),
            o_lora_rank=_int(raw.get("o_lora_rank", 0), "model.mla.o_lora_rank_invalid", minimum=0),
            o_groups=_int(raw.get("o_groups", 0), "model.mla.o_groups_invalid", minimum=0),
            index_topk=_int(raw.get("index_topk", 0), "model.mla.index_topk_invalid", minimum=0),
            index_head_dim=_int(raw.get("index_head_dim", 0), "model.mla.index_head_dim_invalid", minimum=0),
            index_n_heads=_int(raw.get("index_n_heads", 0), "model.mla.index_n_heads_invalid", minimum=0),
            compress_ratio=_int(raw.get("compress_ratio", _UNCOMPRESSED_CACHE), "model.mla.compress_ratio_invalid", minimum=0),
            sliding_window=_int(raw.get("sliding_window", 0), "model.mla.sliding_window_invalid", minimum=0),
            mla_use_nope=bool(raw.get("mla_use_nope", False)),
        )
        # ``to_dict`` emits the derived QK width for readers that consume the
        # exported representation.  It is not an independent input: if a
        # caller supplies it, it must agree with the two component widths.
        declared = raw.get("qk_head_dim", JsonNull.NULL)
        if declared is not JsonNull.NULL:
            declared_width = _int(declared, "model.mla.qk_head_dim_invalid", minimum=1)
            if declared_width != result.qk_head_dim:
                raise ModelingError(
                    f"model.mla.qk_head_dim_conflict:{declared_width}!={result.qk_head_dim}")
        return result

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def to_dict(self) -> JsonObject:
        data = self.canonical_fields(project_json)
        data["qk_head_dim"] = self.qk_head_dim
        return data

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "compress_ratio": encode(self.compress_ratio),
            "index_head_dim": encode(self.index_head_dim),
            "index_n_heads": encode(self.index_n_heads),
            "index_topk": encode(self.index_topk),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "mla_use_nope": encode(self.mla_use_nope),
            "o_groups": encode(self.o_groups),
            "o_lora_rank": encode(self.o_lora_rank),
            "q_lora_rank": encode(self.q_lora_rank),
            "qk_nope_head_dim": encode(self.qk_nope_head_dim),
            "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "sliding_window": encode(self.sliding_window),
            "v_head_dim": encode(self.v_head_dim),
        }

INDEXER_TYPES = frozenset({"none", "c4", "full", "shared"})
DEFAULT_NORM_EPS = 1e-6
_UNIFORM_EXPERT_ROUTING: tuple[()] = ()
ACCOUNTING_SCOPES = frozenset({"text_backbone", "full_checkpoint"})


_DEFAULT_MODEL_COVERAGE = ModelCoverageReport()
_DEFAULT_MODEL_CACHE_POLICY = ModelCachePolicy()
_DEFAULT_MODEL_LOWERING_HINTS = ModelLoweringHints()


@dataclass(frozen=True, slots=True)
class _ModelSpecFields:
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
    expert_routing: tuple[float, ...] = _UNIFORM_EXPERT_ROUTING
    expert_routing_source: str = "declared"
    mla: Slot[MlaSpec] = EMPTY_SLOT
    tie_word_embeddings: bool = False
    layer_plans: LayerSequence[LayerPlan] = LayerSequence()
    state_bytes_per_request: float = 0.0
    catalog_facts: tuple[tuple[str, JsonValue], ...] = ()
    quant: Slot[QuantSpec] = EMPTY_SLOT
    vision: Slot[VisionSpec] = EMPTY_SLOT
    engram: Slot[EngramSpec] = EMPTY_SLOT
    auxiliary: Slot[AuxiliarySpec] = EMPTY_SLOT
    body_layers: int = 0
    #: ``text_backbone`` excludes undeclared multimodal towers; a
    #: ``full_checkpoint`` scope requires exact tower/projector declarations.
    accounting_scope: str = "text_backbone"
    zero_expert_num: int = 0
    checkpoint_repo_id: str = ""
    source_model_type: str = ""
    domain: ModelDomainKind = ""
    use_cla: bool = False
    language_model_only: bool = False
    checkpoint_quant_declared: bool = False
    max_position_embeddings: int = 0
    mrope_section: Slot[tuple[int, ...]] = EMPTY_SLOT
    coverage: ModelCoverageReport = field(default_factory=ModelCoverageReport)
    cache_policy: ModelCachePolicy = field(default_factory=ModelCachePolicy)
    lowering_hints: ModelLoweringHints = field(default_factory=ModelLoweringHints)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class ModelSpec(_ModelSpecFields):


    def __init__(
        self,
        name: str,
        layers: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        intermediate_size: int,
        vocab_size: int,
        attention: str = "gqa",
        ffn: str = "dense",
        num_kv_heads: int = 0,
        activation_dtype: str = "bf16",
        weight_dtype: str = "bf16",
        kv_dtype: str = "bf16",
        compute_dtype: str = "bf16",
        norm_eps: float = 1e-6,
        quantization: str = "none",
        num_experts: int = 0,
        top_k: int = 0,
        moe_intermediate_size: int = 0,
        num_shared_experts: int = 0,
        expert_routing: tuple[float, ...] = _UNIFORM_EXPERT_ROUTING,
        expert_routing_source: str = "declared",
        mla: Slot[MlaSpec] = EMPTY_SLOT,
        tie_word_embeddings: bool = False,
        layer_plans: Iterable[LayerPlan] = LayerSequence(),
        state_bytes_per_request: float = 0.0,
        catalog_facts: tuple[tuple[str, JsonValue], ...] = (),
        quant: Slot[QuantSpec] = EMPTY_SLOT,
        vision: Slot[VisionSpec] = EMPTY_SLOT,
        engram: Slot[EngramSpec] = EMPTY_SLOT,
        auxiliary: Slot[AuxiliarySpec] = EMPTY_SLOT,
        body_layers: int = 0,
        accounting_scope: str = "text_backbone",
        zero_expert_num: int = 0,
        checkpoint_repo_id: str = "",
        source_model_type: str = "",
        domain: ModelDomainKind = "",
        use_cla: bool = False,
        language_model_only: bool = False,
        checkpoint_quant_declared: bool = False,
        max_position_embeddings: int = 0,
        mrope_section: Slot[tuple[int, ...]] = EMPTY_SLOT,
        coverage: ModelCoverageReport = _DEFAULT_MODEL_COVERAGE,
        cache_policy: ModelCachePolicy = _DEFAULT_MODEL_CACHE_POLICY,
        lowering_hints: ModelLoweringHints = _DEFAULT_MODEL_LOWERING_HINTS,
    ) -> None:
        scope = str(accounting_scope) if accounting_scope else "text_backbone"
        if scope not in ACCOUNTING_SCOPES:
            raise ModelingError(f"model_accounting_scope_unknown:{scope}")
        _ModelSpecFields.__init__(
            self,
            name=name,
            layers=layers,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            vocab_size=vocab_size,
            attention=attention,
            ffn=ffn,
            num_kv_heads=num_kv_heads,
            activation_dtype=activation_dtype,
            weight_dtype=weight_dtype,
            kv_dtype=kv_dtype,
            compute_dtype=compute_dtype,
            norm_eps=norm_eps,
            quantization=quantization,
            num_experts=num_experts,
            top_k=top_k,
            moe_intermediate_size=moe_intermediate_size,
            num_shared_experts=num_shared_experts,
            expert_routing=expert_routing,
            expert_routing_source=expert_routing_source,
            mla=mla,
            tie_word_embeddings=tie_word_embeddings,
            layer_plans=LayerSequence.from_layers(layer_plans),
            state_bytes_per_request=state_bytes_per_request,
            catalog_facts=catalog_facts,
            quant=quant,
            vision=vision,
            engram=engram,
            auxiliary=auxiliary,
            body_layers=body_layers,
            accounting_scope=scope,
            zero_expert_num=zero_expert_num,
            checkpoint_repo_id=checkpoint_repo_id,
            source_model_type=source_model_type,
            domain=domain,
            use_cla=use_cla,
            language_model_only=language_model_only,
            checkpoint_quant_declared=checkpoint_quant_declared,
            max_position_embeddings=max_position_embeddings,
            mrope_section=mrope_section,
            coverage=coverage,
            cache_policy=cache_policy,
            lowering_hints=lowering_hints,
        )

    @property
    def fact_normalization(self) -> str:
        """Declared normalization kind from ``catalog_facts``."""
        for key, value in reversed(self.catalog_facts):
            if key == "normalization" and isinstance(value, str):
                return value
        return ""

    @property
    def fact_qk_norm_scope(self) -> str:
        """Declared QK-norm scope from ``catalog_facts``."""
        for key, value in reversed(self.catalog_facts):
            if key == "qk_norm_scope" and isinstance(value, str):
                return value
        return ""

    @property
    def fact_need_fp32_gate(self) -> bool:
        """Whether ``catalog_facts`` requires FP32 router gating."""
        for key, value in reversed(self.catalog_facts):
            if key == "need_fp32_gate" and isinstance(value, bool):
                return value
        return False

    @property
    def fact_model_type(self) -> str:
        """Declared checkpoint ``model_type`` from ``catalog_facts``."""
        for key, value in reversed(self.catalog_facts):
            if key == "model_type" and isinstance(value, str):
                return value
        return ""

    @property
    def is_standalone_draft(self) -> bool:
        return bool(self.auxiliary.present and self.auxiliary.value.standalone_draft)

    @property
    def has_optional_draft(self) -> bool:
        return bool(
            self.auxiliary.present
            and not self.auxiliary.value.standalone_draft
            and (self.auxiliary.value.mtp.present or self.auxiliary.value.dspark.present)
        )

    @staticmethod
    def canonicalize_fields(raw: Mapping[str, JsonValue]) -> JsonObject:
        raw = _mapping(raw, "model_invalid")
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
        result: JsonObject = {}
        for key, item in raw.items():
            name = aliases.get(key, key)
            if name in result and result[name] != item:
                raise ModelingError(f"model_field_alias_conflict:{name}")
            result[name] = item
        return result

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accounting_scope": encode(self.accounting_scope),
            "activation_dtype": encode(self.activation_dtype),
            "attention": encode(self.attention),
            "auxiliary": encode(self.auxiliary),
            "body_layers": encode(self.body_layers),
            "cache_policy": encode(self.cache_policy),
            "catalog_facts": encode(self.catalog_facts),
            "checkpoint_quant_declared": encode(self.checkpoint_quant_declared),
            "checkpoint_repo_id": encode(self.checkpoint_repo_id),
            "compute_dtype": encode(self.compute_dtype),
            "coverage": encode(self.coverage),
            "domain": encode(self.domain),
            "engram": encode(self.engram),
            "expert_routing": encode(self.expert_routing),
            "expert_routing_source": encode(self.expert_routing_source),
            "ffn": encode(self.ffn),
            "head_dim": encode(self.head_dim),
            "hidden_size": encode(self.hidden_size),
            "intermediate_size": encode(self.intermediate_size),
            "kv_dtype": encode(self.kv_dtype),
            "language_model_only": encode(self.language_model_only),
            "layer_plans": encode(self.layer_plans.layers),
            "layers": encode(self.layers),
            "lowering_hints": encode(self.lowering_hints),
            "max_position_embeddings": encode(self.max_position_embeddings),
            "mla": encode(self.mla),
            "moe_intermediate_size": encode(self.moe_intermediate_size),
            "mrope_section": encode(self.mrope_section),
            "name": encode(self.name),
            "norm_eps": encode(self.norm_eps),
            "num_experts": encode(self.num_experts),
            "num_heads": encode(self.num_heads),
            "num_kv_heads": encode(self.num_kv_heads),
            "num_shared_experts": encode(self.num_shared_experts),
            "quant": encode(self.quant),
            "quantization": encode(self.quantization),
            "source_model_type": encode(self.source_model_type),
            "state_bytes_per_request": encode(self.state_bytes_per_request),
            "tie_word_embeddings": encode(self.tie_word_embeddings),
            "top_k": encode(self.top_k),
            "use_cla": encode(self.use_cla),
            "vision": encode(self.vision),
            "vocab_size": encode(self.vocab_size),
            "weight_dtype": encode(self.weight_dtype),
            "zero_expert_num": encode(self.zero_expert_num),
        }

    @property
    def attention_label(self) -> str:
        return self.attention

    def to_dict(self) -> JsonObject:
        data = self.canonical_fields(project_json)
        data["catalog_facts"] = {key: project_json(value) for key, value in self.catalog_facts}
        return data

@dataclass(frozen=True, slots=True)
class SloSpec:
    ttft_ms: Slot[float] = EMPTY_SLOT
    tpot_ms: Slot[float] = EMPTY_SLOT
    itl_ms: Slot[float] = EMPTY_SLOT
    e2e_ms: Slot[float] = EMPTY_SLOT

    @classmethod
    def from_mapping(cls, value: JsonValue) -> SloSpec:
        value = normalize_json(value)
        if value is JsonNull.NULL:
            return cls()
        raw = _mapping(value, "slo_invalid")
        _unknown(raw, {"ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"}, "slo")
        result = cls(
            ttft_ms=_optional_positive(raw.get("ttft_ms", JsonNull.NULL), "slo.ttft_invalid"),
            tpot_ms=_optional_positive(raw.get("tpot_ms", JsonNull.NULL), "slo.tpot_invalid"),
            itl_ms=_optional_positive(raw.get("itl_ms", JsonNull.NULL), "slo.itl_invalid"),
            e2e_ms=_optional_positive(raw.get("e2e_ms", JsonNull.NULL), "slo.e2e_invalid"),
        )
        return result

    def to_dict(self) -> JsonObject:
        return self.wire_fields(project_json)

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "ttft_ms": encode(self.ttft_ms), "tpot_ms": encode(self.tpot_ms),
            "itl_ms": encode(self.itl_ms), "e2e_ms": encode(self.e2e_ms),
        }


def _optional_positive(value: JsonValue, reason: str) -> Slot[float]:
    if value is JsonNull.NULL:
        return EMPTY_SLOT
    return Slot.of(_positive_float(value, reason))


@dataclass(frozen=True, slots=True)
class _RequestSpecFields:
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


@dataclass(frozen=True, slots=True, init=False)
class RequestSpec(_RequestSpecFields):


    def __init__(
        self,
        request_id: str,
        arrival_ms: float,
        prompt_tokens: int,
        output_tokens: int,
        prefix_tokens: int = 0,
        priority: int = 0,
        text_prompt_tokens: int = 0,
        media_tokens: int = 0,
        media_encoded: bool = False,
        chain_id: int = 0,
        gap_ms: float = 0.0,
        prefix_cache_key: str = "",
    ) -> None:
        arrival_ms = _request_number("arrival_ms", arrival_ms)
        gap_ms = _request_number("gap_ms", gap_ms)
        _RequestSpecFields.__init__(
            self,
            request_id=request_id,
            arrival_ms=arrival_ms,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            prefix_tokens=prefix_tokens,
            priority=priority,
            text_prompt_tokens=text_prompt_tokens,
            media_tokens=media_tokens,
            media_encoded=media_encoded,
            chain_id=chain_id,
            gap_ms=gap_ms,
            prefix_cache_key=prefix_cache_key,
        )
        _validate_request(self)


    @classmethod
    def from_mapping(cls, value: JsonValue, index: int) -> RequestSpec:
        raw = _mapping(normalize_json(value), f"workload.requests[{index}]_invalid")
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
            if key in raw and raw[key] is JsonNull.NULL:
                _request_int(label, JsonNull.NULL, minimum=minimum, reason="workload")
        text = raw.get("text_prompt_tokens", raw.get("text_tokens", JsonNull.NULL))
        total = raw.get("prompt_tokens", raw.get("prompt_len", JsonNull.NULL))
        if text is JsonNull.NULL:
            prompt = _request_int("prompt_tokens", total, minimum=1, reason="workload")
            text_prompt = max(0, prompt - media_tokens)
        else:
            text_prompt = _request_int("text_prompt_tokens", text, reason="workload")
            prompt = text_prompt + media_tokens
            if total is not JsonNull.NULL and _request_int("prompt_tokens", total, minimum=1, reason="workload") != prompt:
                raise ModelingError("workload.text_media_prompt_mismatch")
        flags = raw.get("media_encoded", False)
        cache_key = raw.get("prefix_cache_key", "")
        if not isinstance(request_id, str):
            raise ModelingError(f"workload_request_id_invalid:type={type(request_id).__name__}")
        if type(flags) is not bool:
            raise ModelingError(f"workload_media_encoded_invalid:type={type(flags).__name__}")
        if not isinstance(cache_key, str):
            raise ModelingError(f"workload_prefix_cache_key_invalid:type={type(cache_key).__name__}")
        return cls(
            request_id=request_id,
            arrival_ms=_request_number("arrival_ms", raw.get("arrival_ms", 0.0)),
            prompt_tokens=prompt,
            output_tokens=_request_int(
                "output_tokens", raw.get("output_tokens", raw.get("output_len", JsonNull.NULL)), minimum=1,
            ),
            prefix_tokens=_request_int("prefix_tokens", raw.get("prefix_tokens", raw.get("prefix_len", 0))),
            priority=_request_int("priority", raw.get("priority", 0)),
            text_prompt_tokens=text_prompt, media_tokens=media_tokens, media_encoded=flags,
            chain_id=_request_int("chain_id", raw.get("chain_id", _OPEN_LOOP_CHAIN)),
            gap_ms=_request_number("gap_ms", raw.get("gap_ms", 0.0)),
            prefix_cache_key=cache_key,
        )

    def to_dict(self) -> JsonObject:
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

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "request_id": encode(self.request_id),
            "arrival_ms": encode(self.arrival_ms),
            "prompt_tokens": encode(self.prompt_tokens),
            "output_tokens": encode(self.output_tokens),
            "prefix_tokens": encode(self.prefix_tokens),
            "priority": encode(self.priority),
            "text_prompt_tokens": encode(self.text_prompt_tokens),
            "media_tokens": encode(self.media_tokens),
            "media_encoded": encode(self.media_encoded),
            "chain_id": encode(self.chain_id),
            "gap_ms": encode(self.gap_ms),
            "prefix_cache_key": encode(self.prefix_cache_key),
        }

@dataclass(frozen=True, slots=True)
class _WorkloadSpecFields:
    requests: tuple[RequestSpec, ...]
    synthetic: bool = False


@dataclass(frozen=True, slots=True, init=False)
class WorkloadSpec(_WorkloadSpecFields):


    def __init__(
        self,
        requests: tuple[RequestSpec, ...],
        synthetic: bool = False,
        *,
        _pure_model: bool = False,
    ) -> None:
        requests = _sequence_snapshot(requests, "workload.requests_invalid")
        _WorkloadSpecFields.__init__(
            self,
            requests=requests,
            synthetic=synthetic,
        )
        if not (_pure_model and not requests and not synthetic):
            _validate_workload(self, RequestSpec)


    @classmethod
    def _pure_model_sentinel(cls) -> WorkloadSpec:
        """Represent absent workload geometry only for pure-model parsing."""
        return cls((), _pure_model=True)

    @classmethod
    def from_mapping(cls, value: JsonValue) -> WorkloadSpec:
        raw = _mapping(normalize_json(value), "workload_invalid")
        _unknown(raw, {"requests", "num_requests", "prompt_tokens", "prompt_len", "output_tokens",
                       "output_len", "arrival_interval_ms", "prefix_tokens", "synthetic"}, "workload")
        items = raw.get("requests", JsonNull.NULL)
        if items is not JsonNull.NULL:
            if not isinstance(items, list) or not items:
                raise ModelingError("workload.requests_invalid")
            requests = tuple(RequestSpec.from_mapping(item, i) for i, item in enumerate(items))
            synthetic = bool(raw.get("synthetic", False))
        else:
            count = _int(raw.get("num_requests", JsonNull.NULL), "workload.num_requests_required", minimum=1)
            prompts = _lengths(raw.get("prompt_tokens", raw.get("prompt_len", JsonNull.NULL)), count, "workload.prompt_tokens_invalid")
            outputs = _lengths(raw.get("output_tokens", raw.get("output_len", JsonNull.NULL)), count, "workload.output_tokens_invalid")
            prefixes = _lengths(raw.get("prefix_tokens", 0), count, "workload.prefix_tokens_invalid", minimum=0)
            interval = _positive_float(raw.get("arrival_interval_ms", 0.0), "workload.arrival_interval_invalid", allow_zero=True)
            requests = tuple(
                RequestSpec(f"r{i}", i * interval, prompts[i], outputs[i], prefixes[i])
                for i in range(count)
            )
            synthetic = bool(raw.get("synthetic", True))
        return cls(requests=requests, synthetic=synthetic)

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
            limit = runtime.max_num_input_tokens
            budget = min(runtime.max_num_batched_tokens, limit.value_or(runtime.max_num_batched_tokens))
            if not runtime.enable_chunked_prefill and uncached > budget:
                raise ModelingError("prompt_exceeds_batch_budget_without_chunking")

    def to_dict(self) -> JsonObject:
        return {
            "requests": [request.to_dict() for request in self.requests],
            "num_requests": len(self.requests),
            "synthetic": self.synthetic,
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "requests": encode(self.requests),
            "synthetic": encode(self.synthetic),
        }

def _lengths(value: JsonValue, count: int, reason: str, *, minimum: int = 1) -> list[int]:
    if isinstance(value, list):
        if len(value) != count:
            raise ModelingError(f"{reason}:length")
        return [_int(item, reason, minimum=minimum) for item in value]
    return [_int(value, reason, minimum=minimum)] * count

__all__ = ["LayerPlan", "MlaSpec", "ModelSpec", "SloSpec", "RequestSpec", "WorkloadSpec"]
