# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Translate legacy serving declarations into simulator vocabulary."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path

from mindie_agent.sim.catalog.draft_spec import normalize_speculative_method
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    decode_json_object,
    is_wire_null,
)

_FIELDS = {
    "vllm_ascend_commit": "stack_source_revision",
    "vllm_ascend_package": "stack_package",
    "vllm_ascend_device_op_sha256": "device_op_source_sha256",
    "vllm_ascend_layernorm_sha256": "layernorm_source_sha256",
    "vllm_commit": "engine_source_revision",

    "additional_config": "stack_extra_config",
    "enable_dbo": "dual_batch_overlap",
    "finegrained_tp": "scoped_tp",
    "finegrained_tp_config": "scoped_tp_config",
    "lmhead_tp_enable": "lm_head_tp_enabled",
    "vllm_ascend_sequence_parallel": "stack_sequence_parallel",
    "vllm_impl": "stack_impl",
    "vllm_version": "stack_version",
    "deepep_enabled": "ep_alltoall_enabled",
    "deepep_mode": "ep_transport_mode",
    "deepep_high_throughput": "ep_alltoall_high_throughput",
    "deepep_overlap_ratio": "ep_overlap_ratio",
    "deepep_ranks_per_node": "ep_ranks_per_node",
    "vllm_ascend_track": "upstream_track",
    "vllm_ascend_ref": "upstream_ref",
}
_LABELS = {
    "deepep": "ep_alltoall",
    "deepep_low_latency": "ep_alltoall_low_latency",
    "deepep_high_throughput": "ep_alltoall_high_throughput",
    "deepep_normal": "ep_alltoall_normal",
    "moe_deepep_low_latency": "moe_ep_alltoall_low_latency",
    "moe_deepep_normal": "moe_ep_alltoall_normal",
    "deepep_dispatch": "ep_alltoall_dispatch",
    "deepep_combine": "ep_alltoall_combine",
    "deepep_dispatch_copy_epilogue": "ep_alltoall_dispatch_copy_epilogue",
    "deepep_combine_reduce_epilogue": "ep_alltoall_combine_reduce_epilogue",
    "vllm_ngram": "ngram",
    "mooncake": "kv_handoff",
    "mooncake_v1": "kv_handoff_v1",
    "mooncake_v2": "kv_handoff_v2",
    "mooncake_push": "kv_handoff_push",
    "mooncake_hybrid": "kv_handoff_hybrid",
    "mooncake_d2rh": "kv_handoff_d2rh",
    "FULL_DECODE_ONLY": "DECODE_ONLY_GRAPH_CAPTURE",
    "full_decode_only": "decode_only_graph_capture",
    "vllm_ascend_csrc": "ascend_custom_ops",
}
# Stable public aliases for the adapter's native callers.
_IMPLEMENTATIONS = {
    "vllm_ascend_attention_c8_mxfp": "ascend_attention_c8_mxfp",
    "vllm_ascend_kda_gate_prepare": "ascend_kda_gate_prepare",
    "vllm_ascend_kda_fwd_h": "ascend_kda_fwd_h",
    "vllm_ascend_mc2_tp": "ascend_mc2_tp",
    "vllm_ascend_mlapo_decode": "ascend_mlapo_decode",
    "vllm_quant_lightning_indexer_v2": "ascend_quant_lightning_indexer_v2",
    "vllm_candidate_tiler": "upstream_candidate_tiler",
    "vllm_ascend.ops.triton.kda.kda.chunk_kda": "triton_chunk_kda",
    "vllm_ascend.ops.triton.kda.kda.fused_recurrent_kda": "triton_recurrent_kda",
    "vllm_ascend.ops.triton.fused_gdn_gating.fused_gdn_gating_patch": "triton_fused_gdn_gating",

    "vllm_ascend_group_list_prefix": "ascend_group_list_prefix",
    "vllm_ascend_cann_keypool_caller": "ascend_cann_keypool_caller",
    "vllm_ascend_sparse_mla_metadata": "ascend_sparse_mla_metadata",
    "vllm_ascend_mc2_unfused_w8a8": "ascend_mc2_unfused_w8a8",
    "vllm_ascend_mla_head_padding": "ascend_mla_head_padding",
    "vllm_ascend_cann_compressor": "ascend_cann_compressor",
    "vllm_ascend_draft_context_prolog_v3": "ascend_draft_context_prolog_v3",
    "vllm_ascend_kda_mixed_projection": "ascend_kda_mixed_projection",
    "vllm_ascend_recurrent_kda_arch22": "ascend_recurrent_kda_arch22",
    "vllm_ascend_recurrent_kda_arch35": "ascend_recurrent_kda_arch35",
    "vllm_ascend_fla_kda_recurrent": "ascend_fla_kda_recurrent",
    "vllm_ascend_gdn_decode": "ascend_gdn_decode",
    "vllm_ascend_native_norm": "ascend_native_norm",
    "vllm_ascend_attn_res_prefix": "ascend_attn_res_prefix",
    "vllm_ascend_kda_in_kernel_gates": "ascend_kda_in_kernel_gates",
    "vllm_ascend_kda_chunk_state": "ascend_kda_chunk_state",
    "vllm_ascend_kda_chunk_prepare_state": "ascend_kda_chunk_prepare_state",
    "vllm_ascend_mla_prolog_v3": "ascend_mla_prolog_v3",
    "vllm_ascend_sparse_kv_offload": "ascend_sparse_kv_offload",
}
_IMPLEMENTATIONS.update({
    "aclnn_mixed_quant_sparse_flash_mla": "cann_mixed_quant_sparse_flash_mla",
    "vllm_ascend_cann_gating": "ascend_cann_gating",
    "vllm_ascend_gdn_fused_gating": "ascend_gdn_fused_gating",
    "vllm_ascend_native_norm_quant": "ascend_native_norm_quant",
    "vllm_ascend_mla_prolog_v4": "ascend_mla_prolog_v4",
    "vllm_ascend_sharedkv_scfa": "ascend_sharedkv_scfa",
})
_VALUE_FIELDS = frozenset({
    "mode", "cudagraph_mode", "graph_capture_mode", "captured_execution_mode", "capture_mode",
    "all2all_backend", "ep_transport_mode", "protocol", "kv_connector", "implementation",
    "recipe", "recipe_id", "backend", "backend_kind", "supported_recipe_ids", "variant",
})


def normalize_runtime_wire(payload: Mapping[str, JsonValue]) -> JsonObject:
    def normalize(value: JsonValue, *, field: str, kernels: bool) -> JsonValue:
        if field == "metadata" and isinstance(value, list):
            pairs: JsonObject = {}
            for pair in value:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                    raise ModelingError("stack_wire_metadata_pair_invalid")
                pairs[pair[0]] = pair[1]
            value = pairs
        if isinstance(value, dict):
            return normalize_record(value, field=field, kernels=kernels)
        if isinstance(value, list):
            return [normalize(item, field=field, kernels=kernels) for item in value]
        if isinstance(value, str) and (field in _VALUE_FIELDS or kernels):
            return _LABELS.get(value, _IMPLEMENTATIONS.get(value, value))
        return value

    def normalize_record(value: Mapping[str, JsonValue], *, field: str, kernels: bool) -> JsonObject:
        if field == "compilation_config":
            match value.get("cudagraph_mode"):
                case str() as mode if mode in _LABELS:
                    return {**value, "cudagraph_mode": _LABELS[mode]}
                case _:
                    return dict(value)
        result: JsonObject = {}
        for wire_key, item in value.items():
            normalized: JsonValue
            key = _FIELDS.get(wire_key, wire_key)
            if not field and wire_key in {"enable_dbo", "lmhead_tp_enable"}:
                key = wire_key
            if (field == "speculative_config" and key == "method") or key == "spec_method":
                method = "" if is_wire_null(item) else item
                if not isinstance(method, str):
                    raise ModelingError("stack_wire_speculative_method_invalid")
                method = method.strip().lower()
                method_slot = normalize_speculative_method(_LABELS.get(method, method))
                normalized = method_slot.value if method_slot.present else JsonNull.NULL
            else:
                normalized = normalize(item, field=key, kernels=kernels or key == "kernels")
            if key in result and result[key] != normalized:
                raise ModelingError(f"stack_wire_field_conflict:{key}")
            result[key] = normalized
        return result

    return normalize_record(payload, field="", kernels=False)


_ABI_WIRE_FIELDS = {"upstream_track": "vllm_ascend_track", "upstream_ref": "vllm_ascend_ref"}
_ABI_WIRE_BACKENDS = {"ascend_custom_ops": "vllm_ascend_csrc"}


def encode_abi_wire(payload: Mapping[str, JsonValue]) -> JsonObject:
    """Preserve the original wire names covered by sealed ABI catalog digests."""
    wire = {_ABI_WIRE_FIELDS.get(key, key): value for key, value in payload.items()}
    if isinstance(backend := wire.get("backend_kind"), str):
        wire["backend_kind"] = _ABI_WIRE_BACKENDS.get(backend, backend)
    return wire


def normalize_abi_wire(payload: Mapping[str, JsonValue]) -> JsonObject:
    """Normalize the adapter's fields and labels while retaining binary ABI identifiers."""
    return normalize_runtime_wire(payload)


_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "_data" / "stacks" / "vllm_ascend.json"
_MAX_MANIFEST_BYTES = 50 * 1024 * 1024


_cache_manifest: Callable[[Callable[[], dict[str, SourceRef]]], Callable[[], dict[str, SourceRef]]] = cache


@_cache_manifest
def load_manifest_provenance_index() -> dict[str, SourceRef]:
    """Read the packaged stack's sealed provenance records."""
    with _MANIFEST_PATH.open("rb") as manifest:
        encoded = manifest.read(_MAX_MANIFEST_BYTES + 1)
    if len(encoded) > _MAX_MANIFEST_BYTES:
        raise ModelingError("vllm_ascend_manifest_exceeds_50_mib")
    document = decode_json_object(encoded.decode("utf-8"))
    if document.get("schema") != "mindie-sim.stack-manifest/2":
        raise ModelingError("vllm_ascend_manifest_schema_invalid")
    bindings = document.get("bindings")
    if not isinstance(bindings, list):
        raise ModelingError("vllm_ascend_manifest_bindings_invalid")
    index: dict[str, SourceRef] = {}
    for position, binding in enumerate(bindings):
        ref = binding.get("provenance") if isinstance(binding, dict) else None
        if not isinstance(ref, dict):
            raise ModelingError(f"vllm_ascend_manifest_provenance_invalid:{position}")
        path, repository, revision, digest = (
            ref.get(key) for key in ("relative_path", "repository", "revision", "source_sha256")
        )
        if not (
            isinstance(path, str) and path.strip()
            and isinstance(repository, str) and repository.strip()
            and isinstance(revision, str) and revision.strip()
            and isinstance(digest, str) and digest.strip()
        ):
            raise ModelingError(f"vllm_ascend_manifest_provenance_invalid:{position}")
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ModelingError(f"vllm_ascend_manifest_source_sha256_invalid:{position}")
        norm_path = path.strip().lstrip("./")
        index.setdefault(norm_path, SourceRef(repository, revision, norm_path, digest))
    return index
