# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ABI projection tests for the A3 P253 recurrent and sparse attention wrappers."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig


def _port(name: str, shape: tuple[int, ...], dtype: str = "int32") -> OperandPortSig:
    quant = "none" if dtype == "int32" else "dense"
    return OperandPortSig.create(name, dtype, "ND", False, shape, quant, (), "none", ())


def _query(symbol: str, inputs: tuple[OperandPortSig, ...], outputs: tuple[OperandPortSig, ...]) -> AbiQueryKey:
    return AbiQueryKey.create(
        soc_arch="A3", sku_id="Ascend910_9362", abi_id=symbol, graph_motif="attention", model_scope="target",
        draft_quant_mode="none", pr_track="shipping", operands=inputs, outputs=outputs, rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False,
        has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="bf16", has_kpool_indexer=False, dcp_size=1,
        is_act_and_mul=False, enabled_stack_passes=frozenset(), stack_or_cann_version="9.3.0.P253",
    )


@pytest.mark.tier0
def test_recurrent_v2_requires_initial_offset_and_token_or_checkpoint_slots() -> None:
    reg = default_abi_registry()
    inputs = (
        _port("query", (6, 4, 128), "bf16"), _port("key", (6, 4, 128), "bf16"),
        _port("value", (6, 8, 128), "bf16"), _port("beta", (6, 8), "bf16"),
        _port("state", (9, 8, 128, 128), "fp32"), _port("actual_seq_lengths", (3,)),
        _port("ssm_state_indices", (2, 3)), _port("g", (6, 8), "bf16"),
        _port("num_accepted_tokens", (2,)), _port("A_log", (8,), "fp32"), _port("dt_bias", (8,), "fp32"),
    )
    query = _query(symbols.RecurrentGatedDeltaRuleV2, inputs, (_port("out", (6, 8, 128), "bf16"),))
    assert reg.verify(query).status == "admitted_shipping"
    flat = tuple(replace(pt, shape=(6,)) if pt.role == "ssm_state_indices" else pt for pt in inputs)
    assert reg.verify(replace(query, operands=flat)).status == "admitted_shipping"
    for role, invalid in (
        ("query", (6, 3, 128)), ("actual_seq_lengths", (1,)), ("ssm_state_indices", (2,)),
        ("state", (9, 4, 128, 128)), ("num_accepted_tokens", (3,)), ("A_log", (4,)),
    ):
        malformed = tuple(replace(pt, shape=invalid) if pt.role == role else pt for pt in inputs)
        assert "fla_gdn_" in reg.verify(replace(query, operands=malformed)).rejection_reason


@pytest.mark.tier0
@pytest.mark.parametrize("ratio", [1, 4, 128])
def test_sharedkv_paged_planes_and_metadata_are_bound_by_compression(ratio: int) -> None:
    reg = default_abi_registry()
    lengths = (_port("cu_seqlens_q", (3,)), _port("seqused_kv", (2,)))
    metadata = _port("metadata", (1024,))
    schedule = _query(symbols.SparseAttnSharedkvMetadata, lengths, (metadata,))
    assert reg.verify(schedule).status == "admitted_shipping"
    assert "sharedkv_metadata_output" in reg.verify(replace(schedule, outputs=(_port("metadata", (1,)),))).rejection_reason
    q = _port("q", (2, 64, 512), "bf16")
    ports = [q, _port("ori_kv", (32, 128, 1, 512), "bf16")]
    if ratio > 1:
        ports.append(_port("cmp_kv", (2 * max(1, 16 // ratio), 128, 1, 512), "bf16"))
    if ratio == 4:
        ports.append(_port("cmp_sparse_indices", (2, 1, 512)))
    ports.append(_port("ori_block_table", (2, 16)))
    if ratio > 1:
        ports.append(_port("cmp_block_table", (2, max(1, 16 // ratio))))
    inputs = (*ports, *lengths, _port("sinks", (64,), "fp32"), metadata)
    outputs = (replace(q, role="out"), _port("softmax_lse", (0,), "fp32"))
    query = _query(symbols.SparseAttnSharedkv, inputs, outputs)
    assert reg.verify(query).status == "admitted_shipping"
    assert reg.verify(replace(query, outputs=outputs[:1])).status == "rejected_abi"
    wrong_page = tuple(replace(pt, shape=(32, 129, 1, 512)) if pt.role == "ori_kv" else pt for pt in inputs)
    assert "sharedkv_ori_pages" in reg.verify(replace(query, operands=wrong_page)).rejection_reason
    wrong_meta = (*inputs[:-1], replace(metadata, shape=(1023,)))
    assert "sharedkv_query" in reg.verify(replace(query, operands=wrong_meta)).rejection_reason
    for symbol in (schedule.abi_id, query.abi_id):
        assert not reg.lookup(symbol, "A2") and not reg.lookup(symbol, "A5")
