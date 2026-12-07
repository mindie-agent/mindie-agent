# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Versioned CANN ABI evidence, eligibility, and pinned-stack compatibility."""

from dataclasses import replace

import pytest
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.contracts.cann_abi import CANN_VERSION_TIMELINE, parse_cann_version
from mindie_agent.sim.backends.abi_registry import default_abi_registry, parse_abi_snapshot
from mindie_agent.sim.schema.abi import (
    ABI_MATRIX_SCHEMA,
    AbiQueryKey,
    OperandPortSig,
)
from mindie_agent.sim.schema.common import ModelingError

pytestmark = pytest.mark.tier0
QFA_PROVIDER = "cann_ops_transformer.ops.quant_flash_attn"
PROVIDERS = frozenset({"cann_ops_transformer"})


def test_release_timeline_and_evidence():
    releases = [parse_cann_version(tag) for tag in CANN_VERSION_TIMELINE]
    assert releases == sorted(releases)
    assert parse_cann_version("8.0.RC1") < parse_cann_version("8.0")
    assert parse_cann_version("26.2.RC1") == parse_cann_version("26.2.rc1")

    registry = default_abi_registry()
    old = registry.snapshot_for("A3", "8.0.RC1")
    old_ids = {entry.abi_id for entry in old.entries}
    assert {"aclnnFusedInferAttentionScore", "hcom_allReduce"} <= old_ids
    assert "aclnnMlaPrologV4WeightNz" not in old_ids
    assert registry.snapshot_for("A5", "8.5").entries == ()
    early_a5 = registry.snapshot_for("A5", "9.2")
    assert "aclnnMixedQuantSparseFlashMla" in {entry.abi_id for entry in early_a5.entries}
    assert QFA_PROVIDER not in {entry.abi_id for entry in early_a5.entries}

    gating, = old.catalog.entries_for("aclnnMoeGatingTopK")
    assert gating.verification_basis(parse_cann_version("9.3")).value == "verified_shipping"
    assert gating.verification_basis(parse_cann_version("26.2.RC1")).value == "verified_shipping"
    assert gating.verification_basis(parse_cann_version("26.2.0")).value == "range_inferred_shipping"
    bounded = replace(gating, max_cann_version=Slot.of(parse_cann_version("26.2.rc1")))
    assert bounded.supports_cann_version(parse_cann_version("26.2.rc1"))
    assert not bounded.supports_cann_version(parse_cann_version("26.2.0"))
    with pytest.raises(ModelingError, match="verified_version_outside_window"):
        replace(bounded, max_cann_version=Slot.of(parse_cann_version("9.3")))


@pytest.mark.parametrize("arch", ["A2", "A3", "A5"])
def test_catalog_seal_and_shipping_mm_reduce_scatter(arch):
    registry = default_abi_registry()
    assert registry.get_snapshot(arch).schema_version == ABI_MATRIX_SCHEMA
    selected = registry.snapshot_for(arch, "9.3")
    assert selected.catalog.schema_version == ABI_MATRIX_SCHEMA
    assert parse_abi_snapshot(selected.catalog.to_dict()) == selected.catalog
    document = selected.catalog.to_dict()
    document["entries"][0]["optional_provider_pkg"] = "another_provider"
    with pytest.raises(ModelingError, match="abi_catalog_sha256_mismatch"):
        parse_abi_snapshot(document)

    dense, = (
        entry for entry in selected.entries
        if entry.abi_id == "aclnnMatmulReduceScatterV2" and entry.upstream_track == "merged"
    )
    assert {row[0].split(":")[1] for row in dense.dtype_tuple} == {"bf16", "fp16"}
    assert dense.allowed_world_sizes == {2, 4, 8}
    assert (dense.shape_constraints.k_min, dense.shape_constraints.k_max_exclusive) == (256, 65535)
    assert dense.shape_constraints.require_m_divisible_by_ws and not dense.allow_bias
    assert dense.required_stack_pass_id == "mm_reduce_scatter_fusion"
    assert "aclnnMegaMoe" not in {entry.abi_id for entry in selected.entries}
    with_provider = registry.snapshot_for(arch, "9.3", installed_providers=PROVIDERS)
    assert "aclnnMegaMoe" in {entry.abi_id for entry in with_provider.entries}


@pytest.mark.parametrize("release", ["9.3", "26.2.RC1"])
def test_qfa_admission_requires_a5_release_provider_and_joint_io(release):
    registry = default_abi_registry()
    selected = registry.snapshot_for("A5", release, installed_providers=PROVIDERS)
    qfa, = (entry for entry in selected.entries if entry.abi_id == QFA_PROVIDER)
    assert qfa.symbol_or_kernel == "aclnnQuantFlashAttn"
    assert qfa.device_kernel_expansion == ("QuantFlashAttn",)
    assert qfa.verification_basis(selected.cann_version).value == "verified_shipping"
    assert {row[3].split(":")[2] for row in qfa.dtype_tuple} == {"TND", "N2TGD"}

    operands = (
        OperandPortSig.create("q", "fp8_e4m3fn", "TND", False, (8, 8, 128), "mx_fp8", (32,), "fp8_e8m0", ()),
        *(OperandPortSig.create(role, "fp8_e4m3fn", "PA_NZ", False, (2, 1, 4, 512, 32), "mx_fp8", (32,), "fp8_e8m0", ())
          for role in ("k", "v")),
        OperandPortSig.create("q_descale", "fp8_e8m0", "N2TGD", False, (1, 4, 8, 2, 2), "none", (), "none", ()),
        *(OperandPortSig.create(role, "fp8_e8m0", "PA_NZ", False, (2, 1, 2, 512, 2), "none", (), "none", ())
          for role in ("k_descale", "v_descale")),
        OperandPortSig.create("block_table", "int32", "ND", False, (1, 2), "none", (), "none", ()),
    )
    output = OperandPortSig.create("attn_out", "bf16", "TND", False, (8, 8, 128), "none", (), "none", ())
    query = AbiQueryKey.create(
        soc_arch="A5", sku_id=selected.catalog.sku_id, abi_id=QFA_PROVIDER,
        graph_motif=qfa.graph_motif, model_scope="target", draft_quant_mode="none",
        pr_track="shipping", operands=operands, outputs=(output,), rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False,
        has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="mxfp8", has_kpool_indexer=False, dcp_size=1,
        is_act_and_mul=False, enabled_stack_passes=frozenset(), stack_or_cann_version=release,
    )
    assert registry.verify(query).status == "rejected_abi"
    admitted = registry.verify(query, installed_providers=PROVIDERS)
    assert admitted.status == "admitted_shipping"
    assert admitted.probe_manifest_sha256 == selected.catalog.payload_sha256
    if selected.cann_version == parse_cann_version("9.3"):
        pinned = replace(query, stack_or_cann_version=selected.catalog.stack_or_cann_version)
        assert registry.verify(pinned).status == "rejected_abi"
        assert registry.verify(pinned, installed_providers=PROVIDERS).matched_entry_id == admitted.matched_entry_id
    wrong_dtype = replace(query, outputs=(replace(output, dtype="fp32"),))
    assert "output_tuple_mismatch" in registry.verify(wrong_dtype, installed_providers=PROVIDERS).rejection_reason
    for arch, version in (("A5", "9.2"), ("A2", release), ("A3", release)):
        rejected = replace(query, soc_arch=arch, sku_id=registry.get_snapshot(arch).sku_id, stack_or_cann_version=version)
        assert registry.verify(rejected, installed_providers=PROVIDERS).status == "rejected_abi"
