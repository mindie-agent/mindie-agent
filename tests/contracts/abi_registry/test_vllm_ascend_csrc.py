# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate SIG-06 ABI signatures against profiler and simulator data.

[Role]
  Check identity coverage, slot parity and source-grounded wrapper metadata.

[Invariants]
  Profiler slots compare in declaration order. Each matrix architecture is checked.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Read checked-in fixtures without modifying them.
"""

import json
import re
import unittest
from pathlib import Path

from mindie_agent.contracts.abi_registry import all_registry_templates
from mindie_agent.contracts.abi_registry.fla_npu_torch_npu import TEMPLATES as TORCH_TEMPLATES
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import TEMPLATES
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, AbiSignatureRegistry

_PACKAGE = Path(__file__).resolve().parents[3] / "mindie_agent"
_REQUIRED_IDS = frozenset(
    [
        "CausalConv1d",
        "FusedRecurrentGatedDeltaRule",
        "GroupedMatmulSwigluQuant",
        "KvQuantSparseFlashAttention",
        "LightningIndexer",
        "VllmAscendQuantLightningIndexerV2",
        "MegaGdnDecode",
        "MqsmlaKernel",
        "PaMlaAttention",
        "SmlaVa",
        "SparseFlashAttention",
        "SparseFlashAttentionLse",
        "SparseFlashMla",
        "aclnnChunkGatedDeltaRuleFwdHVllm",
        "aclnnPagedAttention",
        "AddRmsNormBias",
        "ChunkKdaFwd",
        "RecurrentKda",
        "IndexerRegionScore",
        "KeyPool",
        "MsaIndexScore",
        "SparseAttnSharedkv",
        "dispatch_ffn_combine",
        "GenericBlockSparseAttentionMetadata",
        "LightningIndexerV2Metadata",
        "SparseFlashMlaMetadata",
        "VllmAscendQuantLightningIndexerV2Metadata",
    ]
)
_TORCH_MATRIX_IDS = {"AttnResFwd", "HcPost", "attn_res_fwd", "hc_pre_sinkhorn"}


class VllmAscendCsrcTests(unittest.TestCase):
    def setUp(self):
        self.by_id = {template.abi_id: template for template in TEMPLATES}

    def test_namespace_and_required_ids(self):
        self.assertEqual(len(TEMPLATES), len(self.by_id))
        self.assertLessEqual(_REQUIRED_IDS, self.by_id.keys())
        for template in TEMPLATES:
            with self.subTest(abi_id=template.abi_id):
                self.assertEqual(template.ecosystem, "vllm_ascend_csrc")
                self.assertTrue(
                    template.abi_id in _REQUIRED_IDS
                    or template.abi_id.startswith(("_C_ascend.", "vllm_ascend::"))
                )
                for slots, direction in ((template.inputs, "input"), (template.outputs, "output")):
                    for slot in slots:
                        self.assertEqual(slot.direction, direction)
                        self.assertTrue(slot.c_name)
                        self.assertTrue(slot.role)
                        if slot.undefined_means_null:
                            self.assertTrue(slot.optional)

    def test_profiler_slot_order(self):
        registry = _PACKAGE / "profiler/data/ascend_op_abi_registry.json"
        operators = json.loads(registry.read_text(encoding="utf-8"))["operators"]
        expected = _REQUIRED_IDS.intersection(operators)
        self.assertGreaterEqual(len(expected), 14)
        for abi_id in expected:
            with self.subTest(abi_id=abi_id):
                template = self.by_id[abi_id]
                spec = operators[abi_id]["c_abi_slots"]
                self.assertEqual([slot.name for slot in template.inputs], spec["input_slots"])
                self.assertEqual([slot.name for slot in template.outputs], spec["output_slots"])

    def test_matrix_coverage(self):
        torch_symbols = {
            symbol
            for template in TORCH_TEMPLATES
            for symbol in (template.abi_id, *template.aliases)
        }
        self.assertLessEqual(_TORCH_MATRIX_IDS, torch_symbols)
        self.assertFalse(_TORCH_MATRIX_IDS.intersection(self.by_id))
        supported = self.by_id.keys() | (_TORCH_MATRIX_IDS & torch_symbols)
        supported.update(alias for template in TEMPLATES for alias in template.aliases)
        supported.update(
            symbol
            for template in all_registry_templates()
            if template.ecosystem == "vllm_ascend_csrc"
            for symbol in (template.abi_id, *template.aliases)
        )
        for arch in ("a2", "a3", "a5"):
            path = _PACKAGE / f"sim/_data/abi/cann_abi_matrix_{arch}.json"
            entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
            matrix_ids = {
                entry["abi_id"] for entry in entries if entry["backend_kind"] == "vllm_ascend_csrc"
            }
            with self.subTest(arch=arch):
                self.assertTrue(matrix_ids)
                self.assertEqual(matrix_ids - supported, set())

    def test_source_citations_match_attribute_declarations(self):
        for template in TEMPLATES:
            kinds = {attr.name: attr.value_kind for attr in template.attrs}
            pinned_names = set()
            for fixed in template.callsite_fixed_attrs:
                with self.subTest(abi_id=template.abi_id, attr=fixed.attr_name):
                    self.assertEqual(fixed.framework, "vllm-ascend")
                    self.assertEqual(kinds[fixed.attr_name], fixed.value_kind)
                    self.assertNotIn(fixed.attr_name, pinned_names)
                    pinned_names.add(fixed.attr_name)
                    self.assertIsNotNone(
                        re.fullmatch(
                            r"vllm-ascend:vllm_ascend/[^#:]+[.]py#L[1-9][0-9]*", fixed.source_ref
                        )
                    )

    def test_wrapper_tensor_lists_and_out_parameters(self):
        grouped = self.by_id["_C_ascend.grouped_matmul_swiglu_quant_weight_nz_tensor_list"]
        self.assertEqual(
            [slot.name for slot in grouped.inputs if slot.is_list], ["weight", "weight_scale"]
        )
        self.assertEqual(
            [slot.name for slot in grouped.inputs if slot.optional], ["bias", "offset"]
        )
        dispatch = self.by_id["dispatch_ffn_combine"]
        self.assertEqual([slot.name for slot in dispatch.outputs], ["out", "expert_token_nums"])
        indexer = self.by_id["_C_ascend.npu_indexer_region_score.ids_out"]
        self.assertEqual([slot.name for slot in indexer.outputs], ["selected_region_ids"])
        self.assertEqual(
            {fixed.attr_name: fixed.value for fixed in indexer.callsite_fixed_attrs},
            {"cache_mode": 1, "mask_mode": 3, "sort_mode": 1},
        )

    def test_consolidated_aliases_resolve_to_canonical_csrc_templates(self):
        reg = AbiSignatureRegistry(TEMPLATES)
        self.assertIs(
            reg.resolve(op_type="KvQuantSparseFlashAttentionVllm"),
            self.by_id["_C_ascend.npu_kv_quant_sparse_flash_attention_vllm"],
        )
        self.assertIs(
            reg.resolve(op_type="SparseAttnSharedkvMetadata"),
            self.by_id["_C_ascend.npu_sparse_attn_sharedkv_metadata"],
        )
        self.assertIs(
            reg.resolve(name="aclnnSparseAttnSharedkvMetadata"),
            self.by_id["_C_ascend.npu_sparse_attn_sharedkv_metadata"],
        )

        abi_id = "aclnnChunkGatedDeltaRuleFwdHVllm"
        alias = "_C_ascend.chunk_gated_delta_rule_fwd_h_vllm"
        canonical = self.by_id[abi_id]
        self.assertIs(DEFAULT_ABI_REGISTRY.get(abi_id), canonical)
        for symbol in (abi_id, alias):
            self.assertIs(DEFAULT_ABI_REGISTRY.resolve(name=symbol), canonical)

        owners = {}
        for template in all_registry_templates():
            for symbol in (template.abi_id, *template.aliases):
                with self.subTest(symbol=symbol):
                    self.assertIs(owners.setdefault(symbol.lower(), template), template)
