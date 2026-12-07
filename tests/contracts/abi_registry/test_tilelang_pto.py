# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the SIG-08 registry against the shipped ABI manifests.

[Role] Check operator coverage, ordered slots, and fixed attributes.
[Invariants] Exercise the exported templates without loading device runtimes.
[Timeouts & Locks] Local reads and assertions with no waits or locks.
[Side-Effect Policy] Read checked-in manifests only.
"""

import json
import re
from pathlib import Path

from mindie_agent.contracts.abi_registry.tilelang_pto import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_DATA = Path(__file__).resolve().parents[3] / "mindie_agent"
_REQUIRED = {
    "tilelang_dsl.mixed_quant_sparse_flash_mla",
    "tilelang::flash_attn",
    "tilelang::gemm",
    "pto::flash_mla",
    "pto::matmul",
    "AdaBlockSparseAttention",
    "EagleBlockSparseAttention",
    "EagleQuantBlockSparseAttention",
    "RmsNormRopeConcatFused",
    "QuantFourOverSixA5",
    "cann_ops_transformer.ops.quant_flash_attn",
}
_REGISTRY = AbiSignatureRegistry(TEMPLATES)


def test_registry_resolves_required_ids_and_aliases():
    assert {template.abi_id for template in TEMPLATES} >= _REQUIRED
    for template in TEMPLATES:
        for symbol in (template.abi_id, *template.aliases):
            assert _REGISTRY.resolve(name=symbol) is template
        assert all(slot.direction == "input" for slot in template.inputs)
        assert all(slot.direction == "output" for slot in template.outputs)


def test_sim_matrix_coverage_and_ordered_tensor_projections():
    for arch in ("a2", "a3", "a5"):
        path = _DATA / "sim" / "_data" / "abi" / f"cann_abi_matrix_{arch}.json"
        for row in json.loads(path.read_text(encoding="utf-8"))["entries"]:
            abi_id = row["abi_id"]
            if abi_id not in _REQUIRED and row["backend_kind"] not in {"tilelang", "pto"}:
                continue
            template = _REGISTRY.get(abi_id)
            assert template is not None, (arch, abi_id)
            assert _REGISTRY.resolve(name=row["symbol_or_kernel"]) is template
            for tuples, slots in (
                (row["dtype_tuple"], template.inputs),
                (row["allowed_output_tuples"], template.outputs),
            ):
                for tensor_tuple in tuples:
                    # Candidate rows can contain bare dtypes without slot names.
                    names = tuple(value.split(":", 1)[0] for value in tensor_tuple if ":" in value)
                    projected = tuple(slot.name for slot in slots if slot.name in names)
                    assert projected == names, (arch, abi_id)


def test_profiler_operator_slot_parity():
    path = _DATA / "profiler" / "data" / "ascend_op_abi_registry.json"
    operators = json.loads(path.read_text(encoding="utf-8"))["operators"]
    for symbol, operator in operators.items():
        template = _REGISTRY.resolve(name=symbol)
        if template is None:
            continue
        assert tuple(slot.name for slot in template.inputs) == tuple(operator["input_slots"])
        assert tuple(slot.name for slot in template.outputs) == tuple(operator["output_slots"])


def test_fixed_attrs_match_declared_types_and_cited_callsites():
    expected = {
        "tilelang_dsl.mixed_quant_sparse_flash_mla": {
            "quant_mode": 1,
            "layout_q": "TND",
            "layout_kv": "PA_BBND",
            "return_softmax_lse": False,
        },
        "cann_ops_transformer.ops.quant_flash_attn": {
            "quant_mode": 1,
            "win_left": -1,
            "win_right": -1,
            "max_seqlen_kv": -1,
            "layout_q": "TND",
            "layout_kv": "PA_NZ",
            "layout_out": "TND",
            "return_softmax_lse": False,
        },
    }
    for template in TEMPLATES:
        attrs = {attr.name: attr.value_kind for attr in template.attrs}
        fixed = template.callsite_attrs_for("vllm-ascend")
        assert len(fixed) == len({attr.attr_name for attr in fixed})
        assert {attr.attr_name: attr.value for attr in fixed} == expected.get(template.abi_id, {})
        for attr in fixed:
            assert attrs[attr.attr_name] == attr.value_kind
            assert re.fullmatch(r"vllm-ascend:vllm_ascend/.+\.py#L[1-9][0-9]*", attr.source_ref)
