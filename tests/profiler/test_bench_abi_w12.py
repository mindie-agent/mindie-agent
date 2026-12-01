# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 12 bench ABI regression tests using injected runtime surfaces."""

from types import SimpleNamespace

import pytest

from mindie_agent.profiler.bench import abi


@pytest.mark.parametrize("unsupported_error", [RuntimeError, ValueError])
def test_optional_unsupported_device_does_not_degrade(monkeypatch, unsupported_error):
    def chunk_kda_fwd(query, key):
        return query, key

    npu = SimpleNamespace(
        set_device=lambda _: None,
        get_device_properties=lambda _: SimpleNamespace(name="Ascend950DT_9582"),
    )
    indexer = SimpleNamespace(_schema="npu::npu_lightning_indexer(Tensor query) -> Tensor")
    torch = SimpleNamespace(
        npu=npu,
        ops=SimpleNamespace(npu=SimpleNamespace(npu_lightning_indexer=indexer)),
    )

    def import_module(name):
        if name == "vllm_ascend":
            return SimpleNamespace(__version__="1.0")
        if name == "vllm_ascend.ops.triton.kda.kda":
            return SimpleNamespace(chunk_kda_fwd=chunk_kda_fwd)
        if name == "flash_attn_npu":
            raise unsupported_error("Unsupported Ascend device: Ascend950DT_9582")
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(abi, "importlib", SimpleNamespace(import_module=import_module))
    receipt = abi.build_abi_receipt(
        environ={"LOCAL_RANK": "0"}, torch=torch, torch_npu=npu, resolver=lambda _: 0
    )

    assert receipt["status"] == "ok"
    assert receipt["abi_errors"] == []
    assert receipt["optional_imports"]["flash_attn_npu"] == {
        "status": "unavailable",
        "reason": "Unsupported Ascend device: Ascend950DT_9582",
    }
    assert receipt["optional_imports"]["fla_npu"]["status"] == "unavailable"
    canaries = {row["name"]: row["status"] for row in receipt["canaries"]}
    assert canaries["schema:chunk_kda_fwd"] == canaries["schema:lightning_indexer"] == "ok"
    targets = {row["key"]: row for row in receipt["operators"]["targets"]}
    assert targets["chunk_kda_fwd"]["namespace"] == "vllm_ascend.ops.triton.kda.kda"
    assert targets["chunk_kda_fwd"]["arguments"] == ["key", "query"]
    assert targets["lightning_indexer"]["symbol"] == "npu_lightning_indexer"
    assert targets["lightning_indexer"]["arguments"] == ["query"]


@pytest.mark.parametrize(
    ("namespace", "symbol", "key"),
    [
        ("fla_npu", "chunk_kda_fwd", "chunk_kda_fwd"),
        ("fla_npu.ops.ascendc", "npu_chunk_kda_fwd", "chunk_kda_fwd"),
        ("fla.ops.kda", "chunk_kda", "chunk_kda_fwd"),
        ("vllm_ascend.ops.triton.kda", "chunk_kda_with_fused_gate", "chunk_kda_fwd"),
        ("cann_ops_transformer", "lightning_indexer", "lightning_indexer"),
        ("torch_npu", "npu_lightning_indexer", "lightning_indexer"),
    ],
)
def test_schema_symbol_is_resolved_in_canonical_namespace(namespace, symbol, key):
    result = abi.inspect_operator_schemas(
        {namespace: SimpleNamespace(**{symbol: lambda query: query})}
    )
    assert result["available"] == [key]
    assert result["abi_errors"] == []


def test_broken_schema_still_degrades_summary():
    class BrokenPacket:
        def overloads(self):
            raise RuntimeError("broken operator schema")

    summary = abi.collect_abi_summary(
        namespaces={"torch_npu": SimpleNamespace(npu_lightning_indexer=BrokenPacket())}
    )
    assert summary["status"] == "degraded"
    assert summary["abi_error_count"] == 1


def test_broken_optional_import_still_degrades_receipt(monkeypatch):
    def import_module(name):
        if name == "flash_attn_npu":
            raise RuntimeError("broken extension")
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(abi, "importlib", SimpleNamespace(import_module=import_module))
    npu = SimpleNamespace(set_device=lambda _: None)
    receipt = abi.build_abi_receipt(
        environ={"LOCAL_RANK": "0"},
        torch=SimpleNamespace(npu=npu, ops=SimpleNamespace()),
        torch_npu=npu,
        resolver=lambda _: 0,
    )
    assert receipt["status"] == "degraded"
    assert receipt["optional_imports"]["flash_attn_npu"]["status"] == "error"
    assert receipt["abi_errors"] == [
        {"target": "flash_attn_npu", "stage": "import", "reason": "broken extension"}
    ]
