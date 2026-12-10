# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 12 ABI regressions against real import and operator registries."""

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench import abi

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_probe(site, code, *args):
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", code, *args),
        deadline=Deadline.from_timeout(50),
        cwd=site.parent,
        env_overrides=(
            ("PYTHONPATH", os.pathsep.join((str(site), str(_REPO_ROOT)))),
            (abi.LOCAL_RANK_ENV, "0"),
        ),
    ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    return result.stdout


@pytest.fixture
def live_package_site(tmp_path, monkeypatch):
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    visible_live_phy_ids(min_count=1)
    pytest.importorskip("torch")
    pytest.importorskip("torch_npu")

    site = tmp_path / "site"
    site.mkdir()
    return site


def _probe_optional_import(site, error_type, message):
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    phy_id = visible_live_phy_ids()[0]
    (site / "flash_attn_npu.py").write_text(
        f"raise {error_type.__name__}({message!r})\n", encoding="utf-8",
    )
    out = site.parent / "receipt.json"
    code = f"""
import json
import sys
from pathlib import Path

import torch
import torch_npu
from mindie_agent.profiler.bench import abi

receipt = abi.build_abi_receipt(torch=torch, torch_npu=torch_npu, allowed_phy_ids=({phy_id},))
Path(sys.argv[1]).write_text(json.dumps(receipt), encoding="utf-8")
"""
    _run_probe(site, code, str(out))
    receipt = json.loads(out.read_text(encoding="utf-8"))
    assert receipt["device"]["physical_id"] == phy_id
    return receipt


@pytest.mark.live_npu
@pytest.mark.parametrize("unsupported_error", [RuntimeError, ValueError])
def test_optional_unsupported_device_does_not_degrade(live_package_site, unsupported_error):
    # Exercise vLLM's KDA fallback when FLA is unavailable in this child.
    (live_package_site / "fla_npu.py").write_text(
        "raise ModuleNotFoundError(f'No module named {__name__!r}', name=__name__)\n",
        encoding="utf-8",
    )
    message = "Unsupported Ascend device: Ascend950DT_9582"
    receipt = _probe_optional_import(live_package_site, unsupported_error, message)

    assert receipt["abi_errors"] == []
    assert receipt["optional_imports"]["flash_attn_npu"] == {
        "status": "unavailable", "reason": message,
    }
    assert receipt["optional_imports"]["fla_npu"]["status"] == "unavailable"
    canaries = {row["name"]: row["status"] for row in receipt["canaries"]}
    assert canaries["schema:chunk_kda_fwd"] == canaries["schema:lightning_indexer"] == "ok"
    assert canaries["vector_add_unit"] == "ok"
    targets = {row["key"]: row for row in receipt["operators"]["targets"]}
    kda = targets["chunk_kda_fwd"]
    assert kda["namespace"] == "vllm_ascend.ops.triton.kda.kda"
    assert {"q", "k"}.issubset(kda["arguments"])
    indexer = targets["lightning_indexer"]
    assert indexer["symbol"] == "npu_lightning_indexer"
    assert "query" in indexer["arguments"]
    missing = {
        key: target["missing_arguments"] for key, target in targets.items()
        if target["available"] and target["missing_arguments"]
    }
    assert receipt["status"] == "ok", missing


@pytest.mark.parametrize(
    ("namespace", "symbol", "key"),
    [
        ("fla_npu", "chunk_kda_fwd", "chunk_kda_fwd"),
        ("fla_npu.ops.ascendc", "npu_chunk_kda_fwd", "chunk_kda_fwd"),
        ("fla.ops.kda", "chunk_kda", "chunk_kda_fwd"),
        ("vllm_ascend.ops.triton.kda", "chunk_kda_with_fused_gate", "chunk_kda_fwd"),
        ("vllm_ascend.ops.triton.kda.kda", "chunk_kda_fwd", "chunk_kda_fwd"),
        ("cann_ops_transformer", "lightning_indexer", "lightning_indexer"),
        ("torch_npu", "npu_lightning_indexer", "lightning_indexer"),
    ],
)
def test_schema_symbol_is_resolved_in_canonical_namespace(namespace, symbol, key):
    import types

    def _op(query):
        return query

    ns = types.ModuleType(namespace.replace(".", "_"))
    ns.__dict__[symbol] = _op
    result = abi.inspect_operator_schemas({namespace: ns})
    assert result["available"] == [key]
    assert result["abi_errors"] == []
    target = next(row for row in result["targets"] if row["key"] == key)
    assert target["namespace"] == namespace
    assert target["symbol"] == symbol
    assert target["arguments"] == ["query"]


def test_broken_schema_still_degrades_summary(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "mindie_lazy_ops.py").write_text(
        "from importlib import import_module\n"
        "def __getattr__(name):\n"
        "    if name == 'npu_lightning_indexer':\n"
        "        return import_module('mindie_missing_indexer_binding').npu_lightning_indexer\n"
        "    raise AttributeError(name)\n", encoding="utf-8",
    )
    code = """
import json
import mindie_lazy_ops
from mindie_agent.profiler.bench import abi

namespaces = {"torch_npu": mindie_lazy_ops}
print(json.dumps({
    "summary": abi.collect_abi_summary(namespaces=namespaces),
    "operators": abi.inspect_operator_schemas(namespaces),
}))
"""
    receipt = json.loads(_run_probe(site, code))
    summary = receipt["summary"]
    assert summary["status"] == "degraded"
    assert summary["abi_error_count"] == 1
    assert receipt["operators"]["abi_errors"] == [
        {"target": "lightning_indexer", "stage": "schema",
         "reason": "No module named 'mindie_missing_indexer_binding'"}
    ]


@pytest.mark.live_npu
def test_broken_optional_import_still_degrades_receipt(live_package_site):
    receipt = _probe_optional_import(live_package_site, RuntimeError, "broken extension")
    assert receipt["status"] == "degraded"
    assert receipt["optional_imports"]["flash_attn_npu"]["status"] == "error"
    assert [row for row in receipt["abi_errors"] if row["target"] == "flash_attn_npu"] == [
        {"target": "flash_attn_npu", "stage": "import", "reason": "broken extension"}
    ]
