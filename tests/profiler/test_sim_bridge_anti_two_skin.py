# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for standalone profiler bridge & geometry invariants.

[Role]
  Verify canonical `(sku, topology_preset)` resolution, parallel override
  parsing (`TP`/`DCP`/`PCP` env vars and CLI flags), canonical execution
  geometry (`phase`, `context`, `media_tokens_per_sequence`, `draft_prepare`)
  at structure ingress, and standalone `export_sim_case` behavior without
  requiring `mindie_sim`.
[Invariants]
  * Pure CPU Tier-0/Tier-1 tests; zero NPU contexts, zero `mindie_sim`
    runtime dependency, and zero host pollution.
  * Every temporary file lives inside pytest `tmp_path`.
[Timeouts & Locks]
  Deterministic in-memory and bounded `tmp_path` tests (< 10s).
[Side-Effect Policy]
  Writes only inside pytest `tmp_path`.
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.sim_structure_ingress import (
    _export_structure,
    _graph_declared,
    apply_structure_ingress,
    resolve_case_geometry,
)
from mindie_agent.profiler.sim_export import sim_bridge, use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge_catalog import (
    _parallel_overrides,
    _resolve_hw_spec,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError


def _complete_raw_capture(hardware: str = "a3-8p", *, tp: int = 8, dp: int = 2) -> dict:
    return {
        "hardware": hardware,
        "graph_mode": "eager",
        "model_name": "custom-inline",
        "model_config": {
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "num_hidden_layers": 2,
            "intermediate_size": 3072,
            "vocab_size": 1024,
        },
        "parallelism": {"tp": tp, "dp": dp, "ep": 1, "pp": 1, "cp": 1, "pcp": 1},
        "workload": {
            "batch_size": 2, "seq_len": 128, "decode_steps": 8,
            "phase": "decode", "prefix_len": 0,
        },
        "runtime": {
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "max_model_len": 4096,
            "kv_block_size": 128,
            "enable_chunked_prefill": False,
        },
    }


def _minimal_case() -> dict:
    return {
        "machine": {"backend": "ascend", "sku": "Ascend910_9392", "num_devices": 8},
        "model": {"name": "deepseek-v3.2", "layers": 2},
        "runtime": {"parallel": {"tp": 8, "dp": 1, "ep": 1, "pp": 1}},
    }


@pytest.fixture
def stub_compose():
    calls: list[dict] = []

    def _compose_case(model, hardware, **kwargs):
        calls.append({"model": model, "hardware": hardware, **kwargs})
        preset = kwargs.get("topology_preset")
        ranks_per_node = 8 if preset == "a3_8p" else 16
        machine = {
            "backend": "ascend",
            "sku": hardware,
            "ranks_per_node": ranks_per_node,
            "num_devices": int(kwargs.get("tp", 1)) * int(kwargs.get("dp", 1)),
        }
        if preset:
            machine["topology_preset"] = preset
        quant = dict(kwargs.get("quant") or {}) if isinstance(kwargs.get("quant"), dict) else {}
        if kwargs.get("kv_cache_dtype"):
            quant.setdefault("name", "bf16")
            quant["kv_dtype"] = kwargs["kv_cache_dtype"]
        runtime_meta = {}
        if kwargs.get("draft_max_model_len") is not None:
            runtime_meta["draft_max_model_len"] = kwargs["draft_max_model_len"]
        conc = max(1, int(kwargs.get("concurrency", 1)))
        prompt = int(kwargs.get("prompt_tokens", 128))
        output = int(kwargs.get("output_tokens", 8))
        return {
            "machine": machine,
            "model": {
                "name": model if isinstance(model, str) else "custom-inline",
                "quant": quant,
                "layers": 2,
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_hidden_layers": 2,
                "intermediate_size": 3072,
                "vocab_size": 1024,
            },
            "workload": {
                "requests": [
                    {
                        "request_id": f"req-{idx}",
                        "arrival_ms": 0.0,
                        "prompt_tokens": prompt,
                        "output_tokens": output,
                        "prefix_tokens": 0,
                    }
                    for idx in range(conc)
                ],
            },
            "runtime": {
                "graph_capture_mode": kwargs["graph_capture_mode"],
                "parallel": {
                    "tp": kwargs.get("tp", 1),
                    "dp": kwargs.get("dp", 1),
                    "ep": kwargs.get("ep", 1),
                    "pp": kwargs.get("pp", 1),
                    "cp": kwargs["dcp"],
                    "pcp": kwargs["pcp"],
                },
                "metadata": runtime_meta,
            },
            "slo": {},
        }

    services = replace(_sim_export_services(), compose_case=_compose_case, list_model_catalog=lambda: {})
    with use_sim_export_services(services):
        yield calls


def test_missing_sim_services_reports_product_entry_point():
    with pytest.raises(ProfilerUsageError, match="Use the product profiler entry point for Sim-backed operations"):
        sim_bridge.export_sim_case(_complete_raw_capture("a3-8p", tp=8, dp=2))


def test_hardware_topology_preset_resolution_and_inline_case_export(stub_compose):
    assert _resolve_hw_spec("a3-8p", strict=True) == ("Ascend910_9392", "a3_8p")
    assert _resolve_hw_spec("950dt-144g-pod", strict=True) == ("Ascend950DT_9581", "a5_pod")
    assert _resolve_hw_spec("capture_a3-8p_tp8_dp2", strict=False) == ("Ascend910_9392", "a3_8p")

    case_8p = sim_bridge.export_sim_case(_complete_raw_capture("a3-8p", tp=8, dp=2))
    assert case_8p["machine"]["sku"] == "Ascend910_9392"
    assert case_8p["machine"]["topology_preset"] == "a3_8p"
    assert case_8p["machine"]["ranks_per_node"] == 8

    case_bare = sim_bridge.export_sim_case(_complete_raw_capture("a3", tp=8, dp=2))
    assert case_bare["machine"]["sku"] == "Ascend910_9392"
    assert case_bare["machine"]["ranks_per_node"] == 16

    rebuilt = sim_bridge.export_sim_case(case_8p, seq_len=256)
    assert rebuilt["machine"]["topology_preset"] == "a3_8p"
    assert rebuilt["machine"]["ranks_per_node"] == 8

    same_alias = sim_bridge.export_sim_case(deepcopy(case_8p), chip="a3")
    assert same_alias["machine"]["sku"] == "Ascend910_9392"
    assert same_alias["machine"]["topology_preset"] == "a3_8p"
    assert same_alias["machine"]["ranks_per_node"] == 8

    other_sku = sim_bridge.export_sim_case(deepcopy(case_8p), chip="a2")
    assert other_sku["machine"]["sku"] == "Ascend910B4"
    assert other_sku["machine"].get("topology_preset") != "a3_8p"

    override_preset = sim_bridge.export_sim_case(deepcopy(case_8p), chip="a3-16p")
    assert override_preset["machine"]["sku"] == "Ascend910_9392"
    assert override_preset["machine"]["topology_preset"] == "a3_16p"
    assert override_preset["machine"]["ranks_per_node"] == 16


def test_raw_capture_kv_cache_dtype_and_draft_max_model_len(stub_compose, tmp_path: Path):
    raw_out = sim_bridge.export_sim_case(
        _complete_raw_capture("a3-8p", tp=8, dp=1),
        runtime_overrides={"kv_cache_dtype": "int8", "draft_max_model_len": 2048},
    )
    assert raw_out["model"]["quant"]["kv_dtype"] == "int8"
    assert raw_out["runtime"]["metadata"]["draft_max_model_len"] == 2048

    in_path = tmp_path / "explicit.json"
    out_path = tmp_path / "overridden.json"
    in_path.write_text(json.dumps(raw_out), encoding="utf-8")
    rc = sim_bridge.main([
        "export-sim-case", "--input", str(in_path),
        "--kv-cache-dtype", "fp8_e4m3", "--draft-max-model-len", "1024",
        "--output", str(out_path),
    ])
    assert rc == 0
    cli_case = json.loads(out_path.read_text(encoding="utf-8"))
    assert cli_case["model"]["quant"]["kv_dtype"] == "fp8_e4m3"
    assert cli_case["runtime"]["metadata"]["draft_max_model_len"] == 1024

    with pytest.raises(ProfilerUsageError, match="invalid_draft_max_model_len"):
        sim_bridge.export_sim_case(deepcopy(raw_out), runtime_overrides={"draft_max_model_len": 0})
    with pytest.raises(ProfilerUsageError, match="invalid_draft_max_model_len"):
        sim_bridge.export_sim_case(deepcopy(raw_out), runtime_overrides={"draft_max_model_len": True})


def test_structure_ingress_reads_canonical_geometry_and_forwards_media_tokens(monkeypatch):
    from mindie_agent.profiler.analyze.structure_mapping import _seal_digest

    case = _minimal_case()
    graph_top = {
        "schema": "mindie-sim.graph/1",
        "phase": "prefill",
        "context": 0,
        "tokens_per_sequence": 512,
        "sequences_per_replica": 2,
        "media_tokens_per_sequence": 256,
        "graph_scope": "model",
        "duration_ms": 1.5,
    }
    declared_top = _graph_declared(graph_top)
    assert declared_top["phase"] == "prefill"
    assert declared_top["context"] == 0
    assert declared_top["media_tokens_per_sequence"] == 256

    _parsed, geom = resolve_case_geometry(case, declared=declared_top)
    assert geom["phase"] == "prefill"
    assert geom["context"] == 0
    assert geom["tokens"] == 512
    assert geom["sequences"] == 2
    assert geom["media_tokens_per_sequence"] == 256

    graph_nested = {
        "schema": "mindie-sim.graph/1",
        "execution": {
            "phase": "prefill",
            "tokens": 256,
            "sequences": 1,
            "context": 128,
            "scope": "body",
            "media_tokens_per_sequence": 64,
        },
        "duration_ms": 1.2,
    }
    _parsed2, geom2 = resolve_case_geometry(case, declared=_graph_declared(graph_nested))
    assert geom2 == {
        "phase": "prefill",
        "tokens": 256,
        "sequences": 1,
        "context": 128,
        "scope": "body",
        "draft_prepare": False,
        "media_tokens_per_sequence": 64,
    }

    with pytest.raises(ProfilerUsageError, match="media-tokens-per-sequence"):
        resolve_case_geometry(
            case, phase="prefill", tokens=64, sequences=1, context=0,
            media_tokens_per_sequence=-1,
        )

    seen_calls: list[dict] = []

    def _fake_export(case_doc, **kwargs):
        seen_calls.append(dict(kwargs))
        doc = {
            "schema_version": "mindie-model-structure/1",
            "nodes": [{
                "node_id": "n0", "replica": "0", "stage": "0",
                "phase": kwargs["phase"], "layer": 0,
            }],
            "subgraphs": [],
            "execution": {
                "phase": kwargs["phase"],
                "tokens": kwargs["tokens"],
                "context": kwargs["context"],
                "sequences": kwargs["sequences"],
                "scope": kwargs["scope"],
                "media_tokens_per_sequence": kwargs.get("media_tokens_per_sequence"),
            },
        }
        doc["graph_id"] = _seal_digest(doc)
        return doc

    services = replace(_sim_export_services(), export_structure=_fake_export)
    with use_sim_export_services(services):
        _export_structure(case, geom)
        assert seen_calls[-1]["media_tokens_per_sequence"] == 256

        monkeypatch.setattr(
            'mindie_agent.profiler.analyze.sim_structure_ingress._compare_cohorts',
            lambda *_a, **_kw: {"status": "stubbed"},
        )
        report: dict = {}
        apply_structure_ingress(report, [], structure=graph_top, sim_case=case)
        assert seen_calls[-1]["media_tokens_per_sequence"] == 256
        assert report["structure_ingress"]["generated_structure"] is True
        assert report["structure_ingress"]["geometry"]["phase"] == "prefill"
        assert report["structure_ingress"]["geometry"]["context"] == 0
        assert report["structure_ingress"]["geometry"]["media_tokens_per_sequence"] == 256

    # Legacy mindie-sim lacking media_tokens_per_sequence fails honestly.
    def _legacy_export(case_doc, *, phase, tokens, context=0, sequences=1, scope="model", source=None):
        return {"ok": True}

    with (
        use_sim_export_services(replace(services, export_structure=_legacy_export)),
        pytest.raises(ProfilerUsageError, match="media_tokens_per_sequence"),
    ):
        _export_structure(case, geom)


def test_parallel_overrides_read_full_env_and_cli_keys():
    env_parsed, _ = _parallel_overrides(
        {}, {}, {"TP": "4", "DCP": "2", "PCP": "2"}, {}, {}, {}, None, {},
        trace={}, profiler_meta={}, launch_parallel={},
    )
    assert env_parsed["tp"] == 4
    assert env_parsed["cp"] == 2
    assert env_parsed["pcp"] == 2

    launch = _sim_export_services().parse_launch(
        "vllm serve m --tensor-parallel-size 2 "
        "--decode-context-parallel-size 2 --prefill-context-parallel-size 2\n"
    )
    cmd_parsed, _ = _parallel_overrides(
        {}, {}, {}, {}, {}, {}, None, {}, trace={}, profiler_meta={},
        launch_parallel={"tp": launch.parallel.tp, "cp": launch.parallel.dcp, "pcp": launch.parallel.pcp},
    )
    assert cmd_parsed["cp"] == 2 and cmd_parsed["pcp"] == 2


def test_launch_flags_use_canonical_shell_expansion() -> None:
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _extract_facts

    with use_sim_export_services(_sim_export_services()):
        facts = _extract_facts(
            {"cmd": 'TP=2; HCCL_OP_EXPANSION_MODE=CCU_SCHED vllm serve qwen3-32b -tp "$TP"'},
            {"chip": "a5"},
        )
    assert facts["parallel"]["tp"] == 2
    assert facts["hccl_op_expansion_mode"] == "ccu_sched"


def test_a5_dispatch_v3_uses_canonical_version_window() -> None:
    from mindie_agent.integrations.abi_catalog import resolve_abi_eligibility
    from mindie_agent.integrations.sim_adapter import bind_profiler_abi_occurrence

    symbol = "aclnnMoeDistributeDispatchV3"
    for release in ("9.3", "26.2.rc1"):
        eligibility = resolve_abi_eligibility(symbol, "A5", release)
        assert eligibility.available
        assert eligibility.device_kernel_expansion
    result = bind_profiler_abi_occurrence({"name": symbol}, soc_arch="A5", cann_version="8.5")
    assert result["status"] == "unknown_abi"
    assert result["repro_block_reason"] == "unknown_abi_release_outside_abi_window"


def test_wire_case_inherits_plan_tensor_parallel_groups() -> None:
    from mindie_agent.profiler.bench.planner import BackendCapabilities, compile_wire_case

    case = {"nodes": [{"node_id": "reduce", "builder": "all_reduce", "group": "tp", "kind": "collective"}]}
    plan = compile_wire_case(case, 4, stage="s1_joint", caps=BackendCapabilities(), parallel_defaults={"tp": 2})
    assert [group.ordered_ranks for group in plan.create_order] == [(0, 1), (2, 3)]
    override = compile_wire_case(
        {**case, "parallel": {"tp": 4}}, 4, stage="s1_joint", caps=BackendCapabilities(),
        parallel_defaults={"tp": 2},
    )
    assert [group.ordered_ranks for group in override.create_order] == [(0, 1, 2, 3)]
