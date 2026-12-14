# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standalone bench ABI admission: LOCAL_RANK-first bind, allowlist, receipts.

[Role]
  Verify that the bench binds the launcher-named ordinal before any device
  query, fails closed on a physical-die allowlist mismatch, enforces the S0
  VRAM envelope, reports absent device facts as ``None``, inspects installed
  operator schemas and canaries, and publishes only portable receipts.

[Invariants]
  * Hardware probes bind only the ordinal reserved by the live A5 runner.
  * A physical-id guard never degrades into an allow-all when it cannot resolve.

[Side-Effect Policy]
  Writes only pytest ``tmp_path`` files.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import abi
from mindie_agent.profiler.bench._device_identity import _checked_id, cann_resolver
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import visible_live_phy_ids


@pytest.fixture
def live_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    visible_live_phy_ids(min_count=1)
    torch = pytest.importorskip("torch")
    torch_npu = pytest.importorskip("torch_npu")
    return torch, torch_npu


@contextmanager
def _observe_npu_calls(torch):
    watched = {
        torch.npu.set_device.__code__: "set_device",
        torch.npu.device_count.__code__: "device_count",
        abi._load_torch.__code__: "load_torch",
    }
    calls = []

    def observe(frame, event, _arg):
        if event == "call" and frame.f_code in watched:
            calls.append((watched[frame.f_code], os.environ.get(abi.VISIBLE_DEVICES_ENV)))

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


@pytest.mark.live_npu
def test_local_rank_is_read_before_any_device_query(live_runtime):
    torch, torch_npu = live_runtime
    phy_id = visible_live_phy_ids()[0]
    environ = {**os.environ, abi.LOCAL_RANK_ENV: "0"}
    with _observe_npu_calls(torch) as calls:
        receipt = abi.bind_device(torch=torch, torch_npu=torch_npu, environ=environ)
    assert receipt["ordinal"] == 0
    assert calls[0] == ("set_device", environ.get(abi.VISIBLE_DEVICES_ENV))
    assert torch.npu.current_device() == 0
    assert receipt["physical_id"] == phy_id


def test_missing_local_rank_is_a_usage_error_not_a_device_count():
    with pytest.raises(ProfilerUsageError, match="bench_device_rank_missing") as error:
        abi.bind_device(environ={})
    assert "never probes torch.npu.device_count() first" in str(error.value)


def test_local_rank_rejects_non_integer_and_out_of_range():
    for raw in ("", "abc", "-1", str(abi.MAX_DEVICE_ORDINAL + 1)):
        with pytest.raises(ProfilerUsageError):
            abi.resolve_local_rank({abi.LOCAL_RANK_ENV: raw})


@pytest.mark.live_npu
def test_physical_allowlist_accepts_only_listed_die_and_records_it(live_runtime):
    torch, torch_npu = live_runtime
    phy_id = visible_live_phy_ids()[0]
    receipt = abi.bind_device(
        torch=torch, torch_npu=torch_npu, environ={**os.environ, abi.LOCAL_RANK_ENV: "0"},
        allowed_phy_ids=(phy_id,),
    )
    assert receipt["physical_id"] == phy_id
    assert receipt["allowed"] is True
    assert receipt["allowed_phy_ids"] == [phy_id]
    assert receipt["verified"] is True


def test_physical_allowlist_is_fail_closed_on_mismatch_and_unresolvable():
    environ = {abi.LOCAL_RANK_ENV: "0", abi.VISIBLE_DEVICES_ENV: "5"}
    with pytest.raises(ProfilerUsageError, match="bench_physical_die_not_allowed"):
        abi.bind_device(environ=environ, allowed_phy_ids=(6,))

    # An admitted mapping still requires an actual runtime before hardware
    # verification, and the independent resolver reports absent evidence.
    with pytest.raises(ProfilerUsageError, match="bench_device_binding_requires_torch_npu"):
        abi.bind_device(environ=environ, allowed_phy_ids=(5,))
    unresolved = abi.resolve_physical_die(0, resolver={}.get)
    assert unresolved["physical_id"] is None
    assert unresolved["ordinal"] == 0
    assert unresolved["source"] == "caller"
    assert unresolved["error"]


@pytest.mark.parametrize("value", [False, -1, "0", [0], (True,), 0.0, abi.MAX_DEVICE_ORDINAL + 1])
def test_physical_resolver_requires_one_integer_id(value):
    identity = abi.resolve_physical_die(0, resolver={0: value}.get)
    assert identity["physical_id"] is None
    assert identity["source"] == "caller"
    assert identity["error"]


def test_device_mapping_rejects_an_unchanged_output_on_cann_failure():
    assert _checked_id("aclrtGetPhyDevIdByUserDevId", 0, 0) == 0
    with pytest.raises(RuntimeError, match="rc=107001"):
        _checked_id("aclrtGetPhyDevIdByUserDevId", 107001, 0)
    with pytest.raises(ValueError, match="invalid device ID"):
        _checked_id("aclrtGetUserDevIdByPhyDevId", 0, -1)


@pytest.mark.live_npu
def test_cann_roundtrip_requires_the_current_bound_ordinal(live_runtime):
    torch, _ = live_runtime
    phy_id = visible_live_phy_ids()[0]
    torch.npu.set_device(0)
    resolve = cann_resolver()
    assert resolve(0) == phy_id
    with pytest.raises(ValueError, match="bound device"):
        resolve(1)
    assert torch.npu.current_device() == 0
    identity = abi.resolve_physical_die(0)
    assert identity["physical_id"] == phy_id
    assert identity["source"] == "aclrtGetPhyDevIdByUserDevId"
    assert identity["error"] is None


@pytest.mark.live_npu
def test_physical_allowlist_rejects_unresolved_post_bind(live_runtime):
    torch, torch_npu = live_runtime
    phy_id = visible_live_phy_ids()[0]
    with pytest.raises(ProfilerUsageError, match="bench_physical_die_unverifiable"):
        abi.bind_device(
            torch=torch, torch_npu=torch_npu,
            environ={**os.environ, abi.LOCAL_RANK_ENV: "0"},
            allowed_phy_ids=(phy_id,), resolver={}.get,
        )
    assert torch.npu.current_device() == 0


def test_visible_device_mask_must_contain_local_rank():
    with pytest.raises(ProfilerUsageError, match="bench_visible_device_mismatch"):
        abi.bind_device(
            environ={abi.LOCAL_RANK_ENV: "2", abi.VISIBLE_DEVICES_ENV: "0,1"},
        )


@pytest.mark.parametrize("raw,expected", [
    ("0,1,4,5,6,7,14,15", (0, 1, 4, 5, 6, 7, 14, 15)),
    ("0..3,5..7", (0, 1, 2, 3, 5, 6, 7)),
    ("12-15", (12, 13, 14, 15)),
    (" 3 , 3 ,1 ", (1, 3)),
    (None, ()),
])
def test_parse_allowed_phy_ids(raw, expected):
    assert abi.parse_allowed_phy_ids(raw) == expected


@pytest.mark.parametrize("raw", ["4..1", "x", "-1", "999999"])
def test_parse_allowed_phy_ids_rejects_malformed(raw):
    with pytest.raises(ProfilerUsageError):
        abi.parse_allowed_phy_ids(raw)


def test_vram_envelope_is_min_of_cap_and_free_minus_reserve():
    budget = abi.vram_budget(24 * abi.GIB, total_bytes=64 * abi.GIB)
    assert budget["cap_bytes"] == 20 * abi.GIB
    assert budget["formula"] == "min(0.85 * free_bytes, free_bytes - 4 GiB)"
    a3_budget = abi.vram_budget(61 * abi.GIB, total_bytes=64 * abi.GIB)
    assert a3_budget["cap_bytes"] == int(61 * abi.GIB * abi.S0_VRAM_CAP_RATIO)
    small = abi.vram_budget(6 * abi.GIB)
    assert small["cap_bytes"] == 2 * abi.GIB
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        abi.vram_budget(abi.S0_VRAM_RESERVE_BYTES)
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_unknown"):
        abi.vram_budget(None)


def test_device_properties_report_missing_facts_instead_of_fabricating():
    facts = abi.device_properties(sys, 0)
    assert facts["aic_count"] is None
    assert facts["hbm_bytes"] is None
    assert facts["l2_bytes"] is None
    assert facts["missing"] == ["aic_count", "clock_mhz", "hbm_bytes", "l2_bytes", "vector_count"]
    assert facts["name"] is None


@pytest.fixture
def cpu_registry(monkeypatch, request):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    torch = pytest.importorskip("torch")
    namespace = request.node.name
    registry = torch.library.Library(namespace, "FRAGMENT")
    yield registry, getattr(torch.ops, namespace)


def test_operator_registry_inspection_reports_schemas_and_missing_arguments(cpu_registry):
    registry, ops = cpu_registry
    registry.define(
        "npu_grouped_matmul(Tensor[] x, Tensor[] w, int[] group_list, *, "
        "Tensor? per_token_scale=None, int group_list_type=0) -> Tensor[]"
    )
    registry.define(
        "npu_fusion_attention(Tensor q, Tensor k, Tensor v, int head_num, "
        "str input_layout) -> Tensor"
    )

    inspected = abi.inspect_operator_schemas({"npu": ops})
    by_key = {item["key"]: item for item in inspected["targets"]}
    grouped = by_key["npu_grouped_matmul"]
    assert grouped["available"] is True
    assert grouped["argument_support"] == {"per_token_scale": True, "group_list_type": True}
    assert grouped["missing_arguments"] == []
    assert grouped["overloads"] == ["default"]
    assert by_key["npu_quant_matmul"]["available"] is False
    assert by_key["npu_quant_matmul"]["missing_arguments"] == ["pertoken_scale"]
    assert "npu_quant_matmul" in inspected["unavailable"]
    assert "npu_fusion_attention" in inspected["available"]
    assert inspected["abi_errors"] == []


def test_numeric_canary_records_mismatch_and_unsupported_without_raising():
    assert abi.run_numeric_canary("ok", lambda: 2.0, lambda: 2.0)["status"] == "ok"
    assert abi.run_numeric_canary("off", lambda: 1.0, lambda: 5.0)["status"] == "mismatch"
    assert abi.run_numeric_canary("absent", None, 1.0)["status"] == "unavailable"

    def boom():
        raise RuntimeError("binding rejected")

    assert abi.run_numeric_canary("boom", boom, 1.0)["status"] == "unsupported_binding"


def test_portable_receipt_scrubs_home_address_device_and_digest(tmp_path):
    home = str(tmp_path / "home")
    payload = {
        "path": f"{home}/capture/rank_0",
        "host": "198.51.100.18",
        "device": "/dev/davinci7",
        "image": f"swr.example/a@sha256:{'a' * 64}",
        "nested": [{"note": "/root/secret"}],
        "count": 3,
    }
    scrubbed = abi.portable_receipt(payload, home=home)
    text = json.dumps(scrubbed)
    assert home not in text
    assert "198.51.100.18" not in text
    assert "/dev/davinci7" not in text
    assert "@sha256:" not in text
    assert scrubbed["count"] == 3
    assert abi.portable_violations(scrubbed, home=home) == []


def test_portable_violations_detects_each_forbidden_token():
    assert abi.portable_violations({"a": "/dev/davinci0"}) == ["device_node"]
    assert abi.portable_violations({"a": "192.0.2.3"}) == ["host_address"]
    assert abi.portable_violations({"a": f"x@sha256:{'b' * 64}"}) == ["image_digest"]
    assert abi.portable_violations({"a": "/" + "home/someone/x"}) == ["home"]


@pytest.mark.parametrize("identifier,member", [
    ("bench-sku", "cases/1.json"),
    ("a1", "x"),
])
def test_capture_uri_is_relative_and_validated(identifier, member):
    assert abi.capture_uri(identifier, member) == f"capture://{identifier}/{member}"


@pytest.mark.parametrize("identifier,member", [
    ("Bad Id", "x"), ("ok", "/abs"), ("ok", "../escape"), ("ok", "a:b"),
    ("ok", "~/user/x"), ("", "x"),
])
def test_capture_uri_rejects_unportable_members(identifier, member):
    with pytest.raises(ProfilerUsageError):
        abi.capture_uri(identifier, member)


@pytest.mark.live_npu
def test_abi_receipt_is_portable_and_reports_no_prebind_probe(live_runtime):
    torch, torch_npu = live_runtime
    with _observe_npu_calls(torch) as calls:
        receipt = abi.build_abi_receipt(
            environ={**os.environ, abi.LOCAL_RANK_ENV: "0"}, torch=torch,
            torch_npu=torch_npu, namespaces={},
        )
    assert receipt["schema"] == abi.ABI_SCHEMA
    assert receipt["device"]["ordinal"] == 0
    assert calls[0][0] == "set_device"
    assert receipt["provenance"]["device_count_probed_before_bind"] is False
    assert receipt["provenance"]["source_uri"] == "capture://bench-abi/schema.json"
    assert abi.portable_violations(receipt) == []
    facts = receipt["device_facts"]
    assert facts["memory"]["measured"] is True
    assert facts["budget"] == abi.vram_budget(
        facts["memory"]["free_bytes"], total_bytes=facts["memory"]["total_bytes"],
    )
    assert receipt["operators"]["available"] == []
    assert receipt["optional_imports"] == {}


def _missing_operator_arguments(receipt):
    return {
        target["key"]: target["missing_arguments"]
        for target in receipt["operators"]["targets"]
        if target["available"] and target["missing_arguments"]
    }


@pytest.mark.live_npu
def test_abi_cli_writes_atomic_json_for_live_runtime(tmp_path, monkeypatch, live_runtime):
    torch, _ = live_runtime
    phy_id = visible_live_phy_ids()[0]
    monkeypatch.setenv(abi.LOCAL_RANK_ENV, "0")
    target = tmp_path / "abi.json"
    target.write_text("previous receipt", encoding="utf-8")
    with target.open(encoding="utf-8") as previous:
        with _observe_npu_calls(torch) as calls:
            assert abi.main(["--out", str(target)]) == 0
        assert previous.read() == "previous receipt"
        assert os.fstat(previous.fileno()).st_ino != target.stat().st_ino
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["operators"]["available"]
    assert payload["device"]["physical_id"] == phy_id
    assert payload["device"]["ordinal"] == 0
    assert not list(tmp_path.glob("*.tmp"))
    first_bind = next(i for i, (name, _) in enumerate(calls) if name == "set_device")
    assert all(name != "device_count" for name, _ in calls[:first_bind])
    assert abi.portable_violations(payload) == []
    assert payload["status"] == "ok", _missing_operator_arguments(payload)


@pytest.mark.live_npu
def test_abi_cli_reports_binding_rejection_without_traceback(
    tmp_path, monkeypatch, capsys, live_runtime,
):
    torch, _ = live_runtime
    phy_id = visible_live_phy_ids()[0]
    disallowed = phy_id + 1
    monkeypatch.setenv(abi.LOCAL_RANK_ENV, "0")
    monkeypatch.setenv(abi.VISIBLE_DEVICES_ENV, str(phy_id))
    target = tmp_path / "rejected.json"
    with _observe_npu_calls(torch) as calls:
        code = abi.main(["--allowed-phy-ids", str(disallowed), "--out", str(target)])
    assert code == 2
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["status"] == "binding_rejected"
    assert "bench_physical_die_not_allowed" in payload["reason"]
    assert "Traceback" not in capsys.readouterr().err
    assert calls == [("load_torch", str(phy_id))]


def test_visible_device_mask_reindexes_physical_ordinals():
    env = {abi.LOCAL_RANK_ENV: "3", abi.VISIBLE_DEVICES_ENV: "12,13,14,15"}
    with pytest.raises(ProfilerUsageError, match="ordinal 3 maps .* to physical die 15"):
        abi.bind_device(environ=env, allowed_phy_ids=(12,))
    assert abi.parse_device_mask(env[abi.VISIBLE_DEVICES_ENV]) == (12, 13, 14, 15)

    env[abi.LOCAL_RANK_ENV] = "12"
    with pytest.raises(ProfilerUsageError, match="bench_visible_device_mismatch"):
        abi.bind_device(environ=env)
    with pytest.raises(ProfilerUsageError, match="ordinal 12 maps .* to physical die 12"):
        abi.bind_device(environ=env, allowed_phy_ids=(15,), sparse_visible_devices=True)
    with pytest.raises(ProfilerUsageError, match="bench_device_binding_requires_torch_npu"):
        abi.bind_device(environ=env, allowed_phy_ids=(12,), sparse_visible_devices=True)


@pytest.mark.live_npu
def test_memory_and_properties_prefer_the_torch_npu_surface(live_runtime):
    torch, _ = live_runtime
    torch.npu.set_device(0)
    # The stdlib module has no NPU APIs. A working torch.npu surface takes precedence.
    memory = abi.measure_memory(sys, 0, torch=torch)
    assert memory["measured"] is True
    assert 0 < memory["free_bytes"] <= memory["total_bytes"]
    assert memory["total_bytes"] == torch.npu.mem_get_info()[1]
    facts = abi.device_properties(sys, 0, torch=torch)
    properties = torch.npu.get_device_properties(0)
    assert facts["hbm_bytes"] == properties.total_memory
    assert facts["name"] == properties.name
    assert facts["source"] == "torch.npu.get_device_properties"
    assert facts["missing"] == sorted(
        key for key in ("aic_count", "vector_count", "clock_mhz", "hbm_bytes", "l2_bytes")
        if facts[key] is None
    )


def test_portable_scrubbing_covers_ipv6_registries_and_encoded_paths():
    payload = {
        "ipv6": "2001:db8::1",
        "registry": "DOCKER.IO/team/image:tag",
        "swr": "SWR.CN-NORTH-1/team/image",
        "encoded": "%252Fhome%252Fsomeone%252Fcapture%252Frank0",
        "root": "/root",
        "volumes": "/" + "Volumes/external/capture",
        "mnt": "/mnt/scratch/capture",
        "home": "$" + "HOME/capture",
        "device": "/dev/davinci_manager",
        "digest": "sha256:" + "a" * 64 + "@sha" + "256:" + "b" * 64,
    }
    scrubbed = abi.portable_receipt(payload)
    text = json.dumps(scrubbed)
    for marker in ("2001:db8", "DOCKER.IO", "SWR.CN-", "%252F", "/root",
                   "/" + "Volumes/", "/mnt/", "$" + "HOME", "/dev/davinci", "@sha" + "256:"):
        assert marker not in text
    assert abi.portable_violations(scrubbed) == []
    assert abi.portable_violations({"ipv6": "2001:db8::1"}) == ["host_address"]
    assert "registry" in abi.portable_violations({"r": "docker.io/x"})


def test_operator_inspection_keeps_per_overload_arguments(cpu_registry):
    registry, ops = cpu_registry
    registry.define(
        "npu_quant_matmul.fp8(Tensor x, Tensor w, *, Tensor? scale=None) -> Tensor"
    )
    registry.define(
        "npu_quant_matmul.int8(Tensor x, Tensor w, *, Tensor? pertoken_scale=None) -> Tensor"
    )
    inspected = abi.inspect_operator_schemas({"npu": ops})
    grouped = inspected["targets"][0]
    by_overload = {item["overload"]: item["arguments"] for item in grouped["overload_schemas"]}
    assert by_overload == {
        "fp8": ["scale", "w", "x"],
        "int8": ["pertoken_scale", "w", "x"],
    }
    assert grouped["argument_support"]["pertoken_scale"] is True
    assert grouped["arguments"] == ["pertoken_scale", "scale", "w", "x"]
    assert inspected["abi_errors"] == []


def _write_lease(path: Path, *, allowed: list[int], local_rank: int) -> None:
    path.write_text(
        json.dumps({
            "schema_version": "mindie-lease-receipt/1",
            "lease_id": "lease-abi-1",
            "fence_token": 11,
            "coordination_epoch": 2,
            "allowed_phy_ids": allowed,
            "ascend_rt_visible_devices": ",".join(str(phy) for phy in allowed),
            "local_rank": local_rank,
        }),
        encoding="utf-8",
    )


def test_abi_cli_consumes_lease_receipt_and_rejects_conflicts(tmp_path, capsys):
    lease_file = tmp_path / "abi_lease.json"
    _write_lease(lease_file, allowed=[4, 5], local_rank=1)
    target = tmp_path / "builders.json"
    args = ["--lease-file", str(lease_file), "--export-builders", "--out", str(target)]
    assert abi.main([*args, "--allowed-phy-ids", "0,1"]) == 2
    assert "lease_receipt_conflict" in capsys.readouterr().err
    assert not target.exists()
    assert abi.main(args) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    from mindie_agent.profiler.bench.operators import export_builder_catalog

    assert payload == abi.portable_receipt(export_builder_catalog())
    assert abi.portable_violations(payload) == []


@pytest.mark.live_npu
def test_abi_cli_records_the_live_lease(tmp_path, live_runtime):
    torch, _ = live_runtime
    phy_id = visible_live_phy_ids()[0]
    lease_file = tmp_path / "abi_lease.json"
    _write_lease(lease_file, allowed=[phy_id], local_rank=0)
    target = tmp_path / "abi_leased.json"
    with _observe_npu_calls(torch) as calls:
        assert abi.main(["--lease-file", str(lease_file), "--out", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["device"]["ordinal"] == 0
    assert payload["device"]["physical_id"] == phy_id
    assert payload["device"]["allowed_phy_ids"] == [phy_id]
    assert payload["lease"]["lease_id"] == "lease-abi-1"
    assert calls[:2] == [("load_torch", str(phy_id)), ("set_device", str(phy_id))]
    assert abi.portable_violations(payload) == []
    assert payload["status"] == "ok", _missing_operator_arguments(payload)


def test_rc9_r2_bench_abi_never_binds_unauthorized_die_before_exiting_2():
    for mask, allowed, physical in (("0,1,2,3,4,5", (4, 5), 0), ("5,4", (4,), 5)):
        # Hardware is deliberately unavailable. If binding is attempted before
        # the guard, the call fails with the distinct runtime-required error.
        with pytest.raises(ProfilerUsageError, match="bench_physical_die_not_allowed") as error:
            abi.bind_device(
                environ={abi.VISIBLE_DEVICES_ENV: mask, abi.LOCAL_RANK_ENV: "0"},
                allowed_phy_ids=allowed,
            )
        assert f"physical die {physical}, allowed {list(allowed)}" in str(error.value)


@pytest.mark.live_npu
def test_abi_cli_scopes_standalone_devices_before_loading_runtime(
    tmp_path, monkeypatch, live_runtime,
):
    torch, _ = live_runtime
    phy_id = visible_live_phy_ids()[0]
    monkeypatch.setenv(abi.LOCAL_RANK_ENV, "0")
    monkeypatch.delenv(abi.VISIBLE_DEVICES_ENV, raising=False)
    output = tmp_path / "abi_scoped.json"
    with _observe_npu_calls(torch) as calls:
        assert abi.main(["--devices", str(phy_id), "--out", str(output)]) == 0
    assert calls[:2] == [("load_torch", str(phy_id)), ("set_device", str(phy_id))]
    assert abi.VISIBLE_DEVICES_ENV not in os.environ
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["device"]["physical_id"] == phy_id
    assert payload["device"]["allowed_phy_ids"] == [phy_id]
    assert payload["status"] == "ok", _missing_operator_arguments(payload)


def test_quant_matmul_needs_the_builders_exact_scale_keyword(cpu_registry):
    registry, ops = cpu_registry
    registry.define(
        "npu_quant_matmul(Tensor x, Tensor w, *, Tensor? per_token_scale=None) -> Tensor"
    )
    inspected = abi.inspect_operator_schemas({"npu": ops})
    quant = next(row for row in inspected["targets"] if row["key"] == "npu_quant_matmul")
    assert "per_token_scale" in quant["arguments"]
    assert quant["argument_support"]["pertoken_scale"] is False
    assert quant["missing_arguments"] == ["pertoken_scale"]
    assert abi.collect_abi_summary(operators=inspected)["status"] == "degraded"
    checks = {row["name"]: row for row in abi._canaries(None, inspected)}
    assert checks["schema:npu_quant_matmul"]["status"] == "failed"


def test_quant_matmul_schema_preserves_arguments_after_tensor_alias_annotations(cpu_registry):
    registry, ops = cpu_registry
    registry.define(
        "npu_quant_matmul(Tensor(a!) x, Tensor w, *, Tensor? pertoken_scale=None) -> Tensor(a!)"
    )
    inspected = abi.inspect_operator_schemas({"npu": ops})
    quant = next(row for row in inspected["targets"] if row["key"] == "npu_quant_matmul")
    assert quant["arguments"] == ["pertoken_scale", "w", "x"]
    assert quant["missing_arguments"] == []
    assert abi.collect_abi_summary(operators=inspected)["status"] == "ok"


def test_grouped_matmul_requires_one_overload_accepting_both_keywords(cpu_registry):
    registry, ops = cpu_registry
    registry.define(
        "npu_grouped_matmul.scale(Tensor[] x, Tensor[] w, *, Tensor[]? per_token_scale=None) -> Tensor[]"
    )
    registry.define(
        "npu_grouped_matmul.mode(Tensor[] x, Tensor[] w, *, int group_list_type=0) -> Tensor[]"
    )
    inspected = abi.inspect_operator_schemas({"npu": ops})
    grouped = next(row for row in inspected["targets"] if row["key"] == "npu_grouped_matmul")
    assert grouped["argument_support"] == {"per_token_scale": True, "group_list_type": True}
    assert grouped["missing_arguments"] == []
    assert abi.collect_abi_summary(operators=inspected)["status"] == "degraded"
    error, = inspected["abi_errors"]
    assert error["target"] == "npu_grouped_matmul" and "overload" in error["reason"]


def test_grouped_matmul_accepts_a_later_complete_overload(cpu_registry):
    registry, ops = cpu_registry
    registry.define(
        "npu_grouped_matmul.mode(Tensor[] x, Tensor[] w, *, int group_list_type=0) -> Tensor[]"
    )
    registry.define(
        "npu_grouped_matmul.full(Tensor[] x, Tensor[] w, *, "
        "Tensor[]? per_token_scale=None, int group_list_type=0) -> Tensor[]"
    )
    inspected = abi.inspect_operator_schemas({"npu": ops})
    assert inspected["abi_errors"] == []
    assert abi.collect_abi_summary(operators=inspected)["status"] == "ok"


@pytest.mark.live_npu
def test_matmul_builders_find_their_exact_keywords_in_one_live_overload(live_runtime):
    torch, torch_npu = live_runtime
    phy_id = visible_live_phy_ids()[0]
    receipt = abi.build_abi_receipt(
        torch=torch, torch_npu=torch_npu, allowed_phy_ids=(phy_id,),
        environ={**os.environ, abi.LOCAL_RANK_ENV: "0"},
        namespaces={"npu": torch.ops.npu},
    )
    assert receipt["device"]["physical_id"] == phy_id
    rows = {row["key"]: row for row in receipt["operators"]["targets"]}
    expected = {
        "npu_quant_matmul": {"pertoken_scale"},
        "npu_grouped_matmul": {"per_token_scale", "group_list_type"},
    }
    for key, required in expected.items():
        row = rows[key]
        assert row["available"] and not row["missing_arguments"]
        assert set(row["required_arguments"]) == required
        assert any(required.issubset(item["arguments"]) for item in row["overload_schemas"])
    assert receipt["status"] == "ok", receipt["abi_errors"]
