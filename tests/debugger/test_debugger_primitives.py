# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Behavioral and import-boundary tests for debugger device primitives.

[Role] Exercise storage, graph, numerical, and capsule paths with CPU PyTorch.
[Invariants] The debugger's lazy exports remain usable with torch imports blocked.
[Timeouts & Locks] The isolated import probe has a finite deadline.
[Side-Effect Policy] Capsule and report fixtures write only within pytest's temporary directory.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import hashlib
import json
import math
import struct
import sys
import tarfile
import zlib
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.debugger import import_cpu_torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEBUGGER_SRC_DIR = REPO_ROOT / "mindie_agent" / "debugger"

pytestmark = pytest.mark.tier0


def test_pep562_import_debugger_zero_torch_and_lazy_exports() -> None:
    probe = """
import sys

class BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in {"torch", "torch_npu"}:
            raise AssertionError(f"Forbidden import during debugger load: {fullname}")
        return None

sys.meta_path.insert(0, BlockTorch())

import mindie_agent.debugger as dbg

for name in dbg.__all__:
    getattr(dbg, name)
assert "ACLGraphVllmInspector" not in dir(dbg)
assert "ACLGraphVllmInspector" not in dbg.__all__
assert not hasattr(dbg, "ACLGraphVllmInspector")
assert dbg.WatchRingBuffer().readout().records == ()
assert dbg.MemoryWatchpoint().check() == ()
assert not any(name.split(".", 1)[0] in {"torch", "torch_npu"} for name in sys.modules)
"""
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-B", "-c", probe),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
        deadline=Deadline.from_timeout(15),
    ))
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")


def test_debugger_source_prohibits_unsafe_serialization_and_profiling() -> None:
    assert (DEBUGGER_SRC_DIR / "__init__.py").is_file()
    forbidden_modules = {"pickle", "dill", "cloudpickle", "_pickle"}
    for source in sorted(DEBUGGER_SRC_DIR.glob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                modules = []
            for module in modules:
                assert module.split(".", 1)[0] not in forbidden_modules, (source, node.lineno, module)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                assert (node.value.id, node.attr) not in {
                    ("sys", "setprofile"), ("torch", "save"), ("torch", "load"),
                }, (source, node.lineno)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "bytes":
                assert not any(
                    isinstance(arg_node, ast.Attribute) and arg_node.attr == "tolist"
                    for arg in node.args
                    for arg_node in ast.walk(arg)
                ), (source, node.lineno)


@dataclasses.dataclass(frozen=True)
class _SampleSafeConfig:
    layer_id: int
    scale: float
    tag: str


@pytest.mark.parametrize("bundle_name", ["capsule", "bundle.mcap.tar"])
def test_capsule_allowed_container_types_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle_name: str,
) -> None:
    from mindie_agent.debugger.capsule import (
        inspect_capsule,
        load_capsule,
        register_safe_dataclass,
        save_capsule,
    )

    torch = import_cpu_torch(monkeypatch)
    register_safe_dataclass("test.SampleSafeConfig", _SampleSafeConfig)
    point = collections.namedtuple("PointNT", ["x", "y"])(7, 8)
    tensor = torch.tensor([[1.5, -2.25], [3.0, 4.75]]).T
    payload = {
        "null": None, "bool": True, "int": 42, "float": 3.14159, "str": "ascend-npu-capsule",
        "bytes": b"\x00\x01\xffraw", "bytearray": bytearray(b"mutable"),
        "list": [1, "two", None], "tuple": (10, 20), "namedtuple": point,
        "int_key_dict": {0: "zero", 1: "one"},
        "dataclass": _SampleSafeConfig(3, 0.125, "q_proj"),
    }
    bundle = tmp_path / bundle_name
    manifest = save_capsule(
        bundle,
        {**payload, "nan": float("nan"), "inf": float("inf"), "neg_inf": float("-inf"), "tensor": tensor},
        compression="zlib",
    )
    assert manifest.schema == "mindie-capsule/2"
    assert manifest.compression == "zlib"
    assert inspect_capsule(bundle) == manifest
    restored = load_capsule(bundle, reconstruct_tensors=True).pre_tree
    assert math.isnan(restored.pop("nan"))
    assert restored.pop("inf") == float("inf")
    assert restored.pop("neg_inf") == float("-inf")
    reconstructed = restored.pop("tensor")
    torch.testing.assert_close(reconstructed, tensor, rtol=0, atol=0, check_stride=True)
    assert restored["namedtuple"]._fields == ("x", "y")
    assert restored == payload
    assert all(type(restored[key]) is type(payload[key]) for key in payload if key != "namedtuple")


def test_capsule_rejects_unsupported_containers(tmp_path: Path) -> None:
    from mindie_agent.debugger.capsule import (
        UnsupportedContainerTypeError,
        decode_safe_tree,
        save_capsule,
    )

    @dataclasses.dataclass
    class UnregisteredConfig:
        value: int

    cyclic: list[Any] = []
    cyclic.append(cyclic)
    bad_inputs = (
        {"opaque": object()}, {"function": lambda value: value}, {"set": {1, 2}},
        {(1, 2): "tuple key"}, {"unregistered": UnregisteredConfig(5)}, cyclic,
    )
    for idx, bad in enumerate(bad_inputs):
        with pytest.raises(UnsupportedContainerTypeError) as failure:
            save_capsule(tmp_path / f"bad_{idx}", bad, compression="none")
        assert failure.value.code == "unsupported_container_type"

    node = {"t": "safe_dataclass", "cls_key": "unknown.ExternalCfg", "fields": {"k": {"t": "int", "v": 9}}}
    with pytest.raises(UnsupportedContainerTypeError):
        decode_safe_tree(node)
    assert decode_safe_tree(node, allow_unregistered_dataclass_namespace=True).k == 9


def test_capsule_sha256sums_tamper_rejected_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.debugger.capsule import (
        CapsuleIntegrityError,
        inspect_capsule,
        load_capsule,
        save_capsule,
    )

    torch = import_cpu_torch(monkeypatch)
    cap_dir = tmp_path / "tamper_cap"
    manifest = save_capsule(cap_dir, {"x": torch.tensor([1.0, 2.0])}, compression="zlib")
    blob_path = cap_dir / manifest.pre_blob.file
    original_blob = blob_path.read_bytes()
    blob_path.write_bytes(original_blob[:-1] + bytes([original_blob[-1] ^ 0xFF]))
    with pytest.raises(CapsuleIntegrityError, match="SHA-256 mismatch"):
        load_capsule(cap_dir)
    blob_path.write_bytes(original_blob)

    manifest_path = cap_dir / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    manifest_path.write_bytes(b"{not-valid-json!")
    with pytest.raises(CapsuleIntegrityError, match="SHA-256 mismatch"):
        inspect_capsule(cap_dir)
    manifest_path.write_bytes(original_manifest)
    (cap_dir / "SHA256SUMS").write_bytes(("0" * 64 + "  ../escape.json\n").encode("utf-8"))
    with pytest.raises(CapsuleIntegrityError):
        inspect_capsule(cap_dir)


def test_capsule_pre_post_delta_deduplicates_unchanged_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.debugger.capsule import load_capsule, save_capsule

    torch = import_cpu_torch(monkeypatch)
    weight = torch.arange(64, dtype=torch.float32)
    before = {"weight": weight, "act": torch.tensor([1.0, 2.0, 3.0, 4.0])}
    after = {"weight": weight, "act": torch.tensor([9.0, 8.0, 7.0, 6.0])}
    cap_dir = tmp_path / "delta"
    manifest = save_capsule(cap_dir, before, post_tree=after, compression="zlib")
    assert manifest.post_delta_blob is not None
    assert manifest.post_delta_blob.dedup_against_pre
    assert manifest.post_delta_blob.raw_safetensors_bytes < manifest.pre_blob.raw_safetensors_bytes
    assert {entry.blob: entry.nbytes for entry in manifest.post_storage_index} == {"pre": 256, "post_delta": 16}
    loaded = load_capsule(cap_dir, reconstruct_tensors=True)
    for key in after:
        torch.testing.assert_close(loaded.pre_tree[key], before[key])
        torch.testing.assert_close(loaded.post_tree[key], after[key])

    unchanged = save_capsule(tmp_path / "unchanged", before, post_tree=before, compression="zlib")
    assert unchanged.post_delta_blob is None
    assert tuple(entry.dedup_ref_storage_key for entry in unchanged.post_storage_index) == tuple(
        entry.storage_key for entry in unchanged.pre_storage_index
    )


def test_capsule_auto_compression_with_only_stdlib(tmp_path: Path) -> None:
    probe = """
import sys
from pathlib import Path

from mindie_agent.debugger import capsule

root = Path(sys.argv[1])
archive = root / "auto.mcap.tar"
manifest = capsule.save_capsule(archive, [1, 2], allow_cli_zstd=False)
assert capsule.load_capsule(archive, reconstruct_tensors=False).pre_tree == [1, 2]

try:
    from compression import zstd
except ImportError:
    assert manifest.compression == "zlib"
    unavailable = root / "unavailable.mcap.tar"
    try:
        capsule.save_capsule(unavailable, [1, 2], compression="zstd", allow_cli_zstd=False)
    except capsule.MissingCompressionBackendError:
        assert not unavailable.exists()
    else:
        raise AssertionError("Explicit zstd compression accepted without a backend")
else:
    assert manifest.compression == "zstd"
"""
    result = run_owned(ProcessSpec(
        argv=(sys.executable, "-E", "-S", "-B", "-c", probe, str(tmp_path)),
        cwd=REPO_ROOT,
        deadline=Deadline.from_timeout(10),
    ))
    assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode(errors="replace")


def test_capsule_compressed_streaming_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger import capsule

    torch = import_cpu_torch(monkeypatch)
    compression, _ = capsule.resolve_compression_backend("auto")

    tensor = torch.tensor([1.0, 2.0, 3.0])
    archive_path = tmp_path / "compressed.mcap.tar"
    manifest = capsule.save_capsule(archive_path, {"tensor": tensor}, compression="auto")
    assert manifest.compression == compression
    with tarfile.open(archive_path) as archive:
        blob = archive.extractfile(manifest.pre_blob.file)
        assert blob is not None
        with blob:
            if compression == "zstd":
                assert blob.read(4) == bytes.fromhex("28b52ffd")
            else:
                assert zlib.decompress(blob.read()).endswith(struct.pack("<3f", 1.0, 2.0, 3.0))
    torch.testing.assert_close(
        capsule.load_capsule(archive_path, reconstruct_tensors=True).pre_tree["tensor"], tensor,
    )


def _require_gloo_distributed(torch_mod: Any) -> Any:
    dist = torch_mod.distributed
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("PyTorch has no Gloo backend")
    return dist


def test_capsule_replay_records_rng_and_distributed_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.capsule import (
        DistributedTraceScope,
        replay_capsule_call,
        save_capsule,
    )

    torch = import_cpu_torch(monkeypatch)
    dist = _require_gloo_distributed(torch)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1,
        timeout=timedelta(seconds=5),
    )
    cap_dir = tmp_path / "replay"
    try:
        with DistributedTraceScope(trace_distributed=True, torch_mod=torch) as scope:
            value = torch.tensor([21])
            scope.wrap_collective("all_reduce", dist.all_reduce)(value)
            assert value.item() == 21
        assert (scope.initialized, scope.rank, scope.world_size) == (True, 0, 1)
        manifest = save_capsule(
            cap_dir, {"args": (3, 4), "kwargs": {"bias": 5}}, det_lock=True,
            distributed_scope=scope, compression="none", torch_mod=torch,
        )
    finally:
        dist.destroy_process_group()

    assert manifest.distributed_initialized is True
    assert (manifest.distributed_rank, manifest.distributed_world_size) == (0, 1)
    assert manifest.det_lock_effective is False
    assert "already initialized" in manifest.det_lock_warning
    assert dict(manifest.runtime_flags)["rng_capture_status"] == "complete"
    assert manifest.distributed_collectives == ("all_reduce",)
    result = replay_capsule_call(
        cap_dir, lambda left, right, bias: left * right + bias, repeat=2, reconstruct_tensors=False,
    )
    assert result["output"] == 17


def test_storage_graph_tree_and_strided_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.storage_graph import (
        flatten_tree_with_paths,
        selected_byte_runs,
        unflatten_tree,
        views_overlap,
    )

    torch = import_cpu_torch(monkeypatch)
    pair = collections.namedtuple("PairNT", ["left", "right"])(3, _SampleSafeConfig(1, 0.5, "k"))
    tree = {"list": [1, (2, pair)]}
    leaves, spec = flatten_tree_with_paths(tree)
    assert len(leaves) == 6
    assert unflatten_tree([value for _, value in leaves], spec) == tree

    base = torch.arange(8)
    assert not views_overlap(base[::2], base[1::2])
    assert views_overlap(base[::2], base[2:4])
    assert len(selected_byte_runs((2,) * 8, (256, 128, 64, 32, 16, 8, 4, 2), 0, 2)) == 256


def test_storage_graph_prunes_restores_and_reconstructs_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.debugger import storage_graph

    torch = import_cpu_torch(monkeypatch)
    nbytes = 1024 * 1024
    storage_path = tmp_path / "storage.bin"
    with storage_path.open("wb") as stream:
        stream.truncate(nbytes)
    storage = torch.UntypedStorage.from_file(str(storage_path), True, nbytes)
    base = torch.empty(0, dtype=torch.float32).set_(storage, 0, (nbytes // 4,), (1,))
    view = base[1024:1040]
    values = torch.arange(1, 17, dtype=torch.float32)
    view.copy_(values)
    tree = {"view": view, "alias": view[::2]}
    snapshot = storage_graph.StorageGraph.capture(tree, capture_full_storage=False)
    assert snapshot.total_orig_storage_bytes == 1024 * 1024
    assert snapshot.total_captured_bytes == 64
    assert len(snapshot.blocks) == 1
    assert snapshot.blocks[0].active_runs == ((4096, 4160),)
    expected_run = struct.pack("<16f", *range(1, 17))
    assert snapshot.blocks[0].payload == expected_run

    with pytest.raises(storage_graph.SnapshotBudgetExceededError) as failure:
        storage_graph.StorageGraph.capture(tree, max_snapshot_bytes=63)
    assert failure.value.code == "snapshot_budget_exceeded"
    assert (failure.value.required_bytes, failure.value.budget_bytes) == (64, 63)

    base[0] = 19
    view.zero_()
    assert storage_graph.StorageGraph.restore_in_place(snapshot, tree) == 64
    torch.testing.assert_close(view, values)
    assert base[0].item() == 19
    with storage_path.open("rb") as stream:
        assert stream.read(4) == struct.pack("<f", 19)
        stream.seek(4096)
        assert stream.read(64) == expected_run
    rebuilt = storage_graph.StorageGraph.reconstruct_tree(snapshot)
    rebuilt["view"][2] = 99
    assert rebuilt["alias"][1].item() == 99
    assert view[2].item() == 3


def test_storage_graph_rejects_unsupported_torch_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.storage_graph import StorageGraph, UnsupportedTensorLayoutError

    torch = import_cpu_torch(monkeypatch)
    for tensor, code in (
        (torch.empty(1, device="meta"), "meta_tensor_unsupported"),
        (torch.quantize_per_tensor(torch.ones(1), 0.25, 0, torch.qint8), "quantized_tensor_unsupported"),
        (torch.ones(1).to_sparse(), "non_strided_layout_unsupported"),
    ):
        with pytest.raises(UnsupportedTensorLayoutError) as failure:
            StorageGraph.capture(tensor)
        assert failure.value.code == code


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_watch_ring_uses_native_reductions_and_bounded_latch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype_name: str,
) -> None:
    from mindie_agent.debugger.trace_compare import summarize_watch_json
    from mindie_agent.debugger.watch_ring import WatchRingBuffer, WatchStreamViolationError

    torch = import_cpu_torch(monkeypatch)
    dtype = getattr(torch, dtype_name)
    transfers: list[int] = []
    norms: list[tuple[Any, Any]] = []

    class WatchOperations(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types_arg: Any, args: tuple[Any, ...], kwargs=None) -> Any:
            options = kwargs or {}
            if func == torch.ops.aten._local_scalar_dense.default:
                pytest.fail("watch() extracted a host scalar")
            if (
                func == torch.ops.aten._to_copy.default
                and args[0].dtype != torch.float32
                and options.get("dtype") == torch.float32
            ):
                transfers.append(args[0].numel())
            if (
                func == torch.ops.aten.copy_.default
                and args[0].dtype == torch.float32
                and args[1].dtype != torch.float32
            ):
                transfers.append(args[1].numel())
            if func == torch.ops.aten.linalg_vector_norm.default:
                norms.append((args[0].dtype, options.get("dtype")))
            return func(*args, **options)

    ring = WatchRingBuffer(capacity=4, max_snapshot_numel=8)
    masked = torch.ones(128, dtype=dtype)
    masked[0] = float("inf")
    masked[100:] = float("nan")
    mask = torch.ones(128, dtype=torch.bool)
    mask[0] = False
    bad = torch.arange(64, dtype=dtype)
    bad[50] = float("nan")
    pre = torch.arange(64, dtype=dtype) * 0.5
    with WatchOperations():
        assert ring.watch(masked, name="masked", step=0, valid_mask=mask, valid_length=100, stream_id=1) == 0
        assert ring.watch(bad, name="bad", step=1, pre_tensor=pre, stream_id=1) == 1
    assert norms == [(dtype, torch.float32)] * 2
    if dtype != torch.float32:
        assert [size for size in transfers if size > 1] == [8, 8, 8]

    with pytest.raises(WatchStreamViolationError):
        ring.watch(masked, name="different-stream", stream_id=99)
    report = ring.readout()
    assert report.total_writes == 2
    assert report.latch_triggered and report.snapshot_complete
    assert (report.latched_step, report.latched_name) == (1, "bad")
    assert report.latched_post_values == tuple(range(8))
    assert report.latched_pre_values == tuple(index * 0.5 for index in range(8))
    clean, dirty = report.records
    assert (clean.nan_count, clean.inf_count) == (0, 0)
    assert clean.l2_norm == pytest.approx(math.sqrt(99))
    assert (dirty.nan_count, dirty.inf_count, dirty.argmax) == (1, 0, 63)
    assert dirty.l2_reduction == "linalg.vector_norm"
    output = tmp_path / "watch.json"
    ring.export_json(output)
    summary = summarize_watch_json(output, latch=True)
    assert (summary.nonfinite_records, summary.first_bad_name) == (1, "bad")


def test_watchpoint_cpu_hash_alias_mutation_and_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.watchpoint import MemoryWatchpoint, update_sha256_zero_copy

    torch = import_cpu_torch(monkeypatch)
    raw = b"mindie-zero-copy-payload"
    chunk = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    digest = hashlib.sha256()
    assert update_sha256_zero_copy(digest, chunk) == len(raw)
    assert digest.digest() == hashlib.sha256(raw).digest()

    tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
    alias = tensor[1:3]
    watchpoint = MemoryWatchpoint()
    storage_key = watchpoint.watch("activations", tensor)
    assert watchpoint.check(step=0) == ()
    assert watchpoint.clean_check_count == 1
    alias[0] = 99
    mutated, = watchpoint.check(step=1, candidate_mutators={"alias": alias, "disjoint": torch.zeros(2)})
    assert mutated.mutation_kind == "in_place_corrupted"
    assert mutated.storage_key == storage_key
    assert mutated.overlapping_mutators == ("alias",)
    assert mutated.previous_sha256 == hashlib.sha256(struct.pack("<4f", 1, 2, 3, 4)).hexdigest()
    assert mutated.observed_sha256 == hashlib.sha256(struct.pack("<4f", 1, 99, 3, 4)).hexdigest()
    assert mutated.bytes_transferred_d2h == 0
    assert watchpoint.check(step=2) == ()
    tensor.set_(tensor.clone())
    rebound, = watchpoint.check(step=3)
    assert rebound.mutation_kind == "rebound_storage"
    assert rebound.observed_sha256 == mutated.observed_sha256
    assert watchpoint.total_d2h_bytes == 0


def test_watchpoint_vectorized_checksum_spans_multiple_runs_and_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.watchpoint import compute_dual_channel_checksum

    torch = import_cpu_torch(monkeypatch)
    raw = torch.arange(16, dtype=torch.uint8)
    runs = ((1, 6), (9, 15))
    active = [*range(1, 6), *range(9, 15)]
    expected = (
        sum((byte + 1) * (index + 1) for index, byte in enumerate(active)),
        sum((byte ^ 0x5A) * (index * 131 + 3) for index, byte in enumerate(active)),
    )
    before = compute_dual_channel_checksum(raw, runs, chunk_bytes=3)
    assert before.total_bytes == len(active)
    assert before.as_ints() == expected
    assert compute_dual_channel_checksum(raw, runs, chunk_bytes=1).hex_digest() == before.hex_digest()
    raw[7] = 99
    assert compute_dual_channel_checksum(raw, runs).as_ints() == expected
    raw[9] = 99
    after = compute_dual_channel_checksum(raw, runs, chunk_bytes=3)
    assert all(left != right for left, right in zip(before.as_ints(), after.as_ints(), strict=True))


def test_lockstep_coarse_to_fine_and_fake_quant(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.lockstep import (
        FakeQuantContract,
        LockstepDiffer,
        resolve_healing_frontier,
        run_with_fake_quant,
    )

    torch = import_cpu_torch(monkeypatch)
    paths = ["layers", "layers.0", "layers.0.attn", "layers.0.mlp", "layers.1", "layers.1.attn"]
    assert resolve_healing_frontier(paths, layer_range=(0, 2), mode="leaves") == (
        "layers.0.attn", "layers.0.mlp", "layers.1.attn",
    )
    assert resolve_healing_frontier(paths, include_patterns=("layers.*",), mode="roots") == (
        "layers.0", "layers.1",
    )

    class Model(torch.nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.layers = torch.nn.Sequential()
            for layer in range(2):
                attn = torch.nn.Linear(4, 4, bias=False)
                attn.weight = torch.nn.Parameter(torch.eye(4))
                mlp = torch.nn.Linear(4, 4)
                mlp.weight = torch.nn.Parameter(torch.eye(4))
                torch.nn.init.constant_(mlp.bias, delta if layer == 1 else 0)
                self.layers.append(torch.nn.Sequential(collections.OrderedDict(attn=attn, mlp=mlp)))

        def forward(self, value: Any) -> Any:
            return self.layers(value)

    inputs = torch.tensor([1.0, 2.0, 3.0, 4.0])
    differ = LockstepDiffer(bisect_mode="coarse_to_fine", snapshot_parameters=False)
    with torch.no_grad():
        report = differ.compare(Model(0), Model(0.5), lambda model: model(inputs))
    assert report.schema == "mindie-lockstep/2"
    assert (report.status, report.bisection_stage, report.first_divergent_path) == (
        "diverged", "leaf", "layers.1.mlp",
    )
    assert report.frontier_paths == ("layers.1.attn", "layers.1.mlp")
    assert not report.parameters_snapshotted
    assert (differ.parameter_snapshots_taken, differ.parameter_snapshots_skipped) == (0, 6)
    assert len(json.dumps(dataclasses.asdict(report)).encode("utf-8")) < 32 * 1024

    linear = torch.nn.Linear(4, 1, bias=False)
    original = torch.tensor([[0.1234, -0.5678, 0.9123, -0.3456]])
    parameter = torch.nn.Parameter(original.clone())
    linear.weight = parameter
    assert run_with_fake_quant(linear, (inputs,)).reason == "missing_explicit_quant_contract"
    contract = FakeQuantContract(module_path="layers.0.attn", weight_bits=4, quant_scheme="per_tensor")
    result = run_with_fake_quant(linear, (inputs,), contract=contract)
    assert result.status == "ok" and result.used_functional_call
    assert linear.weight is parameter
    torch.testing.assert_close(linear.weight, original)
    assert result.output.item() != pytest.approx(linear(inputs).item())


@pytest.mark.parametrize(("tail", "length", "expected"), [
    (0.0, 1, "clean_zero"),
    (2.0, 1, "finite_dirty"),
    (float("nan"), 1, "nonfinite_pollution"),
    (2.0, 2, "not_applicable"),
    (0.0, None, "not_applicable"),
])
def test_lockstep_reports_unused_slots_from_tensor_output(
    monkeypatch: pytest.MonkeyPatch, tail: float, length: int | None, expected: str,
) -> None:
    from mindie_agent.debugger.lockstep import LockstepDiffer

    torch = import_cpu_torch(monkeypatch)
    reference = torch.nn.Sequential(torch.nn.Identity())
    target = torch.nn.Sequential(torch.nn.Identity())
    expected_output = torch.tensor([1.0, 0.0])
    observed_output = torch.tensor([1.0, tail])
    report = LockstepDiffer(bisect_mode="leaf").compare(
        reference, target, lambda model: model(expected_output),
        tgt_run_fn=lambda model: model(observed_output), valid_length=length,
    )
    diff, = report.module_diffs
    assert diff.canonical_path == "0"
    assert diff.unused_slot_status == expected


def test_lockstep_jitter_accumulates_integer_complex_and_nonfinite_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.lockstep import JitterAccumulator

    torch = import_cpu_torch(monkeypatch)
    integers = JitterAccumulator()
    for offset in (0, 1, 2):
        integers.update(torch.tensor([10 + offset, 20]))
    summary = integers.summary()
    assert (summary.count, summary.max_range) == (3, 2)
    assert integers.is_within_jitter(1.5)
    assert not integers.is_within_jitter(5)

    nonfinite = JitterAccumulator()
    for _ in range(3):
        nonfinite.update(torch.tensor([float("nan"), float("inf"), float("-inf"), 1]))
    assert nonfinite.summary().nonfinite_inconsistent_count == 0
    nonfinite.update(torch.tensor([0, float("inf"), float("-inf"), 1]))
    assert nonfinite.summary().nonfinite_inconsistent_count == 1

    complex_values = JitterAccumulator()
    complex_values.update(torch.tensor([1.0 + 3j, 2.0 + 4j]))
    complex_values.update(torch.tensor([1.0 + 3j, 2.5 + 4j]))
    assert complex_values.summary().is_complex
    assert complex_values.summary().max_range == pytest.approx(0.5)


def test_lockstep_control_flow_divergence_and_sjr_baseline_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.lockstep import LockstepDiffer

    torch = import_cpu_torch(monkeypatch)
    inputs = torch.tensor([1.0, 2.0])
    reference = torch.nn.Sequential(collections.OrderedDict(a=torch.nn.Identity(), b=torch.nn.Identity()))
    target = torch.nn.Sequential(collections.OrderedDict(b=torch.nn.Identity(), a=torch.nn.Identity()))
    report = LockstepDiffer(bisect_mode="leaf").compare(reference, target, lambda model: model(inputs))
    assert (report.status, report.first_divergent_path) == ("control_flow_diverged", "b")

    class Add(torch.nn.Module):
        def __init__(self, deltas: tuple[float, ...]) -> None:
            super().__init__()
            self.deltas = iter(deltas)

        def forward(self, value: Any) -> Any:
            return value + next(self.deltas)

    reference = torch.nn.Sequential(Add((0.0, 0.02, -0.02, 0.0)))
    target = torch.nn.Sequential(Add((0.015,)))
    differ = LockstepDiffer(atol=1e-4, rtol=1e-4, bisect_mode="leaf", sjr_baseline_runs=3)
    report = differ.compare(reference, target, lambda model: model(inputs))
    assert (report.status, report.sjr_baseline_runs) == ("clean", 3)


def test_fp32_reference_uses_real_modes_and_dispatches_a_registered_custom_op(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.fp32_reference import fp32_reference_context, run_fp32_reference

    torch = import_cpu_torch(monkeypatch)
    inputs = torch.arange(4, dtype=torch.float32)
    original_to = torch.Tensor.to
    with fp32_reference_context() as state:
        torch.testing.assert_close(inputs.half(), inputs)
        torch.testing.assert_close(inputs.to(dtype=torch.bfloat16), inputs)
        assert "cpu" in state.autocast_devices_disabled
        assert state.promoted_call_count >= 2
        assert torch.Tensor.to is original_to
    assert inputs.half().dtype == torch.float16
    assert torch.Tensor.to is original_to

    library = torch.library.Library("mindie_qa_fp32", "DEF")
    library.define("scale(Tensor value) -> Tensor")
    library.impl("scale", lambda value: value * 2, "CPU")
    custom_op = torch.ops.mindie_qa_fp32.scale.default
    torch.testing.assert_close(custom_op(inputs), inputs * 2)
    report = run_fp32_reference(custom_op, (inputs,))
    assert report.status == "ok"
    assert report.partial_fp32_coverage
    assert report.uncovered_custom_ops == ("mindie_qa_fp32.scale.default",)
    assert any("partial_fp32_coverage" in warning for warning in report.warnings)


def test_fp32_reference_enforces_budget_and_detects_mixed_dtype_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.fp32_reference import (
        Fp32MemoryBudgetExceededError,
        MixedDtypeStorageAliasError,
        run_fp32_reference,
    )

    torch = import_cpu_torch(monkeypatch)
    inputs = torch.ones(512, dtype=torch.float16)

    def must_not_run(*args: Any) -> Any:
        pytest.fail("FP32 reference ran before validating its inputs")

    with pytest.raises(Fp32MemoryBudgetExceededError) as budget:
        run_fp32_reference(must_not_run, (inputs,), memory_budget_bytes=1024)
    assert (budget.value.estimated_bytes, budget.value.budget_bytes) == (2048, 1024)
    report = run_fp32_reference(must_not_run, (inputs,), memory_budget_bytes=1024, raise_on_budget_exceeded=False)
    assert report.status == "budget_exceeded"
    with pytest.raises(MixedDtypeStorageAliasError, match="mixed_dtype_storage_alias"):
        run_fp32_reference(must_not_run, (inputs, inputs.view(torch.bfloat16)))


def test_aclgraph_guard_observes_real_torch_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.aclgraph import ACLGraphCaptureGuard, ACLGraphCaptureHazardError

    torch = import_cpu_torch(monkeypatch)
    inputs = torch.tensor([1.0])
    with ACLGraphCaptureGuard() as guard:
        assert inputs.item() == 1
        indices = inputs.nonzero(as_tuple=True)
    assert torch.equal(indices[0], torch.tensor([0]))
    assert guard.report().status == "capture_hazard"
    assert tuple(violation.kind for violation in guard.report().violations) == ("item", "nonzero_as_tuple")

    meta = torch.empty(1, device="meta")
    with pytest.raises(ACLGraphCaptureHazardError), ACLGraphCaptureGuard(strict=True) as strict_guard:
        meta.to("cpu")
    assert strict_guard.report().violations[0].kind == "d2h_to_cpu_transfer"

    with pytest.raises(ValueError, match="forward failed"), ACLGraphCaptureGuard() as failed:
        inputs.add(1)
        raise ValueError("forward failed")
    assert failed.report().status == "error"
    assert failed.report().error_code == "user_script_exception"

    def timed_out() -> None:
        raise TimeoutError("forward deadline")

    with pytest.raises(TimeoutError, match="forward deadline"):
        ACLGraphCaptureGuard().run_callable(timed_out)


def test_aclgraph_address_tracker_checks_capture_and_replay_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.aclgraph import ACLGraphAddressTracker, CaptureModeForbiddenError

    torch = import_cpu_torch(monkeypatch)
    static = torch.arange(4).reshape(2, 2)
    tracker = ACLGraphAddressTracker()
    if torch.cuda.is_available():
        cuda_input = torch.arange(4, device="cuda")
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            with pytest.raises(CaptureModeForbiddenError, match="capture_mode_forbidden"):
                tracker.snapshot_inputs({"hidden": cuda_input})
            with pytest.raises(CaptureModeForbiddenError):
                tracker.verify_replay_inputs({"hidden": cuda_input})
            cuda_output = cuda_input + 1
        assert cuda_output.shape == cuda_input.shape

    assert tracker.snapshot_inputs({"hidden": static}) == 1
    clean = tracker.verify_replay_inputs(
        {"hidden": static}, slot_mapping=torch.tensor([2, -1, 3, -1]), kv_cache_capacity=16, num_actual_tokens=3,
        local_slot_mask=torch.tensor([True, False, True, False]), block_table=torch.tensor([[-1, -1, 0, 1]]),
        seq_lens=torch.tensor([64]), block_size=16, total_num_blocks=8, swa_window_size=32,
    )
    assert (clean.status, clean.violation_count) == ("clean", 0)

    invalid = tracker.verify_replay_inputs(
        {"hidden": torch.arange(2)}, slot_mapping=[99, 1, 5, -1], kv_cache_capacity=16, num_actual_tokens=2,
        block_table=[[0, 12], [0]], seq_lens=[32, 32], block_size=16, total_num_blocks=8,
    )
    assert invalid.status == "violation"
    assert {violation.kind for violation in invalid.violations} == {
        "rebound_pointer", "shape_mismatch_against_captured_bucket", "active_slot_out_of_bounds",
        "unmasked_padded_slot_mapping", "block_table_out_of_bounds", "block_table_capacity_insufficient",
    }


def test_aclgraph_dumper_budget_hooks_and_divergence(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.debugger.aclgraph import (
        ACLGraphCaptureGuard,
        ACLGraphDumper,
        DumperHbmBudgetExceededError,
    )

    torch = import_cpu_torch(monkeypatch)
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
    for bad_include in ((), ("*",), ("**",), (".*",), ("*.*",)):
        with pytest.raises(ValueError, match="wildcard_include_forbidden"):
            ACLGraphDumper(include=bad_include)
    small = ACLGraphDumper(include=("0", "1"), max_steps=4, max_snapshot_numel=16, max_hbm_bytes=256)
    with pytest.raises(DumperHbmBudgetExceededError) as budget:
        small.attach(model)
    assert budget.value.required_bytes == 576

    graph = ACLGraphDumper(include=("0", "1"), max_steps=2, max_snapshot_numel=4, max_hbm_bytes=4096)
    eager = ACLGraphDumper(include=("0", "1"), max_steps=2, max_snapshot_numel=4, max_hbm_bytes=4096)
    inputs = torch.tensor([1.0, 2.0, 3.0, 4.0])
    try:
        assert graph.attach(model) == ("0", "1")
        assert eager.attach(model) == ("0", "1")
        with ACLGraphCaptureGuard(strict=True) as guard:
            model(inputs)
            graph.advance_step()
            eager.advance_step()
        assert guard.report().status == "clean"
        assert graph.index_copy_writes == 2
        torch.testing.assert_close(graph.get_slot_buffer("0")[0], inputs)
        assert graph.compare_with_eager(eager).status == "ok"
        graph.get_slot_buffer("1")[0, 0] += 5
        report = graph.compare_with_eager(eager)
        assert (report.schema, report.status, report.first_divergent_layer) == ("mindie-aclgraph/2", "diverged", "1")
    finally:
        graph.close()
        eager.close()
