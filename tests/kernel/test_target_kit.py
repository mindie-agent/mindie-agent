# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for the single-package engine-agnostic target_kit and clean-room native templates."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import shutil
import struct
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    CoDesignKind,
    FieldKind,
    GateCode,
    LinearityPoint,
    Parameter,
    ParameterABI,
    PromotionVerdict,
    Verdict,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.evaluate import StateSnapshot, evaluate_universal_bench
from mindie_agent.kernel.target_kit import (
    NATIVE_SOURCE_NAMES,
    SpeculativeStepCase,
    StrideBenchmarkInputs,
    build_2d_grid,
    compile_native_launcher,
    native_source_dir,
    packaged_native_sources,
    run_linearity_sweep,
    run_three_way_stride_diagnostic,
    target_kit_dir,
    verify_slot_addressing_64bit,
    verify_speculative_state_outcomes,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    DEFAULT_A5_HBM_PEAK_GBPS,
    DEFAULT_A5_L2_BYTES,
    SKU_HARDWARE_CEILINGS,
    BenchBlockSample,
    UniversalBenchConfig,
    UniversalBenchReceipt,
    _summarize_abba_blocks,
    compose_universal_receipt,
    load_direct_elf_kernel,
    pack_abi_args,
    resolve_hardware_ceilings,
    run_universal_abba_bench,
)
from mindie_agent.kernel.target_kit.linearity_sweeper import (
    NpuLinearityRunner,
    sweep_npu_2d_linearity,
)
from mindie_agent.kernel.target_kit.stateful_verify import (
    NpuHighSlot64BitReport,
    NpuStatefulForkReport,
    run_npu_high_slot_64bit_test,
    run_npu_stateful_fork_test,
)
from mindie_agent.kernel.target_kit.stride_diagnostic import (
    NpuStrideProbeConfig,
    NpuStrideProbeResult,
    _build_cli_parser,
    probe_npu_stride_bandwidth,
)


def _balanced_cold_blocks(baseline_us: float, candidate_us: float, count: int = 6) -> tuple[BenchBlockSample, ...]:
    ratio = baseline_us / candidate_us
    return tuple(
        BenchBlockSample(i, "AB" if i % 2 == 0 else "BA", "cold_l2", baseline_us, candidate_us, ratio)
        for i in range(count)
    )


def test_packaged_native_sources_present_and_clean_room() -> None:
    assert target_kit_dir().is_dir()
    sources = packaged_native_sources()
    assert tuple(p.name for p in sources) == NATIVE_SOURCE_NAMES
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "Mulan PSL v2" in text
        assert "acl/acl.h" not in text and "acl_rt.h" not in text and "kernel_operator.h" not in text


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("clang++") is None,
    reason="no C++ compiler available on host",
)
def test_native_launcher_and_headers_compile_cleanly(tmp_path: Path) -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler is not None
    built = compile_native_launcher(tmp_path / "lib", compiler=compiler)
    assert built.library_path.is_file() and built.library_path.is_absolute() and not built.cache_hit
    cached = compile_native_launcher(tmp_path / "lib", compiler=compiler)
    assert cached.cache_hit and cached.library_sha256 == built.library_sha256
    assert cached.compiler == built.compiler

    # Relative output_dir must resolve cleanly without double-prefixing relative paths (P1-28).
    repo_root = Path(__file__).resolve().parents[2]
    rel_check = run_owned(ProcessSpec(
        (
            sys.executable,
            "-c",
            "from pathlib import Path; "
            "from mindie_agent.kernel.target_kit.direct_elf_harness import compile_native_launcher; "
            f"res = compile_native_launcher(Path('nested/rel_lib'), compiler={compiler!r}); "
            "assert res.library_path.is_file() and res.library_path.is_absolute(); "
            "assert res.library_path.parent.name == 'rel_lib'; "
            "print(res.library_path)",
        ),
        Deadline.from_timeout(30),
        cwd=tmp_path,
        env_overrides=(("PYTHONPATH", str(repo_root)),),
    ))
    assert rel_check.exit_code == 0, rel_check.stderr
    assert (tmp_path / "nested" / "rel_lib").is_dir()

    # Verify C ABI symbols resolve cleanly; without libascendcl.so, runtime reports unavailable (0).
    lib = ctypes.CDLL(str(built.library_path))
    lib.mindie_elf_runtime_available.restype = ctypes.c_int32
    has_acl = False
    try:
        ctypes.CDLL("libascendcl.so")
        has_acl = True
    except OSError:
        has_acl = False
    assert lib.mindie_elf_runtime_available() == (1 if has_acl else 0)

    # Compile-check all three header-only templates with C++17 strict warnings.
    probe = tmp_path / "header_probe.cpp"
    probe.write_text(
        '#include "cycle_timer.hpp"\n'
        '#include "a5_tile_primitives.hpp"\n'
        '#include "schedule_skeletons.hpp"\n'
        "int main() {\n"
        "  uint64_t off = 0;\n"
        "  bool ok = mindie_kernel::a5::checked_byte_offset_u64(0, 2048ULL, 1048576ULL, 1048576ULL, 4294967296ULL, &off);\n"
        "  if (!ok || off != 2147483648ULL) return 1;\n"
        "  uint8_t s = 0;\n"
        "  if (!mindie_kernel::a5::mx_e2m1_bias_scale_byte(127, &s) || s != 133) return 2;\n"
        "  if (mindie_kernel::a5::mx_e2m1_bias_scale_byte(249, &s)) return 3;\n"
        "  if (!mindie_kernel::a5::mx_e2m1_bias_scale_byte(255, &s) || s != 255) return 4;\n"
        "  int seen = 0;\n"
        "  mindie_kernel::schedules::PagedAttnSchedule<true>::run_blocks(\n"
        "      3, [&](uint32_t, uint32_t){}, [&](uint32_t, uint32_t){ ++seen; },\n"
        "      [&](bool partial){ if (!partial) seen = -1; });\n"
        "  return seen == 3 ? 0 : 5;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "header_probe"
    comp = run_owned(ProcessSpec(
        (compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(native_source_dir()),
         str(probe), "-o", str(exe)),
        Deadline.from_timeout(30),
        cwd=tmp_path,
    ))
    assert comp.exit_code == 0, comp.stderr
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(10), cwd=tmp_path))
    assert run.exit_code == 0, run.stderr


def test_direct_elf_abi_packing_and_loader_validation(tmp_path: Path) -> None:
    """Verify ParameterABI LP64 packing and typed load_direct_elf_kernel validation offline (P1-05)."""
    class _PtrObj:
        def __init__(self, addr: int) -> None:
            self._addr = addr

        def data_ptr(self) -> int:
            return self._addr

    abi = ParameterABI(
        fields=(
            Parameter("src", FieldKind.POINTER, 0, 8, 8),
            Parameter("dst", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 4, 4),
            Parameter("delta", FieldKind.SIGNED, 20, 4, 4),
            Parameter("scale", FieldKind.FLOAT, 24, 4, 4),
        ),
        size=32,
        alignment=8,
    )
    packed = pack_abi_args(abi, {
        "src": _PtrObj(0x1200_0000_1000),
        "dst": 0x1200_0000_2000,
        "count": 4096,
        "delta": -17,
        "scale": 0.25,
    })
    assert len(packed) == 32
    assert struct.unpack_from("<QQIif", packed, 0) == (0x1200_0000_1000, 0x1200_0000_2000, 4096, -17, 0.25)

    with pytest.raises(ValueError, match="ABI parameter mismatch"):
        pack_abi_args(abi, {"src": 0, "dst": 0})
    with pytest.raises(TypeError, match="boolean"):
        pack_abi_args(abi, {"src": True, "dst": 0, "count": 1, "delta": 0, "scale": 1.0})
    with pytest.raises(ValueError, match="outside"):
        pack_abi_args(abi, {"src": 0, "dst": 0, "count": -1, "delta": 0, "scale": 1.0})

    abi_file = tmp_path / "abi.json"
    abi_file.write_bytes(KERNEL_CODEC.dumps(abi))
    with pytest.raises(FileNotFoundError, match="Direct-ELF binary not found"):
        load_direct_elf_kernel(tmp_path / "missing.elf", "k_entry", abi_file)
    fake_elf = tmp_path / "dummy.elf"
    fake_elf.write_bytes(b"\x7fELF")
    with pytest.raises(ValueError, match="block_dim"):
        load_direct_elf_kernel(fake_elf, "k_entry", abi_file, block_dim=0)
    if shutil.which("g++") or shutil.which("clang++"):
        compiler = shutil.which("g++") or shutil.which("clang++")
        assert compiler is not None
        has_acl = False
        try:
            ctypes.CDLL("libascendcl.so")
            has_acl = True
        except OSError:
            has_acl = False
        if not has_acl:
            with pytest.raises(RuntimeError, match="AscendCL runtime"):
                load_direct_elf_kernel(
                    fake_elf,
                    "k_entry",
                    abi_file,
                    build_dir=tmp_path / "launcher_cache",
                    enable_torch_npu_queue=False,
                    compiler=compiler,
                )


def test_calibrated_hardware_ceilings_and_paired_receipt_composition() -> None:
    """Verify calibrated SKU ceilings (P1-15), paired estimator (P1-12), and receipt composition (P1-07)."""
    assert DEFAULT_A5_HBM_PEAK_GBPS == 4000.0
    assert DEFAULT_A5_L2_BYTES == 128 * 1024 * 1024
    assert set(SKU_HARDWARE_CEILINGS.keys()) == {"Ascend950DT_9582", "Ascend910_9382", "Ascend910_9362"}

    a5 = resolve_hardware_ceilings("A5")
    assert a5.hbm_peak_gbps == 4000.0 and a5.l2_bytes == 128 * 1024 * 1024
    assert a5.ub_bytes == 248 * 1024 and a5.l0c_bytes == 256 * 1024
    a3_9382 = resolve_hardware_ceilings("A3")
    assert a3_9382.hbm_peak_gbps == 1600.0 and a3_9382.l2_bytes == 192 * 1024 * 1024
    a3_9362 = resolve_hardware_ceilings("Ascend910_9362")
    assert a3_9362.hbm_peak_gbps == 1600.0 and a3_9362.l2_bytes == 168 * 1024 * 1024

    a3_cfg = UniversalBenchConfig.for_sku("Ascend910_9382")
    assert a3_cfg.hbm_peak_gbps == 1600.0 and a3_cfg.l2_bytes == 192 * 1024 * 1024

    # Paired AB/BA estimator matches evaluate_universal_bench() identically (P1-12).
    blocks = (
        BenchBlockSample(0, "AB", "cold_l2", 100.0, 50.0, 2.0),
        BenchBlockSample(1, "BA", "cold_l2", 110.0, 50.0, 2.2),
        BenchBlockSample(2, "AB", "cold_l2", 120.0, 60.0, 2.0),
        BenchBlockSample(3, "BA", "cold_l2", 132.0, 60.0, 2.2),
    )
    b_med, c_med, sp_med, ab_r, ba_r, oe_pct = _summarize_abba_blocks(blocks)
    assert sp_med == pytest.approx(b_med / c_med)
    assert oe_pct == pytest.approx(abs(2.0 - 2.2) / 2.1 * 100.0)

    receipt = UniversalBenchReceipt(
        schema="mindie-universal-bench/1",
        name="fused_qsa_gather",
        passed=True,
        failure_reasons=(),
        blocks=4,
        replays_per_block=20,
        use_npu_graph=True,
        cold_l2=True,
        cold_l2_strategy="cold_ring(slots=16,unique_bytes=335544320)+npu_graph_streaming_ring",
        baseline_cold_us=b_med,
        candidate_cold_us=c_med,
        speedup_cold_x=sp_med,
        baseline_warm_us=90.0,
        candidate_warm_us=45.0,
        speedup_warm_x=2.0,
        baseline_median_us=b_med,
        candidate_median_us=c_med,
        speedup_x=sp_med,
        ab_block_ratios=ab_r,
        ba_block_ratios=ba_r,
        order_effect_pct=oe_pct,
        block_timings=blocks,
        l_star_us=33.55,
        compulsory_hbm_bytes=134_217_728,
        total_flops=0,
        achieved_hbm_gbps=2440.32,
        mbu=0.6101,
        achieved_tflops=None,
        mfu=None,
        poison_check_passed=True,
        parity_checked=True,
        parity_passed=True,
        rel_l2=1e-4,
        cosine=0.999999,
        max_abs=1e-3,
        nan_or_inf_count=0,
        graph_replay_checked=True,
        graph_replay_deterministic=True,
        eager_vs_graph_max_abs=0.0,
        device_name="Ascend950DT_9582",
        backend="triton",
        region="qsa",
        poison_verified=True,
        achieved_cold_l2=True,
        ring_unique_bytes=335_544_320,
        graph_replay_passed=True,
        eager_vs_graph_rel_l2=0.0,
        eager_vs_graph_cosine=1.0,
    )
    grid = build_2d_grid((4096, 16384), (32, 64))
    sweep = run_linearity_sweep(
        grid,
        lambda ctx, bs: LinearityPoint(ctx, bs, measured_us=ctx * bs / 1000.0,
                                       baseline_us=ctx * bs / 700.0, floor_us=ctx * bs / 1200.0),
    )
    assert len(sweep.to_universal_points()) == 4
    composed = compose_universal_receipt(receipt, linearity=sweep)
    verdict = evaluate_universal_bench(composed)
    assert verdict.promotion_verdict is PromotionVerdict.PASS
    assert verdict.speedup_x == pytest.approx(sp_med)
    assert verdict.order_effect_pct == pytest.approx(oe_pct)
    assert verdict.linearity is not None and verdict.linearity.code is GateCode.PASS

    # Deterministic-but-wrong graph replay must fail UniversalBenchReceipt.to_dict() & evaluate_universal_bench (P0-03).
    bad_graph_receipt = replace(
        receipt,
        passed=False,
        failure_reasons=("NPUGraph replay 0 rel_l2 1 exceeds tol 0.005",),
        graph_replay_deterministic=True,
        graph_replay_passed=False,
        eager_vs_graph_max_abs=2.5,
        eager_vs_graph_rel_l2=1.0,
        eager_vs_graph_cosine=0.0,
    )
    bad_doc = bad_graph_receipt.to_dict()
    assert bad_doc["graph_replay"]["passed"] is False
    bad_verdict = evaluate_universal_bench(bad_doc)
    assert bad_verdict.promotion_verdict is PromotionVerdict.FAIL
    assert bad_verdict.graph_replay_verdict is Verdict.FAIL


def test_stateful_64bit_addressing_and_speculative_outcomes() -> None:
    checks = verify_slot_addressing_64bit(
        (0, 2047, 2048, 4096, 4097),
        stride_bytes=1 << 20,
        payload_bytes=1 << 20,
        allocation_bytes=4097 * (1 << 20),
    )
    assert checks[1].in_bounds and not checks[1].crosses_int32_bytes
    assert checks[2].in_bounds and checks[2].crosses_int32_bytes and checks[2].byte_offset == (1 << 31)
    assert checks[3].in_bounds and checks[3].crosses_int32_elements
    assert not checks[4].in_bounds

    # Start offset < 2^31 must NOT count as crossing 2^31 even if slot end exceeds 2^31 (P0-12).
    straddle = verify_slot_addressing_64bit(
        (2047,),
        stride_bytes=1 << 20,
        payload_bytes=(1 << 20) + 64,
        allocation_bytes=(2049 << 20),
    )
    assert straddle[0].byte_offset < (1 << 31) < straddle[0].last_byte_exclusive
    assert not straddle[0].crosses_int32_bytes

    before = StateSnapshot((b"a0", b"sentinel"), (1, 1), ())
    good_after = StateSnapshot((b"a1", b"sentinel"), (2, 1), (0,))
    bad_after = StateSnapshot((b"a1", b"corrupt!"), (2, 1), (0,))
    ok = verify_speculative_state_outcomes((
        SpeculativeStepCase(0, before, good_after, good_after, b"out0", b"out0"),
        SpeculativeStepCase(1, before, good_after, good_after, b"out1", b"out1"),
    ))
    assert ok.verdict is Verdict.PASS and ok.outcomes_checked == 2
    fail = verify_speculative_state_outcomes((
        SpeculativeStepCase(0, before, good_after, bad_after, b"out0", b"out0"),
        SpeculativeStepCase(1, before, good_after, good_after, b"out1", b"wrong"),
    ))
    assert fail.verdict is Verdict.FAIL
    assert fail.failed_outcomes == (0,)
    assert fail.next_output_mismatches == (1,)


def test_linearity_sweeper_and_three_way_stride_diagnostic() -> None:
    grid = build_2d_grid((4096, 16384), (32, 64), boundary_neighbors=((16384, 65),))
    assert grid == ((4096, 32), (4096, 64), (16384, 32), (16384, 64), (16384, 65))
    summary = run_linearity_sweep(
        grid,
        lambda ctx, bs: LinearityPoint(ctx, bs, measured_us=ctx * bs / 1000.0,
                                       baseline_us=ctx * bs / 800.0, floor_us=ctx * bs / 1200.0),
    )
    assert summary.gate.code is GateCode.PASS
    assert summary.to_dict()["gate"]["points_checked"] == 5
    assert len(summary.to_universal_points()) == 5

    diag = run_three_way_stride_diagnostic(StrideBenchmarkInputs("attention", 2960.0, 344.0, 180.0))
    assert diag.code is GateCode.STRIDE_LAYOUT
    assert diag.codesign_order is not None and diag.codesign_order.kind is CoDesignKind.FRAMEWORK_LAYOUT


def test_target_kit_offline_contracts_and_lazy_torch_npu_isolation(tmp_path: Path) -> None:
    """Offline control-plane imports and validation must remain 100% torch/torch_npu-free."""
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules

    # 1. NpuStrideProbeConfig validation + CLI parser + NpuStrideProbeResult JSON serialization.
    cfg = NpuStrideProbeConfig(
        num_blocks=4096, block_size=128, num_kv_heads=1, head_dim=256, selected_blocks=512, dtype="bf16",
    )
    assert cfg.iters == 30 and cfg.warmup == 5 and cfg.flush_l2 is True
    assert cfg.use_npu_graph is False and cfg.measure_fused_gather is False
    with pytest.raises(ValueError, match="selected_blocks"):
        NpuStrideProbeConfig(64, 128, 1, 256, 65, "bf16")
    with pytest.raises(ValueError, match="unsupported dtype"):
        NpuStrideProbeConfig(64, 128, 1, 256, 32, "int42")

    cli_args = _build_cli_parser().parse_args([
        "--num-blocks", "4096", "--block-size", "128", "--head-dim", "256", "--selected", "512",
        "--no-flush-l2", "--use-npu-graph", "--measure-fused-gather", "--sku", "A5", "--json",
    ])
    assert cli_args.num_blocks == 4096 and cli_args.selected_blocks == 512 and cli_args.as_json is True
    assert cli_args.no_flush_l2 is True and cli_args.use_npu_graph is True and cli_args.measure_fused_gather is True
    assert cli_args.sku == "A5"

    diag = run_three_way_stride_diagnostic(StrideBenchmarkInputs("qsa_kv", 180.0, 42.0, 33.55))
    probe_res = NpuStrideProbeResult(
        real_stride_us=180.0,
        swizzled_stride_us=44.0,
        contiguous_us=42.0,
        real_bandwidth_gbps=745.6,
        swizzled_bandwidth_gbps=3050.4,
        contiguous_bandwidth_gbps=3195.7,
        bytes_moved=134_217_728,
        real_layout_stride=131_072,
        contiguous_layout_stride=65_536,
        diagnostic=diag,
        swizzled_layout_stride=131_584,
        gather_count=2,
        execution_mode="eager",
        flush_l2=True,
    )
    payload = json.loads(json.dumps(probe_res.to_dict()))
    assert payload["real_layout_stride"] == 131_072
    assert payload["swizzled_layout_stride"] == 131_584
    assert payload["gather_count"] == 2 and payload["execution_mode"] == "eager"
    assert payload["diagnostic"]["code"] == GateCode.STRIDE_LAYOUT.value

    # 2. UniversalBenchConfig validation & UniversalBenchReceipt balanced AB/BA serialization.
    bench_cfg = UniversalBenchConfig(blocks=6, replays_per_block=20, compulsory_hbm_bytes=64 * 1024 * 1024)
    assert bench_cfg.blocks == 6 and bench_cfg.hbm_peak_gbps == 4000.0
    with pytest.raises(ValueError, match="even integer"):
        UniversalBenchConfig(blocks=5)
    with pytest.raises(ValueError, match="cosine_tol"):
        UniversalBenchConfig(cosine_tol=1.5)
    with pytest.raises(ValueError, match="max_abs_tol"):
        UniversalBenchConfig(max_abs_tol=-1.0)

    receipt = UniversalBenchReceipt(
        schema="mindie-universal-bench/1",
        name="triton_silu_add",
        passed=True,
        failure_reasons=(),
        blocks=6,
        replays_per_block=20,
        use_npu_graph=True,
        cold_l2=True,
        cold_l2_strategy="cold_ring(slots=16,unique_bytes=335544320)+npu_graph_streaming_ring",
        baseline_cold_us=120.0,
        candidate_cold_us=60.0,
        speedup_cold_x=2.0,
        baseline_warm_us=50.0,
        candidate_warm_us=25.0,
        speedup_warm_x=2.0,
        baseline_median_us=120.0,
        candidate_median_us=60.0,
        speedup_x=2.0,
        ab_block_ratios=(2.0, 2.0, 2.0),
        ba_block_ratios=(2.0, 2.0, 2.0),
        order_effect_pct=0.0,
        block_timings=_balanced_cold_blocks(120.0, 60.0, 6),
        l_star_us=33.55,
        compulsory_hbm_bytes=134_217_728,
        total_flops=0,
        achieved_hbm_gbps=2236.96,
        mbu=0.5592,
        achieved_tflops=None,
        mfu=None,
        poison_check_passed=True,
        parity_checked=True,
        parity_passed=True,
        rel_l2=1e-4,
        cosine=0.999999,
        max_abs=1e-3,
        nan_or_inf_count=0,
        graph_replay_checked=True,
        graph_replay_deterministic=True,
        eager_vs_graph_max_abs=0.0,
        device_name="Ascend950DT_9582",
        poison_verified=True,
        achieved_cold_l2=True,
        ring_unique_bytes=335_544_320,
        graph_replay_passed=True,
        eager_vs_graph_rel_l2=0.0,
        eager_vs_graph_cosine=1.0,
    )
    receipt_json = json.loads(json.dumps(receipt.to_dict()))
    assert receipt_json["schema"] == "mindie-universal-bench/1" and receipt_json["passed"] is True
    assert len(receipt_json["timing"]["pairs"]) == 6
    verdict = evaluate_universal_bench(receipt_json)
    assert verdict.promotion_verdict is PromotionVerdict.PASS
    assert verdict.kernel_name == "triton_silu_add" and verdict.speedup_x == pytest.approx(2.0)

    # 3. enable_torch_npu_queue=True must fail closed when torch/torch_npu are absent.
    if importlib.util.find_spec("torch_npu") is None:
        with pytest.raises(FileNotFoundError):
            compile_native_launcher(tmp_path / "tq_lib", enable_torch_npu_queue=True)

    # 4. Linearity sweeper & stateful verify validate inputs before touching NPU runtime.
    runner = NpuLinearityRunner(candidate_fn=lambda: None, baseline_fn=lambda: None, variant="v1")
    assert runner.variant == "v1"
    with pytest.raises(ValueError, match="at least two"):
        sweep_npu_2d_linearity((4096,), (32,), lambda _c, _b: runner, floor_us_fn=lambda _c, _b: 10.0)
    with pytest.raises(ValueError, match="iters"):
        sweep_npu_2d_linearity((4096, 8192), (32,), lambda _c, _b: runner, floor_us_fn=lambda _c, _b: 10.0, iters=0)

    with pytest.raises(ValueError, match="does not cross 2\\^31"):
        run_npu_high_slot_64bit_test(lambda _p, _s: None, slot_shape=(4, 4), dtype="bf16", high_slot=16, low_slot=1)
    # Slot 2047 of 1 MiB slots starts at 2047 MiB (< 2^31) even though end == 2^31 -> must be rejected (P0-12).
    with pytest.raises(ValueError, match="does not cross 2\\^31"):
        run_npu_high_slot_64bit_test(lambda _p, _s: None, slot_shape=(32, 128, 128), dtype="bf16", high_slot=2047, low_slot=1)
    with pytest.raises(ValueError, match="high_slot"):
        run_npu_high_slot_64bit_test(lambda _p, _s: None, slot_shape=(32, 128, 128), dtype="bf16", high_slot=2, low_slot=3)
    with pytest.raises(ValueError, match="accept_outcomes"):
        run_npu_stateful_fork_test(lambda s, a: s, lambda s, a: s, object(), accept_outcomes=())
    with pytest.raises(ValueError, match="replay_count"):
        run_npu_stateful_fork_test(lambda s, a: s, lambda s, a: s, object(), accept_outcomes=(0, 1), replay_count=1)

    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.live_npu
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires MINDIE_LIVE_NPU=1 on leased Ascend NPU")
def test_live_npu_target_kit_harnesses(tmp_path: Path) -> None:
    """Fast live Ascend NPU positive and negative verification of all 4 target_kit harnesses (<90s)."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # 1. Matched-gather 3-way stride probe (eager cold + eager warm + optional fused gather, P1-16).
    stride_res = probe_npu_stride_bandwidth(
        NpuStrideProbeConfig(
            num_blocks=512, block_size=128, num_kv_heads=1, head_dim=256, selected_blocks=128, dtype="bf16",
            iters=8, warmup=3, flush_l2=True, use_npu_graph=False, measure_fused_gather=True,
        ),
    )
    assert stride_res.real_stride_us > 0 and stride_res.contiguous_us > 0
    assert stride_res.real_layout_stride == 131_072
    assert stride_res.swizzled_layout_stride == 131_584
    assert stride_res.contiguous_layout_stride == 65_536
    assert stride_res.gather_count == 2 and stride_res.execution_mode == "eager" and stride_res.flush_l2 is True
    assert stride_res.fused_swizzled_us is not None and stride_res.fused_swizzled_us > 0
    assert stride_res.fused_bytes_moved == 2 * 128 * 131_584

    warm_eager_stride = probe_npu_stride_bandwidth(
        NpuStrideProbeConfig(
            num_blocks=256, block_size=128, num_kv_heads=1, head_dim=256, selected_blocks=64, dtype="bf16",
            iters=6, warmup=2, flush_l2=False, use_npu_graph=False,
        ),
    )
    assert warm_eager_stride.execution_mode == "eager" and warm_eager_stride.flush_l2 is False

    # 2. Interleaved KV [4096, 2, 128, 256] negative control: layout-preserving clone & speedup ~ 1.0x (P0-05, P0-06).
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7)
    kv_idx = torch.randperm(4096, generator=gen, dtype=torch.int64)[:128].to("npu")
    observed_base_strides: list[tuple[int, ...]] = []
    observed_cand_strides: list[tuple[int, ...]] = []

    def _kv_base(k: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        observed_base_strides.append(tuple(k.stride()))
        return torch.index_select(k, 0, idx)

    def _kv_cand(k: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        observed_cand_strides.append(tuple(k.stride()))
        return torch.index_select(k, 0, idx)

    def _setup_interleaved_kv() -> dict[str, torch.Tensor]:
        pool = torch.randn((4096, 2, 128, 256), device="npu", dtype=torch.bfloat16)
        return {"k": pool[:, 0], "idx": kv_idx.clone()}

    kv_receipt = run_universal_abba_bench(
        baseline_fn=_kv_base,
        candidate_fn=_kv_cand,
        setup_inputs_fn=_setup_interleaved_kv,
        compulsory_hbm_bytes=2 * 128 * 128 * 256 * 2,
        blocks=4,
        replays_per_block=6,
        use_npu_graph=True,
        cold_l2=True,
        poison_outputs=True,
        check_parity=True,
        graph_replay_checks=4,
        warmup_iters=2,
        name="interleaved_kv_negative_control",
    )
    assert kv_receipt.passed is True
    assert kv_receipt.achieved_cold_l2 is True
    assert "slots=1," in kv_receipt.cold_l2_strategy
    assert observed_base_strides and all(st == (65536, 256, 1) for st in observed_base_strides)
    assert observed_cand_strides and all(st == (65536, 256, 1) for st in observed_cand_strides)
    assert 0.80 <= kv_receipt.speedup_x <= 1.25

    # 3. Positive AB/BA + explicit out poison_verified + alt_setup_inputs_fn (P0-03, P0-04).
    n_elems = 1 << 20
    pos_receipt = run_universal_abba_bench(
        baseline_fn=lambda x, y, out: out.copy_(torch.nn.functional.silu(x + y)),
        candidate_fn=lambda x, y, out: out.copy_(torch.nn.functional.silu(x + y)),
        setup_inputs_fn=lambda: {
            "x": torch.randn(n_elems, device="npu", dtype=torch.bfloat16),
            "y": torch.randn(n_elems, device="npu", dtype=torch.bfloat16),
            "out": torch.empty(n_elems, device="npu", dtype=torch.bfloat16),
        },
        alt_setup_inputs_fn=lambda: {
            "x": torch.randn(n_elems, device="npu", dtype=torch.bfloat16) * 1.5,
            "y": torch.randn(n_elems, device="npu", dtype=torch.bfloat16) - 0.5,
            "out": torch.empty(n_elems, device="npu", dtype=torch.bfloat16),
        },
        compulsory_hbm_bytes=3 * n_elems * 2,
        blocks=4,
        replays_per_block=8,
        use_npu_graph=True,
        cold_l2=True,
        poison_outputs=True,
        check_parity=True,
        graph_replay_checks=6,
    )
    assert pos_receipt.passed and pos_receipt.parity_passed and pos_receipt.poison_check_passed
    assert pos_receipt.poison_verified is True and pos_receipt.achieved_cold_l2 is True
    assert pos_receipt.graph_replay_checked and pos_receipt.graph_replay_deterministic and pos_receipt.graph_replay_passed

    # Fresh internal allocation without explicit out must report poison_verified=False honestly (P0-04).
    fresh_out_receipt = run_universal_abba_bench(
        baseline_fn=lambda x, y: torch.nn.functional.silu(x + y),
        candidate_fn=lambda x, y: torch.nn.functional.silu(x + y),
        setup_inputs_fn=lambda: {
            "x": torch.randn(1 << 16, device="npu", dtype=torch.bfloat16),
            "y": torch.randn(1 << 16, device="npu", dtype=torch.bfloat16),
        },
        blocks=2,
        replays_per_block=4,
        use_npu_graph=True,
        cold_l2=False,
        poison_outputs=True,
        check_parity=True,
        graph_replay_checks=4,
    )
    assert fresh_out_receipt.passed is True and fresh_out_receipt.poison_check_passed is True
    assert fresh_out_receipt.poison_verified is False

    # 4. Negative P0-03: deterministically wrong finite zeros during graph capture MUST FAIL graph check!
    def _graph_zero_bug(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if torch.npu.is_current_stream_capturing():
            return torch.zeros_like(x)
        return x + y

    bad_graph = run_universal_abba_bench(
        baseline_fn=lambda x, y: x + y,
        candidate_fn=_graph_zero_bug,
        setup_inputs_fn=lambda: {
            "x": torch.ones(1 << 14, device="npu", dtype=torch.float32) * 2.0,
            "y": torch.ones(1 << 14, device="npu", dtype=torch.float32) * 3.0,
        },
        blocks=2,
        replays_per_block=4,
        use_npu_graph=True,
        cold_l2=False,
        poison_outputs=True,
        check_parity=True,
        graph_replay_checks=4,
    )
    assert bad_graph.parity_passed is True
    assert bad_graph.graph_replay_deterministic is True
    assert bad_graph.graph_replay_passed is False
    assert bad_graph.passed is False
    assert bad_graph.to_dict()["graph_replay"]["passed"] is False

    # 5. Negative P0-04: baseline NaN MUST FAIL parity (never rel_l2=0, cosine=1)!
    nan_base = run_universal_abba_bench(
        baseline_fn=lambda x: torch.full_like(x, float("nan")),
        candidate_fn=lambda x: x * 2.0,
        setup_inputs_fn=lambda: {"x": torch.ones(1 << 14, device="npu", dtype=torch.float32)},
        blocks=2,
        replays_per_block=4,
        use_npu_graph=False,
        cold_l2=False,
        poison_outputs=True,
        check_parity=True,
    )
    assert nan_base.parity_passed is False and nan_base.passed is False and nan_base.nan_or_inf_count > 0

    # Negative P0-04: integer sentinel poison check catches unwritten int32 explicit output.
    int_noop = run_universal_abba_bench(
        baseline_fn=lambda x, out: out.copy_(x + 1),
        candidate_fn=lambda x, out: out,
        setup_inputs_fn=lambda: {
            "x": torch.arange(1024, device="npu", dtype=torch.int32),
            "out": torch.zeros(1024, device="npu", dtype=torch.int32),
        },
        blocks=2,
        replays_per_block=4,
        use_npu_graph=False,
        cold_l2=False,
        poison_outputs=True,
        check_parity=True,
    )
    assert int_noop.poison_check_passed is False and int_noop.passed is False

    # 6. Real 2D linearity sweep: never fabricates baseline_us when omitted, aggregates non-first fallback (P1-11).
    def _no_base_factory(ctx: int, bs: int) -> NpuLinearityRunner:
        x = torch.randn((bs, ctx), device="npu", dtype=torch.bfloat16)
        return NpuLinearityRunner(candidate_fn=lambda: torch.nn.functional.silu(x))

    no_base_sweep = sweep_npu_2d_linearity(
        (1024, 2048),
        (32, 64),
        _no_base_factory,
        floor_us_fn=lambda ctx, bs: (2 * ctx * bs * 2) / (DEFAULT_A5_HBM_PEAK_GBPS * 1e3),
        iters=3,
        use_npu_graph=False,
        cold_l2=False,
    )
    assert no_base_sweep.gate.code is GateCode.LINEARITY
    assert all(p.baseline_us is None and p.baseline_measured is False for p in no_base_sweep.points)

    def _lin_factory(ctx: int, bs: int) -> NpuLinearityRunner:
        x = torch.randn((bs, ctx), device="npu", dtype=torch.bfloat16)
        return NpuLinearityRunner(
            candidate_fn=lambda: torch.nn.functional.silu(x),
            baseline_fn=lambda: torch.nn.functional.silu(x),
            variant="silu_npu",
        )

    sweep = sweep_npu_2d_linearity(
        (2048, 4096),
        (32, 64),
        _lin_factory,
        floor_us_fn=lambda ctx, bs: (2 * ctx * bs * 2) / (DEFAULT_A5_HBM_PEAK_GBPS * 1e3),
        iters=6,
        use_npu_graph=True,
        cold_l2=False,
    )
    assert len(sweep.points) == 4
    assert all(p.measured_us > 0 and p.baseline_us > 0 for p in sweep.points)

    # Fallback on a non-first slot must be aggregated into LinearityPoint.fell_back (P1-11).
    slot_counter = [0]

    def _fb_factory(ctx: int, bs: int) -> NpuLinearityRunner:
        slot_idx = slot_counter[0]
        slot_counter[0] += 1
        x = torch.randn((bs, ctx), device="npu", dtype=torch.bfloat16)
        return NpuLinearityRunner(
            candidate_fn=lambda: torch.nn.functional.silu(x),
            baseline_fn=lambda: torch.nn.functional.silu(x),
            used_fallback=(slot_idx == 1),
            variant="fb_probe",
        )

    fb_sweep = sweep_npu_2d_linearity(
        (2048, 4096),
        (32,),
        _fb_factory,
        floor_us_fn=lambda ctx, bs: (2 * ctx * bs * 2) / (DEFAULT_A5_HBM_PEAK_GBPS * 1e3),
        iters=4,
        use_npu_graph=False,
        cold_l2=True,
    )
    assert fb_sweep.gate.code is GateCode.LINEARITY and fb_sweep.gate.fallback_count >= 1

    # 7. Real 64-bit high-slot (>2 GiB): no-op FAILS while real write with independent reference PASSES (P0-12).
    noop_hs = run_npu_high_slot_64bit_test(
        lambda _pool, _slot: None,
        slot_shape=(32, 128, 128),
        dtype="bf16",
        high_slot=2048,
        low_slot=3,
        sentinel_offsets=(-2, -1, 1, 2),
    )
    assert noop_hs.verdict is Verdict.FAIL and not noop_hs.high_slot_mutated and not noop_hs.low_slot_mutated

    def _slot_step(pool: torch.Tensor, slot_idx: int) -> torch.Tensor:
        pool[slot_idx].mul_(0.5).add_(0.25)
        return pool[slot_idx].sum(dim=-1)

    hs_report = run_npu_high_slot_64bit_test(
        _slot_step,
        slot_shape=(32, 128, 128),
        dtype="bf16",
        high_slot=2048,
        low_slot=3,
        sentinel_offsets=(-2, -1, 1, 2),
        reference_step_fn=_slot_step,
        require_output=True,
    )
    assert isinstance(hs_report, NpuHighSlot64BitReport)
    assert hs_report.verdict is Verdict.PASS and hs_report.crosses_int32_bytes
    assert hs_report.high_slot_byte_offset == (1 << 31)
    assert hs_report.high_slot_mutated and hs_report.low_slot_mutated and hs_report.reference_checked
    assert not hs_report.corrupted_sentinels

    # 8. Real 2-step MTP fork: good kernel passes all branches, branch-specific step-2 graph bug FAILS (P0-12).
    def _state_step(state: torch.Tensor, accept: int, step_idx: int = 0) -> torch.Tensor:
        scale = 1.0 / float(accept + 2 + step_idx)
        state.mul_(scale).add_(float(accept + step_idx) * 0.1)
        return state.mean(dim=-1)

    init_state = torch.randn((16, 128), device="npu", dtype=torch.bfloat16)
    fork_report = run_npu_stateful_fork_test(
        _state_step, _state_step, init_state, accept_outcomes=(0, 1, 2, 3), replay_count=6, use_npu_graph=True,
    )
    assert isinstance(fork_report, NpuStatefulForkReport)
    assert fork_report.verdict is Verdict.PASS and fork_report.graph_replay_deterministic
    assert fork_report.graph_replay_vs_eager_ok and fork_report.graph_outcomes_checked == (0, 1, 2, 3)

    # Branch-specific step-2 corruption (accept=1, step_idx=1) during graph capture must be caught!
    last_accept = [-1]

    def _corrupt_step2_branch1(state: torch.Tensor, accept: int, step_idx: int = 0) -> torch.Tensor:
        if step_idx == 0:
            last_accept[0] = accept
        out = _state_step(state, accept, step_idx)
        if step_idx == 1 and last_accept[0] == 1 and torch.npu.is_current_stream_capturing():
            state.add_(5.0)
            return out + 5.0
        return out

    bad_fork = run_npu_stateful_fork_test(
        _state_step,
        _corrupt_step2_branch1,
        init_state,
        accept_outcomes=(0, 1, 2, 3),
        replay_count=4,
        use_npu_graph=True,
    )
    assert bad_fork.verdict is Verdict.FAIL
    assert bad_fork.graph_replay_vs_eager_ok is False
    assert 1 in bad_fork.failed_graph_outcomes

    # State-alias return (kernel returns mutated state view directly) must not be corrupted by output poisoning.
    def _alias_state_step(state: torch.Tensor, accept: int, step_idx: int = 0) -> torch.Tensor:
        state.mul_(0.5).add_(float(accept + step_idx) * 0.1)
        return state

    alias_fork = run_npu_stateful_fork_test(
        _alias_state_step, _alias_state_step, init_state, accept_outcomes=(0, 2), replay_count=4, use_npu_graph=True,
    )
    assert alias_fork.verdict is Verdict.PASS and alias_fork.graph_replay_vs_eager_ok

    # 9. Real torch_npu queue launcher build on NPU host.
    tq_built = compile_native_launcher(tmp_path / "tq_lib", enable_torch_npu_queue=True)
    assert tq_built.library_path.is_file()
