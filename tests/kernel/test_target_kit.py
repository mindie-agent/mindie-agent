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
    LayoutTradeoffAdvice,
    NpuStrideProbeConfig,
    NpuStrideProbeResult,
    _assemble_stride_probe_result,
    _build_cli_parser,
    _invoke_custom_consumer,
    _validate_custom_consumer_contract,
    classify_stride_layout_recommendation,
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
    assert "acl_graph_elf_launcher.hpp" in NATIVE_SOURCE_NAMES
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
def test_r51_packaged_native_sources_compile_in_isolated_export_dir(tmp_path: Path) -> None:
    """R51: Copying ONLY packaged_native_sources() into an isolated dir must compile acl_graph_elf_launcher.cpp."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler is not None
    isolated = tmp_path / "exported_native"
    isolated.mkdir()
    for src in packaged_native_sources():
        shutil.copy2(src, isolated / src.name)
    assert (isolated / "acl_graph_elf_launcher.hpp").is_file()
    assert (isolated / "acl_graph_elf_launcher.cpp").is_file()
    out_obj = tmp_path / "acl_graph_elf_launcher.o"
    res = run_owned(ProcessSpec(
        (
            compiler,
            "-std=c++17",
            "-fPIC",
            "-c",
            str(isolated / "acl_graph_elf_launcher.cpp"),
            "-I",
            str(isolated),
            "-o",
            str(out_obj),
        ),
        Deadline.from_timeout(30),
    ))
    assert res.exit_code == 0, res.stderr
    assert out_obj.is_file() and out_obj.stat().st_size > 0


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
        build_purpose="release",
    )
    grid = build_2d_grid((4096, 16384), (32, 64))
    sweep = run_linearity_sweep(
        grid,
        lambda ctx, bs: LinearityPoint(ctx, bs, measured_us=ctx * bs / 1000.0,
                                       baseline_us=ctx * bs / 700.0, floor_us=ctx * bs / 1200.0),
    )
    assert len(sweep.to_universal_points()) == 4
    composed = compose_universal_receipt(receipt, linearity=sweep)
    assert composed["build_purpose"] == "release"
    verdict = evaluate_universal_bench(composed)
    assert verdict.promotion_verdict is PromotionVerdict.PASS
    assert verdict.speedup_x == pytest.approx(sp_med)
    assert verdict.order_effect_pct == pytest.approx(oe_pct)
    assert verdict.linearity is not None and verdict.linearity.code is GateCode.PASS

    # R22: Omitting build_purpose from receipt & compose_universal_receipt MUST fail closed.
    no_purpose_receipt = replace(receipt, build_purpose=None)
    assert "build_purpose" not in no_purpose_receipt.to_dict()
    assert evaluate_universal_bench(no_purpose_receipt.to_dict()).promotion_verdict is PromotionVerdict.FAIL
    with pytest.raises(ValueError, match="explicit build_purpose"):
        compose_universal_receipt(no_purpose_receipt, linearity=sweep)
    with pytest.raises(ValueError, match="non-empty BuildPurpose"):
        compose_universal_receipt(no_purpose_receipt, linearity=sweep, build_purpose="")
    with pytest.raises(ValueError, match="conflicts with"):
        compose_universal_receipt(receipt, linearity=sweep, extra={"build_purpose": "debug_trace"})
    composed_with_kwarg = compose_universal_receipt(no_purpose_receipt, linearity=sweep, build_purpose="release")
    assert composed_with_kwarg["build_purpose"] == "release"
    assert evaluate_universal_bench(composed_with_kwarg).promotion_verdict is PromotionVerdict.PASS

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

    # Phase-aware runtime copy separation: high pre-contiguous gain erased by runtime repack copy.
    adv_persistent = classify_stride_layout_recommendation(
        180.0, 120.0, runtime_copy_us=190.0, phase="decode"
    )
    assert isinstance(adv_persistent, LayoutTradeoffAdvice)
    assert adv_persistent.pre_contiguous_speedup_x == pytest.approx(1.5)
    assert adv_persistent.runtime_copy_speedup_x == pytest.approx(180.0 / 190.0)
    assert adv_persistent.recommendation == "change_persistent_allocator_or_write_end"
    assert "Do NOT insert per-layer runtime repack" in adv_persistent.rationale

    # Phase-aware layout insensitivity in mixed/prefill phase emits explicit cross-phase warning.
    adv_mixed = classify_stride_layout_recommendation(
        108.0, 100.0, runtime_copy_us=120.0, phase="mixed"
    )
    assert adv_mixed.recommendation == "attack_core_algorithm_or_reuse"
    assert adv_mixed.phase_note == (
        "layout_insensitive_in_phase:mixed; verify other phases (e.g. decode) separately "
        "and attack core algorithm/reuse"
    )

    adv_decode_insens = classify_stride_layout_recommendation(105.0, 100.0, phase="decode")
    assert adv_decode_insens.phase_note.startswith("layout_insensitive_in_phase:decode;")
    assert "prefill/mixed" in adv_decode_insens.phase_note

    # Marginal pre-contiguous (1.16x) with regressive runtime repack (0.93x): explicitly blocks runtime repack.
    adv_v10 = classify_stride_layout_recommendation(
        116.0, 100.0, runtime_copy_us=116.0 / 0.93, phase="mixed"
    )
    assert adv_v10.pre_contiguous_speedup_x == pytest.approx(1.16)
    assert adv_v10.runtime_copy_speedup_x == pytest.approx(0.93)
    assert adv_v10.recommendation == "avoid_runtime_repack_prefer_persistent_or_core"

    # Viable runtime repack when both pre-contiguous >= 1.25x and runtime_copy >= 1.05x.
    adv_viable = classify_stride_layout_recommendation(
        200.0, 100.0, runtime_copy_us=150.0, phase="decode"
    )
    assert adv_viable.recommendation == "runtime_repack_viable"

    # Missing repack arm with high pre-contiguous gain prompts measuring runtime_copy_us.
    adv_norepack = classify_stride_layout_recommendation(160.0, 100.0, phase="prefill")
    assert adv_norepack.recommendation == "pre_contiguous_beneficial_verify_repack"

    with pytest.raises(ValueError, match="invalid phase"):
        classify_stride_layout_recommendation(100.0, 80.0, phase="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive finite"):
        classify_stride_layout_recommendation(0.0, 80.0)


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
    assert cfg.phase == "unspecified" and cfg.include_repack_arm is True
    with pytest.raises(ValueError, match="selected_blocks"):
        NpuStrideProbeConfig(64, 128, 1, 256, 65, "bf16")
    with pytest.raises(ValueError, match="unsupported dtype"):
        NpuStrideProbeConfig(64, 128, 1, 256, 32, "int42")
    with pytest.raises(ValueError, match="invalid phase"):
        NpuStrideProbeConfig(64, 128, 1, 256, 32, "bf16", phase="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="consumer_fn must be callable"):
        probe_npu_stride_bandwidth(cfg, consumer_fn="not_callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="repack_scope"):
        NpuStrideProbeConfig(64, 128, 1, 256, 32, "bf16", repack_scope="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bytes_transferred"):
        probe_npu_stride_bandwidth(cfg, bytes_transferred=0)
    with pytest.raises(TypeError, match="indices"):
        probe_npu_stride_bandwidth(cfg, consumer_fn=lambda k, v: (k, v), indices=(0, 1))
    with pytest.raises(ValueError, match="selected_blocks"):
        probe_npu_stride_bandwidth(
            cfg,
            consumer_fn=lambda k, v: (k, v),
            include_repack_arm=True,
            repack_scope="selected_blocks",
        )

    # P1-10: Custom consumer contract passes indices and suppresses fictitious bandwidth/L* when bytes_transferred=None.
    received_calls: list[tuple[object, object, object]] = []

    def _three_arg_consumer(k_view: object, v_view: object, block_indices: object) -> tuple[object, object, object]:
        received_calls.append((k_view, v_view, block_indices))
        return (k_view, v_view, block_indices)

    assert (
        _validate_custom_consumer_contract(
            _three_arg_consumer,
            indices_provided=True,
            include_repack_arm=True,
            repack_scope="selected_blocks",
        )
        is True
    )
    assert (
        _validate_custom_consumer_contract(
            lambda k, v: (k, v),
            indices_provided=False,
            include_repack_arm=True,
            repack_scope="full_pool",
        )
        is False
    )
    sentinel_indices = (3, 11, 19)
    _invoke_custom_consumer(_three_arg_consumer, "k_real", "v_real", sentinel_indices, accepts_indices=True)
    assert received_calls == [("k_real", "v_real", sentinel_indices)]

    # Changing selected_count alone must NEVER fabricate bandwidth or L* for a custom consumer without bytes_transferred.
    custom_small_idx = _assemble_stride_probe_result(
        region="qsa_kv",
        eff_phase="decode",
        consumer_mode="custom_consumer",
        execution_mode="eager",
        flush_l2=True,
        real_us=180.0,
        swiz_us=90.0,
        contig_us=60.0,
        runtime_copy_us=195.0,
        real_layout_stride=131_072,
        swizzled_layout_stride=131_584,
        contiguous_layout_stride=65_536,
        selected_count=16,
        plane_bytes=65_536,
        eff_hbm_gbps=4000.0,
        sim_l_star_us=None,
        bytes_transferred=None,
        repack_scope="selected_blocks",
    )
    custom_large_idx = _assemble_stride_probe_result(
        region="qsa_kv",
        eff_phase="decode",
        consumer_mode="custom_consumer",
        execution_mode="eager",
        flush_l2=True,
        real_us=180.0,
        swiz_us=90.0,
        contig_us=60.0,
        runtime_copy_us=195.0,
        real_layout_stride=131_072,
        swizzled_layout_stride=131_584,
        contiguous_layout_stride=65_536,
        selected_count=512,
        plane_bytes=65_536,
        eff_hbm_gbps=4000.0,
        sim_l_star_us=None,
        bytes_transferred=None,
        repack_scope="selected_blocks",
    )
    for res_custom in (custom_small_idx, custom_large_idx):
        assert res_custom.bytes_moved is None
        assert res_custom.real_bandwidth_gbps is None
        assert res_custom.swizzled_bandwidth_gbps is None
        assert res_custom.contiguous_bandwidth_gbps is None
        assert res_custom.l_star_us is None
        assert res_custom.diagnostic is None
        assert res_custom.gather_count is None
        assert res_custom.repack_scope == "selected_blocks"
        assert res_custom.recommendation == "change_persistent_allocator_or_write_end"

    # Explicit bytes_transferred enables exact bandwidth + L* + StrideDiagnosticReport for custom consumer.
    custom_explicit_bytes = _assemble_stride_probe_result(
        region="qsa_kv",
        eff_phase="decode",
        consumer_mode="custom_consumer",
        execution_mode="eager",
        flush_l2=True,
        real_us=180.0,
        swiz_us=90.0,
        contig_us=60.0,
        runtime_copy_us=195.0,
        real_layout_stride=131_072,
        swizzled_layout_stride=131_584,
        contiguous_layout_stride=65_536,
        selected_count=16,
        plane_bytes=65_536,
        eff_hbm_gbps=4000.0,
        sim_l_star_us=None,
        bytes_transferred=120_000_000,
        repack_scope="selected_blocks",
    )
    assert custom_explicit_bytes.bytes_moved == 120_000_000
    assert custom_explicit_bytes.real_bandwidth_gbps == pytest.approx(120_000_000 / 180_000.0)
    assert custom_explicit_bytes.l_star_us == pytest.approx(120_000_000 / 4_000_000.0)
    assert custom_explicit_bytes.diagnostic is not None
    assert custom_explicit_bytes.diagnostic.code is GateCode.STRIDE_LAYOUT

    cli_args = _build_cli_parser().parse_args([
        "--num-blocks", "4096", "--block-size", "128", "--head-dim", "256", "--selected", "512",
        "--no-flush-l2", "--use-npu-graph", "--measure-fused-gather",
        "--phase", "decode", "--no-repack-arm", "--repack-scope", "full_pool", "--sku", "A5", "--json",
    ])
    assert cli_args.num_blocks == 4096 and cli_args.selected_blocks == 512 and cli_args.as_json is True
    assert cli_args.no_flush_l2 is True and cli_args.use_npu_graph is True and cli_args.measure_fused_gather is True
    assert cli_args.phase == "decode" and cli_args.no_repack_arm is True and cli_args.repack_scope == "full_pool"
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
        build_purpose="release",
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
def test_live_npu_target_kit_harnesses(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """Fast live Ascend NPU positive and negative verification of all 4 target_kit harnesses (<90s)."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # 1. Matched-gather 3-way stride probe with phase tagging + runtime copy separation + custom consumer_fn.
    stride_res = probe_npu_stride_bandwidth(
        NpuStrideProbeConfig(
            num_blocks=512, block_size=128, num_kv_heads=1, head_dim=256, selected_blocks=128, dtype="bf16",
            iters=8, warmup=3, flush_l2=True, use_npu_graph=False, measure_fused_gather=True,
            phase="decode", include_repack_arm=True,
        ),
    )
    assert stride_res.real_stride_us > 0 and stride_res.contiguous_us > 0
    assert stride_res.pre_contiguous_us == stride_res.contiguous_us
    assert stride_res.runtime_copy_us is not None and stride_res.runtime_copy_us > 0
    assert stride_res.phase == "decode" and stride_res.consumer_mode == "synthetic_index_select"
    assert stride_res.recommendation != ""
    assert stride_res.real_layout_stride == 131_072
    assert stride_res.swizzled_layout_stride == 131_584
    assert stride_res.contiguous_layout_stride == 65_536
    assert stride_res.gather_count == 2 and stride_res.execution_mode == "eager" and stride_res.flush_l2 is True
    assert stride_res.fused_swizzled_us is not None and stride_res.fused_swizzled_us > 0
    assert stride_res.fused_bytes_moved == 2 * 128 * 131_584

    custom_idx = torch.arange(0, 64, device="npu", dtype=torch.int64)
    custom_out = torch.empty((64, 128, 256), device="npu", dtype=torch.bfloat16)
    seen_custom_index_counts: list[int] = []

    def _custom_kv_consumer(
        k_cache: torch.Tensor, v_cache: torch.Tensor, block_indices: torch.Tensor
    ) -> torch.Tensor:
        seen_custom_index_counts.append(int(block_indices.numel()))
        torch.index_select(k_cache, 0, block_indices, out=custom_out)
        return custom_out.add_(v_cache.index_select(0, block_indices))

    warm_eager_stride = probe_npu_stride_bandwidth(
        NpuStrideProbeConfig(
            num_blocks=256, block_size=128, num_kv_heads=1, head_dim=256, selected_blocks=64, dtype="bf16",
            iters=6, warmup=2, flush_l2=False, use_npu_graph=False, phase="mixed", include_repack_arm=True,
            repack_scope="selected_blocks",
        ),
        consumer_fn=_custom_kv_consumer,
        indices=custom_idx,
    )
    assert warm_eager_stride.execution_mode == "eager" and warm_eager_stride.flush_l2 is False
    assert warm_eager_stride.consumer_mode == "custom_consumer" and warm_eager_stride.phase == "mixed"
    assert warm_eager_stride.repack_scope == "selected_blocks"
    assert warm_eager_stride.runtime_copy_us is not None and warm_eager_stride.runtime_copy_us > 0
    assert seen_custom_index_counts and all(c == 64 for c in seen_custom_index_counts)
    assert warm_eager_stride.bytes_moved is None
    assert warm_eager_stride.real_bandwidth_gbps is None
    assert warm_eager_stride.swizzled_bandwidth_gbps is None
    assert warm_eager_stride.contiguous_bandwidth_gbps is None
    assert warm_eager_stride.l_star_us is None
    assert warm_eager_stride.diagnostic is None

    explicit_custom_bytes = 3 * 64 * 128 * 256 * 2
    warm_explicit_stride = probe_npu_stride_bandwidth(
        NpuStrideProbeConfig(
            num_blocks=256, block_size=128, num_kv_heads=1, head_dim=256, selected_blocks=64, dtype="bf16",
            iters=4, warmup=2, flush_l2=False, use_npu_graph=False, phase="mixed", include_repack_arm=True,
            repack_scope="selected_blocks",
        ),
        consumer_fn=_custom_kv_consumer,
        indices=custom_idx,
        bytes_transferred=explicit_custom_bytes,
    )
    assert warm_explicit_stride.bytes_moved == explicit_custom_bytes
    assert warm_explicit_stride.real_bandwidth_gbps is not None and warm_explicit_stride.real_bandwidth_gbps > 0
    assert warm_explicit_stride.l_star_us is not None and warm_explicit_stride.l_star_us > 0
    assert warm_explicit_stride.diagnostic is not None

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

    from tests.conftest import record_live_npu_case_evidence

    record_live_npu_case_evidence(request, execution_mode="eager", backend="torch_npu")


@pytest.mark.tier1
def test_r2_36_overlay_opt_in_serving_worker_jit_lifecycle_subprocess(tmp_path: Path) -> None:
    """R2-36: Opt-in serving-worker JIT lifecycle hook in overlay_stacker (subprocess + adapter)."""
    import hashlib
    import subprocess

    from mindie_agent.contracts.jit import (
        ActiveSelectionKey,
        JitCandidateSpec,
        derive_physical_symbol,
    )
    from mindie_agent.contracts.kernel import Role, Worker
    from mindie_agent.kernel.target_kit.jit_runtime import (
        ControlledElfBackend,
        JitRuntime,
        ShadowValidationCase,
        get_worker_jit_runtime,
        register_worker_jit_runtime,
    )
    from mindie_agent.kernel.target_kit.overlay_stacker import (
        KernelHitTracker,
        OverlayLayerSpec,
        OverlayWorkerJitAdapter,
        build_symlink_overlay,
        verify_hit_receipt,
    )

    from kernel.records import ABI, digest, elf

    repo_root = Path(__file__).resolve().parents[2]
    base_pkg = tmp_path / "target_pkg"
    base_pkg.mkdir()
    (base_pkg / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    patch_file = tmp_path / "patched_init.py"
    patch_file.write_text("VALUE = 2\n", encoding="utf-8")

    # 1. Default overlay (enable_jit_runtime=False) keeps JIT runtime strictly opted out!
    overlay_off = tmp_path / "overlay_off"
    build_symlink_overlay(
        base_pkg,
        (OverlayLayerSpec("l0", "target_pkg", tmp_path, {"__init__.py": patch_file}),),
        overlay_off,
    )
    env_off = dict(os.environ)
    env_off["PYTHONPATH"] = f"{overlay_off}{os.pathsep}{repo_root}"
    env_off.pop("MINDIE_OVERLAY_ENABLE_JIT_RUNTIME", None)
    off_out = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys, sitecustomize; "
                "print(json.dumps({"
                "'enabled': sitecustomize.MINDIE_OVERLAY_JIT_RUNTIME_ENABLED, "
                "'rt_is_none': sitecustomize.get_overlay_jit_runtime() is None, "
                "'jit_imported': 'mindie_agent.kernel.target_kit.jit_runtime' in sys.modules"
                "}))"
            ),
        ],
        env=env_off,
        check=True,
        capture_output=True,
        text=True,
    )
    off_doc = json.loads(off_out.stdout.strip().splitlines()[-1])
    assert off_doc == {"enabled": False, "rt_is_none": True, "jit_imported": False}

    # 1b. Env-var opt-in (MINDIE_OVERLAY_ENABLE_JIT_RUNTIME=1) activates the hook on a default overlay!
    env_optin = dict(env_off)
    env_optin["MINDIE_OVERLAY_ENABLE_JIT_RUNTIME"] = "1"
    env_optin["MINDIE_JIT_WORKER_ID"] = "env-optin-worker"
    env_optin["MINDIE_JIT_CACHE_DIR"] = str(tmp_path / "env_optin_cache")
    optin_out = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sitecustomize; "
                "wid = sitecustomize.MINDIE_OVERLAY_JIT_WORKER_ID; "
                "rt = sitecustomize.get_overlay_jit_runtime(); "
                "ok_shutdown = sitecustomize.shutdown_worker_jit_runtime(); "
                "print(json.dumps({"
                "'enabled': sitecustomize.MINDIE_OVERLAY_JIT_RUNTIME_ENABLED, "
                "'wid': wid, "
                "'rt_present': rt is not None, "
                "'shutdown_ok': ok_shutdown, "
                "'after_none': sitecustomize.get_overlay_jit_runtime() is None"
                "}))"
            ),
        ],
        env=env_optin,
        check=True,
        capture_output=True,
        text=True,
    )
    optin_doc = json.loads(optin_out.stdout.strip().splitlines()[-1])
    assert optin_doc == {
        "enabled": True,
        "wid": "env-optin-worker",
        "rt_present": True,
        "shutdown_ok": True,
        "after_none": True,
    }

    # 2. Opt-in overlay (enable_jit_runtime=True) in a real subprocess proves:
    #    startup registration -> duplicate registration rejection -> validated activation & request
    #    dispatch lookup + reconciled hit receipt -> clean shutdown unregistration & re-registration!
    overlay_on = tmp_path / "overlay_on"
    comp = build_symlink_overlay(
        base_pkg,
        (OverlayLayerSpec("l0", "target_pkg", tmp_path, {"__init__.py": patch_file}),),
        overlay_on,
        enable_jit_runtime=True,
    )
    receipt_path = tmp_path / "jit_worker_receipt.json"
    cache_dir = tmp_path / "jit_cache"
    src_file = tmp_path / "kernel.asc"
    src_file.write_text("// r2-36 jit kernel\n", encoding="utf-8")
    abi_file = tmp_path / "abi.json"
    abi_file.write_text('{"abi":"v1"}\n', encoding="utf-8")

    sym = derive_physical_symbol("jit_fused_op", "r236_tpl", (("BM", "64"),), is_mix=True)
    raw_elf = elf(41, metadata=sym.metadata_section_names)
    elf_file = tmp_path / "cand_r236.elf"
    elf_file.write_bytes(raw_elf)
    elf_sha = hashlib.sha256(raw_elf).hexdigest()

    worker_script = f"""
import json
from pathlib import Path
import sitecustomize
from mindie_agent.contracts.jit import (
    ActiveSelectionKey,
    JitCandidateSpec,
    derive_physical_symbol,
)
from mindie_agent.contracts.kernel import Role
from mindie_agent.kernel.target_kit.jit_runtime import (
    ShadowValidationCase,
    get_worker_jit_runtime,
    register_worker_jit_runtime,
)
from kernel.records import ABI, digest

wid = sitecustomize.MINDIE_OVERLAY_JIT_WORKER_ID
assert sitecustomize.MINDIE_OVERLAY_JIT_RUNTIME_ENABLED is True
assert wid == "srv-worker-r0"
rt = sitecustomize.get_overlay_jit_runtime()
assert rt is not None
assert get_worker_jit_runtime(wid) is rt

# Duplicate registration for the same worker_id MUST fail closed!
dup_rejected = False
try:
    sitecustomize.start_worker_jit_runtime(worker_id=wid, runtime=rt)
except RuntimeError:
    dup_rejected = True
assert dup_rejected is True

dup_reg_rejected = False
try:
    register_worker_jit_runtime(wid, rt)
except RuntimeError:
    dup_reg_rejected = True
assert dup_reg_rejected is True

sym = derive_physical_symbol("jit_fused_op", "r236_tpl", (("BM", "64"),), is_mix=True)
cand = JitCandidateSpec(
    candidate_id="cand-r236",
    logical_entry="jit_fused_op",
    template_id="r236_tpl",
    specialization_params=(("BM", "64"),),
    source_path={str(src_file)!r},
    abi_path={str(abi_file)!r},
    sku="Ascend950DT_9582",
    purpose="release",
    is_mix=True,
    estimated_hbm_bytes=1 << 20,
    workspace_bytes=4096,
)
raw_elf = Path({str(elf_file)!r}).read_bytes()
handle = rt.prepare(
    cand,
    elf_bytes=raw_elf,
    abi=ABI,
    build_key=digest(b"bk-r236"),
    current_used_hbm_bytes=1 << 20,
    graph_pool_bytes=1 << 20,
    shadow_state_bytes=1 << 18,
    capture_temp_bytes=1 << 18,
)
report = rt.validate(
    handle,
    (
        ShadowValidationCase("c0", (1.0, 2.0, 3.0), (3.0, 5.0, 7.0)),
        ShadowValidationCase("c1", (4.0, 5.0, 6.0), (9.0, 11.0, 13.0)),
    ),
)
assert report.passed is True
sel_key = ActiveSelectionKey(wid, "overlay_default", Role.MAIN, "decode", 64, 0)
rt.activate(handle, expected_epoch=0, selection_key=sel_key, effective_step=1)

# Request dispatch through sitecustomize lookup hook records reconciled runtime hit!
outputs, _outcome, sel = sitecustomize.dispatch_overlay_jit_step(
    step=1,
    inputs=(1.0, 2.0, 3.0),
    kernel_id="jit_fused_op",
    selection_key=sel_key,
)
assert list(outputs) == [3.0, 5.0, 7.0]
assert sel.physical_entry == sym.physical_entry
assert sel.artifact_sha256 == {elf_sha!r}
sitecustomize.flush_kernel_hits()

# Clean shutdown drains generations and unregisters worker runtime!
unreg_ok = sitecustomize.shutdown_worker_jit_runtime(wid)
assert unreg_ok is True
assert get_worker_jit_runtime(wid) is None
assert sitecustomize.get_overlay_jit_runtime(wid) is None
assert all(rc == 0 for _, rc in rt.live_refcounts())

# After clean shutdown, re-registration succeeds cleanly (and atexit cleans it up).
tok2, rt2 = sitecustomize.start_worker_jit_runtime(worker_id=wid, cache_dir={str(cache_dir / "re")!r})
assert get_worker_jit_runtime(wid) is rt2
assert tok2.registration_generation > 1
print(json.dumps({{"ok": True, "physical_entry": sel.physical_entry, "outputs": list(outputs)}}))
"""
    env_on = dict(os.environ)
    env_on["PYTHONPATH"] = f"{overlay_on}{os.pathsep}{repo_root}{os.pathsep}{repo_root / 'tests'}"
    env_on["MINDIE_JIT_WORKER_ID"] = "srv-worker-r0"
    env_on["MINDIE_JIT_CACHE_DIR"] = str(cache_dir)
    env_on["MINDIE_KERNEL_RECEIPT_PATH"] = str(receipt_path)
    env_on["MINDIE_KERNEL_RUN_ID"] = "r2-36-run"
    env_on["MINDIE_WORKER_RANK"] = "0"
    env_on.pop("MINDIE_OVERLAY_ENABLE_JIT_RUNTIME", None)
    sub_res = subprocess.run(
        [sys.executable, "-c", worker_script],
        env=env_on,
        capture_output=True,
        text=True,
    )
    assert sub_res.returncode == 0, f"stdout={sub_res.stdout}\nstderr={sub_res.stderr}"
    sub_doc = json.loads(sub_res.stdout.strip().splitlines()[-1])
    assert sub_doc == {"ok": True, "physical_entry": sym.physical_entry, "outputs": [3.0, 5.0, 7.0]}

    # Verify the flushed hit receipt from the opt-in JIT worker passes strict R2-08 verification!
    rcpt_ver = verify_hit_receipt(
        receipt_path,
        required_kernels=("jit_fused_op",),
        expected_run_id="r2-36-run",
        expected_overlay_sha256=comp.overlay_sha256,
        expected_ranks=(0,),
        expected_loaded_sha256=elf_sha,
        expected_entry=sym.physical_entry,
        require_loaded_sha256=True,
    )
    assert rcpt_ver.passed is True, rcpt_ver.error

    # 3. Direct OverlayWorkerJitAdapter lifecycle (in-process): startup -> dup reject -> dispatch -> shutdown.
    wid_direct = f"adapter-worker-{os.getpid()}"
    sel_key_direct = ActiveSelectionKey(wid_direct, "overlay_default", Role.MAIN, "decode", 64, 0)
    rt_direct = JitRuntime(
        worker=Worker("r2-36-adapter", "r0", wid_direct, 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "adapter_cache",
        hbm_budget_bytes=32 << 20,
        backend=ControlledElfBackend(),
        default_selection_key=sel_key_direct,
    )
    tracker = KernelHitTracker(register_atexit=False, run_id="r2-36-adapter", worker_rank=0)
    adapter = OverlayWorkerJitAdapter(
        worker_id=wid_direct,
        runtime=rt_direct,
        hit_tracker=tracker,
        register_atexit=False,
    )
    try:
        adapter.startup()
        assert adapter.is_active is True
        assert adapter.lookup_runtime() is rt_direct
        assert get_worker_jit_runtime(wid_direct) is rt_direct
        with pytest.raises(RuntimeError):
            register_worker_jit_runtime(wid_direct, rt_direct)

        cand_d = JitCandidateSpec(
            candidate_id="cand-r236-direct",
            logical_entry="jit_fused_op",
            template_id="r236_tpl",
            specialization_params=(("BM", "64"),),
            source_path=str(src_file),
            abi_path=str(abi_file),
            sku="Ascend950DT_9582",
            purpose="release",
            is_mix=True,
            estimated_hbm_bytes=1 << 20,
            workspace_bytes=4096,
        )
        h_d = rt_direct.prepare(
            cand_d,
            elf_bytes=raw_elf,
            abi=ABI,
            build_key=digest(b"bk-r236-direct"),
            current_used_hbm_bytes=1 << 20,
            graph_pool_bytes=1 << 20,
            shadow_state_bytes=1 << 18,
            capture_temp_bytes=1 << 18,
        )
        assert rt_direct.validate(
            h_d,
            (
                ShadowValidationCase("c0", (1.0, 2.0), (3.0, 5.0)),
                ShadowValidationCase("c1", (3.0, 4.0), (7.0, 9.0)),
            ),
        ).passed
        adapter.activate_validated(h_d, expected_epoch=0, selection_key=sel_key_direct, effective_step=1)
        disp = adapter.dispatch_step(
            step=1,
            inputs=(2.0, 3.0),
            kernel_id="jit_fused_op",
            selection_key=sel_key_direct,
        )
        assert disp.outputs == (5.0, 7.0)
        assert disp.artifact_sha256 == elf_sha
        assert disp.physical_entry == sym.physical_entry

        adapter_rcpt = tracker.write_receipt(tmp_path / "adapter_receipt.json")
        adapter_ver = verify_hit_receipt(
            adapter_rcpt,
            required_kernels=("jit_fused_op",),
            expected_run_id="r2-36-adapter",
            expected_ranks=(0,),
            expected_loaded_sha256=elf_sha,
            expected_entry=sym.physical_entry,
            require_loaded_sha256=True,
        )
        assert adapter_ver.passed is True, adapter_ver.error
    finally:
        assert adapter.shutdown() is True
    assert adapter.is_active is False
    assert adapter.lookup_runtime() is None
    assert get_worker_jit_runtime(wid_direct) is None
    assert all(rc == 0 for _, rc in rt_direct.live_refcounts())
