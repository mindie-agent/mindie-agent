# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Startup pool geometry and allocator closure against U133 worker logs and traces."""

from dataclasses import dataclass, replace
from decimal import Decimal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.ledger import StartupMemoryProfile, compute_kv_pool_blocks
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_STEP = StepRequest("decode", admission_mode=_PROBE)
_GIB = 1024**3
_KERNEL_PAGE_TOKENS = 128
_ROUNDING_GIB = Decimal("0.005")

pytestmark = pytest.mark.tier0


def _case(
    kv_dtype: str, index_dtype: str, *,
    hw: str = _A3, layers: int = 16, experts: int = 64, tp: int = 4, dp: int = 1,
) -> Case:
    return compose_case("glm-5.3-flash", hw, options={
        "admission_mode": _PROBE, "layers": layers, "n_routed_experts": experts, "quant": (
            "w8a8" if hw == _A3 else "w8a8_mxfp8"
        ),
        "kv_cache_dtype": kv_dtype, "indexer_kv_dtype": index_dtype, "tp": tp, "dp": dp, "ep": tp * dp,
    })


@pytest.mark.parametrize(("kv", "index", "main_row", "index_planes", "block", "small_page"), [
    ("bf16", "bf16", 1024, (256,), 1152, 73_728),
    ("int8", "bf16", 528, (256,), 2176, 139_264),
    ("int8", "int8", 528, (128, 2), 2176, 87_040),
])
def test_startup_page_classes(kv, index, main_row, index_planes, block, small_page):
    case = _case(kv, index)
    abis = CanonicalOriginSpine(case).resolve_environment(_STEP).cache_state_abis
    mla = next(abi for abi in abis if abi.component_role == "mla_latent")
    indexer = next(abi for abi in abis if abi.component_role == "index_k")
    state = next(abi for abi in abis if abi.component_role == "recurrent_state")
    assert tuple(plane.exact_bytes() for plane in mla.planes) == ((512, 16) if kv == "int8" else (1024,))
    assert tuple(plane.exact_bytes() for plane in indexer.planes) == (*index_planes, 4 * 1024)
    assert tuple(plane.exact_bytes() for plane in state.planes) == (1_048_576, 36_864)

    layout = Memory(case).kpool_startup_layout().value
    assert layout.normalized_block_size == block
    assert layout.main_page_bytes == block * main_row
    assert layout.small_page_bytes == small_page
    assert layout.local_slot_counts == layout.small_slot_counts == (4,)
    assert layout.mamba_group_counts == (3,)


def test_quantized_small_page_alignment_without_tail():
    case = _case("int8", "int8")
    model = replace(case.model, layer_plans=tuple(
        replace(layer, index_kpool_always_select_tail=False) for layer in case.model.layer_plans
    ))
    layout = Memory(replace(case, model=model)).kpool_startup_layout().value
    assert layout.small_page_bytes == 544 * (128 + 2)
    assert layout.main_page_bytes == 2176 * 528


@pytest.mark.parametrize(("kv", "expected_block"), [("bf16", 4224), ("int8", 2176)])
def test_manager_block_alignment_and_packed_page_cap(kv, expected_block):
    case = _case(kv, "bf16")
    runtime = replace(case.runtime, kv_block_size=4100)
    layout = Memory(replace(case, runtime=runtime)).kpool_startup_layout().value
    assert layout.normalized_block_size == expected_block


@dataclass(frozen=True, slots=True)
class _Capture:
    hw: str
    layers: int
    experts: int
    tp: int
    dp: int
    kv_dtype: str
    index_dtype: str
    manager_tokens: int
    sfa_pages: int
    manager_blocks: int
    stride_bytes: int
    # Minimum rank's printed total, weight, activation, non-torch and KV GiB.
    startup_gib: tuple[str, str, str, str, str]


# U133 capture_meta.json, CausalConv1d/SFA shapes and worker startup log (decode
# worker for PD). Printed GiB values are rounded to two decimal places.
@pytest.mark.parametrize("capture", [
    pytest.param(_Capture(_A3, 16, 64, 4, 1, "bf16", "bf16", 1152, 82_908, 9_212, 5_013_504,
                         ("61.27", "7.09", "0.48", "1.50", "43.01")),
                 id="V4C-A3-9382-GLM53FLASH-16L-W8A8-QUIET-NIGHTLY"),
    pytest.param(_Capture(_A3, 16, 288, 4, 1, "int8", "bf16", 2176, 90_508, 5_324, 5_152_768,
                         ("61.27", "24.56", "0.48", "1.49", "25.55")),
                 id="V4C-A3-9382-GLM53FLASH-16L-W8A8-C8KV-FC1-NIGHTLY"),
    pytest.param(_Capture(_A5, 8, 64, 2, 1, "bf16", "bf16", 2176, 262_531, 15_443, 4_734_976,
                         ("91.75", "7.12", "1.13", "1.64", "68.10")),
                 id="V4B-A5-GLM53FLASH-8L-MXFP8-FLASHCOMM1-NIGHTLY"),
    pytest.param(_Capture(_A5, 8, 64, 1, 2, "int8", "int8", 8320, 482_690, 7_426, 9_451_520,
                         ("91.75", "8.89", "1.97", "1.75", "65.37")),
                 id="V4B-A5-GLM53FLASH-8L-MXFP8-PD-QKVIPROJTP-NIGHTLY"),
])
def test_u133_startup_blocks(capture):
    case = _case(capture.kv_dtype, capture.index_dtype, hw=capture.hw, layers=capture.layers,
                 experts=capture.experts, tp=capture.tp, dp=capture.dp)
    util = 0.85
    total, weights, activation, non_torch, budget = map(Decimal, capture.startup_gib)
    layout = Memory(case).kpool_startup_layout().value
    assert layout.normalized_block_size == capture.manager_tokens
    assert capture.sfa_pages * _KERNEL_PAGE_TOKENS == capture.manager_blocks * layout.normalized_block_size
    assert layout.main_page_bytes * layout.local_slot_counts[0] + (
        layout.small_page_bytes * layout.small_slot_counts[0]
    ) == capture.stride_bytes

    # Verify the observed count lies inside the one interval supported by the
    # printed budget, using the real ledger allocation path at both endpoints.
    abis = CanonicalOriginSpine(case).resolve_environment(_STEP).cache_state_abis
    bounds = []
    for limit in (budget - _ROUNDING_GIB, budget + _ROUNDING_GIB):
        runtime = replace(
            case.runtime,
            gpu_memory_utilization=util,
            execution_overrides=replace(
                case.runtime.execution_overrides,
                kv_cache_memory_bytes=Slot.of(int(limit * _GIB)),
            ),
        )
        memory = Memory(replace(case, runtime=runtime))
        bounds.append(memory.kv_pool_blocks(abis, (), ()))
    assert bounds[0] <= capture.manager_blocks <= bounds[1]

    # Bound the independent startup subtraction by the precision of all four
    # printed memory terms. Graph capture happens after startup pool sizing.
    predicted = compute_kv_pool_blocks(
        hbm_bytes=round(total * _GIB), gpu_memory_utilization=util, bytes_per_manager_block=capture.stride_bytes,
        weight_bytes=round(weights * _GIB), workspace_bytes=round(activation * _GIB),
        other_reserved_bytes=round(non_torch * _GIB),
    )
    rounding_blocks = (util + 3) * float(_ROUNDING_GIB) * _GIB / capture.stride_bytes
    assert abs(predicted - capture.manager_blocks) < rounding_blocks + 1


def test_startup_covers_recurrent_state_once_and_respects_override():
    case = _case("int8", "int8")
    runtime = replace(case.runtime, gpu_memory_utilization=1)
    memory = Memory(replace(case, runtime=runtime))
    abis = CanonicalOriginSpine(case).resolve_environment(_STEP).cache_state_abis
    weights = max(die.checkpoint_weight_bytes for die in memory.resident_memory_receipt().dies)
    stride = 4 * (1_148_928 + 87_040)
    blocks = 11
    profile = StartupMemoryProfile(weights + stride * blocks, 0, 0)
    assert memory.kv_pool_blocks(abis, (), (), startup_profile=Slot.of(profile)) == blocks
    profile = replace(profile, total_hbm_bytes=profile.total_hbm_bytes - 1)
    assert memory.kv_pool_blocks(abis, (), (), startup_profile=Slot.of(profile)) == blocks - 1

    runtime = replace(
        runtime,
        execution_overrides=replace(runtime.execution_overrides, num_gpu_blocks_override=Slot.of(7)),
    )
    assert Memory(replace(case, runtime=runtime)).kv_pool_blocks(abis, (), ()) == 7


def test_single_page_paired_sfa_startup_matches_baseline():
    case = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "n_routed_experts": 64, "tp": 4, "ep": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "max_num_batched_tokens": 2048, "max_num_seqs": 16,
    })
    assert not Memory(case).kpool_startup_layout().present
    binding = CanonicalOriginSpine(case).resolve_environment(_STEP).checkpoint_quant.cache_state_abi
    assert binding.kv_block_size_tokens == 1536
    assert binding.kv_pool_regions[0].slab_bytes_per_pool_block == 2_162_688
    assert binding.kv_pool_num_blocks.value == 22_645


@pytest.mark.live_npu
def test_int8_kpool_key_and_scale_share_aligned_device_page():
    torch, _ = require_live_npu()
    layout = Memory(_case("int8", "int8")).kpool_startup_layout().value
    rows = layout.normalized_block_size // layout.kpool_ratio
    index_dim = 128
    key_bytes = rows * index_dim
    raw = torch.zeros((2, layout.small_page_bytes), dtype=torch.uint8, device="npu")
    keys = raw[:, :key_bytes].view(torch.int8).view(2, rows, index_dim)
    scales = raw[:, key_bytes:key_bytes + rows * 2].view(torch.float16)
    tail = raw[:, :layout.kpool_ratio * 1024].view(torch.float32)
    scales[1].fill_(0.5)
    assert float(scales[1, -1].item()) == 0.5
    assert int(keys[1, -1, -1].item()) == 0
    assert float(tail[0, -1].item()) == 0
