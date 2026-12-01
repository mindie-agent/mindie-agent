# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Anti-regression and contract invariant tests for canonical ``kv_len`` / sequence geometry.

Locks the single-source ``resolve_kv_sequence_geometry`` contract aligned with
``mindie_sim``'s ``canonical_shapes`` semantics:
  * ``kv_len`` and ``seq_len`` are ALWAYS per-sequence KV lengths (never divided by ``sequences``).
  * Total KV rows / paged blocks scale linearly with ``sequences``.
  * Builders never silently collapse ``kv_len`` to ``tokens`` or shrink KV traffic on multi-seq batches.
  * Oversized ``sequences * kv_len`` working sets fail fast on budget limits instead of shrinking.
"""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import pytest
from test_bench_builder_silicon_fixes import (
    _DT_BF16,
    _DT_INT8,
    _DT_UINT8,
    _make_context,
    _StubTensor,
    _StubTorch,
)

from mindie_agent.profiler.bench import campaign_runner, timing
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import (
    BenchUnmodeledOperatorError,
    resolve_indexer_head_dims,
    resolve_kv_block_size,
    resolve_kv_sequence_geometry,
    shape_evidence_problem,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError


def _tensor_vals(val: Any) -> Any:
    return val.values if isinstance(val, _StubTensor) else val


class _NarrowStubTensor(_StubTensor):
    """_StubTensor with 1D narrow() support so absorbed_mla plane slicing preserves shapes."""

    def narrow(self, dim: int, start: int, length: int) -> _NarrowStubTensor:
        dims = list(self.shape)
        dims[dim] = int(length)
        return _NarrowStubTensor(
            tuple(dims), dtype=self.dtype, device=self.device,
            offset=self._offset + int(start), contiguous=True,
        )

    def view(self, *dims: Any) -> _NarrowStubTensor:
        target = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
        return _NarrowStubTensor(
            tuple(max(1, int(d)) for d in target), dtype=self.dtype, device=self.device,
            offset=self._offset, contiguous=self._contiguous, values=self.values,
        )


def _make_full_npu_torch() -> tuple[_StubTorch, list[tuple[str, tuple[Any, ...], dict[str, Any]]]]:
    """Return a stub torch handle exposing all attention, MLA, indexer, and KV kernels."""
    torch = _StubTorch()
    orig_zeros = torch.zeros
    orig_ones = torch.ones

    def _wrap_tensor(t: _StubTensor) -> _NarrowStubTensor:
        return _NarrowStubTensor(
            t.shape, dtype=t.dtype, device=t.device, offset=t._offset,
            contiguous=t._contiguous, values=t.values,
        )

    torch.zeros = lambda *dims, dtype=None, device="npu:0": _wrap_tensor(orig_zeros(*dims, dtype=dtype, device=device))
    torch.ones = lambda *dims, dtype=None, device="npu:0": _wrap_tensor(orig_ones(*dims, dtype=dtype, device=device))
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = torch.calls

    def _rec(name: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, args, kwargs))
            return args[0] if args else _StubTensor((1,), dtype=_DT_BF16)
        _fn.__name__ = name
        return _fn

    torch.ops._C_ascend = types.SimpleNamespace()
    for name in (
        "npu_sparse_flash_attention",
        "npu_generic_block_sparse_attention",
        "npu_sparse_flash_mla",
        "npu_sparse_flash_mla_metadata",
        "npu_pool_key_indexer",
        "npu_scatter_nd_update",
        "npu_mla_kv_compressor",
        "npu_key_pool",
        "npu_indexer_quant_cache",
        "npu_ring_attention_update",
        "npu_mla_prolog_v3",
        "npu_quant_lightning_indexer_v2",
        "npu_quant_lightning_indexer_v2_metadata",
        "npu_lightning_indexer",
    ):
        setattr(torch.ops._C_ascend, name, _rec(name))
    torch.ops.cann_ops_transformer = types.SimpleNamespace(
        mixed_quant_sparse_flash_mla=_rec("mixed_quant_sparse_flash_mla"),
        mixed_quant_sparse_flash_mla_metadata=_rec("mixed_quant_sparse_flash_mla_metadata"),
    )
    torch.topk = _rec("torch.topk")
    return torch, calls


def test_empirical_reproducers_execute_full_per_sequence_kv_geometry() -> None:
    """Lock the 3 exact A3+A5 Live Silicon campaign reproducers against silent KV collapse."""
    torch, calls = _make_full_npu_torch()

    # 1. absorbed_mla (A5 aclgraph): sequences=104, kv_len=2048, head_dim=576 -> 1664 pages (245.37 MiB c_kv).
    ctx = _make_context(torch, arch="A5")
    ctx["_actual_shape"] = {}
    absorbed_case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "shape": {
            "kv_len": 2048,
            "sequences": 104,
            "tokens": 104,
            "heads": 8,
            "kv_heads": 8,
            "head_dim": 576,
        },
    }
    ops.build_operator_enqueue(torch, absorbed_case, ctx)()
    _n, args, kw = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert args[0].shape == (104, 8, 512)
    assert args[1].shape == (104 * 16, 128, 512)
    assert kw["key_rope"].shape == (104 * 16, 128, 64)
    assert kw["block_table"].shape == (104, 16)
    assert kw["actual_seq_lengths"] == list(range(1, 105))
    assert kw["actual_seq_lengths_kv"] == [2048] * 104
    assert ctx["_actual_shape"]["kv_len"] == 2048
    assert ctx["_actual_shape"]["seq_len"] == 2048
    assert ctx["_actual_shape"]["head_dim"] == 576
    assert ctx["_actual_shape"]["total_kv_tokens"] == 104 * 2048
    assert timing.estimate_working_set_bytes(absorbed_case) >= 104 * 2048 * 576 * 2

    # 2. incre_flash_attention (A5 aclgraph): sequences=120, kv_len=8193 -> 120 * 8193 KV rows (NO 8193//120=68!).
    calls.clear()
    ctx_ifa = _make_context(torch, arch="A5")
    ctx_ifa["_actual_shape"] = {}
    ifa_case = {
        "builder": "incre_flash_attention",
        "dtype": "fp8_e4m3",
        "shape": {
            "kv_len": 8193,
            "seq_len": 8193,
            "sequences": 120,
            "tokens": 120,
            "heads": 32,
            "kv_heads": 2,
            "head_dim": 256,
        },
    }
    ops.build_operator_enqueue(torch, ifa_case, ctx_ifa)()
    _n, ifa_args, ifa_kw = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert ifa_args[0].shape == (120, 1, 32 * 256)
    assert ifa_args[1].shape == (120, 8193, 2 * 256)
    assert ifa_args[2].shape == (120, 8193, 2 * 256)
    assert ifa_kw["actual_seq_lengths"] == [1] * 120
    assert ifa_kw["actual_seq_lengths_kv"] == [8193] * 120
    assert ctx_ifa["_actual_shape"]["kv_len"] == 8193
    assert ctx_ifa["_actual_shape"]["total_kv_tokens"] == 120 * 8193
    assert shape_evidence_problem(ifa_case["shape"], ctx_ifa["_actual_shape"]) is None
    # Analytical FP8 K+V read bytes = 2 * 120 * 8193 * 2 * 256 * 1B = 1.007 GB matching Roofline L* (252.67 us).
    assert timing.estimate_working_set_bytes(ifa_case) >= 2 * 120 * 8193 * 2 * 256

    # 3. glm-5.3 decode absorbed_mla: kv_len=32769, sequences=1, tokens=1 (NO collapse to seq_len=1!).
    calls.clear()
    ctx_glm = _make_context(torch, arch="A5")
    ctx_glm["_actual_shape"] = {}
    glm_case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "shape": {"kv_len": 32769, "sequences": 1, "tokens": 1, "heads": 8},
    }
    ops.build_operator_enqueue(torch, glm_case, ctx_glm)()
    _n, g_args, g_kw = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    expected_pages = math.ceil(32769 / 128)  # 257
    assert g_args[1].shape == (expected_pages, 128, 512)
    assert g_kw["key_rope"].shape == (expected_pages, 128, 64)
    assert g_kw["block_table"].shape == (1, expected_pages)
    assert g_kw["actual_seq_lengths"] == [1]
    assert g_kw["actual_seq_lengths_kv"] == [32769]
    assert ctx_glm["_actual_shape"]["kv_len"] == 32769
    assert shape_evidence_problem(glm_case["shape"], ctx_glm["_actual_shape"]) is None


def test_regimes_prefill_tnd_paged_decode_chunked_prefill_mtp_and_short_kv() -> None:
    """Verify ragged TND prefill, paged/non-paged decode, chunked prefill, MTP (q_len>1), and kv_len<tokens."""
    torch, calls = _make_full_npu_torch()

    # Chunked prefill (fusion_attention): 4 seqs x q_len=512 attending to per-seq kv_len=8192 -> 32768 total KV.
    ctx = _make_context(torch, arch="A5")
    ctx["_actual_shape"] = {}
    chunked = {
        "builder": "fusion_attention",
        "dtype": "bf16",
        "causal": True,
        "shape": {
            "tokens": 2048, "sequences": 4, "q_len": 512, "kv_len": 8192,
            "heads": 32, "kv_heads": 4, "head_dim": 128, "is_prefill": 1,
        },
    }
    ops.build_operator_enqueue(torch, chunked, ctx)()
    _n, fa_args, fa_kw = [c for c in calls if c[0] == "npu_fusion_attention"][-1]
    assert fa_args[0].shape == (2048, 32, 128)
    assert fa_args[1].shape == (32768, 4, 128)
    assert fa_args[2].shape == (32768, 4, 128)
    assert fa_kw["actual_seq_qlen"] == [512, 1024, 1536, 2048]
    assert fa_kw["actual_seq_kvlen"] == [8192, 16384, 24576, 32768]
    assert shape_evidence_problem(chunked["shape"], ctx["_actual_shape"]) is None

    # Non-paged TND fused_infer_attention (MTP: sequences=16, q_len=4, tokens=64, kv_len=2048).
    calls.clear()
    ctx_fia = _make_context(torch, arch="A5")
    ctx_fia["_actual_shape"] = {}
    fia_mtp = {
        "builder": "fused_infer_attention",
        "dtype": "bf16",
        "shape": {
            "tokens": 64, "sequences": 16, "q_len": 4, "kv_len": 2048,
            "heads": 16, "kv_heads": 2, "head_dim": 128,
        },
    }
    ops.build_operator_enqueue(torch, fia_mtp, ctx_fia)()
    _n, f_args, f_kw = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert f_args[0].shape == (64, 16, 128)
    assert f_args[1].shape == (16 * 2048, 2, 128)
    assert f_kw["actual_seq_lengths"] == [4 * i for i in range(1, 17)]
    assert f_kw["actual_seq_lengths_kv"] == [2048 * i for i in range(1, 17)]
    assert shape_evidence_problem(fia_mtp["shape"], ctx_fia["_actual_shape"]) is None

    # Paged decode fused_infer_attention with kv_len < tokens (sequences=128, tokens=128, kv_len=64): NO inflation!
    calls.clear()
    ctx_short = _make_context(torch, arch="A5")
    ctx_short["_actual_shape"] = {}
    short_kv = {
        "builder": "fused_infer_attention",
        "dtype": "bf16",
        "paged": True,
        "shape": {
            "tokens": 128, "sequences": 128, "q_len": 1, "kv_len": 64,
            "heads": 8, "kv_heads": 1, "head_dim": 128, "block_size": 128,
        },
    }
    ops.build_operator_enqueue(torch, short_kv, ctx_short)()
    _n, s_args, s_kw = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert s_args[1].shape == (128, 1, 128, 128)
    assert s_kw["actual_seq_lengths_kv"] == [64] * 128
    assert ctx_short["_actual_shape"]["kv_len"] == 64
    assert shape_evidence_problem(short_kv["shape"], ctx_short["_actual_shape"]) is None

    # BNSD absorbed_mla MTP (sequences=8, q_len=4, tokens=32, kv_len=4096).
    calls.clear()
    ctx_bnsd = _make_context(torch, arch="A5")
    ctx_bnsd["_actual_shape"] = {}
    bnsd_mtp = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "layout": "BNSD",
        "shape": {
            "tokens": 32, "sequences": 8, "q_len": 4, "kv_len": 4096,
            "heads": 16, "kv_heads": 1, "head_dim": 576,
        },
    }
    ops.build_operator_enqueue(torch, bnsd_mtp, ctx_bnsd)()
    _n, b_args, b_kw = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert b_args[0].shape == (8, 16, 4, 512)
    assert b_args[1].shape == (8 * 32, 128, 512)
    assert b_kw["actual_seq_lengths"] == [4] * 8
    assert b_kw["actual_seq_lengths_kv"] == [4096] * 8
    assert shape_evidence_problem(bnsd_mtp["shape"], ctx_bnsd["_actual_shape"]) is None


def test_confirmed_ten_builders_kv_indexer_and_arch_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mixed_quant_sparse_mla, lightning_indexer, pool_key_indexer, indexer_topk, scatter_*, kv_compress_epilog."""
    torch, calls = _make_full_npu_torch()

    # 1. mixed_quant_sparse_mla: sequences=16, kv_len=2048 -> seqused_ori_kv=[2048]*16 (NOT [128]*16!), eff_topk=2048.
    ctx = _make_context(torch, arch="A5")
    ctx["_actual_shape"] = {}
    mq_shape = {
        "tokens": 16, "sequences": 16, "q_len": 1, "heads": 8, "kv_heads": 1,
        "head_dim": 512, "qk_rope_head_dim": 64, "kv_len": 2048, "sparse_count": 2048,
    }
    ops.build_operator_enqueue(
        torch, {"builder": "mixed_quant_sparse_mla", "dtype": "bf16", "kv_dtype": "int8", "shape": mq_shape}, ctx
    )()
    _n, _m_args, m_kw = [c for c in calls if c[0] == "mixed_quant_sparse_flash_mla"][-1]
    assert _tensor_vals(m_kw["seqused_ori_kv"]) == [2048] * 16
    assert m_kw["ori_kv"].shape[0] == 16 * 16  # 16 seqs * (2048 / 128) pages/seq = 256 blocks
    assert _tensor_vals(m_kw["ori_topk_length"]) == [2048] * 16
    assert shape_evidence_problem(mq_shape, ctx["_actual_shape"]) is None

    # 2. lightning_indexer INT8 with width=2048 + page_geometry(slot_stride=128, num_pages=640) + phase=decode.
    calls.clear()
    ctx_li = _make_context(torch, arch="A5")
    ctx_li["_actual_shape"] = {}
    li_case = {
        "builder": "lightning_indexer",
        "dtype": "int8",
        "phase": "decode",
        "aclgraph_padded_bucket": 16,
        "kv_kernel_block_size": 128,
        "page_geometry": {"num_pages": 640, "slot_stride": 128},
        "shape": {"tokens": 16, "width": 2048},
    }
    ops.build_operator_enqueue(torch, li_case, ctx_li)()
    _n, li_args, li_kw = [c for c in calls if c[0] == "npu_quant_lightning_indexer_v2"][-1]
    # Width 2048 cleanly splits via slot_stride=128 -> heads=16, head_dim=128 (never head_dim=2048!).
    assert li_args[0].shape == (16, 16, 128)
    assert li_args[1].shape == (640, 128, 1, 128)
    assert _tensor_vals(li_kw["seqused_k"]) == [40 * 128] * 16
    assert li_kw["block_table"].shape == (16, 40)
    assert shape_evidence_problem(li_case["shape"], ctx_li["_actual_shape"]) is None

    # 2b. lightning_indexer BF16 with 3D input strides [64*128, 128, 1] infers heads=64, head_dim=128.
    calls.clear()
    ctx_li3d = _make_context(torch, arch="A5")
    ctx_li3d["_actual_shape"] = {}
    li_3d = {
        "builder": "lightning_indexer",
        "dtype": "bf16",
        "phase": "decode",
        "strides": {"input": [64 * 128, 128, 1]},
        "kv_kernel_block_size": 128,
        "page_geometry": {"num_pages": 64, "slot_stride": 128},
        "shape": {"tokens": 8, "width": 128},
    }
    ops.build_operator_enqueue(torch, li_3d, ctx_li3d)()
    _n, li3_args, li3_kw = [c for c in calls if c[0] == "npu_lightning_indexer"][-1]
    assert li3_args[0].shape == (8, 64, 128)
    assert li3_args[1].shape == (64 * 128, 1, 128)
    assert _tensor_vals(li3_kw["actual_seq_lengths_key"]) == [1024 * i for i in range(1, 9)]
    assert shape_evidence_problem(li_3d["shape"], ctx_li3d["_actual_shape"]) is None

    # 2c. lightning_indexer quantized MUST NOT fall back to BF16-only npu_lightning_indexer.
    bf16_only_torch = _StubTorch()
    bf16_only_torch.ops._C_ascend = types.SimpleNamespace(
        npu_lightning_indexer=lambda *a, **k: a[0]
    )
    bf16_only_torch.ops._C_ascend.npu_lightning_indexer.__name__ = "npu_lightning_indexer"
    bf16_only_torch.npu = types.SimpleNamespace(synchronize=lambda: None)
    bf16_only_torch.ops.npu = bf16_only_torch.npu
    bf16_only_torch.ops.cann_ops_transformer = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch_npu", bf16_only_torch.npu)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", types.SimpleNamespace())
    with pytest.raises(BenchUnmodeledOperatorError):
        ops.build_operator_enqueue(
            bf16_only_torch,
            {"builder": "lightning_indexer", "dtype": "fp8_e4m3", "shape": {"tokens": 4, "width": 128, "kv_len": 256}},
            {"torch_npu": bf16_only_torch.npu, "device": {"ordinal": 0}, "soc_arch": "A5", "extra_modules": {}},
        )

    # 3. pool_key_indexer multi-seq kv_len + 3D strides.
    calls.clear()
    ctx_pki = _make_context(torch, arch="A5")
    ctx_pki["_actual_shape"] = {}
    pki_case = {
        "builder": "pool_key_indexer",
        "dtype": "bf16",
        "strides": {"input": [64 * 128, 128, 1]},
        "shape": {"tokens": 4, "sequences": 4, "width": 128, "kv_len": 2050, "topk": 256},
    }
    ops.build_operator_enqueue(torch, pki_case, ctx_pki)()
    _n, p_args, p_kw = [c for c in calls if c[0] == "npu_pool_key_indexer"][-1]
    per_seq_pools = math.ceil(2050 / 16)  # 129
    assert p_args[0].shape == (4, 64, 128)
    assert p_args[1].shape == (4 * per_seq_pools, 1, 128)
    assert _tensor_vals(p_args[3]) == [2050 % 16] * 4
    assert _tensor_vals(p_kw["actual_seq_k"]) == [per_seq_pools * i for i in range(1, 5)]
    assert shape_evidence_problem(pki_case["shape"], ctx_pki["_actual_shape"]) is None

    # 4. indexer_topk honors kv_len when width is omitted + topk alias.
    calls.clear()
    ctx_topk = _make_context(torch, arch="A5")
    ctx_topk["_actual_shape"] = {}
    topk_case = {"builder": "indexer_topk", "dtype": "fp32", "shape": {"tokens": 16, "kv_len": 8192, "topk": 2048}}
    ops.build_operator_enqueue(torch, topk_case, ctx_topk)()
    _n, tk_args, _ = [c for c in calls if c[0] in {"npu_topk_v2", "indexer_topk", "torch.topk"}][-1]
    assert tk_args[0].shape == (16, 8192) and tk_args[1] == 2048
    assert shape_evidence_problem(topk_case["shape"], ctx_topk["_actual_shape"]) is None

    # 5. scatter_pa_kv_cache & scatter_index_cache honor kv_len + sequences + block_size.
    calls.clear()
    ctx_spa = _make_context(torch, arch="A5")
    ctx_spa["_actual_shape"] = {}
    spa_case = {
        "builder": "scatter_pa_kv_cache",
        "dtype": "bf16",
        "kv_kernel_block_size": 128,
        "shape": {"tokens": 8, "sequences": 8, "width": 256, "heads": 1, "kv_len": 2048},
    }
    ops.build_operator_enqueue(torch, spa_case, ctx_spa)()
    _n, spa_args, _ = [c for c in calls if c[0] == "npu_scatter_pa_kv_cache"][-1]
    assert spa_args[2].shape == (8 * 16, 128, 1, 256)
    assert shape_evidence_problem(spa_case["shape"], ctx_spa["_actual_shape"]) is None

    calls.clear()
    ctx_sic = _make_context(torch, arch="A5")
    ctx_sic["_actual_shape"] = {}
    sic_case = {
        "builder": "scatter_index_cache",
        "dtype": "fp8_e4m3",
        "shape": {"tokens": 8, "sequences": 8, "width": 128, "kv_len": 1024},
    }
    ops.build_operator_enqueue(torch, sic_case, ctx_sic)()
    _n, sic_args, _ = [c for c in calls if c[0] == "npu_scatter_nd_update"][-1]
    assert sic_args[0].shape == (8 * 1024, 128) and sic_args[0].dtype == _DT_INT8
    assert shape_evidence_problem(sic_case["shape"], ctx_sic["_actual_shape"]) is None

    # 6. kv_compress_epilog: A5 honors kv_len + feeds BF16 input on quantized dtype; A3/A2 fail fast.
    calls.clear()
    ctx_kvc = _make_context(torch, arch="A5")
    ctx_kvc["_actual_shape"] = {}
    kvc_case = {
        "builder": "kv_compress_epilog",
        "dtype": "fp8_e4m3",
        "kv_kernel_block_size": 128,
        "shape": {"tokens": 8, "sequences": 8, "width": 576, "kv_len": 2048},
    }
    ops.build_operator_enqueue(torch, kvc_case, ctx_kvc)()
    _n, kvc_args, _ = [c for c in calls if c[0] == "npu_kv_compress_epilog"][-1]
    assert kvc_args[0].shape[:2] == (8 * 16, 128) and kvc_args[0].dtype == _DT_UINT8
    assert kvc_args[1].shape == (8, 576) and kvc_args[1].dtype == _DT_BF16
    assert shape_evidence_problem(kvc_case["shape"], ctx_kvc["_actual_shape"]) is None

    for unsupported_arch in ("A3", "A2"):
        with pytest.raises(BenchUnmodeledOperatorError) as exc_info:
            ops.build_operator_enqueue(
                torch,
                {"builder": "kv_compress_epilog", "dtype": "bf16", "shape": {"tokens": 4, "width": 576, "kv_len": 128}},
                _make_context(torch, arch=unsupported_arch),
            )
        assert f"kv_compress_epilog_requires_a5:unsupported_arch:{unsupported_arch}" in exc_info.value.payload["reason"]


def test_oversized_kv_fails_on_vram_budget_instead_of_shrinking() -> None:
    """Huge sequences * kv_len must refuse via over_budget / bench_vram_budget_exceeded, never shrink KV."""
    torch, _calls = _make_full_npu_torch()
    huge_case = {
        "builder": "incre_flash_attention",
        "dtype": "bf16",
        "shape": {
            "tokens": 256, "sequences": 256, "q_len": 1, "kv_len": 131072,
            "heads": 32, "kv_heads": 4, "head_dim": 128,
        },
    }
    # 2 * 256 * 131072 * 4 * 128 * 2B = 68.72 GB >> 8 GiB S0 cap.
    cap_8gib = 8 * (1024 ** 3)
    assert timing.estimate_working_set_bytes(huge_case) > cap_8gib
    assert timing.case_over_budget(huge_case, {"cap_bytes": cap_8gib}) is True
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        ops.build_operator_enqueue(
            torch, huge_case, {**_make_context(torch, arch="A5"), "budget": {"cap_bytes": cap_8gib}}
        )


def test_bench_plan_v2_normalize_forwards_kv_metadata_to_builders() -> None:
    """campaign_runner.normalize_plan must forward block size, cache dtype, phase, bucket, and strides."""
    from mindie_agent.profiler.bench.campaign_store import (
        canonical_case_id,
        canonical_key_digest,
        normalize_canonical_key,
        seal_payload,
    )

    ckey = normalize_canonical_key({
        "sig_version": 2,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "kind": "operator",
        "bench_builder": "lightning_indexer",
        "upstream_abi": "aclnnQuantLightningIndexerV2",
        "abi_backend": "aclnn",
        "capture_mode": "aclgraph",
        "residency": "cold_hbm",
        "canonical_shapes": {"tokens": 8, "width": 2048},
        "dtypes": {"input": "int8", "output": "fp32", "cache": "int8"},
        "layouts": {"input": "TND", "output": "TND", "cache": "PA_BBND"},
        "strides": {"input": [2048, 1]},
        "storage_offsets": {"input": 0},
        "kv_kernel_block_size": 128,
        "kv_allocator_block_size": 128,
        "page_geometry": {"num_pages": 256, "page_bytes": 16384, "slot_stride": 128},
        "aclgraph_padded_bucket": 8,
        "op_attrs": {"phase": "decode"},
    })
    plan = seal_payload({
        "schema": "mindie-bench-plan/2",
        "plan_id": "kvlen-v2-test",
        "plan_kind": "model_matrix",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "stage": "s0_local",
        "world_size": 1,
        "cache_partition": "shared",
        "training_manifest_sha256": None,
        "cases": [{
            "case_id": canonical_case_id(ckey),
            "canonical_key_digest": canonical_key_digest(ckey),
            "canonical_key": ckey,
        }],
        "reverse_index": {canonical_case_id(ckey): []},
    }, "plan_sha256")
    norm = campaign_runner.normalize_plan(plan)
    node = norm["cases"][0]["nodes"][0]
    assert node["kv_kernel_block_size"] == 128
    assert node["kv_allocator_block_size"] == 128
    assert node["kv_dtype"] == "int8"
    assert node["cache_layout"] == "PA_BBND"
    assert node["phase"] == "decode"
    assert node["aclgraph_padded_bucket"] == 8
    assert node["strides"] == {"input": [2048, 1]}

    torch, calls = _make_full_npu_torch()
    ctx = _make_context(torch, arch="A5")
    ctx["_actual_shape"] = {}
    ops.build_operator_enqueue(torch, node, ctx)()
    _n, args, kw = [c for c in calls if c[0] == "npu_quant_lightning_indexer_v2"][-1]
    assert args[0].shape == (8, 16, 128)
    assert args[1].shape == (256, 128, 1, 128)
    assert _tensor_vals(kw["seqused_k"]) == [32 * 128] * 8


def test_systematic_all_16_kv_attention_builders_match_work_bytes_and_flops() -> None:
    """Systematic builder invariant: every attention/MLA/indexer/KV builder scales KV with sequences * kv_len."""
    torch, calls = _make_full_npu_torch()
    seqs, q_len, kv_len = 8, 2, 1024
    tokens = seqs * q_len
    total_kv = seqs * kv_len
    blk = 128
    expected_blocks = seqs * math.ceil(kv_len / blk)

    specs: list[tuple[str, dict[str, Any], str, Any]] = [
        (
            "incre_flash_attention",
            {
                "builder": "incre_flash_attention", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + 2 * total_kv * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fused_infer_attention_score",
            lambda args, kw: (args[1].shape[0] * args[1].shape[1], sum(kw["actual_seq_lengths_kv"])),
        ),
        (
            "fused_infer_attention_tnd",
            {
                "builder": "fused_infer_attention", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + 2 * total_kv * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fused_infer_attention_score",
            lambda args, kw: (args[1].shape[0], kw["actual_seq_lengths_kv"][-1]),
        ),
        (
            "fused_infer_attention_paged",
            {
                "builder": "fused_infer_attention", "dtype": "bf16", "paged": True,
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128, "block_size": blk},
                "work_bytes": (tokens * 8 + 2 * expected_blocks * blk * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fused_infer_attention_score",
            lambda args, kw: (args[1].shape[0] * args[1].shape[2], sum(kw["actual_seq_lengths_kv"])),
        ),
        (
            "fusion_attention",
            {
                "builder": "fusion_attention", "dtype": "bf16", "causal": True,
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + 2 * total_kv * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fusion_attention",
            lambda args, kw: (args[1].shape[0], kw["actual_seq_kvlen"][-1]),
        ),
        (
            "absorbed_mla",
            {
                "builder": "absorbed_mla", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 1, "head_dim": 576, "block_size": blk},
                "work_bytes": (tokens * 8 + expected_blocks * blk) * 576 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * (576 + 512),
            },
            "npu_fused_infer_attention_score",
            lambda args, kw: (args[1].shape[0] * args[1].shape[1], sum(kw["actual_seq_lengths_kv"])),
        ),
        (
            "sparse_flash_attention",
            {
                "builder": "sparse_flash_attention", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64, "topk": 512},
                "work_bytes": (tokens * 8 + total_kv) * 576 * 2,
                "work_flops": 2 * seqs * 8 * q_len * 512 * (576 + 512),
            },
            "npu_sparse_flash_attention",
            lambda args, kw: (args[1].shape[0], _tensor_vals(kw["actual_seq_lengths_kv"])[-1]),
        ),
        (
            "block_sparse_attention_c8",
            {
                "builder": "block_sparse_attention_c8", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + total_kv * 2) * 128,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_generic_block_sparse_attention",
            lambda args, _kw: (args[1].shape[0], total_kv),
        ),
        (
            "mixed_quant_sparse_mla",
            {
                "builder": "mixed_quant_sparse_mla", "dtype": "bf16", "kv_dtype": "int8",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64,
                          "block_size": blk, "sparse_count": 512},
                "work_bytes": tokens * 8 * 576 * 2 + expected_blocks * blk * 672,
                "work_flops": 2 * seqs * 8 * q_len * 512 * (576 + 512),
            },
            "mixed_quant_sparse_flash_mla",
            lambda _args, kw: (kw["ori_kv"].shape[0] * kw["ori_kv"].shape[1], sum(_tensor_vals(kw["seqused_ori_kv"]))),
        ),
        (
            "lightning_indexer_bf16",
            {
                "builder": "lightning_indexer", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "head_dim": 128, "topk": 256},
                "work_bytes": (tokens * 8 + total_kv) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 128,
            },
            "npu_lightning_indexer",
            lambda args, kw: (args[1].shape[0], _tensor_vals(kw["actual_seq_lengths_key"])[-1]),
        ),
        (
            "lightning_indexer_fp8",
            {
                "builder": "lightning_indexer", "dtype": "fp8_e4m3",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "head_dim": 128, "block_size": blk, "topk": 256},
                "work_bytes": (tokens * 8 + expected_blocks * blk) * 128,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 128,
            },
            "npu_quant_lightning_indexer_v2",
            lambda args, kw: (args[1].shape[0] * args[1].shape[1], sum(_tensor_vals(kw["seqused_k"]))),
        ),
        (
            "pool_key_indexer",
            {
                "builder": "pool_key_indexer", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "head_dim": 128, "topk": 256},
                "work_bytes": (tokens * 8 + total_kv // 16) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * (kv_len // 16) * 128,
            },
            "npu_pool_key_indexer",
            lambda args, kw: (args[1].shape[0] * 16, _tensor_vals(kw["actual_seq_k"])[-1] * 16),
        ),
        (
            "scatter_pa_kv_cache",
            {
                "builder": "scatter_pa_kv_cache", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 256, "num_kv_heads": 1, "kv_len": kv_len, "block_size": blk},
                "work_bytes": (tokens + 2 * expected_blocks * blk) * 256 * 2,
                "work_flops": 0,
            },
            "npu_scatter_pa_kv_cache",
            lambda args, _kw: (args[2].shape[0] * args[2].shape[1], total_kv),
        ),
        (
            "scatter_index_cache",
            {
                "builder": "scatter_index_cache", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 128, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 128 * 2,
                "work_flops": 0,
            },
            "npu_scatter_nd_update",
            lambda args, _kw: (args[0].shape[0], total_kv),
        ),
        (
            "kv_compress_epilog",
            {
                "builder": "kv_compress_epilog", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 576, "kv_len": kv_len, "block_size": blk},
                "work_bytes": (tokens + expected_blocks * blk) * 576,
                "work_flops": 0,
            },
            "npu_kv_compress_epilog",
            lambda args, _kw: (args[0].shape[0] * args[0].shape[1], total_kv),
        ),
        (
            "mla_kv_compressor",
            {
                "builder": "mla_kv_compressor", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 576, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 576 * 2,
                "work_flops": 0,
            },
            "compressor_from_projected",
            lambda args, _kw: (args[1].shape[0], total_kv),
        ),
        (
            "key_pool",
            {
                "builder": "key_pool", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 128, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 128 * 2,
                "work_flops": 0,
            },
            "npu_key_pool",
            lambda args, _kw: (args[1].shape[0], total_kv),
        ),
        (
            "indexer_quant_cache",
            {
                "builder": "indexer_quant_cache", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 128, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 128 * 2,
                "work_flops": 0,
            },
            "npu_indexer_quant_cache",
            lambda args, _kw: (args[1].shape[0], total_kv),
        ),
    ]

    for tag, case, expected_op, extract_kv in specs:
        calls.clear()
        ctx = _make_context(torch, arch="A5")
        ctx["_actual_shape"] = {}
        ops.build_operator_enqueue(torch, case, ctx)()
        matching = [c for c in calls if c[0] == expected_op]
        assert matching, f"{tag} did not invoke {expected_op}"
        _n, args, kw = matching[-1]
        alloc_kv_rows, executed_kv_rows = extract_kv(args, kw)
        assert alloc_kv_rows >= total_kv, f"{tag}: allocated KV {alloc_kv_rows} < sequences*kv_len={total_kv}"
        assert executed_kv_rows == total_kv, f"{tag}: executed KV {executed_kv_rows} != sequences*kv_len={total_kv}"
        assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None, (tag, ctx["_actual_shape"])
        # Working set estimate must stay consistent with case["work_bytes"] (no silent batch-fold shrink).
        est_bytes = timing.estimate_working_set_bytes({k: v for k, v in case.items() if k != "work_bytes"})
        assert est_bytes >= case["work_bytes"] // 2, f"{tag}: est={est_bytes} << work_bytes={case['work_bytes']}"

    # Shape evidence gate MUST reject any builder that drops kv_len or seq_len from actual_shape.
    assert shape_evidence_problem({"tokens": 8, "kv_len": 2048}, {"tokens": 8}) == "missing"
    assert shape_evidence_problem({"tokens": 8, "seq_len": 2048}, {"tokens": 8}) == "missing"
    assert shape_evidence_problem({"tokens": 8, "kv_len": 2048}, {"tokens": 8, "kv_len": 8}) == "mismatch"


def test_single_source_geometry_helper_edge_cases() -> None:
    """Lock resolve_kv_sequence_geometry, resolve_kv_block_size, and resolve_indexer_head_dims directly."""
    # Priority: kv_len > seq_len > context_len > page_geometry > q_len.
    g_kv = resolve_kv_sequence_geometry({"shape": {"tokens": 8, "sequences": 4, "kv_len": 256, "seq_len": 64}})
    assert g_kv.kv_source == "kv_len" and g_kv.kv_lens == (256, 256, 256, 256) and g_kv.total_kv_tokens == 1024

    g_ctx = resolve_kv_sequence_geometry({"shape": {"tokens": 6, "sequences": 3, "context_len": 100}})
    assert g_ctx.kv_source == "context_len" and g_ctx.q_lens == (2, 2, 2) and g_ctx.kv_lens == (102, 102, 102)

    g_pg = resolve_kv_sequence_geometry({
        "phase": "decode", "kv_kernel_block_size": 64,
        "page_geometry": {"num_pages": 40}, "shape": {"tokens": 4, "width": 128},
    }, default_sequences_mode="phase_aware")
    assert g_pg.kv_source == "page_geometry" and g_pg.sequences == 4 and g_pg.pages_per_seq == 10 and g_pg.total_blocks == 40
    assert g_pg.kv_lens == (640, 640, 640, 640)

    length_only = {"shape": {"tokens": 4, "kv_len": 129}}
    for builder in ("absorbed_mla", "kv_compress_epilog", "scatter_pa_kv_cache", "mixed_quant_sparse_mla"):
        geom = resolve_kv_sequence_geometry(length_only, builder=builder, default_block_size=64)
        assert geom.block_size == 64 and geom.pages_per_seq == 3
        for overrides in ({"paged": True}, {"block_table": [0]}, {"num_pages": 3}, {"page_geometry": {}}):
            with pytest.raises(ProfilerUsageError, match="block_size"):
                resolve_kv_sequence_geometry({**length_only, **overrides}, builder=builder, default_block_size=64)
        with pytest.raises(ProfilerUsageError, match="block_size"):
            resolve_kv_sequence_geometry({"shape": {"tokens": 4}}, builder=builder, default_block_size=64)
        with pytest.raises(ProfilerUsageError, match="page_tokens"):
            resolve_kv_sequence_geometry({**length_only, "page_tokens": 0}, builder=builder, default_block_size=64)

    with pytest.raises(ProfilerUsageError, match="bench_kv_block_size_conflict"):
        resolve_kv_block_size({"page_geometry": {"page_tokens": 32}, "shape": {"block_size": 128}})
    assert resolve_kv_block_size({"canonical_key": {"kv_kernel_block_size": 256}, "shape": {}}) == 256
    assert resolve_indexer_head_dims({"strides": {"input": [64 * 128, 128, 1]}}, {"tokens": 8, "width": 128}, 128) == (64, 128)
    assert resolve_indexer_head_dims({"page_geometry": {"slot_stride": 128}}, {"tokens": 8, "width": 2048}, 2048) == (16, 128)


def test_absorbed_mla_batch_total_kvlen_and_gqa_per_seq_preservation() -> None:
    """Blocker-1: frozen sim batch_general_mla_ops emits batch-total kv_len on absorbed_mla without B^2 explosion."""
    from mindie_agent.profiler.bench.campaign_store import (
        canonical_case_id,
        canonical_key_digest,
        normalize_canonical_key,
        seal_payload,
    )

    torch, calls = _make_full_npu_torch()
    gib = 1024 ** 3

    # 1. k2-6ce89671cd048e5d: sequences=46, kv_len=376878 (= 46 * 8193), work_flops=26.24G.
    ctx_46 = _make_context(torch, arch="A5")
    ctx_46["_actual_shape"] = {}
    case_46 = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_flops": 26_242_768_896,
        "work_bytes": 440_000_000,
        "strides": {"input": [376878 * 32 * 576 * 512, 32 * 576 * 512, 576 * 512, 512, 1]},
        "shape": {
            "tokens": 46, "sequences": 46, "q_len": 1, "kv_len": 376878,
            "heads": 32, "kv_heads": 1, "head_dim": 512, "is_prefill": 0,
        },
    }
    geom_46 = resolve_kv_sequence_geometry(case_46, ctx_46, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_46.kv_source == "kv_len_batch_total"
    assert geom_46.per_seq_kv_len == 8193
    assert geom_46.total_kv_tokens == 376878
    assert geom_46.pages_per_seq == 65
    assert geom_46.total_blocks == 46 * 65
    ops.build_operator_enqueue(torch, case_46, ctx_46)()
    _n, args_46, kw_46 = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert args_46[1].shape == (46 * 65, 128, 512)
    assert kw_46["key_rope"].shape == (46 * 65, 128, 64)
    assert kw_46["block_table"].shape == (46, 65)
    assert kw_46["actual_seq_lengths_kv"] == [8193] * 46
    assert ctx_46["_actual_shape"]["kv_len"] == 8193
    assert ctx_46["_actual_shape"]["per_seq_kv_len"] == 8193
    assert ctx_46["_actual_shape"]["total_kv_tokens"] == 376878
    assert ctx_46["_actual_shape"]["kv_len_semantics"] == "batch_total"
    assert shape_evidence_problem(case_46["shape"], ctx_46["_actual_shape"]) is None
    assert timing.estimate_working_set_bytes(case_46) < 1 * gib
    assert timing.case_over_budget(case_46, {"cap_bytes": 8 * gib}) is False

    # 2. k2-b9c81e392d4cd8f1: sequences=208, kv_len=27664 (= 208 * 133), work_flops=18.13G (MTP q_len=5).
    calls.clear()
    ctx_208 = _make_context(torch, arch="A5")
    ctx_208["_actual_shape"] = {}
    case_208 = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_flops": 18_130_000_000,
        "shape": {
            "tokens": 208 * 5, "sequences": 208, "q_len": 5, "kv_len": 27664,
            "heads": 64, "kv_heads": 1, "head_dim": 512, "is_prefill": 0,
        },
    }
    geom_208 = resolve_kv_sequence_geometry(case_208, ctx_208, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_208.kv_source == "kv_len_batch_total"
    assert geom_208.per_seq_kv_len == 133
    assert geom_208.total_kv_tokens == 27664
    ops.build_operator_enqueue(torch, case_208, ctx_208)()
    _n, args_208, kw_208 = [c for c in calls if c[0] == "npu_fused_infer_attention_score"][-1]
    assert args_208[1].shape == (208 * 2, 128, 512)
    assert kw_208["actual_seq_lengths_kv"] == [133] * 208
    assert ctx_208["_actual_shape"]["kv_len"] == 133
    assert ctx_208["_actual_shape"]["per_seq_kv_len"] == 133
    assert ctx_208["_actual_shape"]["total_kv_tokens"] == 27664
    assert ctx_208["_actual_shape"]["kv_len_semantics"] == "batch_total"
    assert shape_evidence_problem(case_208["shape"], ctx_208["_actual_shape"]) is None
    # RC-8: shape_evidence_problem honors per_sequence kv_len under batch_total semantics,
    # accepts non-divisible batch-total ceiling, and still rejects genuine mismatches.
    assert shape_evidence_problem(
        {"sequences": 3, "kv_len": 100},
        {"sequences": 3, "kv_len": 34, "total_kv_tokens": 100, "kv_len_semantics": "batch_total"},
    ) is None
    assert shape_evidence_problem(
        case_208["shape"], {**ctx_208["_actual_shape"], "kv_len": 64}
    ) == "mismatch"
    no_sem = {k: v for k, v in ctx_208["_actual_shape"].items() if k != "kv_len_semantics"}
    assert shape_evidence_problem(case_208["shape"], no_sem) == "mismatch"

    # 3. Shard max: sequences=512, kv_len=67111936 (= 512 * 131078) via work_flops AND via 5D strides alone.
    case_512_flops = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_flops": 2 * 6 * 32 * 67111936 * (576 + 512),
        "shape": {
            "tokens": 512 * 6, "sequences": 512, "q_len": 6, "kv_len": 67111936,
            "heads": 32, "kv_heads": 1, "head_dim": 512,
        },
    }
    geom_512 = resolve_kv_sequence_geometry(case_512_flops, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_512.kv_source == "kv_len_batch_total"
    assert geom_512.per_seq_kv_len == 131078
    assert geom_512.total_kv_tokens == 67111936

    case_512_strides = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "strides": {"input": [67111936 * 32 * 576 * 512, 32 * 576 * 512, 576 * 512, 512, 1]},
        "shape": {
            "tokens": 512 * 6, "sequences": 512, "q_len": 6, "kv_len": 67111936,
            "heads": 32, "kv_heads": 1, "head_dim": 512,
        },
    }
    geom_512_s = resolve_kv_sequence_geometry(case_512_strides, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_512_s.kv_source == "kv_len_batch_total"
    assert geom_512_s.per_seq_kv_len == 131078
    assert geom_512_s.total_kv_tokens == 67111936

    # 4. glm-5.3 single-sequence decode: sequences=1, kv_len=32769 -> per_seq=total=32769.
    geom_glm = resolve_kv_sequence_geometry(
        {"builder": "absorbed_mla", "shape": {"tokens": 1, "sequences": 1, "kv_len": 32769, "heads": 8}},
        builder="absorbed_mla",
        default_sequences_mode="decode_tokens",
    )
    assert geom_glm.per_seq_kv_len == 32769
    assert geom_glm.total_kv_tokens == 32769

    # 5. Per-sequence absorbed_mla (batch_ops 3D strides + 492.7MB work_bytes) MUST stay per-sequence!
    geom_per = resolve_kv_sequence_geometry(
        {
            "builder": "absorbed_mla",
            "dtype": "bf16",
            "work_bytes": 492_700_000,
            "strides": {"input": [8 * 576, 576, 1]},
            "shape": {"tokens": 104, "sequences": 104, "kv_len": 2048, "heads": 8, "head_dim": 576},
        },
        builder="absorbed_mla",
        default_sequences_mode="decode_tokens",
    )
    assert geom_per.kv_source == "kv_len"
    assert geom_per.per_seq_kv_len == 2048
    assert geom_per.total_kv_tokens == 104 * 2048

    # 6. incre_flash_attention / fused_infer_attention (kv_len=8193, seq_len=8193, seq=120) stay 100% per-sequence.
    for attn_builder in ("incre_flash_attention", "fused_infer_attention"):
        g_attn = resolve_kv_sequence_geometry(
            {
                "builder": attn_builder,
                "dtype": "fp8_e4m3",
                "work_flops": 2 * 120 * 32 * 1 * 8193 * 512,
                "shape": {
                    "tokens": 120, "sequences": 120, "q_len": 1,
                    "kv_len": 8193, "seq_len": 8193, "heads": 32, "kv_heads": 2, "head_dim": 256,
                },
            },
            builder=attn_builder,
            default_sequences_mode="tokens" if attn_builder == "incre_flash_attention" else "one",
        )
        assert g_attn.kv_source == "kv_len"
        assert g_attn.per_seq_kv_len == 8193
        assert g_attn.total_kv_tokens == 983160

    # 7. bench-plan/2 normalize_plan forwards work_flops & work_bytes onto single node for absorbed_mla.
    ckey = normalize_canonical_key({
        "sig_version": 2,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "kind": "operator",
        "bench_builder": "absorbed_mla",
        "upstream_abi": "aclnnFusedInferAttentionScoreV4",
        "abi_backend": "aclnn",
        "capture_mode": "aclgraph",
        "residency": "cold_hbm",
        "canonical_shapes": {
            "tokens": 46, "sequences": 46, "q_len": 1, "kv_len": 376878,
            "heads": 32, "kv_heads": 1, "head_dim": 512, "is_prefill": 0,
        },
        "dtypes": {"input": "bf16", "output": "bf16", "cache": "bf16"},
        "layouts": {"input": "TND", "output": "TND", "cache": "PA_BSND"},
        "strides": {"input": [376878 * 32 * 576 * 512, 32 * 576 * 512, 576 * 512, 512, 1]},
        "storage_offsets": {"input": 0},
        "kv_kernel_block_size": 128,
        "kv_allocator_block_size": 128,
        "page_geometry": {"num_pages": 135470, "page_bytes": 131072, "slot_stride": 512},
        "op_attrs": {"phase": "decode"},
    })
    plan = seal_payload({
        "schema": "mindie-bench-plan/2",
        "plan_id": "absorbed-mla-v2-test",
        "plan_kind": "model_matrix",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "stage": "s0_local",
        "world_size": 1,
        "cache_partition": "shared",
        "training_manifest_sha256": None,
        "cases": [{
            "case_id": canonical_case_id(ckey),
            "canonical_key_digest": canonical_key_digest(ckey),
            "canonical_key": ckey,
            "work_flops": 26_242_768_896,
            "work_bytes": 440_000_000,
        }],
        "reverse_index": {canonical_case_id(ckey): []},
    }, "plan_sha256")
    norm_case = campaign_runner.normalize_plan(plan)["cases"][0]
    assert norm_case["nodes"][0]["work_flops"] == 26_242_768_896
    assert norm_case["nodes"][0]["work_bytes"] == 440_000_000
    assert timing.case_over_budget(norm_case, {"cap_bytes": 8 * gib}) is False


def test_global_131k_page_pool_active_allocation_and_single_slot_cold_ring_eviction() -> None:
    """Blocker-2: never allocate 131k global serving pages; allow single-slot ColdRing + explicit L2 flush."""
    from mindie_agent.profiler.bench.operators_common import cold_ring_slot_count
    from mindie_agent.profiler.bench.subgraph_runtime import OperatorExecutor, execute_local_case

    torch, calls = _make_full_npu_torch()
    mib = 1024 ** 2
    gib = 1024 ** 3
    cap_8gib = 8 * gib
    global_pool = {"num_pages": 131072, "page_bytes": 131072, "slot_stride": 128}

    # 1. scatter_pa_kv_cache: tokens=4096, width=512, work_bytes=8.4MB, num_pages=131072 -> O(tokens) pages, NOT 34 GiB!
    ctx_spa = _make_context(torch, arch="A5")
    ctx_spa["_actual_shape"] = {}
    ctx_spa["budget"] = {"cap_bytes": cap_8gib}
    spa_case = {
        "builder": "scatter_pa_kv_cache",
        "dtype": "bf16",
        "kv_kernel_block_size": 128,
        "page_geometry": global_pool,
        "work_bytes": 8_388_608,
        "shape": {"tokens": 4096, "width": 512, "head_dim": 512},
    }
    assert timing.estimate_working_set_bytes(spa_case) < 64 * mib
    assert timing.case_over_budget(spa_case, {"cap_bytes": cap_8gib}) is False
    ops.build_operator_enqueue(torch, spa_case, ctx_spa)()
    _n, spa_args, _ = [c for c in calls if c[0] == "npu_scatter_pa_kv_cache"][-1]
    assert 32 <= spa_args[2].shape[0] <= 64
    assert spa_args[2].shape[1] == 128
    assert max(_tensor_vals(spa_args[4])) < spa_args[2].shape[0] * 128
    assert shape_evidence_problem(spa_case["shape"], ctx_spa["_actual_shape"]) is None

    # 2. kv_compress_epilog: tokens=4096, width=512, work_bytes=6.4MB, num_pages=131072 -> O(tokens) pages, NOT 17 GiB!
    calls.clear()
    ctx_kvc = _make_context(torch, arch="A5")
    ctx_kvc["_actual_shape"] = {}
    ctx_kvc["budget"] = {"cap_bytes": cap_8gib}
    kvc_case = {
        "builder": "kv_compress_epilog",
        "dtype": "bf16",
        "kv_kernel_block_size": 128,
        "page_geometry": global_pool,
        "work_bytes": 6_400_000,
        "shape": {"tokens": 4096, "width": 512},
    }
    assert timing.estimate_working_set_bytes(kvc_case) < 64 * mib
    assert timing.case_over_budget(kvc_case, {"cap_bytes": cap_8gib}) is False
    ops.build_operator_enqueue(torch, kvc_case, ctx_kvc)()
    _n, kvc_args, _ = [c for c in calls if c[0] == "npu_kv_compress_epilog"][-1]
    assert 32 <= kvc_args[0].shape[0] <= 64
    assert shape_evidence_problem(kvc_case["shape"], ctx_kvc["_actual_shape"]) is None

    # 3. Other write/cache builders (scatter_index_cache, mla_kv_compressor, key_pool, indexer_quant_cache).
    for write_builder, expected_op in (
        ("scatter_index_cache", "npu_scatter_nd_update"),
        ("mla_kv_compressor", "compressor_from_projected"),
        ("key_pool", "npu_key_pool"),
        ("indexer_quant_cache", "npu_indexer_quant_cache"),
    ):
        calls.clear()
        ctx_w = _make_context(torch, arch="A5")
        ctx_w["_actual_shape"] = {}
        ctx_w["budget"] = {"cap_bytes": cap_8gib}
        w_case = {
            "builder": write_builder,
            "dtype": "bf16",
            "kv_kernel_block_size": 128,
            "page_geometry": global_pool,
            "work_bytes": 8_388_608,
            "shape": {"tokens": 4096, "width": 512},
        }
        assert timing.estimate_working_set_bytes(w_case) < 64 * mib
        ops.build_operator_enqueue(torch, w_case, ctx_w)()
        matching = [c for c in calls if c[0] == expected_op]
        assert matching, write_builder
        cache_tensor = matching[-1][1][0] if write_builder == "scatter_index_cache" else matching[-1][1][1]
        assert 4096 <= cache_tensor.shape[0] <= 8192

    # 4. lightning_indexer with tokens=4096, width=512, work_bytes=8MB, num_pages=131072 -> << 8 GiB (NOT 13.72 GiB!).
    calls.clear()
    ctx_li = _make_context(torch, arch="A5")
    ctx_li["_actual_shape"] = {}
    ctx_li["budget"] = {"cap_bytes": cap_8gib}
    li_case = {
        "builder": "lightning_indexer",
        "dtype": "bf16",
        "phase": "decode",
        "aclgraph_padded_bucket": 64,
        "kv_kernel_block_size": 128,
        "page_geometry": global_pool,
        "work_bytes": 8_388_608,
        "shape": {"tokens": 4096, "width": 512},
    }
    assert timing.estimate_working_set_bytes(li_case) < 64 * mib
    assert timing.case_over_budget(li_case, {"cap_bytes": cap_8gib}) is False
    ops.build_operator_enqueue(torch, li_case, ctx_li)()
    _n, li_args, _ = [c for c in calls if c[0] == "npu_lightning_indexer"][-1]
    assert li_args[0].shape == (4096, 4, 128)
    assert 4096 <= li_args[1].shape[0] <= 32768
    assert shape_evidence_problem(li_case["shape"], ctx_li["_actual_shape"]) is None

    # 4b. lightning_indexer with work_flops recovers exact active per-seq KV length cleanly.
    g_li_flops = resolve_kv_sequence_geometry(
        {
            "builder": "lightning_indexer",
            "dtype": "int8",
            "phase": "decode",
            "aclgraph_padded_bucket": 16,
            "kv_kernel_block_size": 128,
            "page_geometry": global_pool,
            "work_flops": 2 * 16 * 16 * 5120 * 128,
            "shape": {"tokens": 16, "width": 2048},
        },
        builder="lightning_indexer",
        tokens_override=16,
        default_sequences_mode="phase_aware",
        default_block_size=128,
    )
    assert g_li_flops.kv_source == "page_geometry_work_active"
    assert g_li_flops.per_seq_kv_len == 5120
    assert g_li_flops.total_blocks == 640

    # 5. ColdRing drops cleanly to slots=1 + explicit L2 flush for a 4.30 GB single-slot working set under 8 GiB cap!
    ring_plan = timing.cold_ring_plan(128 * mib)  # 384 MiB cold ring
    fake_ring = types.SimpleNamespace(allocated=True, allocated_bytes=ring_plan["total_bytes"], plan=ring_plan)
    ws_4_3gb = 4_300_000_000
    ctx_flush = {
        "ring": fake_ring,
        "ring_plan": ring_plan,
        "budget": {"cap_bytes": cap_8gib},
        "explicit_l2_flush": True,
    }
    slots = cold_ring_slot_count({"cold_ring": True}, ctx_flush, ws_4_3gb)
    assert slots == 1
    assert ctx_flush["_single_slot_l2_flush_required"] is True
    assert ctx_flush["_cold_coverage"]["slots"] == 1
    assert ctx_flush["_cold_coverage"]["single_slot_fallback"] is True
    assert ctx_flush["_cold_coverage"]["cold_coverage_verified"] is True
    assert ctx_flush["_cold_coverage"]["qualified"] is True

    # Without explicit_l2_flush, slots still drops to 1 (no false over_budget), while coverage stays honestly False.
    ctx_no_flush = {
        "ring": fake_ring,
        "ring_plan": ring_plan,
        "budget": {"cap_bytes": cap_8gib},
        "explicit_l2_flush": False,
    }
    assert cold_ring_slot_count({"cold_ring": True}, ctx_no_flush, ws_4_3gb) == 1
    assert ctx_no_flush["_cold_coverage"]["cold_coverage_verified"] is False

    # Genuine >8 GiB single-slot working set MUST still raise bench_vram_budget_exceeded!
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        cold_ring_slot_count({"cold_ring": True}, ctx_flush, cap_8gib - ring_plan["total_bytes"] + 1)

    # 6. execute_local_case auto-wires explicit L2 flush & avoids duplicate 4.3GB hot allocation for single-slot cases.
    flush_calls: list[int] = []

    class _FlushTensor(_NarrowStubTensor):
        def zero_(self) -> _FlushTensor:
            flush_calls.append(self.shape[0])
            return self

    orig_empty = getattr(torch, "empty", None)
    torch.empty = lambda *dims, dtype=None, device="npu:0": _FlushTensor(
        dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims,
        dtype=dtype or _DT_UINT8, device=device,
    )
    try:
        hot_flags: list[bool] = []
        big_ring = timing.ColdRing(torch, ring_plan, ordinal=0)
        big_ring._buffer = _FlushTensor((ring_plan["total_bytes"],), dtype=_DT_UINT8)
        big_ctx = {
            **_make_context(torch, arch="A5"),
            "ring": big_ring,
            "ring_plan": ring_plan,
            "budget": {"cap_bytes": cap_8gib},
            "l2_bytes": 128 * mib,
        }
        executor = OperatorExecutor(torch, big_ctx)
        big_case = {
            "case_id": "ifa-4.3gb-single-slot",
            "phase": "decode",
            "execution_modes": ["eager"],
            "nodes": [{
                "node_id": "n0",
                "kind": "operator",
                "builder": "incre_flash_attention",
                "dtype": "bf16",
                "shape": {
                    "tokens": 64, "sequences": 64, "q_len": 1, "kv_len": 8192,
                    "seq_len": 8192, "heads": 32, "kv_heads": 8, "head_dim": 256,
                },
            }],
            "edges": [],
            "timed_boundary": {"include": ["n0"]},
        }
        assert 4 * gib <= timing.estimate_working_set_bytes(big_case) <= cap_8gib
        seen_pre_repeat: list[bool] = []

        class _StubProto:
            def run(self, enqueue: Any, **kwargs: Any) -> dict[str, Any]:
                pre = kwargs.get("pre_repeat")
                seen_pre_repeat.append(callable(pre))
                if callable(pre):
                    pre()
                enqueue()
                hot_fn = kwargs.get("hot_enqueue")
                if callable(hot_fn):
                    hot_fn()
                return {
                    "minimum_ms": 0.5,
                    "qualified": True,
                    "timer_source": "torch.npu.Event(enable_timing=True)",
                    "modes": {"eager": {"qualified": True, "p50_us": 500.0}},
                }

        orig_launch = executor.launch

        def _track_launch(node: Any, upstream: Any = (), *, hot: bool = False) -> Any:
            hot_flags.append(bool(hot))
            return orig_launch(node, upstream, hot=hot)

        executor.launch = _track_launch  # type: ignore[method-assign]
        rec = execute_local_case(executor, big_case, _StubProto(), execution_modes=["eager"])
        assert rec["status"] == "ok"
        assert seen_pre_repeat == [True]
        assert flush_calls and flush_calls[0] == 2 * 128 * mib + 128
        assert big_ctx["_cold_coverage"]["slots"] == 1
        assert big_ctx["_cold_coverage"]["cold_coverage_verified"] is True
        # Single-slot rings omit hot_enqueue (A20) instead of allocating a second 4.3GB buffer!
        assert hot_flags == [False]
    finally:
        if orig_empty is not None:
            torch.empty = orig_empty


def test_rc8_r2_shape_evidence_problem_rejects_aliased_batch_total_kv_len() -> None:
    """RC-8 (R2): 101-token absorbed_mla execution accepts 101 and rejects 102 and 34."""
    torch, _ = _make_full_npu_torch()
    ctx = _make_context(torch, arch="A5")
    ctx["_actual_shape"] = {}
    shape = {"tokens": 3, "sequences": 3, "heads": 1, "kv_len": 101}
    z = 576 * 512
    case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "shape": shape,
        "strides": {"input": [101 * z, z, z, 512, 1]},
    }
    ops.build_operator_enqueue(torch, case, ctx)()
    assert ctx["_actual_shape"]["kv_len"] == 34
    assert ctx["_actual_shape"]["total_kv_tokens"] == 101
    assert ctx["_actual_shape"]["kv_len_semantics"] == "batch_total"
    assert [
        shape_evidence_problem(dict(shape, kv_len=k), ctx["_actual_shape"])
        for k in (101, 102, 34)
    ] == [None, "mismatch", "mismatch"]

    # When total_kv_tokens is absent, batch_total still rejects per-sequence equality (34 != 34*3).
    no_total = {k: v for k, v in ctx["_actual_shape"].items() if k != "total_kv_tokens"}
    assert shape_evidence_problem(dict(shape, kv_len=102), no_total) is None
    assert shape_evidence_problem(dict(shape, kv_len=34), no_total) == "mismatch"
    assert shape_evidence_problem(dict(shape, kv_len=101), no_total) == "mismatch"

