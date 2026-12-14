# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-layer residual producers, mutable history and native fused outputs."""

from __future__ import annotations

import importlib.util
import os
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.live_npu_arch import require_live_arch


def _isolated_native_check(kind: str) -> None:
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    require_live_arch(torch.npu.get_device_name(torch.npu.current_device()), "A3")
    with TemporaryDirectory(prefix="hc-") as scratch:
        result = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "tests.sim.operators.test_c3_g7_residual", kind),
            Deadline.from_timeout(70, cleanup_grace_s=3), env_overrides=(("TMPDIR", scratch),),
        ))
    assert result.exit_code == 0, (result.stderr + result.stdout).decode(errors="replace")


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned A3 NPU")
def test_live_three_returns_and_interleaved_rotary() -> None:
    if importlib.util.find_spec("vllm_ascend") is None:
        pytest.skip("requires vllm_ascend custom op provider")
    _isolated_native_check("residual")


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned A3 NPU")
def test_live_text_gated_residual_with_gate() -> None:
    if importlib.util.find_spec("cann_ops_transformer") is None:
        pytest.skip("requires the CANN TextGatedResidual provider")
    _isolated_native_check("text_gate")


def _native_residual() -> None:
    torch, _ = require_live_npu()
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    ops = torch.ops._C_ascend
    # Zero logits assign equal weight to the previous bank row and the
    # updated prefix. A final RMSNorm distinguishes output from the mixture.
    width = 7168
    prefix = torch.ones((2, width), dtype=torch.bfloat16, device=device)
    bank = torch.ones((2, 2, width), dtype=prefix.dtype, device=device)
    bank[:, 1].zero_()
    projection = torch.zeros((1, width), dtype=prefix.dtype, device=device)
    gamma = torch.ones(width, dtype=prefix.dtype, device=device)
    hidden, raw, materialized = ops.attn_res_fwd(
        prefix, prefix.clone(), bank, projection, gamma, 1e-5, 1, gamma, 1e-5, 1, True,
    )
    one = prefix.cpu()
    torch.testing.assert_close(hidden.cpu(), one, rtol=0.01, atol=0)
    torch.testing.assert_close(raw.cpu(), one * 2, rtol=0, atol=0)
    torch.testing.assert_close(materialized.cpu(), one * 1.5, rtol=0.01, atol=0)
    torch.testing.assert_close(bank[:, 0].cpu(), one, rtol=0, atol=0)
    torch.testing.assert_close(bank[:, 1].cpu(), one * 2, rtol=0, atol=0)
    result, unchanged, alias = ops.attn_res_fwd(raw, None, bank, projection, gamma, 1e-5, 2)
    assert unchanged.data_ptr() == raw.data_ptr() and result.data_ptr() == alias.data_ptr()
    torch.testing.assert_close(result.cpu(), one * (5 / 3), rtol=0.01, atol=0)
    # Zero HC coefficients produce pre=1/2+eps, post=1 and a uniform
    # row/column-normalized 4x4 mixing matrix.
    x = torch.ones((4, 4, 4096), dtype=prefix.dtype, device=device)
    fn = torch.zeros((24, 4 * 4096), dtype=torch.float32, device=device)
    scale = torch.ones(3, dtype=torch.float32, device=device)
    bias = torch.zeros(24, dtype=torch.float32, device=device)
    y, post, comb = ops.npu_hc_pre_v2(x, fn, scale, bias, 4, 20, 1e-6, 1e-6)
    assert y.shape == (4, 4096) and post.shape == (4, 4) and comb.shape == (4, 4, 4)
    for actual, target in ((y, 2.0), (post, 1.0), (comb, 0.25)):
        torch.testing.assert_close(actual.cpu().float(), torch.full(actual.shape, target), rtol=0.001, atol=0)
    # Check both directions of the same partial, head-broadcast rotary slice.
    vec = torch.ones((2, 1, 64, 512), dtype=torch.bfloat16, device=device)
    cos = torch.zeros((2, 1, 1, 64), dtype=torch.float32, device=device)
    sin = torch.ones_like(cos)
    reference = vec.cpu()
    reference[..., 448::2] = -1
    ops.inplace_partial_rotary_mul(vec, cos, sin, "interleave", [448, 512])
    torch.testing.assert_close(vec.cpu(), reference, rtol=0, atol=0)
    ops.inplace_partial_rotary_mul(vec, cos, -sin, "interleave", [448, 512])
    torch.testing.assert_close(vec.cpu(), torch.ones_like(reference), rtol=0, atol=0)


def _native_text_gate() -> None:
    torch, torch_npu = require_live_npu()
    from torch.utils.cpp_extension import load

    # P253 packages eagerly import all extensions. Build the installed
    # operator's own public PyBind entry point directly in private scratch.
    # ops-transformer d91ac184 / mhc/text_gated_residual/torch_extension.
    package = importlib.util.find_spec("cann_ops_transformer")
    assert package is not None and package.origin
    root = Path(package.origin).parent
    src = root / "csrc/mhc/text_gated_residual.cpp"
    assert sha256(src.read_bytes()).hexdigest() == "564ba127d15a08e858f5ec2ae1ab9f7b528c5c5e0a9ef378fe527a1a5a7d7600"
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    npu = Path(torch_npu.__file__).parent
    include = (
        cann / "include", cann / "include/aclnnop", npu / "include",
        npu / "include/third_party/acl/inc", npu / "include/third_party/hccl/inc",
        npu / "include/third_party/op-plugin", root / "common",
    )
    with TemporaryDirectory(prefix="tg-") as build:
        extension = load(
            name="text_gated_residual", sources=[str(src)], build_directory=build,
            extra_include_paths=[str(d) for d in include],
            extra_cflags=["-O0", "-fPIC", "-fvisibility=hidden", "-fstack-protector-strong"],
            extra_ldflags=[f"-L{cann / 'lib64'}", "-lascendcl", f"-L{npu / 'lib'}", "-ltorch_npu"],
        )
    device = torch.device("npu", torch.npu.current_device())
    width, rank, channels = 10240, 320, 4
    x = torch.ones((1, 2, width), dtype=torch.bfloat16, device=device)
    down = torch.zeros((rank, width), dtype=x.dtype, device=device)
    up = torch.zeros((width, rank), dtype=x.dtype, device=device)
    gate = torch.zeros((channels, width), dtype=x.dtype, device=device)
    gamma = torch.ones(width, dtype=torch.float32, device=device)
    mixed, inject, *saved = extension.text_gated_residual(x, down, up, gate, channels, gamma, 1e-6, False)
    assert len(saved) == 3 and all(t.numel() == 0 for t in saved)
    assert mixed.shape == (1, 2, width // channels) and inject.shape == (1, 2, channels)
    # The extension uses raw gamma, hence (1 + 1) * sigmoid(0) is one.
    torch.testing.assert_close(mixed.cpu().float(), torch.ones(mixed.shape), rtol=0.01, atol=0)
    torch.testing.assert_close(inject.cpu().float(), torch.ones(inject.shape), rtol=0.01, atol=0)


if __name__ == "__main__":
    {"residual": _native_residual, "text_gate": _native_text_gate}[sys.argv[1]]()
