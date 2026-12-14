# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Live NPU shape and output parity tests for TextGatedResidual and HcPre [M, C, H]."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids


def _run_isolated(mode: str) -> None:
    visible_live_phy_ids()
    require_live_npu()
    with TemporaryDirectory(prefix="c3-r2-tgr-hc-") as scratch:
        result = run_owned(
            ProcessSpec(
                (sys.executable, "-B", "-m", "tests.sim.operators.test_c3_r2_tgr_hc_live_npu", mode),
                Deadline.from_timeout(25, cleanup_grace_s=3),
                env_overrides=(("TMPDIR", scratch),),
            )
        )
    assert result.exit_code == 0, (result.stderr + result.stdout).decode(errors="replace")


@pytest.mark.live_npu
@pytest.mark.case_timeout(30)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_tgr_non_specialized_shape_and_output_parity() -> None:
    if importlib.util.find_spec("cann_ops_transformer") is None:
        pytest.skip("requires cann_ops_transformer provider for TextGatedResidual")
    _run_isolated("tgr")


@pytest.mark.live_npu
@pytest.mark.case_timeout(30)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_hc_pre_explicit_m_c_h_shape_and_output_parity() -> None:
    if importlib.util.find_spec("vllm_ascend") is None:
        pytest.skip("requires vllm_ascend custom op provider for npu_hc_pre_v2")
    _run_isolated("hc_pre")


def _check_tgr_live() -> None:
    torch, torch_npu = require_live_npu()
    from torch.utils.cpp_extension import load

    package = importlib.util.find_spec("cann_ops_transformer")
    assert package is not None and package.origin
    root = Path(package.origin).parent
    src = root / "csrc/mhc/text_gated_residual.cpp"
    assert src.is_file(), f"missing TGR extension source: {src}"
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    npu = Path(torch_npu.__file__).parent
    include = (
        cann / "include",
        cann / "include/aclnnop",
        npu / "include",
        npu / "include/third_party/acl/inc",
        npu / "include/third_party/hccl/inc",
        npu / "include/third_party/op-plugin",
        root / "common",
    )
    with TemporaryDirectory(prefix="tg-r2-") as build:
        extension = load(
            name="text_gated_residual_r2",
            sources=[str(src)],
            build_directory=build,
            extra_include_paths=[str(d) for d in include],
            extra_cflags=["-O0", "-fPIC", "-fvisibility=hidden", "-fstack-protector-strong"],
            extra_ldflags=[f"-L{cann / 'lib64'}", "-lascendcl", f"-L{npu / 'lib'}", "-ltorch_npu"],
        )
    device = torch.device("npu", torch.npu.current_device())
    # Non-specialized D=8192, R=256, C=4, H=2048 small-M geometry.
    d_dim, rank, channels = 8192, 256, 4
    hidden = d_dim // channels
    for seq_len in (1, 4):
        x = torch.ones((1, seq_len, d_dim), dtype=torch.bfloat16, device=device)
        w_down = torch.zeros((rank, d_dim), dtype=x.dtype, device=device)
        w_up = torch.zeros((d_dim, rank), dtype=x.dtype, device=device)
        w_gate = torch.zeros((channels, d_dim), dtype=x.dtype, device=device)
        gamma = torch.ones(d_dim, dtype=torch.float32, device=device)
        mixed, inject, *_ = extension.text_gated_residual(
            x, w_down, w_up, w_gate, channels, gamma, 1e-6, False,
        )
        assert tuple(mixed.shape) == (1, seq_len, hidden)
        assert tuple(inject.shape) == (1, seq_len, channels)
        torch.testing.assert_close(mixed.cpu().float(), torch.ones(mixed.shape), rtol=0.01, atol=0)
        torch.testing.assert_close(inject.cpu().float(), torch.ones(inject.shape), rtol=0.01, atol=0)


def _check_hc_pre_live() -> None:
    torch, _ = require_live_npu()
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    ops = torch.ops._C_ascend
    # Explicit [M, C, H] input (M=4, C=4, H=4096) preserves M=4 without double-dividing C.
    rows, streams, hidden = 4, 4, 4096
    x = torch.ones((rows, streams, hidden), dtype=torch.bfloat16, device=device)
    fn = torch.zeros(((2 + streams) * streams, streams * hidden), dtype=torch.float32, device=device)
    scale = torch.ones(3, dtype=torch.float32, device=device)
    bias = torch.zeros((2 + streams) * streams, dtype=torch.float32, device=device)
    y, post, comb = ops.npu_hc_pre_v2(x, fn, scale, bias, streams, 20, 1e-6, 1e-6)
    assert tuple(y.shape) == (rows, hidden)
    assert tuple(post.shape) == (rows, streams)
    assert tuple(comb.shape) == (rows, streams, streams)
    for actual, target in ((y, 2.0), (post, 1.0), (comb, 0.25)):
        torch.testing.assert_close(
            actual.cpu().float(),
            torch.full(actual.shape, target),
            rtol=0.001,
            atol=0,
        )


if __name__ == "__main__":
    {"tgr": _check_tgr_live, "hc_pre": _check_hc_pre_live}[sys.argv[1]]()
