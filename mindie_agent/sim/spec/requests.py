# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dynamic single-step workload request contracts for L0/L2 resolution.

[Role] Define dynamic per-step workload descriptors (``DecodeRequest``,
  ``PrefillRequest``, ``VerifyRequest``, ``DenoiseRequest``) and re-export
  canonical ``RequestView`` from ``sim.schema.workload``.
[Invariants] Strictly L0; dynamic step inputs are decoupled from static
  ``SimulationSpec`` deployment facts so one ``ResolvedScenario`` can be
  reused across arbitrary batch/context combinations.
[Timeouts & Locks] Pure frozen value validation; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from mindie_agent.sim.schema.workload import RequestView as RequestView

from .diagnostics import invalid_value_error
from .overrides import UNSET, Maybe, is_set
from .validation import require_bool, require_nonneg_int, require_pos_int


@dataclass(frozen=True, slots=True)
class DecodeRequest:
    """Dynamic single-step steady decode workload request."""

    bs: int
    ctx: int
    context_lens: Maybe[tuple[int, ...]] = UNSET
    request_views: tuple[RequestView, ...] = ()
    kv_hit_tokens: int = 0

    def __post_init__(self) -> None:
        require_pos_int(self.bs, "decode_request.bs")
        require_pos_int(self.ctx, "decode_request.ctx")
        require_nonneg_int(self.kv_hit_tokens, "decode_request.kv_hit_tokens")
        if is_set(self.context_lens) and (
            len(self.context_lens) != self.bs
            or any(type(c) is not int or c < 1 for c in self.context_lens)
        ):
            raise invalid_value_error(
                "decode_request.context_lens",
                self.context_lens,
                reason="context_lens must have length == bs with positive ints.",
                suggested_fix="Provide one positive context length per active request.",
            )

    @property
    def batch_size(self) -> int:
        return self.bs

    @property
    def context_len(self) -> int:
        return self.ctx


@dataclass(frozen=True, slots=True)
class PrefillRequest:
    """Dynamic single-step prefill (or chunked prefill) workload request."""

    bs: int = 1
    prompt_len: int = 1
    prefix_len: int = 0
    chunk_tokens: Maybe[int] = UNSET
    prompt_lens: Maybe[tuple[int, ...]] = UNSET
    request_views: tuple[RequestView, ...] = ()

    def __post_init__(self) -> None:
        require_pos_int(self.bs, "prefill_request.bs")
        require_pos_int(self.prompt_len, "prefill_request.prompt_len")
        require_nonneg_int(self.prefix_len, "prefill_request.prefix_len")
        require_pos_int(self.chunk_tokens, "prefill_request.chunk_tokens")
        if self.prefix_len >= self.prompt_len:
            raise invalid_value_error(
                "prefill_request.prefix_len",
                self.prefix_len,
                reason="prefix_len must be strictly less than prompt_len so >=1 suffix token computes.",
                suggested_fix="Set prefill_request.prefix_len < prefill_request.prompt_len.",
            )
        if is_set(self.prompt_lens) and (
            len(self.prompt_lens) != self.bs
            or any(type(p) is not int or p < 1 for p in self.prompt_lens)
        ):
            raise invalid_value_error(
                "prefill_request.prompt_lens",
                self.prompt_lens,
                reason="prompt_lens must have length == bs with positive ints.",
                suggested_fix="Provide one positive prompt length per active request.",
            )

    @property
    def batch_size(self) -> int:
        return self.bs


@dataclass(frozen=True, slots=True)
class VerifyRequest:
    """Dynamic speculative verification step workload request."""

    bs: int
    ctx: int
    proposal_tokens: int
    accepted_tokens: Maybe[int] = UNSET
    context_lens: Maybe[tuple[int, ...]] = UNSET
    recover_ssm: Maybe[bool] = UNSET
    request_views: tuple[RequestView, ...] = ()

    def __post_init__(self) -> None:
        require_pos_int(self.bs, "verify_request.bs")
        require_pos_int(self.ctx, "verify_request.ctx")
        require_pos_int(self.proposal_tokens, "verify_request.proposal_tokens")
        require_nonneg_int(self.accepted_tokens, "verify_request.accepted_tokens")
        require_bool(self.recover_ssm, "verify_request.recover_ssm")
        if is_set(self.accepted_tokens) and self.accepted_tokens > self.proposal_tokens:
            raise invalid_value_error(
                "verify_request.accepted_tokens",
                self.accepted_tokens,
                reason="accepted_tokens cannot exceed proposal_tokens.",
                suggested_fix="Set verify_request.accepted_tokens <= verify_request.proposal_tokens.",
            )
        if is_set(self.context_lens) and (
            len(self.context_lens) != self.bs
            or any(type(c) is not int or c < 1 for c in self.context_lens)
        ):
            raise invalid_value_error(
                "verify_request.context_lens",
                self.context_lens,
                reason="context_lens must have length == bs with positive ints.",
                suggested_fix="Provide one positive context length per active request.",
            )

    @property
    def batch_size(self) -> int:
        return self.bs

    @property
    def context_len(self) -> int:
        return self.ctx

    @property
    def verify_width(self) -> int:
        """Query rows verified per sequence in this speculative step (``1 + proposal_tokens``)."""
        return 1 + self.proposal_tokens


@dataclass(frozen=True, slots=True)
class DenoiseRequest:
    """Dynamic single-step diffusion / DiT denoise workload request."""

    bs: int = 1
    latent_tokens: int = 1
    step_index: int = 0
    total_steps: int = 1
    cfg_scale_factor: int = 1
    request_views: tuple[RequestView, ...] = ()

    def __post_init__(self) -> None:
        require_pos_int(self.bs, "denoise_request.bs")
        require_pos_int(self.latent_tokens, "denoise_request.latent_tokens")
        require_nonneg_int(self.step_index, "denoise_request.step_index")
        require_pos_int(self.total_steps, "denoise_request.total_steps")
        require_pos_int(self.cfg_scale_factor, "denoise_request.cfg_scale_factor")
        if self.step_index >= self.total_steps:
            raise invalid_value_error(
                "denoise_request.step_index",
                self.step_index,
                reason="step_index must be strictly less than total_steps.",
                suggested_fix="Provide 0 <= step_index < total_steps.",
            )

    @property
    def batch_size(self) -> int:
        return self.bs


StepWorkloadRequest: TypeAlias = DecodeRequest | PrefillRequest | VerifyRequest | DenoiseRequest

__all__ = [
    "DecodeRequest",
    "DenoiseRequest",
    "PrefillRequest",
    "RequestView",
    "StepWorkloadRequest",
    "VerifyRequest",
]
