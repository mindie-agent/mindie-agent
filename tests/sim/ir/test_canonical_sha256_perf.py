# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical hash parity and memo lifetime regressions."""

from dataclasses import dataclass, replace
from hashlib import sha256
from weakref import ref

import pytest
from mindie_agent.sim.ir import bindings
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DTypeCode,
    ResolvedAbiCapability,
    cached_canonical_sha256,
    canonical_json_value,
    canonical_sha256,
)
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.physical_plan import PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.json_wire import encode_json

pytestmark = pytest.mark.tier0


def _wire_digest(value: object) -> str:
    return sha256(encode_json(canonical_json_value(value)).encode("utf-8")).hexdigest()


def _abi() -> ResolvedAbiCapability:
    return ResolvedAbiCapability(
        "matrix", "aclnnMm", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )


def test_repeated_record_chunks_preserve_canonical_wire() -> None:
    abi = _abi()
    layout = PhysicalTensorLayout("activation", (2, 16), (2, 16), "ND", DTypeCode.BF16, 64, 64)
    quant = OpQuantContract(input_dtype=Slot.of(DTypeCode.BF16))
    assert canonical_sha256(layout) == _wire_digest(layout)
    assert cached_canonical_sha256(quant) == _wire_digest(quant)
    assert cached_canonical_sha256(abi) == _wire_digest(abi)

    repeated = (abi, quant, layout, layout, quant, abi) * 32
    assert canonical_sha256(repeated) == _wire_digest(repeated)
    changed = (*repeated[:-1], replace(abi, aclnn_symbol="aclnnMatmul"))
    assert canonical_sha256(changed) == _wire_digest(changed)
    assert canonical_sha256(changed) != canonical_sha256(repeated)


def test_ranked_tuples_stream_in_canonical_order_across_cache_batches() -> None:
    abi = _abi()
    rows = tuple(replace(abi, aclnn_symbol=f"op{i}") for i in range(bindings._RECORD_BATCH_SIZE + 1))
    payload = ((0, rows), (1, (abi, rows[-1], rows[0])), (), ("昇腾", 'quoted"'))
    chunks: list[bytes] = []
    bindings._CanonicalHashWriter().write(payload, chunks.append)
    expected = encode_json(canonical_json_value(payload)).encode("utf-8")
    assert b"".join(chunks) == expected
    assert max(map(len, chunks)) < len(expected) // len(rows) * 2
    assert canonical_sha256(payload) == sha256(expected).hexdigest()


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _ExternalRecord:
    rows: list[int]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"rows": encode(self.rows)}


def test_caching_does_not_retain_or_hide_external_mutable_values() -> None:
    record = _ExternalRecord([1])
    reference = ref(record)
    original = cached_canonical_sha256(record)
    record.rows.append(2)
    assert cached_canonical_sha256(record) == _wire_digest(record) != original
    del record
    assert reference() is None


def test_digest_cache_reuses_immutable_identity_and_evicts_it() -> None:
    abi = _abi()
    digest = cached_canonical_sha256(abi)
    assert cached_canonical_sha256(abi) is digest
    assert digest == _wire_digest(abi)

    for _ in range(bindings._CANONICAL_DIGEST_CACHE_SIZE):
        cached_canonical_sha256(_abi())
    assert cached_canonical_sha256(abi) is not digest
