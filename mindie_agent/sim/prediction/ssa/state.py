# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA builder state version tracking, in-place aliasing, and transaction lifecycles.

[Role] Track declarative ``StateVersionRef`` versions, emit ``StateAliasSpec``
  records for in-place KV/SSM updates, and manage ``StateTransactionOp``
  (``begin`` / ``commit`` / ``rollback``) scopes inside ``LogicalGraphBuilder``.
[Invariants]
  * Strictly builder-side state declaration only: NEVER creates, mutates, or
    self-certifies ``SourceObligationLedger`` or ``VerifiedLogicalProgram``.
  * Independent verification of version continuity, rollback balance, and
    obligation bijection remains solely with ``sim/ir/conservation.py`` and
    ``sim/catalog/obligation_deriver.py``.
[Timeouts & Locks] Pure O(1) dictionary operations; no I/O or locks.
[Side-Effect Policy] Mutates only instance-local tracker state owned by one
  ``LogicalGraphBuilder``.
"""
from __future__ import annotations

from mindie_agent.sim.ir.bindings import BufferName, ModelingError, PortName
from mindie_agent.sim.ir.logical_graph import (
    StateAliasKind,
    StateAliasSpec,
    StateHandleId,
    StateObligationPlane,
    StateTransactionOp,
    StateVersionRef,
    TransactionId,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot


class SsaStateTracker:
    """Mutable per-builder tracker for declarative state versions and transactions."""

    def __init__(self) -> None:
        self._live: dict[StateHandleId, StateVersionRef] = {}
        self._open_tx: dict[StateHandleId, tuple[TransactionId, int]] = {}
        self._closed_tx: set[tuple[TransactionId, StateHandleId]] = set()

    def declare(
        self,
        state_id: StateHandleId,
        plane: StateObligationPlane,
        *,
        initial_version: int = 0,
        native_layer_id: Slot[int] = EMPTY_SLOT,
        replica: int = 0,
    ) -> StateVersionRef:
        if state_id in self._live:
            raise ModelingError(f"ssa_duplicate_state_handle:{state_id.value}")
        ref = StateVersionRef(
            state_id=state_id,
            plane=plane,
            version=initial_version,
            native_layer_id=native_layer_id,
            replica=replica,
        )
        self._live[state_id] = ref
        return ref

    def current(self, state_id: StateHandleId) -> StateVersionRef:
        if state_id not in self._live:
            raise ModelingError(f"ssa_unknown_state_handle:{state_id.value}")
        return self._live[state_id]

    def active_transaction(self, state_id: StateHandleId) -> Slot[TransactionId]:
        active = self._open_tx.get(state_id)
        return Slot.of(active[0]) if active is not None else EMPTY_SLOT

    def all_handles(self) -> tuple[StateVersionRef, ...]:
        return tuple(self._live.values())

    def advance_inplace(
        self,
        state_id: StateHandleId,
        *,
        alias_kind: StateAliasKind,
        backing_pool_id: Slot[BufferName] = EMPTY_SLOT,
        indexed_by_port: Slot[PortName] = EMPTY_SLOT,
        transaction_id: Slot[TransactionId] = EMPTY_SLOT,
    ) -> StateAliasSpec:
        cur = self.current(state_id)
        active = self._open_tx.get(state_id)
        eff_tx = transaction_id
        if active is not None:
            if eff_tx.present and eff_tx.value != active[0]:
                raise ModelingError(
                    f"ssa_state_alias_tx_mismatch:{state_id.value}:{eff_tx.value.value}!={active[0].value}"
                )
            eff_tx = Slot.of(active[0])
        elif eff_tx.present:
            raise ModelingError(f"ssa_state_alias_unopened_tx:{state_id.value}:{eff_tx.value.value}")
        nxt = cur.next_version()
        alias = StateAliasSpec(
            input_state=cur,
            output_state=nxt,
            alias_kind=alias_kind,
            backing_pool_id=backing_pool_id,
            indexed_by_port=indexed_by_port,
            transaction_id=eff_tx,
        )
        self._live[state_id] = nxt
        return alias

    def begin_transaction(self, transaction_id: TransactionId, state_id: StateHandleId) -> StateTransactionOp:
        cur = self.current(state_id)
        if state_id in self._open_tx or (transaction_id, state_id) in self._closed_tx:
            raise ModelingError(f"ssa_state_tx_duplicate_or_nested:{transaction_id.value}:{state_id.value}")
        op = StateTransactionOp(
            transaction_id=transaction_id,
            action="begin",
            state_id=cur.state_id,
            plane=cur.plane,
            checkpoint_version=cur.version,
            active_version=cur.version,
            replica=cur.replica,
        )
        self._open_tx[state_id] = (transaction_id, cur.version)
        return op

    def commit_transaction(
        self,
        transaction_id: TransactionId,
        state_id: StateHandleId,
        *,
        accepted_tokens: Slot[int] = EMPTY_SLOT,
    ) -> StateTransactionOp:
        cur = self.current(state_id)
        active = self._open_tx.get(state_id)
        if active is None or active[0] != transaction_id:
            raise ModelingError(f"ssa_state_tx_unpaired_commit:{transaction_id.value}:{state_id.value}")
        op = StateTransactionOp(
            transaction_id=transaction_id,
            action="commit",
            state_id=cur.state_id,
            plane=cur.plane,
            checkpoint_version=active[1],
            active_version=cur.version,
            replica=cur.replica,
            accepted_tokens=accepted_tokens,
        )
        del self._open_tx[state_id]
        self._closed_tx.add((transaction_id, state_id))
        return op

    def rollback_transaction(
        self,
        transaction_id: TransactionId,
        state_id: StateHandleId,
        *,
        accepted_tokens: Slot[int] = EMPTY_SLOT,
    ) -> StateTransactionOp:
        cur = self.current(state_id)
        active = self._open_tx.get(state_id)
        if active is None or active[0] != transaction_id:
            raise ModelingError(f"ssa_state_tx_unpaired_rollback:{transaction_id.value}:{state_id.value}")
        checkpoint = active[1]
        op = StateTransactionOp(
            transaction_id=transaction_id,
            action="rollback",
            state_id=cur.state_id,
            plane=cur.plane,
            checkpoint_version=checkpoint,
            active_version=cur.version,
            replica=cur.replica,
            accepted_tokens=accepted_tokens,
        )
        del self._open_tx[state_id]
        self._closed_tx.add((transaction_id, state_id))
        self._live[state_id] = StateVersionRef(
            state_id=cur.state_id,
            plane=cur.plane,
            version=checkpoint,
            native_layer_id=cur.native_layer_id,
            replica=cur.replica,
        )
        return op


__all__ = ("SsaStateTracker",)
