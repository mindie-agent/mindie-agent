# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime-owned state contracts and the seeded restart wire format."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import ClassVar

from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.schema.json_wire import encode_json, parse_json

from ..runtime.state_ledger import (
    _DEFAULT_STATE_VERSION_LIMIT as _DEFAULT_STATE_VERSION_LIMIT,
)
from ..runtime.state_ledger import (
    _STATE_ACTIONS_WRITE as _STATE_ACTIONS_WRITE,
)
from ..runtime.state_ledger import (
    FragmentContractError as FragmentContractError,
)
from ..runtime.state_ledger import (
    StateLedger as StateLedger,
)
from ..runtime.state_ledger import (
    UnsupportedFragmentSemantics as UnsupportedFragmentSemantics,
)
from ..runtime.state_ledger import (
    _nonnegative_int as _nonnegative_int,
)
from ..runtime.state_ledger import (
    _version as _version,
)


def _restart_digest(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class RestartCheckpoint:
    """Replay cut for an exact seed and the complete ordered input journal."""

    seed_id: str
    random_seed: int
    random_state: str
    initial: str
    frontier: str
    journal: tuple[str, ...]
    checksum: str

    _SCHEMA: ClassVar[str] = "mindie-sim.scheduler-restart/1"

    def _payload(self) -> list[JsonValue]:
        rows: list[JsonValue] = list(self.journal)
        return [self._SCHEMA, self.seed_id, self.random_seed, self.random_state, self.initial, self.frontier, rows]

    @classmethod
    def seal(
        cls, seed_id: str, random_seed: int, random_state: str,
        initial: str, frontier: str, journal: tuple[str, ...],
    ) -> RestartCheckpoint:
        rows: list[JsonValue] = list(journal)
        payload: list[JsonValue] = [cls._SCHEMA, seed_id, random_seed, random_state, initial, frontier, rows]
        checksum = _restart_digest(encode_json(payload))
        return cls(seed_id, random_seed, random_state, initial, frontier, journal, checksum)

    def validate(self) -> None:
        if self.checksum != _restart_digest(encode_json(self._payload())):
            raise FragmentContractError("scheduler_restart_checksum_mismatch")

    def to_json(self) -> str:
        self.validate()
        return encode_json([*self._payload(), self.checksum])

    @classmethod
    def from_json(cls, data: str) -> RestartCheckpoint:
        payload = parse_json(data)
        match payload:
            case [
                cls._SCHEMA, str(seed), int(random_seed), str(random_state), str(initial),
                str(frontier), list(raw), str(checksum),
            ]:
                if isinstance(random_seed, bool) or not all(isinstance(row, str) for row in raw):
                    raise FragmentContractError("scheduler_restart_schema_invalid")
                result = cls(seed, random_seed, random_state, initial, frontier,
                             tuple(row for row in raw if isinstance(row, str)), checksum)
                result.validate()
                return result
            case _:
                raise FragmentContractError("scheduler_restart_schema_invalid")


def _ledger_restart_state(ledger: StateLedger) -> str:
    """Include equal-tick arbitration and read ancestry in the cut witness."""
    return repr((
        ledger.snapshot(), ledger.version_limit, ledger._commit_counter,
        ledger._causal_time, ledger._commit_base, ledger._pending,
        tuple((key, tuple(sorted(versions))) for key, versions in ledger._committed_at_t.items()),
        tuple((key, tuple(sorted(tokens))) for key, tokens in ledger._event_commits.items()),
        tuple((key, tuple(sorted(tokens))) for key, tokens in ledger._read_ancestors.items()),
        ledger._event_preds,
    ))
