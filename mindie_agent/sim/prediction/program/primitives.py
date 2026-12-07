# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent kernel measurements consumed by the public predictor.

[Role] Store repeated, implementation-matched primitive observations.
[Invariants] Keys contain execution geometry, never model/request/cell names.
  Held-out observations are readable evidence but cannot price a prediction.
  A missing measurement remains a miss; a neighbouring cell is not substituted.
[Timeouts & Locks] SQLite WAL and a five-second busy timeout on writable open.
  Queries are indexed and bounded; the reader does not load the database.
[Side-Effect Policy] Writable stores can create or edit files. The ``:memory:``
  entry point owns a temporary WAL database and removes it on close.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import statistics
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType

from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.sim.schema.json_wire import PlainJsonValue


@dataclass(frozen=True)
class PrimitiveKey:
    """The complete declared condition of one executable kernel."""

    document: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, PlainJsonValue]) -> PrimitiveKey:
        required = {"hardware", "implementation", "kernel", "dtype", "shape", "scope"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"primitive_identity_missing:{','.join(sorted(missing))}")
        return cls(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.document.encode()).hexdigest()


@dataclass(frozen=True)
class PrimitiveTiming:
    duration_ms: float
    trials: int
    minimum_ms: float
    maximum_ms: float
    sources: tuple[str, ...]

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "duration_ms": self.duration_ms,
            "trials": self.trials,
            "minimum_ms": self.minimum_ms,
            "maximum_ms": self.maximum_ms,
            "sources": list(self.sources),
            "estimator": "median_of_trial_medians",
            "basis": "independent_primitive",
        }


class PrimitiveStore:
    """A small exact-condition store; context management owns its connection."""

    def __init__(self, path: str | Path, *, writable: bool = False) -> None:
        ephemeral = str(path) == ":memory:"
        self.writable = writable or ephemeral
        self._cache: OrderedDict[str, PrimitiveTiming | None] = OrderedDict()
        with ExitStack() as resources:
            db_path = Path(path).expanduser()
            if ephemeral:
                directory = resources.enter_context(TemporaryDirectory(prefix="mindie-primitive-"))
                db_path = Path(directory) / "primitives.sqlite"
            connection = open_database(db_path, policy=SqlitePolicy(readonly=not self.writable))
            if connection is None:
                raise sqlite3.OperationalError(f"primitive_store_missing:{db_path}")
            resources.callback(connection.close)
            self.connection = connection
            self.connection.row_factory = sqlite3.Row
            self._initialize()
            self._resources = resources.pop_all()

    def _initialize(self) -> None:
        if self.writable:
            mode: tuple[str] | None = self.connection.execute("PRAGMA journal_mode").fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                raise sqlite3.OperationalError(f"primitive_store_wal_required:{mode[0] if mode is not None else None}")
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS primitive_samples (
                    condition TEXT NOT NULL,
                    identity TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    repeat_index INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    source TEXT NOT NULL,
                    split TEXT NOT NULL,
                    PRIMARY KEY (condition, run_id, repeat_index, split)
                )
            """)
        else:
            # Validate the public store contract once, before any simulation.
            self.connection.execute("SELECT condition FROM primitive_samples LIMIT 0")

    def __enter__(self) -> PrimitiveStore:
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        self._resources.close()

    def record(
        self, key: PrimitiveKey, *, duration_ms: float, run_id: str,
        repeat_index: int, source: str, split: str = "train",
    ) -> None:
        if not self.writable:
            raise ValueError("primitive_store_read_only")
        if not math.isfinite(duration_ms) or duration_ms <= 0:
            raise ValueError("primitive_duration_must_be_positive")
        if not run_id or not source:
            raise ValueError("primitive_measurement_requires_run_and_source")
        if split not in {"train", "heldout"}:
            raise ValueError("primitive_split_invalid")
        values = (
            key.digest, key.document, run_id, repeat_index,
            float(duration_ms), source, split,
        )
        existing: tuple[str, str, str, int, float, str, str] | None = self.connection.execute(
            "SELECT * FROM primitive_samples "
            "WHERE condition=? AND run_id=? AND repeat_index=? AND split=?",
            (key.digest, run_id, repeat_index, split),
        ).fetchone()
        if existing is not None and tuple(existing) != values:
            raise ValueError("primitive_repeat_conflicts_with_recorded_measurement")
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO primitive_samples VALUES (?,?,?,?,?,?,?)", values,
            )
        self._cache.pop(key.digest, None)

    def lookup(self, key: PrimitiveKey) -> PrimitiveTiming | None:
        digest = key.digest
        if digest in self._cache:
            self._cache.move_to_end(digest)
            return self._cache[digest]
        # LIMIT applies to observations at one condition, not the whole store.
        # Excessive repeats are a data issue, not a reason to silently truncate.
        rows: list[sqlite3.Row] = self.connection.execute(
            "SELECT run_id,duration_ms,source FROM primitive_samples "
            "WHERE condition=? AND split='train' ORDER BY run_id,repeat_index LIMIT 10001",
            (digest,),
        ).fetchall()
        if len(rows) > 10000:
            raise ValueError(f"primitive_condition_repeat_limit:{digest}")
        grouped: dict[str, list[float]] = {}
        for row in rows:
            run_id: str = row["run_id"]
            duration_ms: float = row["duration_ms"]
            grouped.setdefault(run_id, []).append(float(duration_ms))
        medians = [statistics.median(values) for values in grouped.values()]

        def sources() -> Iterator[str]:
            for row in rows:
                source: str = row["source"]
                yield str(source)

        result = None if not medians else PrimitiveTiming(
            duration_ms=statistics.median(medians),
            trials=len(medians), minimum_ms=min(medians), maximum_ms=max(medians),
            sources=tuple(sorted(set(sources()))),
        )
        self._cache[digest] = result
        if len(self._cache) > 1024:
            self._cache.popitem(last=False)
        return result

    def inventory(self) -> dict[str, dict[str, int]]:
        rows: Iterator[tuple[str, int, int]] = iter(self.connection.execute(
            "SELECT split,COUNT(*),COUNT(DISTINCT condition) "
            "FROM primitive_samples GROUP BY split",
        ))
        return {
            split: {"repeats": repeats, "conditions": conditions}
            for split, repeats, conditions in rows
        }
