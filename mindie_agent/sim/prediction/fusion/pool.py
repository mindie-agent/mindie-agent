# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Private recipe-book overlays and real shared-pool prefetch programs.

[Role] Clone a ``ExecutionPrograms`` so a trial owns its registry, register one
  occurrence-scoped recipe, and run the prefetch/release pair that acquires the
  declared L1 pool at copy start and frees it only after both the producer copy
  and the consumer have retired.
[Invariants] A rejected trial can never mutate the baseline or an accepted
  book. Pool grants are real ``Engine`` allocations with declared units; a
  reservation is held from prefetch start until both the producer copy and the
  consumer retire. Each running engine owns a lease keyed by (occurrence id,
  invocation token, physical pool scope, replica, stage), so interleaved DP/PP
  replicas and overlapping same-scope invocations acquire and release their own
  exact per-unit grants; a release never pops another invocation's handle.
  Every acquisition mints a fresh monotonic generation id, even for an explicit
  caller ``lease_token``.  A live key stays reserved while its free is merely
  scheduled; the key is retired only when the Engine free task actually
  executes.  Copy handles and the token label's first binding are persistent
  capabilities, so a stale or double handle release is a harmless no-op and can
  never free a newer generation.  An explicit or registered copy-event handle
  always outranks a reusable token alias; a token-only release consumes that
  label's oldest unclaimed live generation. A new acquisition is rejected
  while that token has an unclaimed live generation; failed release submission
  restores the original generation's place in that queue.
[Timeouts & Locks] Finite event/program construction; no I/O, clocks or locks.
[Side-Effect Policy] Pure book construction plus Engine submissions supplied by
  the caller's recipe context.
"""
from __future__ import annotations

import re
import weakref
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeVar, runtime_checkable

from mindie_agent.sim.prediction.engine import Allocation, Engine, Event
from mindie_agent.sim.prediction.execution.leaf_replay import LeafReplayPrograms
from mindie_agent.sim.prediction.execution.weight_prefetch import PREFETCH_TASK_PRIORITY
from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms, RecipeBinding
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime

ReplayProgramBook: TypeAlias = ExecutionPrograms | LeafReplayPrograms
_Book = TypeVar("_Book", bound=ReplayProgramBook)
_PoolInput = TypeVar("_PoolInput")


def clone_book(book: _Book) -> _Book:
    """A private overlay: dictionaries/frozensets are copied, recipes are shared."""
    if isinstance(book, LeafReplayPrograms):
        replay = copy(book)
        replay.programs = clone_book(book.program_book)
        return replay
    clone = copy(book)
    clone.recipes = dict(book.recipes)
    clone.families = dict(book.families)
    clone.programs = dict(book.programs)
    clone._explicit_recipes = frozenset(book._explicit_recipes)
    clone._caller_recipes = frozenset(book._caller_recipes)
    clone._caller_programs = frozenset(book._caller_programs)
    clone._explicit_families = frozenset(book._explicit_families)
    clone._select_id_cache = {}
    clone._expand_id_cache = {}
    clone._prev_expand = None
    return clone


def register_recipe(book: _Book, recipe_id: str, recipe: RecipeBinding) -> _Book:
    """Return a clone with one recipe registered; never edit the input book."""
    clone = clone_book(book)
    programs = clone.program_book if isinstance(clone, LeafReplayPrograms) else clone
    programs.recipes[recipe_id] = recipe
    programs._explicit_recipes = programs._explicit_recipes | {recipe_id}
    programs._caller_recipes = programs._caller_recipes | {recipe_id}
    return clone


_POOL_SCOPE = re.compile(r"(?:^|@)r(?P<replica>\d+):s(?P<stage>\d+)$")
_RUNTIME_PREFIX = re.compile(r"^r(?P<replica>\d+):i(?P<iteration>\d+):")
_RELEASE_SUFFIX = ":release"
_CANONICAL_COPY_PREFIX = "prefetch_W_"
_CANONICAL_RELEASE_PREFIX = "release_W_"


_LeaseIdentity = tuple[str, int | None, int | None, int | None]
_LeaseKey = tuple[str, str, str, int | None, int | None, int | None]


def lease_identity(scope: str, name: str = "") -> _LeaseIdentity:
    """Exact physical lease identity: pool scope + replica/stage + iteration.

    Canonical programs run several replicas/stages on one shared ``Engine``;
    the per-(replica, stage) pool namespace alone already distinguishes their
    buffer accounting, but a repeated iteration of one replica must not
    overwrite an earlier grant either.  Both the copy and the release task
    names carry the same ``rN:iM:`` submission prefix, so that prefix is part
    of the identity when present.
    """
    text = str(scope or "")
    match = _POOL_SCOPE.search(text)
    replica = int(match.group("replica")) if match is not None else None
    stage = int(match.group("stage")) if match is not None else None
    runtime = _RUNTIME_PREFIX.match(str(name or ""))
    iteration = int(runtime.group("iteration")) if runtime is not None else None
    return (text, replica, stage, iteration)


def _without_runtime_prefix(name: str) -> str:
    return _RUNTIME_PREFIX.sub("", str(name or ""), count=1)


def invocation_token(name: str = "") -> str:
    """Verbatim caller invocation key shared by one copy task and its release.

    Only the execution-scoped ``rN:iM:`` prefix and the canonical
    ``prefetch_W_`` label are structural; every caller-supplied suffix is part
    of the invocation name and is never stripped.  ``trial`` and
    ``trial:copy`` therefore remain two different leases.
    """
    text = _without_runtime_prefix(name)
    if text.startswith(_CANONICAL_COPY_PREFIX):
        text = text[len(_CANONICAL_COPY_PREFIX):]
    elif text.startswith(_CANONICAL_RELEASE_PREFIX):
        text = text[len(_CANONICAL_RELEASE_PREFIX):]
    return text or "lease"


def release_invocation_token(name: str = "") -> str:
    """Target invocation key for a release name.

    Exactly one trailing ``:release`` role suffix is removed (never a repeated
    suffix chain), so ``trial:release`` maps to ``trial`` and
    ``trial:copy:release`` maps to ``trial:copy``: an exact bijection.  The
    canonical ``release_W_<op>`` label maps to the same ``<op>`` key its
    ``prefetch_W_<op>`` copy used.
    """
    text = _without_runtime_prefix(name)
    if text.endswith(_RELEASE_SUFFIX):
        text = text[:-len(_RELEASE_SUFFIX)]
    if text.startswith(_CANONICAL_RELEASE_PREFIX):
        text = text[len(_CANONICAL_RELEASE_PREFIX):]
    elif text.startswith(_CANONICAL_COPY_PREFIX):
        text = text[len(_CANONICAL_COPY_PREFIX):]
    return text or "lease"


@runtime_checkable
class _EventHandle(Protocol):
    @property
    def sequence(self) -> int | str | None: ...


def _handle_sequence(handle: _EventHandle | None) -> int | str | None:
    match handle:
        case _EventHandle(sequence=sequence):
            return sequence
    return None


@dataclass
class _Grant:
    """One generation-scoped pool capability and its true lifetime."""
    grant_id: str
    key: _LeaseKey
    allocation: Allocation
    release_scheduled: bool = False
    retired: bool = False
    token: str | None = None


class _Grants:
    """One engine's live keys plus persistent capability history.

    ``active_by_key`` contains only grants whose Engine allocation is still
    live.  ``by_id`` and ``capabilities`` are never pruned: a stale copy handle
    (or the token label's first binding) keeps its original generation and
    becomes a no-op instead of falling back to a newer textual-key lease.
    ``token_live`` orders each reusable token label's unclaimed live
    generations so a token-only release has one deterministic target.
    """

    __slots__ = ("active_by_key", "by_id", "capabilities", "copy_handles",
                 "token_live")

    def __init__(self) -> None:
        self.active_by_key: dict[_LeaseKey, _Grant] = {}
        self.by_id: dict[str, _Grant] = {}
        self.capabilities: dict[tuple[str, str | int], str] = {}
        # Every copy event sequence is recorded, even a zero-byte copy that
        # acquired no grant, so a release cannot mistake it for a plain wait
        # dependency and fall back to a textual key.
        self.copy_handles: set[int] = set()
        self.token_live: dict[str, list[str]] = {}


class PoolHolder:
    """Per-Engine lease registry shared by one copy/release recipe pair.

    Recipes are shared between cloned books and may run in several concurrent
    ``Engine`` evaluations.  Allocation state therefore cannot live in one
    mutable slot: every engine owns its own leases keyed by this holder's
    occurrence-scoped lease id, the exact ``(replica, stage, iteration)``
    physical submission identity, and the caller's verbatim invocation name.
    Each acquire mints a strictly monotonic generation id and binds it to the
    returned copy event, so a release can free exactly the grant it was given
    even when several invocations overlap.  A live key is never a list: a
    second overlapping acquire under the same key is rejected before
    submission, including while its free is scheduled but not yet executed.  A
    key may be reused only after the Engine free task has actually retired its
    grant.  Weak keys make a destroyed engine's lease unreachable even if it
    never reached release.
    """

    def __init__(self, lease_id: str = "lease") -> None:
        self.lease_id = str(lease_id)
        self._leases: weakref.WeakKeyDictionary[ProgramRuntime, _Grants] = weakref.WeakKeyDictionary()
        self.generation = 0

    def _bucket(self, engine: ProgramRuntime) -> _Grants:
        grants = self._leases.get(engine)
        if grants is None:
            grants = _Grants()
            self._leases[engine] = grants
        return grants

    @staticmethod
    def _key_text(key: _LeaseKey) -> str:
        return ":".join(str(part) for part in key)

    def allocate(self, engine: ProgramRuntime, allocation: Allocation, *,
                 scope: str = "", name: str = "",
                 token: str | None = None) -> str:
        """Register one live grant; reject an overlapping live key outright."""
        invocation = invocation_token(name) if token is None else str(token)
        key = (self.lease_id, invocation, *lease_identity(scope, name))
        grants = self._bucket(engine)
        if key in grants.active_by_key:
            # Whether the release is pending or not, the Engine allocation is
            # still live until the free task executes at ``t_free``.
            raise ValueError("pool_lease_key_already_live:" + self._key_text(key))
        if token is not None and self._token_grants(grants, str(token)):
            # A mutable caller alias cannot identify two concurrently live
            # generations: a later token-only release would be ambiguous.
            raise ValueError("pool_lease_token_already_live:" + str(token))
        # A caller token is a capability alias, never the generation identity.
        # Every acquisition, including one that reuses a token, mints a fresh
        # strictly monotonic id; the handle remains the exact capability.
        self.generation += 1
        grant_id = f"grant:{self.generation}"
        grant = _Grant(grant_id, key, allocation,
                       token=str(token) if token is not None else None)
        grants.active_by_key[key] = grant
        grants.by_id[grant_id] = grant
        if token is not None:
            # The token alias is a caller label, never the mutable target of a
            # release: it keeps the first generation it ever named, while the
            # ordered ``token_live`` queue tracks later unclaimed generations.
            grants.capabilities.setdefault(("token", str(token)), grant_id)
            grants.token_live.setdefault(str(token), []).append(grant_id)
        return grant_id

    @staticmethod
    def _token_grants(grants: _Grants, token: str) -> tuple[str, ...]:
        """Unclaimed, still-live generations of one token, oldest first."""
        live = []
        for grant_id in grants.token_live.get(token, ()):
            grant = grants.by_id.get(grant_id)
            if grant is None or grant.retired or grant.release_scheduled:
                continue
            if grants.active_by_key.get(grant.key) is not grant:
                continue
            live.append(grant_id)
        return tuple(live)

    @staticmethod
    def _forget_token(grants: _Grants, grant: _Grant) -> None:
        """Retire one generation from its token's unclaimed FIFO."""
        if grant.token is None:
            return
        remaining = [grant_id for grant_id
                     in grants.token_live.get(grant.token, ())
                     if grant_id != grant.grant_id]
        if remaining:
            grants.token_live[grant.token] = remaining
        else:
            grants.token_live.pop(grant.token, None)

    def bind_handle(self, engine: ProgramRuntime, event: _EventHandle | None, grant: str | None) -> None:
        """Mark the actual copy event as a persistent capability handle."""
        sequence = _handle_sequence(event)
        if sequence is None:
            return
        grants = self._bucket(engine)
        grants.copy_handles.add(int(sequence))
        if grant is None:
            return
        # Persistent capability history: retirement never erases this binding.
        grants.capabilities[("handle", int(sequence))] = str(grant)

    @staticmethod
    def _known_copy_handle(grants: _Grants, handle: _EventHandle | None) -> bool:
        sequence = _handle_sequence(handle)
        return sequence is not None and int(sequence) in grants.copy_handles

    def claim_release(self, engine: ProgramRuntime, *, scope: str = "",
                      name: str = "", token: str | None = None,
                      handle: _EventHandle | None = None, strict_handle: bool = False
                      ) -> _Grant | None:
        """Reserve the exact grant named by capability, handle or release key.

        Resolution precedence is immutable capability first: an explicitly
        supplied ``copy_handle`` (even an unknown one) or a registered copy
        event selects exactly that generation, and a retired handle is a no-op
        that can never fall through to a newer mutable token alias.  A pure
        token-only release consumes that token's oldest unclaimed live
        generation.  A textual-key-only release may claim the currently active
        grant once; a second free is a no-op even if a newer generation later
        reuses the key.
        """
        grants = self._bucket(engine)
        grant: _Grant | None = None
        explicit_handle = handle is not None and (
            strict_handle or self._known_copy_handle(grants, handle))
        if explicit_handle:
            sequence = _handle_sequence(handle)
            if sequence is not None:
                grant_id = grants.capabilities.get(("handle", int(sequence)))
                if grant_id is not None:
                    grant = grants.by_id.get(grant_id)
        elif token is not None:
            token_ids = self._token_grants(grants, str(token))
            if token_ids:
                grant = grants.by_id.get(token_ids[0])
        else:
            invocation = release_invocation_token(name)
            key = (self.lease_id, invocation, *lease_identity(scope, name))
            grant = grants.active_by_key.get(key)
        if grant is None or grant.retired or grant.release_scheduled:
            return None
        if grants.active_by_key.get(grant.key) is not grant:
            return None
        grant.release_scheduled = True
        # The claimed generation is no longer available to a later token-only
        # release; the persistent ``by_id``/``capabilities`` history remains.
        self._forget_token(grants, grant)
        return grant

    def rollback_release(self, engine: ProgramRuntime, grant: _Grant) -> None:
        """Restore one uncommitted claim to its monotonic token FIFO position."""
        grants = self._bucket(engine)
        if grants.by_id.get(grant.grant_id) is not grant:
            return
        grant.release_scheduled = False
        if (grant.token is None or grant.retired
                or grants.active_by_key.get(grant.key) is not grant):
            return
        queue = grants.token_live.setdefault(grant.token, [])
        if grant.grant_id in queue:
            return
        generation = int(grant.grant_id.split(":")[1])
        for index, grant_id in enumerate(queue):
            if int(grant_id.split(":")[1]) > generation:
                queue.insert(index, grant.grant_id)
                break
        else:
            queue.append(grant.grant_id)

    def finish_release(self, engine: ProgramRuntime, grant_id: str) -> None:
        """Retire a grant only when its Engine free task actually executed."""
        grants = self._bucket(engine)
        grant = grants.by_id.get(str(grant_id))
        if grant is None:
            return
        if grants.active_by_key.get(grant.key) is grant:
            grants.active_by_key.pop(grant.key, None)
        grant.retired = True
        self._forget_token(grants, grant)

    def retire(self, engine: ProgramRuntime, allocation: Allocation) -> bool:
        """Remove exactly one handle (failed-submit rollback), never a peer's."""
        grants = self._bucket(engine)
        for key, grant in list(grants.active_by_key.items()):
            if grant.allocation is allocation:
                grants.active_by_key.pop(key, None)
                grant.retired = True
                self._forget_token(grants, grant)
                return True
        return False


def pool_units(units: int) -> tuple[int, ...]:
    return tuple(range(max(1, int(units))))


@runtime_checkable
class _PoolUnitsContext(Protocol):
    @property
    def pool_units(self) -> Mapping[str, int]: ...


def units_for_pool(context: _PoolInput, pool: str = "l1") -> int:
    match context:
        case _PoolUnitsContext(pool_units=units):
            by_pool = dict(units or {})
        case _:
            by_pool = {}
    declared = int(by_pool.get(pool, 1) or 1)
    return max(1, declared)


class PrefetchPoolProgram:
    """Copy work plus a real L1 grant acquired at task start."""

    def __init__(self, holder: PoolHolder, amount: float, units: int,
                 *, caps: Mapping[str, float] | None = None, priority: int = PREFETCH_TASK_PRIORITY,
                 work_resource: str | Sequence[str] | Mapping[str, float] = "hbm",
                 pool_name: str = "l1",
                 lease_token: str | None = None,
                 unit_ids: Sequence[int] | None = None) -> None:
        self.holder = holder
        self.amount = float(amount)
        if unit_ids:
            self._unit_ids = tuple({int(u): None for u in unit_ids})
            self.units = max(1, len(self._unit_ids))
        else:
            self.units = max(1, int(units))
            self._unit_ids = pool_units(self.units)
        self._caps = tuple((str(key), float(val)) for key, val in (caps or {}).items())
        self.caps = dict(self._caps)
        self.priority = int(priority)
        if isinstance(work_resource, Mapping):
            self._work_items = tuple(
                (str(res), float(val))
                for res, val in work_resource.items()
                if float(val) > 0.0
            )
            self.work_resource = self._work_items[0][0] if self._work_items else "hbm"
        elif isinstance(work_resource, (tuple, list, set, frozenset)):
            names = tuple({str(res): None for res in work_resource if str(res)})
            self._work_items = (
                tuple((res, self.amount) for res in names) if self.amount > 0.0 else ()
            )
            self.work_resource = names[0] if names else "hbm"
        else:
            self.work_resource = str(work_resource)
            self._work_items = ((self.work_resource, self.amount),) if self.amount > 0.0 else ()
        self.pool_name = str(pool_name)
        self.lease_token = lease_token

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if str(name).endswith(_RELEASE_SUFFIX):
            # The copy and release namespaces are disjoint: a copy named
            # ``x:release`` could not be paired unambiguously with ``x``.
            raise ValueError(f"prefetch_invocation_name_reserved:{name}")
        per_unit = (self.amount / self.units) if self.amount > 0 else 0.0
        allocation = (Allocation(f"{name}:pool", self.pool_name, per_unit,
                                 self._unit_ids)
                      if per_unit > 0 else None)
        grant = None
        if allocation is not None:
            grant = self.holder.allocate(
                engine, allocation, scope=self.pool_name, name=name,
                token=self.lease_token)
        copy_work = {res: amt for res, amt in self._work_items if amt > 0.0}
        copy_caps = dict(self._caps)
        committed = False
        try:
            event = engine.submit(
                name + ":copy",
                copy_work,
                after=(ready,), caps=copy_caps, priority=self.priority,
                owner=owner,
                acquire=(allocation,) if allocation is not None else ())
            committed = True
        finally:
            if not committed and allocation is not None:
                self.holder.retire(engine, allocation)
        # Mark every copy event, including a zero-byte copy that acquired no
        # grant, so its handle is an unambiguous capability.
        self.holder.bind_handle(engine, event, grant)
        return event


class ReleasePoolProgram:
    """Zero-work free of the exact grant acquired by the matching copy program."""

    def __init__(self, holder: PoolHolder, scope: str = "l1",
                 lease_token: str | None = None) -> None:
        self.holder = holder
        self.scope = str(scope)
        self.lease_token = lease_token

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "",
              copy_handle: _EventHandle | None = None) -> Event:
        handle = ready if copy_handle is None else copy_handle
        grant = self.holder.claim_release(
            engine, scope=self.scope, name=name, token=self.lease_token,
            handle=handle, strict_handle=copy_handle is not None)
        if grant is None:
            # Unknown, retired or already-scheduled capability: never touch a
            # newer textual-key generation.
            return engine.submit(name + ":noop", after=(ready,), owner=owner)
        committed = False
        try:
            event = engine.submit(name + ":free", after=(ready,),
                                  free=(grant.allocation,), owner=owner)
            committed = True
        finally:
            if not committed:
                self.holder.rollback_release(engine, grant)
        # The live key remains reserved until the Engine free task actually
        # executes at ``t_free`` and the pool bytes are returned.
        def finish(_event: Event) -> None:
            self.holder.finish_release(engine, grant.grant_id)

        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        engine.on_complete(event, finish)
        return event


_PoolTraceValue = str | int | float | tuple[int, ...] | list[int]


def _trace_float(value: _PoolTraceValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not {type(value).__name__!r}")


def _trace_units(value: _PoolTraceValue) -> int:
    if isinstance(value, (tuple, list, str)):
        return len(value)
    raise TypeError(f"{type(value).__name__!r} object is not iterable")


def l1_peak_holders(trace: Iterable[Mapping[str, _PoolTraceValue]] | None,
                    start: float, end: float) -> int:
    """Peak live L1 bytes in ``[start, end]`` from real Engine grant/release events."""
    if not trace:
        return 0
    events = sorted(
        (_trace_float(row.get("time", 0.0)), row.get("action"), int(_trace_float(row.get("size", 0))),
         _trace_units(row.get("units") or ()))
        for row in trace if str(row.get("pool", "")).startswith("l1"))
    live = 0
    peak = 0
    for time, action, size, units in events:
        if time > end + 1e-12:
            break
        delta = size * units
        if action == "acquire":
            live += delta
        elif action == "release":
            live = max(0, live - delta)
        if time >= start - 1e-12:
            peak = max(peak, live)
    return int(peak)


@dataclass
class PoolLedger:
    """Residency intervals of prefetched tiles: start -> consumer completion."""
    intervals: list[tuple[float, float, int]] = field(default_factory=list)

    def add(self, start: float, end: float, amount: int) -> None:
        if amount > 0 and end >= start:
            self.intervals.append((float(start), float(max(start, end)), int(amount)))

    @property
    def reserved(self) -> int:
        return sum(amount for _, _, amount in self.intervals)

    def peak(self) -> int:
        events: list[tuple[float, int, int]] = []
        for start, end, amount in self.intervals:
            events.append((start, 0, amount))
            events.append((max(start, end), 1, amount))
        live = peak = 0
        for _time, kind, amount in sorted(events):
            live += amount if kind == 0 else -amount
            peak = max(peak, live)
        return peak
