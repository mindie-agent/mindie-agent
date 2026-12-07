# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Selected allocations and shared cache-page holders.

[Role] Bind selected allocation plans and effects and retain shared pages.
[Invariants] The physical backing and its generation remain associated with each
  live holder. Releasing one holder preserves the other owners.
[Timeouts & Locks] Bounded by selected allocations and live shared pages. No locks or I/O.
[Side-Effect Policy] Updates selected and shared holders and records release events.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.cache_pages import Allocation, AllocationPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.operators import AllocationEffect

from ..runtime.contracts import Event, LocalBoundaryToken
from .contracts import _union_bytes
from .residency import (
    _EffectBinding,
    _GrantBinding,
    _GrantEvent,
    _HbmUsage,
    _HoldEvent,
    _HostUsage,
    _MemoryState,
    _OnchipEffect,
    _SharedKey,
    _SharedRecord,
)

if TYPE_CHECKING:
    from ..evaluation import Report, ReportValue


class _EffectActionLike(Protocol):
    @property
    def action(self) -> str: ...


class _EffectSizeLike(Protocol):
    @property
    def size(self) -> float: ...


def _shared_report_sort_key(item: tuple[_SharedKey, _SharedRecord]) -> tuple[int, str, int, _SharedKey]:
    key, _ = item
    return key[0], key[1], len(key), key


def _shared_report(record: _SharedRecord) -> Report:
    return {
        "stages": record["stages"], "version": record["version"], "refs": record["refs"],
        "owners": record["owners"], "storage": record["storage"], "rank": record["rank"],
        "tier": record["tier"], "charged": record["charged"],
    }


def _event_report(event: _GrantEvent) -> ReportValue:
    if event is None or isinstance(event, (str, int, float)):
        return event
    if not isinstance(event, (Event, LocalBoundaryToken)):
        return repr(event)
    return event.sequence


def _onchip_report(binding: _OnchipEffect) -> Report:
    return {
        "pool": binding["pool"], "size": binding["size"], "units": binding["units"],
        "rank": binding["rank"], "lifetime": binding["lifetime"], "owner": binding["owner"],
        "storage": binding["storage"], "ranges": binding["ranges"], "generation": binding["generation"],
        "event": _event_report(binding["event"]),
    }


_ONCHIP_POOL_ALIASES = {
    "fixpipe_buffer": "fb",
    "fixpipe": "fb",
}


class _MemorySelectionsMixin(_MemoryState, Protocol):
    onchip_effects: dict[tuple[int, int, str], _OnchipEffect]
    selected_physical: dict[tuple[int, int, str], float]

    def _install_selected(
        self, replica: int, stage: int, items: dict[str, Allocation], *,
        staged_released: set[tuple[int, int, str]] | None = None,
    ) -> bool:
        plan = AllocationPlan(tuple(items.values()))
        # Resolve once to preserve alias-cycle/pool-overcommit validation; the
        # unified physical refs below decide the actual byte union.
        plan.resolve()
        refs = self._selected_refs(replica, stage, items)
        old_names = set(self.selected_items.get((replica, stage), {}))
        drop = {(replica, "selected", stage, name) for name in old_names}
        extra = [
            ((replica, "selected", stage, name), (ref,))
            for name, ref in refs.items()
        ]
        hbm, host = self._state_usage(
            extra_holders=extra, drop_holders=drop)
        if not self._usage_budget_ok(hbm, host):
            return False
        for name in old_names - set(refs):
            self._set_ref((replica, "selected", stage, name), ())
        for name, ref in refs.items():
            self._set_ref((replica, "selected", stage, name), (ref,))
        self.selected_items[(replica, stage)] = dict(items)
        self.selected_plans[(replica, stage)] = plan
        self.selected_physical = {
            key: value for key, value in self.selected_physical.items()
            if not (key[0] == replica and key[1] == stage)
        }
        for ref in refs.values():
            self.selected_physical[(replica, stage, ref.physical_key)] = (
                _union_bytes(ref.ranges))
        if staged_released is not None:
            self.selected_released = set(staged_released)
        self._sync_usage()
        self.budget_version += 1
        for released_key in list(self.selected_released):
            if (released_key[0] == replica and released_key[1] == stage
                    and released_key[2] not in items):
                self.selected_released.discard(released_key)
        return True

    def attach_allocation_plan(
        self, plan: AllocationPlan, *, replica: int = 0, stage: int = 0,
        replace: bool = False,
    ) -> bool:
        """Attach/replace a selected implementation's alias/pool allocations.

        ``replace=False`` is an incremental acquire: existing live acquisitions
        remain and duplicate names are rejected.  ``replace=True`` treats the
        supplied plan as a complete replacement and commits only its peak
        difference.  All checks precede the single commit.
        """
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp or not 0 <= stage < p.pp:
            raise ValueError("memory_selected_plan_index_out_of_range")
        incoming = {item.name: item for item in plan.allocations}
        if len(incoming) != len(plan.allocations):
            return False
        if replace:
            items = incoming
        else:
            items = dict(self.selected_items.get((replica, stage), {}))
            for name, item in incoming.items():
                if name in items:
                    return False
                items[name] = item
        if not self._install_selected(replica, stage, items):
            return False
        discard_names = items if replace else incoming
        for name in discard_names:
            self.selected_released.discard((replica, stage, name))
        return True

    @staticmethod
    def _binding_report(binding: _GrantBinding) -> Report:
        return {
            "owner": binding["owner"], "storage": binding["storage"], "tier": binding["tier"],
            "rank": binding["rank"], "stage": binding["stage"], "generation": binding["generation"],
            "ranges": binding["ranges"], "event": _event_report(binding["event"]),
            "host_bytes": binding["host_bytes"], "physical_key": binding["physical_key"],
        }

    @staticmethod
    def _canonical_onchip_pool(pool: str) -> str:
        norm = str(pool).strip().lower()
        return _ONCHIP_POOL_ALIASES.get(norm, norm)

    @staticmethod
    def _effect_is_onchip(effect: AllocationEffect) -> bool:
        pool = str(effect.pool).strip().lower()
        return pool in {"l0a", "l0b", "l0c", "l1", "l2", "ub", "fb",
                        "fixpipe", "fixpipe_buffer", "smp", "aic", "aiv",
                        "onchip", "local"}

    def _onchip_budget_ok(
        self, replica: int, stage: int, staged_onchip: Mapping[tuple[int, int, str], _OnchipEffect],
    ) -> bool:
        """Check staged on-chip effects against every declared die & engine pool cap."""
        dies = self._stage_dies(replica, stage)
        stage_entries = [
            rec for (rep, st, _name), rec in staged_onchip.items()
            if rep == replica and st == stage
        ]
        if not stage_entries:
            return True
        engine_pools = (
            self.runtime_state.value.pools
            if self.runtime_state.present else None
        )
        engine_pool_units = (
            self.runtime_state.value.pool_units
            if self.runtime_state.present else None
        )
        engine_caps: dict[str, float] = {}
        engine_units: dict[str, int] = {}
        if isinstance(engine_pools, dict):
            for k, val in engine_pools.items():
                norm_k = self._canonical_onchip_pool(k)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    cap_v = float(val)
                    engine_caps[norm_k] = (
                        min(engine_caps[norm_k], cap_v) if norm_k in engine_caps else cap_v
                    )
        if isinstance(engine_pool_units, dict):
            for k, val in engine_pool_units.items():
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    norm_k = self._canonical_onchip_pool(k)
                    u_v = int(val)
                    engine_units[norm_k] = (
                        min(engine_units[norm_k], u_v) if norm_k in engine_units else u_v
                    )
        for die_idx, die in enumerate(dies):
            buffers: dict[str, float] = {}
            for k, v in dict(die.buffers or ()).items():
                norm_k = self._canonical_onchip_pool(k)
                cap_v = float(v)
                buffers[norm_k] = min(buffers[norm_k], cap_v) if norm_k in buffers else cap_v
            unit_counts: dict[str, int] = {}
            for k, v in dict(die.buffer_units or ()).items():
                norm_k = self._canonical_onchip_pool(k)
                u_v = int(v)
                unit_counts[norm_k] = (
                    min(unit_counts[norm_k], u_v) if norm_k in unit_counts else u_v
                )
            default_units = max(1, int(die.compute_units or 1))
            usage: dict[tuple[str, int], float] = {}
            for rec in stage_entries:
                rec_rank = rec.get("rank")
                if rec_rank is not None and self._account_rank(rec_rank) != die_idx:
                    continue
                pool_norm = self._canonical_onchip_pool(rec.get("pool", ""))
                size = float(rec.get("size", 0.0))
                units = tuple(int(u) for u in (rec.get("units") or (0,)))
                hw_cap = buffers.get(pool_norm)
                eng_cap = engine_caps.get(pool_norm)
                caps = [c for c in (hw_cap, eng_cap) if c is not None]
                if not caps:
                    continue
                cap = min(caps)
                unit_bounds = []
                if hw_cap is not None:
                    unit_bounds.append(max(1, int(unit_counts.get(pool_norm, default_units))))
                if eng_cap is not None:
                    unit_bounds.append(max(1, int(engine_units.get(pool_norm, default_units if hw_cap is not None else 1))))
                unit_limit = min(unit_bounds)
                for u_idx in units:
                    if not 0 <= u_idx < unit_limit:
                        return False
                    used = usage.get((pool_norm, u_idx), 0.0) + size
                    if used > cap + max(1e-9, abs(cap) * 1e-12):
                        return False
                    usage[(pool_norm, u_idx)] = used
        return True

    def _record_step_peaks(self, step_peaks: Sequence[tuple[_HbmUsage, _HostUsage]]) -> None:
        p = self.case.runtime.parallel
        for step_hbm, step_host in step_peaks:
            for rep in range(p.dp):
                self.host_dram_peak[rep] = max(self.host_dram_peak[rep], float(step_host[rep]))
                for st in range(p.pp):
                    row = step_hbm[rep][st]
                    for rk, used in enumerate(row):
                        self.peak_rank[rep][st][rk] = max(
                            self.peak_rank[rep][st][rk], float(used),
                        )
                    self.peak_combined[rep][st] = max(
                        self.peak_combined[rep][st], max(row, default=0.0),
                    )

    def attach_allocation_effects(
        self, effects: Iterable[_EffectActionLike | _EffectSizeLike], *, replica: int = 0, stage: int = 0,
        owner: str | None = None, storage: str | None = None,
        ranges: Sequence[tuple[float, float]] | None = None, generation: int | None = None, event: _HoldEvent | None = None,
    ) -> bool:
        """Apply a selected program's acquire/release list atomically.

        Every intermediate acquire step is validated against HBM/host and
        declared on-chip die pool capacities before committing.  Rejected
        transactions mutate no items, on-chip effects, release markers or peaks.
        """
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp or not 0 <= stage < p.pp:
            raise ValueError("memory_selected_plan_index_out_of_range")
        old_names = set(self.selected_items.get((replica, stage), {}))
        old_drop = {(replica, "selected", stage, name) for name in old_names}
        items = dict(self.selected_items.get((replica, stage), {}))
        bindings: dict[str, _EffectBinding] = {}
        staged_onchip = dict(self.onchip_effects)
        staged_released = set(self.selected_released)
        step_peaks: list[tuple[_HbmUsage, _HostUsage]] = []
        for effect in effects:
            if not isinstance(effect, AllocationEffect):
                return False
            name = f"selected:{effect.name}"
            action = effect.action
            if action == "release":
                staged_onchip.pop((replica, stage, name), None)
                items = self._release_selected_item(
                    replica, stage, items, name, released=staged_released,
                )
                continue
            if action != "acquire":
                return False
            if effect.unit != "bytes":
                return False
            if self._effect_is_onchip(effect):
                if (replica, stage, name) in staged_onchip:
                    return False
                staged_onchip[(replica, stage, name)] = {
                    "pool": effect.pool,
                    "size": float(effect.size),
                    "units": tuple(int(u) for u in (effect.units or (0,))),
                    "rank": None,
                    "lifetime": effect.lifetime,
                    "owner": owner, "storage": storage,
                    "ranges": tuple(ranges) if ranges is not None else (),
                    "generation": generation, "event": event,
                }
                if not self._onchip_budget_ok(replica, stage, staged_onchip):
                    return False
                continue
            if name in items:
                return False
            items[name] = Allocation(
                name, float(effect.size), "workspace",
                note=f"pool={effect.pool};"
                     f"lifetime={effect.lifetime};"
                     f"condition={effect.condition}",
                storage=Slot.of(storage) if storage is not None else EMPTY_SLOT,
                generation=Slot.of(generation) if generation is not None else EMPTY_SLOT,
                ranges=Slot.of(tuple(ranges)) if ranges is not None else EMPTY_SLOT,
            )
            bindings[name] = {
                "owner": owner, "storage": storage,
                "ranges": tuple(ranges) if ranges is not None else (),
                "generation": generation, "event": event,
                "pool": effect.pool,
                "lifetime": effect.lifetime,
                "condition": effect.condition,
            }
            AllocationPlan(tuple(items.values())).resolve()
            step_refs = self._selected_refs(replica, stage, items)
            step_extra = [
                ((replica, "selected", stage, ref_name), (ref,))
                for ref_name, ref in step_refs.items()
            ]
            step_hbm, step_host = self._state_usage(
                extra_holders=step_extra, drop_holders=old_drop,
            )
            if not self._usage_budget_ok(step_hbm, step_host):
                return False
            step_peaks.append((step_hbm, step_host))
        if not self._install_selected(
            replica, stage, items, staged_released=staged_released,
        ):
            return False
        self.onchip_effects = staged_onchip
        self._record_step_peaks(step_peaks)
        for name, binding in bindings.items():
            if name in items:
                self.effect_bindings[(replica, stage, name)] = binding
                self.selected_released.discard((replica, stage, name))
        for binding_key in list(self.effect_bindings):
            if (binding_key[0] == replica and binding_key[1] == stage
                    and binding_key[2] not in items):
                self.effect_bindings.pop(binding_key, None)
        return True

    def _release_selected_item(
        self, replica: int, stage: int, items: dict[str, Allocation], name: str, *,
        released: set[tuple[int, int, str]] | None = None,
    ) -> dict[str, Allocation]:
        """Release a name while aliases keep their physical backing live."""
        if name not in items:
            return items
        released_set = self.selected_released if released is None else released
        target = items[name]
        replaced = dict(items)
        aliases = [value.name for value in replaced.values()
                   if value.live and value.alias_of.present and value.alias_of.value == name and value.name != name]
        if aliases:
            # The alias is the remaining reader of the backing allocation.
            released_set.add((replica, stage, name))
            return replaced
        del replaced[name]
        released_set.discard((replica, stage, name))
        parent_name = target.alias_of.value_or("")
        seen = {name}
        while parent_name and parent_name not in seen:
            seen.add(parent_name)
            if (replica, stage, parent_name) not in released_set:
                break
            has_live_alias = any(
                value.live and value.alias_of.present and value.alias_of.value == parent_name and value.name != parent_name
                for value in replaced.values()
            )
            if has_live_alias:
                break
            parent_item = replaced.pop(parent_name, None)
            released_set.discard((replica, stage, parent_name))
            parent_name = parent_item.alias_of.value_or("") if parent_item is not None else ""
        return replaced

    def release_selected_plan(
        self, replica: int = 0, stage: int = 0, name: str | None = None,
    ) -> bool:
        key = (replica, stage)
        items = dict(self.selected_items.get(key, {}))
        if not items:
            return False
        staged_released = set(self.selected_released)
        if name is None:
            items = {}
            staged_released = {
                record for record in staged_released
                if not (record[0] == replica and record[1] == stage)
            }
        else:
            if name not in items:
                return False
            items = self._release_selected_item(
                replica, stage, items, name, released=staged_released,
            )
        before_hbm, before_host = self._state_usage()
        if not self._install_selected(
            replica, stage, items, staged_released=staged_released,
        ):
            return False
        after_hbm, after_host = self._state_usage()
        released = self._freed_replica_hbm(replica, before_hbm, after_hbm) + max(
            0.0, float(before_host[replica]) - float(after_host[replica]),
        )
        if name is not None:
            self.release_events.append({
                "kind": "selected", "replica": replica, "stage": stage,
                "name": name, "released_bytes": released,
            })
        for binding_key in list(self.effect_bindings):
            if (binding_key[0] == replica and binding_key[1] == stage
                    and binding_key[2] not in items):
                self.effect_bindings.pop(binding_key, None)
        return True

    def release_selected_allocation(
        self, name: str, *, replica: int = 0, stage: int = 0,
    ) -> bool:
        return self.release_selected_plan(replica, stage, name=name)

    def _shared_page_key(
        self, replica: int, rank: int | None, physical: str,
        storage: str | None, tier: str,
    ) -> _SharedKey:
        account_rank = self._account_rank(rank)
        storage_norm = str(storage or "")
        tier_norm = str(tier or "hbm").lower()
        full_key = (replica, physical, account_rank, storage_norm, tier_norm)
        if full_key in self.shared_pages:
            return full_key
        base_key = (replica, physical)
        if account_rank == 0:
            existing = self.shared_pages.get(base_key)
            if existing is None or (
                self._account_rank(existing.get("rank")) == 0
                and str(existing.get("storage") or "") == storage_norm
                and str(existing.get("tier") or "hbm").lower() == tier_norm
            ):
                return base_key
        return full_key

    def retain_shared_pages(
        self, replica: int, owner: str, stages: Iterable[float], *, version: int = 0,
        physical_key: str | None = None, storage: str | None = None,
        rank: int | None = None, tier: str = "hbm", stage: int = 0,
    ) -> bool:
        """Retain a physical shared-page owner used by another request.

        The first retain charges the page range on its physical rank/storage/tier;
        subsequent readers on that exact physical backing only bump the reference
        count, while distinct physical ranks retain independent allocations.
        """
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp or not owner:
            raise ValueError("memory_shared_pages_index_invalid")
        ranges = tuple(float(value) for value in stages)
        if len(ranges) != p.pp or any(value < 0.0 for value in ranges):
            raise ValueError("memory_shared_pages_range_invalid")
        physical = str(physical_key or owner)
        key = self._shared_page_key(replica, rank, physical, storage, tier)
        existing = self.shared_pages.get(key)
        if existing is not None:
            if ranges != existing["stages"]:
                return False
            existing["owners"][str(owner)] = existing["owners"].get(str(owner), 0) + 1
            existing["refs"] += 1
            existing["version"] = max(existing["version"], int(version))
            self.budget_version += 1
            return True
        record: _SharedRecord = {
            "stages": ranges, "version": int(version), "refs": 1,
            "owners": {str(owner): 1}, "storage": storage,
            "rank": rank, "tier": tier, "charged": False,
        }
        holder = (replica, "shared", key)
        refs = self._shared_ref(replica, physical, record)
        candidate = [(holder, refs)]
        hbm, host = self._state_usage(extra_holders=candidate)
        if not self._usage_budget_ok(hbm, host) or self._additional_pool_shortfalls(candidate):
            return False
        self.shared_pages[key] = record
        self._set_ref(holder, refs)
        self._sync_usage()
        self.budget_version += 1
        return True

    def release_shared_pages(self, replica: int, owner: str) -> bool:
        released = False
        for key, existing in list(self.shared_pages.items()):
            if key[0] != replica or str(owner) not in existing.get("owners", {}):
                continue
            released = True
            existing["owners"][str(owner)] -= 1
            if existing["owners"][str(owner)] <= 0:
                del existing["owners"][str(owner)]
            existing["refs"] -= 1
            if existing["refs"] > 0:
                self.budget_version += 1
                continue
            before_hbm, before_host = self._state_usage()
            self._set_ref((replica, "shared", key), ())
            del self.shared_pages[key]
            after_hbm, after_host = self._state_usage()
            freed = self._freed_replica_hbm(replica, before_hbm, after_hbm) + max(
                0.0, float(before_host[replica]) - float(after_host[replica]),
            )
            self._sync_usage()
            self.release_events.append({
                "kind": "shared", "replica": replica, "owner": owner,
                "physical_key": key[1], **_shared_report(existing),
                "released_bytes": freed,
            })
            self.budget_version += 1
        return released
