# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""HostQueue engine used by the stdlib-only SSH zipapp."""

import contextlib
import errno
import json
import math
import os
import re
import sqlite3
import stat
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from ..core.outcome import Deadline, PreconditionError
from ..core.platform import _notify_degraded
from ..core.process import ProcessSpec, run_owned
from ..core.sqlite import SqlitePolicy, open_database
from .api import DEFAULT_MAX_COMPILE_SLOTS, MAX_HEARTBEAT_TTL_S
from .npu_smi_parser import HbmFallbackSample, parse_npu_smi
from .python_selector import compute_build_jobs

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
try:
    import grp
except ImportError:  # pragma: no cover
    grp = None

HOST_QUEUE_PROTOCOL_VERSION, HOST_QUEUE_SCHEMA_VERSION = 2, 1
DEFAULT_HOST_STATE_DIR = "/var/tmp/mindie-coord/v2"
SERVICE_PORT_MIN, SERVICE_PORT_MAX = 30000, 45999
AGING_QUANTUM_S = 120.0
_PORT = re.compile(r":(\d+)$")

_DDL = (
    "CREATE TABLE meta(id INTEGER PRIMARY KEY CHECK(id=1),coordination_epoch TEXT NOT NULL,"
    "min_protocol_version INTEGER DEFAULT 2,next_fence INTEGER DEFAULT 1,"
    "last_pruned_at REAL DEFAULT 0.0,writes_since_prune INTEGER DEFAULT 0,created_at REAL NOT NULL);"
    "CREATE TABLE leases(lease_id TEXT PRIMARY KEY,owner TEXT NOT NULL,"
    "mode TEXT CHECK(mode IN('exclusive','shared','compile')),"
    "state TEXT CHECK(state IN('queued','active','released','expired','orphaned_busy')),"
    "priority INTEGER DEFAULT 0,requested_count INTEGER DEFAULT 0,"
    "requested_devices_json TEXT DEFAULT '[]',allocated_phy_ids_json TEXT DEFAULT '[]',"
    "per_die_hbm_mb INTEGER DEFAULT 0,allow_external_busy INTEGER DEFAULT 0,"
    "compile_slots_req INTEGER DEFAULT 0,service_port_count INTEGER DEFAULT 0,"
    "requested_ports_json TEXT DEFAULT '[]',fence_token INTEGER DEFAULT 0,"
    "queue_ttl_s REAL DEFAULT 3600.0,heartbeat_ttl_s REAL DEFAULT 120.0,"
    "estimated_duration_s REAL DEFAULT 3600.0,queued_at REAL NOT NULL,"
    "activated_at REAL,last_heartbeat_at REAL,expires_at REAL NOT NULL,released_at REAL,"
    "anchor_host_pid INTEGER,anchor_start_ticks INTEGER,anchor_boot_id TEXT,"
    "anchor_lock_path TEXT,container_name TEXT,gang_id TEXT,reason TEXT);"
    "CREATE TABLE ports(port INTEGER PRIMARY KEY CHECK(port BETWEEN 30000 AND 45999),"
    "lease_id TEXT NOT NULL REFERENCES leases(lease_id) ON DELETE CASCADE,allocated_at REAL NOT NULL);"
    "CREATE TABLE compile_slots(lease_id TEXT PRIMARY KEY REFERENCES leases(lease_id) ON DELETE CASCADE,"
    "slots INTEGER CHECK(slots>0),jobs_per_slot INTEGER CHECK(jobs_per_slot>0),"
    "memory_limit_mb INTEGER CHECK(memory_limit_mb>0),cpu_quota_cores REAL DEFAULT 0.0,allocated_at REAL NOT NULL);"
    "CREATE TABLE events(seq INTEGER PRIMARY KEY AUTOINCREMENT,ts REAL NOT NULL,"
    "lease_id TEXT NOT NULL,action TEXT NOT NULL,owner TEXT NOT NULL,detail_json TEXT DEFAULT '{}');"
    "CREATE INDEX idx_leases_state_queue ON leases(state,priority DESC,queued_at ASC,lease_id ASC);"
    "CREATE INDEX idx_leases_state_expires ON leases(state,expires_at ASC);"
    "CREATE INDEX idx_leases_terminal_prune ON leases(state,released_at ASC);"
    "CREATE INDEX idx_ports_lease_id ON ports(lease_id);"
    "CREATE INDEX idx_events_ts ON events(ts ASC);"
    "PRAGMA user_version=1"
)


class HostStateDirError(Exception):
    def __init__(self, code, msg, rem):
        super().__init__(msg)
        self.error_code, self.message, self.remediation = code, msg, rem


def _rd(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def _perr(v):
    return {"ok": False, "error_code": "protocol_version_unsupported", "min_protocol_version": v,
            "remediation": "Upgrade mindie-agent client: mindie-agent update"}


def ensure_non_sticky_state_dir(
    state_dir, shared_group=None, *, protected_regular_path="/proc/sys/fs/protected_regular", strip_sticky=True
):
    try:
        prot = int(_rd(protected_regular_path).strip())
    except TimeoutError:
        raise
    except (OSError, ValueError):
        prot = 2
    tm, um = (0o2770, 0o007) if shared_group else (0o777, 0o000)
    uid = os.geteuid() if hasattr(os, "geteuid") else 0
    old = os.umask(0)
    try:
        ad = os.path.abspath(state_dir)
        for d in (os.path.dirname(ad), ad, os.path.join(ad, "scripts")):
            if not d or d == "/":
                continue
            if not os.path.exists(d):
                with contextlib.suppress(OSError):
                    os.makedirs(d, mode=tm, exist_ok=True)
            if os.path.exists(d):
                dst = os.stat(d)
                if (
                    dst.st_uid == uid
                    and not (dst.st_mode & stat.S_ISVTX)
                    and os.path.realpath(d) not in ("/", "/tmp", "/var/tmp", "/private/tmp")
                ):
                    if shared_group and grp:
                        with contextlib.suppress(KeyError, OSError):
                            os.chown(d, -1, grp.getgrnam(shared_group).gr_gid)
                    with contextlib.suppress(OSError):
                        os.chmod(d, tm)
        st = os.stat(ad)
        m, ww = st.st_mode, bool(st.st_mode & stat.S_IWOTH)
        bad = prot >= 1 and bool(m & stat.S_ISVTX) and (ww or (prot >= 2 and bool(m & stat.S_IWGRP)))
        if bad and strip_sticky and st.st_uid == uid and os.path.realpath(ad) not in ("/tmp", "/var/tmp", "/private/tmp"):
            with contextlib.suppress(OSError):
                os.chmod(ad, (m & 0o7777) & ~stat.S_ISVTX)
                m = os.stat(ad).st_mode
                bad = bool(m & stat.S_ISVTX)
        if bad:
            raise HostStateDirError(
                "host_state_dir_sticky_protected_regular",
                f"Sticky dir {state_dir!r} ({oct(m & 0o7777)}) under protected_regular={prot}.",
                f"chmod 0777 {state_dir} or chmod 02770 {state_dir} && chgrp <group> {state_dir}",
            )
        return 0o007 if ((m & stat.S_ISGID) and not ww) else um
    finally:
        os.umask(old)


def _run(argv, t):
    try:
        outcome = run_owned(ProcessSpec(argv=tuple(argv), deadline=Deadline.from_timeout(t, cleanup_grace_s=0.0)))
    except TimeoutError:
        raise
    except OSError:
        return 127, ""
    if outcome.timed_out:
        return 124, ""
    if outcome.stdout_truncated or outcome.exit_code is None:
        return 125, ""
    return outcome.exit_code, outcome.stdout.decode("utf-8", errors="replace")


def parse_ss_listening_ports(text):
    return {int(m.group(1)) for ln in text.splitlines() if len(p := ln.split()) >= 4 and (m := _PORT.search(p[3]))}


def is_anchor_alive(anchor, *, proc_root="/proc", boot_id_override=None):
    if not anchor:
        return False
    lp = anchor.get("lock_path")
    if lp and fcntl:
        fd = -1
        try:
            fd = os.open(str(lp), os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        except TimeoutError:
            raise
        except FileNotFoundError:
            # The lock path disappeared; use the process identity below.
            _notify_degraded("anchor_lock_disappeared", str(lp))
        except PermissionError:
            if fd >= 0:
                raise
            _notify_degraded("anchor_lock_permission_denied", str(lp))
        finally:
            if fd >= 0:
                os.close(fd)
    pid, ticks, boot = anchor.get("host_pid"), anchor.get("start_ticks"), anchor.get("boot_id")
    if not pid or ticks is None or not boot:
        return False
    cur = boot_id_override if boot_id_override is not None else _rd(f"{proc_root}/sys/kernel/random/boot_id").strip()
    if not cur:
        raise ValueError("Empty process anchor boot ID")
    if cur != str(boot):
        return False
    try:
        st = _rd(f"{proc_root}/{int(pid)}/stat")
    except TimeoutError:
        raise
    except OSError as exc:
        if isinstance(exc, (FileNotFoundError, ProcessLookupError)) or exc.errno == errno.ESRCH:
            return False
        if exc.errno in {errno.EPERM, errno.EACCES}:
            return True
        raise
    fields = st[st.rfind(")") + 2 :].split() if ")" in st else []
    if len(fields) <= 19:
        raise ValueError(f"Malformed process stat for anchor PID {pid}")
    return fields[0] != "Z" and int(fields[19]) == int(ticks)


def _up(q, lid, **kw):
    q(f"UPDATE leases SET {','.join(f'{k}=?' for k in kw)} WHERE lease_id=?", (*kw.values(), lid))


def _log(q, t, lid, act, own, d):
    return int(q("INSERT INTO events(ts,lease_id,action,owner,detail_json) VALUES(?,?,?,?,?)",
                 (t, lid, act, own, json.dumps(d, separators=(",", ":")))).lastrowid or 0)


def _end(q, lid, t, st, rsn, act, own, d):
    _up(q, lid, state=st, released_at=t, reason=rsn)
    q("DELETE FROM ports WHERE lease_id=?", (lid,))
    q("DELETE FROM compile_slots WHERE lease_id=?", (lid,))
    return _log(q, t, lid, act, own, d)


def _busy(r, lp, hw, listen, env):
    anc = {"host_pid": r["anchor_host_pid"], "start_ticks": r["anchor_start_ticks"],
           "boot_id": r["anchor_boot_id"], "lock_path": r["anchor_lock_path"]}
    pb = bool(lp) and (not env.get("port_ok", True) or any(p in listen for p in lp))
    ab = is_anchor_alive(anc if (anc["host_pid"] or anc["lock_path"]) else None, proc_root=env["proc"], boot_id_override=env["boot"])
    hb = r["mode"] == "exclusive" and (hw is not None) and any((p not in hw) or hw[p].busy_exclusive for p in json.loads(r["allocated_phy_ids_json"]))
    return (pb, ab, hb)


def _expire_queued(q, t):
    seq = 0
    for r in q("SELECT lease_id,owner,queued_at,queue_ttl_s FROM leases WHERE state='queued'").fetchall():
        if t >= r[2] + r[3]:
            seq = _end(q, r[0], t, "expired", "queue_ttl_expired", "queue_expired", r[1], {})
    return seq


def _housekeep(q, t, hw, listen, env):
    seq = _expire_queued(q, t)
    pbl = {}
    for pr in q("SELECT lease_id,port FROM ports"):
        pbl.setdefault(pr[0], []).append(pr[1])
    for r in q("SELECT * FROM leases WHERE state IN('active','orphaned_busy')").fetchall():
        lid = r["lease_id"]
        if r["state"] == "active" and t < r["expires_at"]:
            continue
        if r["mode"] == "exclusive" and hw is None:
            continue
        pb, ab, hb = _busy(r, pbl.get(lid, []), hw, listen, env)
        if r["state"] == "active":
            if pb or ab or hb:
                _up(q, lid, state="orphaned_busy", reason="heartbeat_expired_busy")
                seq = _log(q, t, lid, "orphaned_busy", r["owner"], {"ports": pb, "anchor": ab, "hw": hb})
            else:
                seq = _end(q, lid, t, "expired", "heartbeat_expired", "expired", r["owner"], {})
        elif not (pb or ab or hb):
            seq = _end(q, lid, t, "released", "orphan_quiet_reclaimed", "orphan_reclaimed", r["owner"], {})
    return seq


def _akey(r, t):
    return (-(r["priority"] + int(max(0.0, t - r["queued_at"]) // 120.0)), r["queued_at"], r["lease_id"])


def _pick_pool(cands, cnt, hw):
    cs = set(cands)
    if cnt == 1:
        # Best-fit anti-fragmentation: fill broken 2-die pairs first, then broken 4-die quads,
        # preserving intact power-of-2 topology blocks (A3 dual-die pairs, TP2/TP4/TP8).
        for p in cands:
            if (p ^ 1) not in cs:
                return [p]
        for p in cands:
            q0 = (p // 4) * 4
            if any((q0 + i) not in cs for i in range(4)):
                return [p]
        return [cands[0]]
    if cnt > 0 and (cnt & (cnt - 1)) == 0:
        aligned = [s for s in cands if s % cnt == 0 and all((s + i) in cs for i in range(cnt))]
        if aligned:
            blk = cnt * 2
            for s in aligned:
                b0 = (s // blk) * blk
                if any((b0 + i) not in cs for i in range(blk)):
                    return [s + i for i in range(cnt)]
            return [aligned[0] + i for i in range(cnt)]
    if any(hw[p].chip_family == "A3" for p in cands):
        pairs = [(p, p + 1) for p in cands if p % 2 == 0 and (p + 1) in cs]
        sing = [p for p in cands if p not in {x for pr in pairs for x in pr}]
        ch = [p for pr in pairs for p in pr][: (cnt // 2) * 2]
        for p in sing + [x for pr in pairs for x in pr]:
            if len(ch) < cnt and p not in ch:
                ch.append(p)
        return sorted(ch[:cnt])
    for i in range(len(cands) - cnt + 1):
        if cands[i + cnt - 1] - cands[i] == cnt - 1:
            return cands[i : i + cnt]
    return cands[:cnt]


def _pick(cands, cnt, hw):
    chosen = []
    for tier in (0, 1, 2):
        rem = cnt - len(chosen)
        if rem <= 0:
            break
        pool = [p for p in cands if hw[p].health_tier == tier]
        if not pool:
            continue
        chosen.extend(pool if len(pool) <= rem else _pick_pool(pool, rem, hw))
    return sorted(chosen[:cnt])


def _ports(r, occ, port_ok=True):
    rp, need = json.loads(r["requested_ports_json"]), r["service_port_count"]
    if (rp or need > 0) and not port_ok:
        return None
    if rp:
        return rp if all(30000 <= p <= 45999 and p not in occ for p in rp) else None
    ch = [p for p in range(30000, 46000) if p not in occ][:need]
    return ch if len(ch) == need else None


def _admit(q, r, t, phys, ports, comp=None):
    ft = q("SELECT next_fence FROM meta WHERE id=1").fetchone()[0]
    q("UPDATE meta SET next_fence=next_fence+1,writes_since_prune=writes_since_prune+1 WHERE id=1")
    _up(q, r["lease_id"], state="active", allocated_phy_ids_json=json.dumps(phys), fence_token=ft,
        activated_at=t, last_heartbeat_at=t, expires_at=t + r["heartbeat_ttl_s"], reason=None)
    for p in ports:
        q("INSERT INTO ports VALUES(?,?,?)", (p, r["lease_id"], t))
    if comp:
        q("INSERT INTO compile_slots VALUES(?,?,?,?,?,?)", (r["lease_id"], *comp, t))
        return _log(q, t, r["lease_id"], "compile_activated", r["owner"], {"slots": comp[0], "fence": ft})
    return _log(q, t, r["lease_id"], "activated", r["owner"], {"phy_ids": phys, "ports": ports, "fence": ft})


def schedule_queued_npu_leases(c, now, hw, listen, *, port_ok=True):
    q = c.execute
    hx, hs, committed_hbm_mb, holders = set(), Counter(), Counter(), []

    def record_holder(mode, phys, until, hbm):
        hbm = max(0, hbm)
        if mode == "exclusive":
            hx.update(phys)
        else:
            hs.update(phys)
            committed_hbm_mb.update(dict.fromkeys(phys, hbm))
        holders.append((until, phys, mode, hbm))

    for r in q("SELECT * FROM leases WHERE state IN('active','orphaned_busy') AND mode IN('exclusive','shared')"):
        start = r["activated_at"] if r["activated_at"] is not None else r["queued_at"]
        record_holder(r["mode"], json.loads(r["allocated_phy_ids_json"]),
                      max(now + 1.0, start + max(1.0, r["estimated_duration_s"])), r["per_die_hbm_mb"])
    occ = {r[0] for r in q("SELECT port FROM ports")} | listen
    qrows = sorted(q("SELECT * FROM leases WHERE state='queued' AND mode IN('exclusive','shared')").fetchall(), key=lambda r: _akey(r, now))

    def try_d(r, eb, sb, committed, forb=frozenset()):
        rd, hbm, sh = json.loads(r["requested_devices_json"]), r["per_die_hbm_mb"], r["mode"] == "shared"
        cnt = len(rd) if rd else r["requested_count"]

        def ok(p):
            if p in forb or p in eb or p not in hw:
                return False
            d = hw[p]
            if not d.is_healthy:
                return False
            if sh:
                return d.can_admit_shared(max(0, hbm) + committed[p])
            return not sb[p] and not d.busy_exclusive and (
                hbm <= 0 or (d.vram_free_observed and d.hbm_free_mb >= hbm)
            )

        return (rd if all(ok(p) for p in rd) else None) if rd else (_pick(cs, cnt, hw) if len(cs := sorted(p for p in hw if ok(p))) >= cnt else None)

    act, seq, shadow, res = [], 0, None, set()
    for r in qrows:
        forb = frozenset() if (shadow is None or now + max(1.0, r["estimated_duration_s"]) <= shadow) else frozenset(res)
        phys = try_d(r, hx, hs, committed_hbm_mb, forb)
        pts = _ports(r, occ, port_ok) if phys is not None else None
        if phys is not None and pts is not None:
            seq = _admit(q, r, now, phys, pts)
            record_holder(r["mode"], phys, now + max(1.0, r["estimated_duration_s"]), r["per_die_hbm_mb"])
            occ.update(pts)
            act.append(r["lease_id"])
        elif shadow is None:
            se, ss, future_hbm = set(hx), hs.copy(), committed_hbm_mb.copy()
            hs_t, hp = None, None
            for te, ps, m, hbm in sorted(holders, key=lambda x: x[0]):
                if m == "exclusive":
                    se.difference_update(ps)
                else:
                    ss.subtract(ps)
                    future_hbm.subtract(dict.fromkeys(ps, hbm))
                if (plan := try_d(r, se, ss, future_hbm)) is not None:
                    hs_t, hp = te, plan
                    break
            shadow = hs_t if hs_t is not None else now + min(r["estimated_duration_s"], 300.0)
            if hs_t is not None:
                res = set(hp or ()) & (set(hw) - hx).difference(hs if r["mode"] == "exclusive" else ())
            else:
                rd_req = json.loads(r["requested_devices_json"])
                cand_pool = set(rd_req) if rd_req else set(hw)
                res = {p for p in cand_pool if p in hw and p not in hx and hw[p].is_healthy and not hw[p].busy_exclusive}
    return (act, seq)


def _sched_compile(q, t, listen, b_ov, proc_root, cgroup_root, *, port_ok=True, budgets=None):
    qrows = sorted(q("SELECT * FROM leases WHERE state='queued' AND mode='compile'").fetchall(), key=lambda r: _akey(r, t))
    if not qrows:
        return ([], 0)
    used, used_w = q("SELECT COALESCE(SUM(slots),0),COALESCE(SUM(slots*jobs_per_slot),0) FROM compile_slots").fetchone()
    occ = {r[0] for r in q("SELECT port FROM ports")} | listen
    act, seq = [], 0
    if budgets is None:
        budgets = {}
    for r in qrows:
        rs = r["compile_slots_req"]
        if not 1 <= rs <= DEFAULT_MAX_COMPILE_SLOTS:
            _up(q, r["lease_id"], reason="compile_slots_invalid")
            continue
        try:
            if rs not in budgets:
                budgets[rs] = b_ov if b_ov is not None else compute_build_jobs(
                    rs, proc_root=Path(proc_root), cgroup_root=Path(cgroup_root)
                )
            b = budgets[rs]
        except PreconditionError as exc:
            _up(q, r["lease_id"], reason=exc.error_code)
            continue
        pts = _ports(r, occ, port_ok)
        rem_w = int(b["total_workers"]) - used_w
        eff_jps = min(int(b["jobs_per_slot"]), rem_w // rs)
        if used + rs > DEFAULT_MAX_COMPILE_SLOTS or eff_jps < 1 or pts is None:
            _up(q, r["lease_id"], reason="port_probe_failed" if (pts is None and not port_ok) else "compile_budget_insufficient")
            continue
        seq = _admit(q, r, t, [], pts, (rs, eff_jps, b["memory_limit_mb"], b["cpu_quota_cores"]))
        occ.update(pts)
        used += rs
        used_w += rs * eff_jps
        act.append(r["lease_id"])
    return (act, seq)


def _ser(q, r, now=None):
    pts = [x[0] for x in q("SELECT port FROM ports WHERE lease_id=? ORDER BY port", (r["lease_id"],))]
    cs = q("SELECT * FROM compile_slots WHERE lease_id=?", (r["lease_id"],)).fetchone()
    d = {k: r[k] for k in ("lease_id", "owner", "mode", "state", "priority", "fence_token", "queued_at", "activated_at", "last_heartbeat_at", "heartbeat_ttl_s", "expires_at", "released_at", "container_name", "gang_id", "reason")}
    if now is not None:
        d["ttl_elapsed"] = now >= r["expires_at"]
    if r["state"] == "orphaned_busy":
        event = q("SELECT detail_json FROM events WHERE lease_id=? AND action='orphaned_busy' ORDER BY seq DESC LIMIT 1",
                  (r["lease_id"],)).fetchone()
        if event is not None:
            d["busy_evidence"] = json.loads(event[0])
    d["allowed_phy_ids"] = json.loads(r["allocated_phy_ids_json"])
    d["service_ports"] = pts
    d["compile_budget"] = {k: cs[k] for k in ("slots", "jobs_per_slot", "memory_limit_mb", "cpu_quota_cores")} if cs else None
    return d


def _budget_end(req):
    raw = req.get("budget_s") if req.get("budget_s") is not None else req.get("deadline_s")
    if raw is None:
        return None
    try:
        budget = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid_request_budget_s:{raw!r}") from exc
    if isinstance(raw, bool) or not math.isfinite(budget):
        raise ValueError(f"invalid_request_budget_s:{raw!r}")
    return time.monotonic() + max(0.0, budget)


def _rem_s(end):
    return None if end is None else max(0.0, end - time.monotonic())


def _status(db, req, end=None, now=None):
    deadline = None if end is None else Deadline.from_monotonic(end)
    c = open_database(db, policy=SqlitePolicy(readonly=True, sealed_snapshot=not any(Path(f'{db}-{s}').exists() for s in ('wal','shm'))), deadline=deadline)
    if c is None:
        return dict(ok=True, initialized=False, coordination_epoch=None, min_protocol_version=2,
                    leases=[], ports=[], compile_slots=[])
    c.row_factory = sqlite3.Row
    q = c.execute
    try:
        q("BEGIN;")
        if (uv := q("PRAGMA user_version;").fetchone()[0]) != 1:
            return {"ok": False, "error_code": "schema_version_mismatch", "user_version": uv}
        meta = q("SELECT * FROM meta WHERE id=1").fetchone()
        mpv = meta["min_protocol_version"] if meta else 2
        if int(req.get("protocol_version", 0)) < mpv:
            return _perr(mpv)
        lid = req.get("lease_id")
        active_only = bool(req.get("active_only")) and lid is None
        if lid:
            rows = q("SELECT * FROM leases WHERE lease_id=?", (str(lid),)).fetchall()
            hist_cnt = None
        elif active_only:
            rows = q("SELECT * FROM leases WHERE state IN('active','queued','orphaned_busy') ORDER BY queued_at,lease_id").fetchall()
            hist_cnt = int(q("SELECT COUNT(*) FROM leases WHERE state NOT IN('active','queued','orphaned_busy')").fetchone()[0])
        else:
            rows = q("SELECT * FROM leases ORDER BY queued_at,lease_id").fetchall()
            hist_cnt = None
        observed_at = time.time() if now is None else float(now)
        res = {"ok": True, "initialized": True, "coordination_epoch": meta["coordination_epoch"] if meta else None, "min_protocol_version": mpv,
               "leases": [_ser(q, r, observed_at) for r in rows],
               "ports": [{"port": p[0], "lease_id": p[1]} for p in q("SELECT port,lease_id FROM ports ORDER BY port")],
               "compile_slots": [{"lease_id": x[0], "slots": x[1], "jobs_per_slot": x[2]} for x in q("SELECT lease_id,slots,jobs_per_slot FROM compile_slots")]}
        if hist_cnt is not None:
            res["history_count"] = hist_cnt
        return res
    finally:
        c.close()


def _collect_env(act, mode, npu_text, lports, end=None):
    need_hw = (act == "submit-acquire" and mode != "compile") or act in ("release", "housekeep")
    hw, inc = ({} if need_hw else None), False
    if need_hw:
        if npu_text is not None:
            hw = {dev.phy_id: dev for dev in parse_npu_smi(npu_text)}
        else:
            r0 = _rem_s(end)
            if r0 is not None and r0 < 0.25:
                hw, inc = {}, True
            else:
                rc, out = _run(["npu-smi", "info"], 8.0 if r0 is None else min(8.0, max(0.1, r0 - 0.1)))
                if rc == 124:
                    inc = True
                if rc == 0:
                    hw = {dev.phy_id: dev for dev in parse_npu_smi(out)}
                    zn = sorted({d.npu_id for d in hw.values() if not d.vram_free_observed})[:8]
                    if zn:
                        fb = {}
                        for n in zn:
                            r1 = _rem_s(end)
                            if r1 is not None and r1 < 0.35:
                                inc = True
                                fb[n] = HbmFallbackSample(npu_id=n, rc=124, stdout="")
                                break
                            urc, uout = _run(["npu-smi", "info", "-t", "usages", "-i", str(n)], 3.0 if r1 is None else min(3.0, max(0.1, r1 - 0.1)))
                            if urc == 124:
                                inc = True
                            fb[n] = HbmFallbackSample(npu_id=n, rc=urc, stdout=uout)
                        hw = {dev.phy_id: dev for dev in parse_npu_smi(out, hbm_fallbacks=fb)}
    if need_hw and (not hw or any(not device.vram_free_observed for device in hw.values())):
        inc = True
    if lports is not None:
        listen, port_ok = {int(p) for p in lports}, True
    elif need_hw or act in ("submit-acquire", "release", "reclaim", "housekeep"):
        r2 = _rem_s(end)
        if r2 is not None and r2 < 0.2:
            listen, port_ok, inc = set(), False, True
        else:
            prc, pout = _run(["ss", "-ltnH"], 3.0 if r2 is None else min(3.0, max(0.1, r2 - 0.05)))
            port_ok = prc == 0
            if prc == 124:
                inc = True
            listen = parse_ss_listening_ports(pout) if port_ok else set()
    else:
        listen, port_ok = set(), True
    return hw, listen, port_ok, inc


def _die_hbm_cap(d):
    cap = d.hbm_total_mb
    return cap if type(cap) is int and cap > 0 else 0


def _pos_finite(raw, default):
    v = default if raw is None else raw
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def _check_npu_feasibility(req, hw):
    rd = [int(x) for x in req.get("requested_devices", [])]
    cnt = len(rd) if rd else int(req.get("requested_count", 0))
    hbm = int(req.get("per_die_hbm_mb", 0))
    healthy_hw = {p: d for p, d in hw.items() if d.is_healthy}
    healthy_ids = sorted(healthy_hw)
    if rd:
        missing = [p for p in rd if p not in hw]
        if missing:
            return {
                "ok": False, "error_code": "lease_devices_unsatisfiable",
                "message": f"Requested device(s) {missing} not present on host (available={healthy_ids})",
                "remediation": f"Choose healthy phy_ids within {healthy_ids} or lower --count.",
            }
        unhealthy = [(p, hw[p].health) for p in rd if not hw[p].is_healthy]
        if unhealthy:
            bad = ", ".join(f"{p}:{h}" for p, h in unhealthy)
            return {
                "ok": False, "error_code": "lease_devices_unhealthy",
                "message": f"Requested device(s) unhealthy ({bad}); healthy available={healthy_ids}",
                "remediation": f"Choose healthy phy_ids within {healthy_ids} or lower --count.",
            }
        if hbm > 0:
            too_small = [(p, cap) for p in rd if (cap := _die_hbm_cap(hw[p])) > 0 and hbm > cap]
            if too_small:
                cap = min(c for _, c in too_small)
                bad_ids = [p for p, _ in too_small]
                return {
                    "ok": False, "error_code": "lease_hbm_unsatisfiable",
                    "message": f"Requested per_die_hbm_mb={hbm} MB exceeds physical HBM capacity ({cap} MB on devices {bad_ids})",
                    "remediation": f"Lower --per-die-hbm-mb to <= {cap} MB or target a higher-HBM host.",
                }
        return None
    if cnt > len(healthy_hw):
        unhealthy_ids = sorted(p for p, d in hw.items() if not d.is_healthy)
        unhealthy_note = f"; unhealthy excluded={unhealthy_ids}" if unhealthy_ids else ""
        return {
            "ok": False, "error_code": "lease_device_count_unsatisfiable",
            "message": f"Requested {cnt} NPU die(s) exceeds healthy die count ({len(healthy_hw)}/{len(hw)}{unhealthy_note})",
            "remediation": f"Request --count <= {len(healthy_hw)} or use `mindie-agent lease gang`.",
        }
    if hbm > 0:
        capable = sum(1 for d in healthy_hw.values() if (cap := _die_hbm_cap(d)) == 0 or cap >= hbm)
        if capable < cnt:
            cap = max((_die_hbm_cap(d) for d in healthy_hw.values()), default=0)
            return {
                "ok": False, "error_code": "lease_hbm_unsatisfiable",
                "message": f"Requested per_die_hbm_mb={hbm} MB exceeds healthy physical HBM capacity (max={cap} MB; {capable}/{cnt} capable dies)",
                "remediation": f"Lower --per-die-hbm-mb to <= {cap} MB or target a higher-HBM host.",
            }
    return None


def handle_request(
    req, *, now=None, npu_smi_text=None, listening_ports=None, compile_budget_override=None,
    proc_root="/proc", cgroup_root="/sys/fs/cgroup", boot_id_override=None, protected_regular_path="/proc/sys/fs/protected_regular",
):
    sdir = str(req.get("host_state_dir") or os.environ.get("MINDIE_COORD_HOST_STATE_DIR") or DEFAULT_HOST_STATE_DIR)
    db = str(req.get("db_path") or os.path.join(sdir, "queue.sqlite3"))
    act, pv, end = str(req.get("action", "")).strip(), int(req.get("protocol_version", 0)), _budget_end(req)
    if pv < 2:
        return _perr(2)
    if act == "status":
        status = _status(db, req, end, now)
        if status["ok"]:
            status["host_state_dir"] = sdir
        return status
    mode = str(req.get("mode", "exclusive"))
    budgets = {}
    hb_ttl = q_ttl = est_dur = None
    if act == "submit-acquire":
        hb_ttl = _pos_finite(req.get("heartbeat_ttl_s"), 120.0)
        q_ttl = _pos_finite(req.get("queue_ttl_s"), 3600.0)
        est_dur = _pos_finite(req.get("estimated_duration_s"), 3600.0)
        if hb_ttl is None or q_ttl is None or est_dur is None or hb_ttl > MAX_HEARTBEAT_TTL_S:
            bad_k = "heartbeat_ttl_s" if (hb_ttl is None or hb_ttl > MAX_HEARTBEAT_TTL_S) else ("queue_ttl_s" if q_ttl is None else "estimated_duration_s")
            bound = f"in (0, {MAX_HEARTBEAT_TTL_S:g}]" if bad_k == "heartbeat_ttl_s" else "> 0"
            return {
                "ok": False, "error_code": "lease_ttl_invalid",
                "message": f"{bad_k} must be a finite number {bound} (got {req.get(bad_k)!r})",
                "remediation": f"Pass --ttl <= {MAX_HEARTBEAT_TTL_S:g}s; use `mindie-agent lease run` for auto-heartbeat & auto-release.",
            }
        if mode == "compile":
            slots = req.get("compile_slots")
            if type(slots) is not int or not 1 <= slots <= DEFAULT_MAX_COMPILE_SLOTS:
                return {"ok": False, "error_code": "compile_slots_invalid"}
            if compile_budget_override is None:
                try:
                    budgets[slots] = compute_build_jobs(
                        slots, proc_root=Path(proc_root), cgroup_root=Path(cgroup_root)
                    )
                except PreconditionError as exc:
                    return {"ok": False, "error_code": exc.error_code,
                            "message": str(exc), "remediation": exc.remediation}
        elif mode not in ("exclusive", "shared"):
            return {"ok": False, "error_code": "lease_mode_invalid"}
        else:
            rd_raw = [int(x) for x in req.get("requested_devices", [])]
            if (not rd_raw and int(req.get("requested_count", 0)) <= 0) or len(set(rd_raw)) != len(rd_raw) or any(x < 0 for x in rd_raw):
                return {"ok": False, "error_code": "lease_device_count_invalid"}
    try:
        um = ensure_non_sticky_state_dir(sdir, req.get("shared_group") or os.environ.get("MINDIE_COORD_SHARED_GROUP") or None, protected_regular_path=protected_regular_path)
    except HostStateDirError as e:
        return {"ok": False, "error_code": e.error_code, "message": e.message, "remediation": e.remediation}
    hw, listen, port_ok, obs_inc = _collect_env(act, mode, npu_smi_text, listening_ports, end)
    if act == "submit-acquire" and mode in ("exclusive", "shared") and hw:
        feas_err = _check_npu_feasibility(req, hw)
        if feas_err is not None:
            return feas_err
    env = {"proc": proc_root, "boot": boot_id_override, "port_ok": port_ok}
    old_u, c = os.umask(um), None
    try:
        deadline = None if end is None else Deadline.from_monotonic(end)
        c = open_database(db, policy=SqlitePolicy(journal_size_limit=16777216), deadline=deadline)
        if c is None:
            raise sqlite3.DatabaseError("HostQueue writable SQLite connection is unavailable")
        c.row_factory = sqlite3.Row
        q = c.execute
        journal = q("PRAGMA journal_mode;").fetchone()
        if journal is None or journal[0].lower() != "wal":
            return {"ok": False, "error_code": "host_queue_wal_unavailable"}
        q("BEGIN IMMEDIATE;")
        t = time.time() if now is None else float(now)

        def fail(code, **kw):
            q("ROLLBACK;")
            return {"ok": False, "error_code": code, **kw}

        def get_r(lid):
            return q("SELECT * FROM leases WHERE lease_id=?", (lid,)).fetchone()

        uv = q("PRAGMA user_version;").fetchone()[0]
        if uv == 0:
            for s in _DDL.split(";"):
                q(s)
            q("INSERT INTO meta VALUES(1,?,2,1,?,0,?)", (uuid.uuid4().hex[:16], t, t))
        elif uv != 1:
            return fail("schema_version_mismatch", user_version=uv)
        meta = q("SELECT * FROM meta WHERE id=1").fetchone()
        mpv, ep, exp_ep = meta["min_protocol_version"], meta["coordination_epoch"], str(req.get("expected_epoch", "auto"))
        if pv < mpv:
            q("ROLLBACK;")
            return _perr(mpv)
        if act != "housekeep" and exp_ep != "auto" and exp_ep != ep:
            return fail("epoch_mismatch", coordination_epoch=ep, expected_epoch=exp_ep)

        seq, lid, resp = 0, None, None
        if act == "submit-acquire":
            lid, own, qttl = str(req.get("lease_id") or f"lease-{uuid.uuid4().hex[:12]}"), str(req.get("owner") or "user"), q_ttl
            allow_q = bool(req.get("allow_queue", True))
            ins = {"lease_id": lid, "owner": own, "mode": mode, "state": "queued", "priority": int(req.get("priority", 0)),
                   "requested_count": int(req.get("requested_count", 0)), "requested_devices_json": json.dumps([int(x) for x in req.get("requested_devices", [])]),
                   "per_die_hbm_mb": int(req.get("per_die_hbm_mb", 0)), "allow_external_busy": 1 if req.get("allow_external_busy") else 0,
                   "compile_slots_req": int(req.get("compile_slots", 0)), "service_port_count": int(req.get("service_port_count", 0)),
                   "requested_ports_json": json.dumps([int(x) for x in req.get("requested_ports", [])]), "queue_ttl_s": qttl,
                   "heartbeat_ttl_s": hb_ttl, "estimated_duration_s": est_dur,
                   "queued_at": t, "expires_at": t + qttl, "container_name": req.get("container_name"), "gang_id": req.get("gang_id")}
            if allow_q:
                q(f"INSERT INTO leases({','.join(ins)}) VALUES({','.join('?' * len(ins))})", tuple(ins.values()))
                seq = max(_log(q, t, lid, "queued", own, {"mode": mode}), _housekeep(q, t, None if mode == "compile" else hw, listen, env))
                _, s2 = _sched_compile(q, t, listen, compile_budget_override, proc_root, cgroup_root, port_ok=port_ok, budgets=budgets) if mode == "compile" else schedule_queued_npu_leases(c, t, hw or {}, listen, port_ok=port_ok)
                seq = max(seq, s2)
            else:
                seq = _housekeep(q, t, None if mode == "compile" else hw, listen, env)
                _, s0 = _sched_compile(q, t, listen, compile_budget_override, proc_root, cgroup_root, port_ok=port_ok, budgets=budgets) if mode == "compile" else schedule_queued_npu_leases(c, t, hw or {}, listen, port_ok=port_ok)
                seq = max(seq, s0)
                q("SAVEPOINT noq;")
                q(f"INSERT INTO leases({','.join(ins)}) VALUES({','.join('?' * len(ins))})", tuple(ins.values()))
                seq2 = _log(q, t, lid, "queued", own, {"mode": mode})
                _, s2 = _sched_compile(q, t, listen, compile_budget_override, proc_root, cgroup_root, port_ok=port_ok, budgets=budgets) if mode == "compile" else schedule_queued_npu_leases(c, t, hw or {}, listen, port_ok=port_ok)
                row = get_r(lid)
                if row["state"] == "active":
                    q("RELEASE SAVEPOINT noq;")
                    seq = max(seq, seq2, s2)
                else:
                    reason = row["reason"] or ("compile_budget_insufficient" if mode == "compile" else "resource_unavailable")
                    q("ROLLBACK TO SAVEPOINT noq;")
                    q("RELEASE SAVEPOINT noq;")
                    resp = {
                        "ok": True,
                        "coordination_epoch": ep,
                        "lease": {
                            "lease_id": lid, "owner": own, "mode": mode, "state": "released",
                            "priority": ins["priority"], "fence_token": 0, "queued_at": t,
                            "activated_at": None, "expires_at": None, "released_at": t,
                            "container_name": ins["container_name"], "gang_id": ins["gang_id"],
                            "reason": reason, "allowed_phy_ids": [], "service_ports": [],
                            "compile_budget": None,
                        },
                    }
        elif act in ("heartbeat", "anchor"):
            if exp_ep != ep:
                return fail("epoch_mismatch", coordination_epoch=ep)
            lid = str(req["lease_id"])
            fence = req.get("fence_token")
            row = get_r(lid)
            if (type(fence) is not int or fence <= 0 or row is None
                    or row["state"] != "active" or row["fence_token"] != fence):
                return fail("fence_mismatch", coordination_epoch=ep)
            if t >= row["expires_at"]:
                return fail("lease_expired", coordination_epoch=ep)
            exp_phys = req.get("expected_phy_ids")
            if exp_phys is not None:
                try:
                    want = sorted(int(x) for x in exp_phys)
                except (TypeError, ValueError):
                    return fail("device_mismatch", coordination_epoch=ep)
                if want != sorted(json.loads(row["allocated_phy_ids_json"])):
                    return fail("device_mismatch", coordination_epoch=ep)
            if act == "heartbeat":
                ttl = _pos_finite(req.get("heartbeat_ttl_s"), row["heartbeat_ttl_s"])
                if ttl is None or ttl > MAX_HEARTBEAT_TTL_S:
                    return fail("lease_ttl_invalid", coordination_epoch=ep)
                _up(q, lid, heartbeat_ttl_s=ttl, last_heartbeat_at=t, expires_at=t + ttl)
            else:
                a = req.get("anchor") or {}
                cur_a = {"host_pid": row["anchor_host_pid"], "start_ticks": row["anchor_start_ticks"],
                         "boot_id": row["anchor_boot_id"], "lock_path": row["anchor_lock_path"]}
                new_a = {"host_pid": a.get("host_pid"), "start_ticks": a.get("start_ticks"),
                         "boot_id": a.get("boot_id"), "lock_path": a.get("lock_path")}
                if cur_a["host_pid"] or cur_a["lock_path"]:
                    same_lp = bool(cur_a["lock_path"]) and cur_a["lock_path"] == new_a["lock_path"]
                    same_pid = (
                        bool(cur_a["host_pid"]) and cur_a["host_pid"] == new_a["host_pid"]
                        and cur_a["start_ticks"] == new_a["start_ticks"] and cur_a["boot_id"] == new_a["boot_id"]
                    )
                    if cur_a["lock_path"] and new_a["lock_path"]:
                        same = same_lp
                    elif cur_a["lock_path"] or new_a["lock_path"]:
                        same = False
                    else:
                        same = same_pid
                    if not same and is_anchor_alive(cur_a, proc_root=env["proc"], boot_id_override=env["boot"]):
                        return fail("anchor_already_live", coordination_epoch=ep)
                upd = {"anchor_host_pid": new_a["host_pid"], "anchor_start_ticks": new_a["start_ticks"],
                       "anchor_boot_id": new_a["boot_id"], "anchor_lock_path": new_a["lock_path"]}
                if req.get("refresh_heartbeat"):
                    upd["last_heartbeat_at"] = t
                    upd["expires_at"] = t + row["heartbeat_ttl_s"]
                _up(q, lid, **upd)
        elif act in ("release", "reclaim"):
            if act == "reclaim" and not req.get("force"):
                return fail("reclaim_requires_force", coordination_epoch=ep)
            lid = str(req["lease_id"])
            row = get_r(lid)
            if exp_ep != ep:
                return fail("epoch_mismatch", coordination_epoch=ep)
            if row is None:
                return fail("lease_not_found", coordination_epoch=ep)
            supplied_fence = req.get("fence_token")
            if act == "release" and supplied_fence is not None and (
                type(supplied_fence) is not int or supplied_fence <= 0 or row["fence_token"] != supplied_fence
            ):
                return fail("fence_mismatch", coordination_epoch=ep)
            if act == "reclaim":
                seq = _end(q, lid, t, "released", "reclaim_force", "reclaim_force", row["owner"], {"killed_pids": []})
            elif row["state"] not in ("released", "expired"):
                if row["state"] in ("active", "orphaned_busy") and supplied_fence is None:
                    return fail("fence_mismatch", coordination_epoch=ep)
                quiet = req.get("quiet") is True
                if row["state"] == "queued":
                    seq = _end(q, lid, t, "released", "cancelled_queued", "released", row["owner"], {"quiet": quiet})
                else:
                    lp = [x[0] for x in q("SELECT port FROM ports WHERE lease_id=?", (lid,))]
                    pb, ab, hb = _busy(row, lp, hw, listen, env)
                    if pb or ab or hb:
                        _up(q, lid, state="orphaned_busy", reason="release_observed_busy")
                        seq = _log(q, t, lid, "orphaned_busy", row["owner"], {"ports": pb, "anchor": ab, "hw": hb})
                    else:
                        seq = _end(q, lid, t, "released", "released_clean", "released", row["owner"], {"quiet": quiet})
            seq = max(seq, _expire_queued(q, t))
            _, s2 = _sched_compile(q, t, listen, compile_budget_override, proc_root, cgroup_root, port_ok=port_ok) if row["mode"] == "compile" else (schedule_queued_npu_leases(c, t, hw, listen, port_ok=port_ok) if hw else ([], 0))
            seq = max(seq, s2)
        elif act == "housekeep":
            seq = _housekeep(q, t, hw, listen, env)
            a1, s1 = schedule_queued_npu_leases(c, t, hw or {}, listen, port_ok=port_ok)
            a2, s2 = _sched_compile(q, t, listen, compile_budget_override, proc_root, cgroup_root, port_ok=port_ok)
            seq, resp = max(seq, s1, s2), {"ok": True, "coordination_epoch": ep, "activated_leases": a1 + a2}
        else:
            return fail("unknown_action", action=act)

        if resp is None:
            lser = _ser(q, get_r(lid))
            if hw and lser.get("allowed_phy_ids"):
                hw_warns = [w for p in lser["allowed_phy_ids"] if p in hw and (w := hw[p].health_warning)]
                if hw_warns:
                    lser["health_warnings"] = hw_warns
            resp = {"ok": True, "coordination_epoch": ep, "host_state_dir": sdir, "lease": lser}
        mr = q("SELECT last_pruned_at,writes_since_prune FROM meta WHERE id=1").fetchone()
        pruned = False
        if mr and (t - mr[0] >= 300.0 or mr[1] >= 64 or (seq > 4096 and seq % 64 == 0)):
            q("DELETE FROM leases WHERE state IN('released','expired') AND COALESCE(released_at,expires_at)<?", (t - 7 * 86400.0,))
            q("DELETE FROM events WHERE seq<=(SELECT seq FROM events ORDER BY seq DESC LIMIT 1 OFFSET 4096)")
            q("UPDATE meta SET last_pruned_at=?,writes_since_prune=0 WHERE id=1", (t,))
            pruned = True
        q("COMMIT;")
        fm = 0o660 if um == 0o007 else 0o666
        uid = os.geteuid() if hasattr(os, "geteuid") else 0
        for fp in (db, f"{db}-wal", f"{db}-shm"):
            if os.path.exists(fp):
                with contextlib.suppress(OSError):
                    if os.stat(fp).st_uid == uid:
                        os.chmod(fp, fm)
        resp["pruned"] = pruned
        resp["observation_incomplete"] = obs_inc
        return resp
    finally:
        if c is not None:
            c.close()
        os.umask(old_u)


def main():
    raw = sys.stdin.read()
    try:
        req = json.loads(raw) if raw.strip() else {}
    except ValueError as e:
        print(json.dumps({"ok": False, "error_code": "invalid_json", "message": str(e)}))
        return 2
    kw = {}
    if os.environ.get("MINDIE_HQ_TEST_HOOKS") == "1":
        alias = {"compile_budget": "compile_budget_override", "boot_id": "boot_id_override"}
        kw = {alias.get(k[6:], k[6:]): v for k, v in req.items() if k.startswith("_test_")}
    res = handle_request(req, **kw)
    print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
