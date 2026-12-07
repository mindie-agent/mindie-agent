# `mindie_agent/coord` — Daemonless Cluster Coordination & `HostQueue`

Inherits [root `AGENTS.md`](../../AGENTS.md). Owns the `machines.json` cluster ledger, Ascend `A2` / dual-die `A3` / `A5` topology discovery, container reuse, and daemonless `HostQueue` NPU/port leasing.

## Architectural & Payload Invariants
- **Allowed Imports**: Import only `contracts/`, `core/`, `remote/`, and `coord/` (`scripts/ci/check_monorepo_isolation.py`); keep frozen models and TTL defaults in [api.py](api.py).
- **`HostQueue` Zipapp Budget**: Keep `load_host_queue_payload().size_bytes <= 98,304` bytes (`HOST_QUEUE_MAX_BYTES` in `scripts/ci/pre_gate_check.py`, warning below `1,024 B` headroom) whenever modifying `host_queue*` or `mindie_agent/core/sqlite.py`.
- **Monotonic Fence Tokens & Lease Validation**: Bind device, HBM, compile-slot, and port leases to positive finite TTLs and monotonic `fence_token` values in `host_queue_remote.py` / `host_queue_client.py`.
- **Three-Tier Device Health Admission**: Rank healthy devices as `OK > Warning > Alarm` (attaching `health_warnings` for benign optical/sensor alarms) while failing closed (`lease_devices_unhealthy`) on `Critical`, `Fault`, `Error`, `Offline`, or `Fail`.
- **Address Redaction**: Derive public host identifiers through `public_canonical_host_id()` in [api.py](api.py) so raw IPv4/IPv6 literals stay hashed in diagnostics and telemetry.

## Verification
- Sync CLI (`host`, `probe`, `container`, `lease`) or topology changes with [architecture.md](../../docs/architecture.md) and [cli-and-mcp.md](../../docs/cli-and-mcp.md) (plus `.en.md`).
```bash
python3 scripts/ci/pre_gate_check.py --base HEAD~1
python3 -m pytest -q tests/coord
```
