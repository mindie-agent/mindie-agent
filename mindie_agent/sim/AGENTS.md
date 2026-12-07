# `mindie_agent/sim` — First-Principles Ascend Causal Performance Simulator

Inherits [root `AGENTS.md`](../../AGENTS.md). Isolated 678K-line CPU-only discrete-event performance simulator spanning 5 causal layers (`L0..L5b` + `DEV`), hardware primitives, 56 model catalogs, pluggable runtime stacks, SLA/PD Pareto solvers, and read-only multi-format exports.

## Scoped Subtree Charters (3-Level Hierarchy)
- **L2 Subsystems**: [prediction](prediction/AGENTS.md) (`CanonicalOriginSpine`), [catalog](catalog/AGENTS.md) (models, quant, `_data/`), [stacks](stacks/AGENTS.md) (`RuntimeStackAdapter`), [export](export/AGENTS.md) (read-only `.xlsx`/`.html`/trace/brief).
- **L3 Heavyweight Cores**: [prediction/operators](prediction/operators/AGENTS.md) (20+ operator families & ABI templates), [prediction/runtime](prediction/runtime/AGENTS.md) (discrete-event `Engine` & C11 `engine-arena/2`).

## Core Engine Invariants (`AG001..AG020`)
- **Engine Isolation & Single Primitive SSOT**: Import only `contracts/`, `core/`, and `sim/` (`scripts/ci/check_monorepo_isolation.py`). Keep [`primitives/schema.py`](primitives/schema.py) (`PrimitiveTable`) as the single hardware capacity/rate table (`AG019`) targeting Ascend (`A2`, dual-die `A3`, `A5`) and hardware-neutral `TARGET_BACKEND` (`AG015-C`).
- **Architecture & Reachability Bijection (`AG015`)**: Keep every `.py`, `.c`, `.h`, and `.json` file under `mindie_agent/sim/` mapped 1:1 in [`mindie-sim.md`](../../docs/architecture/mindie-sim.md) and [`mindie-sim.en.md`](../../docs/architecture/mindie-sim.en.md) (`ag015:architecture-manifest` + canonical Mermaid diagram), and reachable from [`__init__.py`](__init__.py) `_REVIEWED_INIT_ALL` or [`hub/leaf_registry.py`](hub/leaf_registry.py) `_DEFAULT_DESCRIPTORS`.
- **Unidirectional Subsystems & Structural Dispatch**: Follow declared `L0 -> L5b` subsystem edges (`check_sim_hub_dag.py`), import peer subpackages via public surfaces rather than private `_*.py` modules (`AG016`), and branch on structural model/hardware traits (`AG014`).
- **Host Compute Safety & Sealed Assets**: Gate multi-candidate sweeps through Pre-Flight ETA admission (`runtime_advisor.py`) and a single flat `BoundedMapPool` v2 (`sweep/mapreduce.py`), emit `mindie-sim-heartbeat/1` frames to `stderr`, express thresholds as semantic `UPPER_SNAKE_CASE` constants (`scripts/ci/sim/check_no_magic_numbers.py`), and seal `_data/*.json` updates in `scripts/ci/l4_asset_deltas.json` (`check_data_sha256.py`).
- **Copyright & License (Hard)**: Stamp Mulan PSL v2 headers on source files, and MUST NEVER copy, vendor, or bundle restricted proprietary CANN SDK headers, closed-source binaries, or unattributed third-party code (`scripts/ci/check_cann_firewall.py`).

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity
python3 scripts/ci/check_sim_decouple.py --phase b4_strict
python3 scripts/ci/sim/check_no_magic_numbers.py --base HEAD~1
```
