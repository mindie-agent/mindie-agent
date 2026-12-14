# `mindie_agent/sim/prediction/runtime` — Discrete-Event Engine & C11 Arena (`engine-arena/2`)

Inherits [`prediction/AGENTS.md`](../AGENTS.md) and [`sim/AGENTS.md`](../../AGENTS.md). Owns the bounded-window discrete-event causal engine, direction-aware L2 cache residency physics, and the zero-dependency C11 native accelerator ([`_engine_accel.c`](_engine_accel.c) + `_engine_accel_*.h`).

## Engine & C11 Parity Contracts
- **Single-SSA Bounded-Window Discrete-Event Execution (`AG027`)**: Consume lowered pure-SSA `PhysicalKernelOp`/`LeafExecutionProgram` contracts (zero legacy dual-track shims or bare dtype `Slot.of("<dtype>")`), expanding intra-kernel `PipelineProgram` stages lazily as predecessor dependencies clear so memory scales with active tasks, active pipeline windows, and in-flight requests.
- **Direction-Aware L2 Residency & Shared Hardware Units**: Track `(die, allocation, version, sector_interval)` read/write residency and evictions across `memory_physics.py`, `l2_residency.py`, and `engine_submit.py`, charging cold HBM RTT on verified exposed misses and honoring `Device.service_modes` across shared physical units (`Cube`, `Vector`, `MTE1..3`, `Fixpipe`, `Scalar`, `AICPU`, `SDMA`, `STARS`).
- **C11 `engine-arena/2` Bit Consistency**: Keep `_engine_accel.c` (`ABI_VERSION = 2`) and the pure-Python reference engine numerically aligned under `msim_abi_probe` and IEEE-754 `binary64` (`accel_abi.py`, `accel_bridge.py`). When a host lacks a C compiler, record an explicit `DegradedReason` in the execution receipt.
- **Synchronized Architecture Manifest**: Update [`mindie-sim.md`](../../../../docs/architecture/mindie-sim.md) and [`mindie-sim.en.md`](../../../../docs/architecture/mindie-sim.en.md) whenever adding or renaming `.py`, `.c`, or `.h` files (`AG015`).
- **Copyright & License (Hard)**: Keep all C11 and Python sources first-party Mulan PSL v2, and MUST NEVER include restricted proprietary CANN SDK headers or closed-source objects (`scripts/ci/check_cann_firewall.py`).

Directional HBM service for simultaneous normalized read and write times `r` and `w` is `max(r,w) + alpha * min(r,w)`. Directional capacity rows and the linear lower bound clamp the cross coefficient to one. Turnaround above one applies only to overlapping directions on the same die. A P04 read-modify-write throughput counts logical payload once.

## Verification
```bash
python3 -m pytest -q tests/sim/runtime/test_c3_hbm_service.py tests/sim/test_c11_memory_safety_concurrency.py
MINDIE_SIM_ACCEL=python python3 -m pytest -q tests/sim/hub/test_evaluator_engine_physics_parity.py
MINDIE_SIM_ACCEL=c python3 -m pytest -q tests/sim/hub/test_evaluator_engine_physics_parity.py
# Run ASan, UBSan and LSan on Linux with a supported GCC or Clang toolchain.
python3 scripts/ci/test_c11_sanitizers.py
python3 scripts/check_lean_no_sorry.py
```
