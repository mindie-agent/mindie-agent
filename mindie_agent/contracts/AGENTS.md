# `mindie_agent/contracts` — Shared Stdlib Contract Foundation

Inherits [root `AGENTS.md`](../../AGENTS.md). Owns cross-package immutable records, hardware/topology IR, calibration custody, and Ascend operator C-ABI signature registries shared between control-plane services, `profiler`, and `sim`.

## Architectural Invariants
- **Pure Python Stdlib Imports**: Import only Python standard-library modules and relative sibling modules inside `mindie_agent/contracts/` (`scripts/ci/check_monorepo_isolation.py`).
- **Zero Import-Time Side Effects**: Keep modules pure data declarations and deterministic codecs without filesystem, subprocess, or network I/O.
- **Frozen Value Contracts**: Declare records with `@dataclass(frozen=True, slots=True)`, `Enum`, and `Literal` so wire/cache serialization stays deterministic across `profiler` and `sim`.

## Key Subtrees & Responsibilities
- **`ir/`**: Shared hardware topology (`Ascend 910B (A2)`, dual-die `Ascend 910C (A3)`, `Ascend 950DT (A5)`), dtype/layout descriptors, and cross-engine observation/scenario schemas.
- **`abi_signatures.py` & `abi_registry/`**: Authoritative `AbiInvocationSpec` and `AbiSignatureTemplate` packs (`ECOSYSTEM_PACK_BUILDERS` in [abi_registry/__init__.py](abi_registry/__init__.py)) spanning 10 Ascend ecosystems (`cann_aclnn`, `torch_npu`, `triton`, `tilelang`, `ascendc`, `catlass`, `hccl`, `aicpu`, etc.) with globally unique `abi_id` keys.
- **`calibration_custody.py`**: Signed/digest-verified user-space calibration bundle schemas (`$MINDIE_DATA_HOME/calibrations/`) matching target chip generation and interconnect capabilities.
- **Copyright & License (Hard)**: Author clean-room signature specifications under Mulan PSL v2, and MUST NEVER copy or vendor restricted proprietary CANN SDK headers, closed-source binaries, or unattributed third-party code (`../../scripts/ci/check_cann_firewall.py`).

## Verification
```bash
python3 scripts/ci/check_monorepo_isolation.py
ruff check mindie_agent/contracts
python3 -m pytest -q tests/contracts
```
