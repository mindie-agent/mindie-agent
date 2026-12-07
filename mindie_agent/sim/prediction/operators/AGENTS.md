# `mindie_agent/sim/prediction/operators` — Ascend Operator Families & ABI Provenance

Inherits [`prediction/AGENTS.md`](../AGENTS.md) and [`sim/AGENTS.md`](../../AGENTS.md). Owns leaf physics for 20+ governed Ascend operator families (`attention`, `mla`, `paged_mla`, `mla_prolog`, `sparse_indexer`, `linear_attention`, `kda`, `recurrent`, `matrix`, `mx_quant_matrix`, `grouped_moe`, `moe_routing`, `moe_transport`, `mc2`, `collectives`, `hyper_connections`, `diffusion`, `rotary`, `causal_conv`, `sharedkv`, `vector`) alongside `sim/templates/`.

## Modeling & Provenance Contracts
- **Governed Family Packages (`AG001`)**: Put pure Track A kernels in `operators/<family>/` and register their `LeafKernelDescriptor` in [`hub/leaf_registry.py`](../../hub/leaf_registry.py). Receive hardware and ABI evidence through typed inputs.
- **CANN ABI & Physical Work Conservation**: Bind operator dispatches to sealed `_data/abi/cann_abi_matrix_{a2,a3,a5}.json` entries, [`PrimitiveTable`](../../primitives/schema.py) rates, on-chip buffer capacities (`L1`, `L0A`, `L0B`, `L0C`, `UB`, tail panels), and `OwnerScheduleSpec` core schedules.
- **Explicit Capability Gaps**: Surface unmodeled hardware/dtype combinations explicitly via `CapabilityGap` / `UnmodeledCapabilityError` (`scripts/ci/check_no_silent_fallback.py`).
- **Pinned `SourceRef` Provenance & Named Constants**: Anchor K2/K3 kernel templates to approved Ascend upstream repositories with 40-hex commit hashes, repo-relative paths, SHA-256 digests, and inclusive line ranges (`scripts/ci/sim/check_template_provenance.py`), and define thresholds as semantic `UPPER_SNAKE_CASE` constants (`scripts/ci/sim/check_no_magic_numbers.py`).
- **Copyright & License (Hard)**: Author clean-room analytical models from hardware principles and open-source references under Mulan PSL v2, and MUST NEVER copy restricted proprietary CANN SDK code, headers, or closed-source binaries (`scripts/ci/check_cann_firewall.py`).

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/sim/check_template_provenance.py --no-runtime
python3 scripts/ci/sim/check_no_magic_numbers.py --base HEAD~1
python3 -m pytest -q tests/sim/operators
```
