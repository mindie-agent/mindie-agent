# `mindie_agent/sim/stacks` — Pluggable Runtime Stack Adapters

Inherits [`sim/AGENTS.md`](../AGENTS.md). Encapsulates framework-specific lowering rules, graph capture buckets, cache block decoupling, and launch-script codecs behind the inversion-of-control stack protocol ([`../ir/stack_protocol.py`](../ir/stack_protocol.py)).

## Stack Firewall & Adapter Contracts
- **Inversion-of-Control Boundary (`check_sim_decouple.py`, `AG017`)**: Keep all framework-specific flags, environment variables, fusion schedules, and `StackLoweringPlan` construction inside `sim/stacks/` (`vllm_ascend/`, `diffusion_native/`, `ideal_target/`, `raw_eager/`), registered via [`registry.py`](registry.py) (`mindie_agent.sim.bootstrap` entrypoint in `pyproject.toml`).
- **Typed `SealedStackState` & Strict Release Isolation (`AG026`, `AG027`)**: Emit all stack/parallel/graph/quant policies through typed `SealedStackState` (using typed `StackReleasePin` and `DTypeCode`, never raw `str` revisions or bare `Slot.of("<dtype>")`) + `CannVersionSpec.build_patch` + frozen `Software` sub-contracts, strictly isolating RC vs Nightly behavior with zero untyped config key-value bags or dual-source legacy fallbacks.
- **Four Built-In Stack Profiles**:
  - **`vllm_ascend/`**: Default LLM/VLM stack owning operator fusions, speculative decoding, `ACLGraph` `CaptureBucketRule` (`FULL_DECODE_ONLY` normalization), `CacheStateABI.kernel_block_size` vs allocator `kv_block_size`, and `--from-script` parsing/emission.
  - **`diffusion_native/`**: DiT denoising steps, VAE codecs, and conditioning branches without autoregressive KV-cache assumptions.
  - **`ideal_target/` & `raw_eager/`**: Hardware-realizable upper-bound fusion reference (preserving on-disk quantization precision) and unfused eager baseline.
- **Path Redaction**: Redact local user home/checkpoint paths to `<redacted>` across all emitted launch bundles, receipts, and error messages.

## Verification
```bash
python3 scripts/ci/check_sim_decouple.py --phase b4_strict
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 -m pytest -q tests/sim/stacks
```
