# `mindie_agent/sim/catalog` — Model Architectures, Streaming Quantization & `_data/` Assets

Inherits [`sim/AGENTS.md`](../AGENTS.md). Owns model structural loaders, KV/recurrent/draft cache topology descriptors, bounded-memory quantization parsing ([`quant.py`](quant.py), [`checkpoint_reader.py`](checkpoint_reader.py)), and governed JSON catalogs under `mindie_agent/sim/_data/`.

## Catalog & Asset Contracts
- **Trait-Driven Model Parameterization (`AG014`)**: Express the 56 built-in architectures (`_data/model_configs/*.json` + checkpoint profiles covering MHA/GQA, `MLA`, `DSA` Lightning Indexer, `GDN`/`KDA`, `MoE`, `Engram`, `MTP`/EAGLE, ViT, DiT) and 5 session workloads (`_data/workloads/*.json`) via declarative config traits rather than model-name conditionals in Python code.
- **Bounded Streaming Quantization (`CheckpointQuantMap`)**: Stream large (`> 50 MiB`) ModelSlim `quant_model_description*.json` and HuggingFace `quantization_config` descriptors (`BF16`, `FP16`, `W8A8`, `FP8`, `MXFP8`, `MXFP4`, `W4A8`, `FlatQuant`, `AWQ`, `GPTQ`, per-layer/per-expert overrides), raising explicit `ModelingError` on unrecognized quantization tags.
- **Typed Frozen Model Contracts & `DTypeCode` (`AG026`, `AG027`)**: Hydrate catalog JSON strictly into frozen typed `ModelSpec` sub-records (`ModelCoverageReport`, `ModelCachePolicy`, `ModelLoweringHints`) and `DTypeCode` enums (zero untyped config key-value bags or bare `Slot.of("<dtype>")`).
- **Sealed `_data/` SHA-256 Lock & Manifest Bijection**: Whenever adding or modifying `sim/_data/**/*.json` (keeping `_data/abi/abi_schema_manifest.json` free of `source_recipe`/`temp_legacy`/`legacy_tag` per `AG027`), update both `scripts/ci/l4_asset_deltas.json` (with explicit provenance reason for `check_data_sha256.py`) and `ag015:architecture-manifest` in [`mindie-sim.md`](../../../docs/architecture/mindie-sim.md) + [`mindie-sim.en.md`](../../../docs/architecture/mindie-sim.en.md) (`AG015`).

## Verification
```bash
python3 scripts/ci/check_data_sha256.py
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_cli_abi_docs_parity.py
python3 -m pytest -q tests/sim/catalog
```
