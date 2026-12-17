# Third-Party and Converged First-Party Notices

This repository (`Ascend/MindIE-Agent`) is licensed under the **Mulan Permissive Software License, Version 2 (MulanPSL-2.0)**. See [`LICENSE`](LICENSE) for the full license text.

## Converged First-Party Packages

### `mindie_profiler` (`mindie_agent/profiler/`)

- **Origin**: First-party Ascend NPU profiling, memory attribution, ACLGraph diagnostics, operator ABI registry, CANN 9.x MSPTI/aclprof C11 preload shim (`_cann9_capture_shim.c`, `_cann9_capture_mspti.h`), and silicon microbenchmark suite converged into `Ascend/MindIE-Agent` from the standalone first-party `mindie-profiler` codebase.
- **License**: Contributed under the **MulanPSL-2.0** CLA (`SPDX-License-Identifier: MulanPSL-2.0`). Prior standalone releases were published by the same first-party copyright holders under the MIT License; all source files converged into this monorepo are dual-cleared and distributed here under `MulanPSL-2.0`.
- **Native Headers Boundary**: `mindie_agent/profiler/capture/_cann9_capture_shim.c` and `mindie_agent/profiler/capture/_cann9_capture_mspti.h` are 100% first-party C11 sources referencing only POSIX libc and host-installed CANN public headers at runtime compilation time; zero third-party or proprietary headers are vendored in this repository or wheel.
- **Stripped Archive Artifacts**: Historical physical-service dumps, large capture traces, and third-party C++ test fixtures from standalone development history were excluded prior to convergence.

### `mindie_sim` (`mindie_agent/sim/`)

- **Origin**: First-party Ascend NPU 5-layer causal performance modeling, operator/collective lowering, dual-track bounds & optimization solvers, 16-SKU Ascend hardware profiles (`mindie_agent/sim/_data/profiles/ascend.json`), CANN 9.3 shipping ABI and primitive tables (`mindie_agent/sim/_data/{abi,primitives}/`), and optional C11 runtime engine accelerator (`mindie_agent/sim/prediction/runtime/_engine_accel*.{c,h}`) converged into `Ascend/MindIE-Agent` from the standalone first-party `mindie-sim` codebase.
- **License**: Contributed under the **MulanPSL-2.0** CLA (`SPDX-License-Identifier: MulanPSL-2.0`). Prior standalone releases were published by the same first-party copyright holders under the MIT License; all source files converged into this monorepo are dual-cleared and distributed here under `MulanPSL-2.0`.
- **Native C11 Boundary**: `mindie_agent/sim/prediction/runtime/_engine_accel.c` and `_engine_accel_{abi,core,coupled,rates,submit,terms}.h` (along with test sanitizer harnesses under `tests/sim/runtime/native/`) are 100% first-party C11 sources referencing only standard C/POSIX headers at runtime compilation time; zero prebuilt binaries (`.so`/`.dylib`/`.dll`/`.o`), CUDA sources, or third-party native headers are vendored in this repository or wheel.
- **Stripped Archive Artifacts**: Tier-3 observation logs (`data/observations/**`), verification archives (`data/verification/**`), raw primitive captures (`data/primitives/captures/**`), legacy examples/tools/archives, and orphaned or host-specific test fixtures were excluded prior to convergence.

## Framework control names

The feature design catalog (`mindie_agent/feature_design/_data/controls.json`) records setting names,
source locations and first-party mathematical classifications from two Apache-2.0 projects,
[vLLM](https://github.com/vllm-project/vllm/tree/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71)
and [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/03f5fd86a677e95399dae791d0f5a34d8c60d715).
No framework implementation, SDK header or binary is distributed with the catalog.

## Third-Party Dependencies

The following external packages are declared in `pyproject.toml` (not vendored into the repository source tree). When bundled in offline wheelhouses, preserve each upstream distribution's original license and notice files (including YAJL under the `ISC` license where bundled in upstream `ijson` wheels):

| Dependency | Scope | License | Upstream |
| --- | --- | --- | --- |
| PyYAML | runtime | `MIT` | `https://github.com/yaml/pyyaml` |
| packaging | runtime | `Apache-2.0 OR BSD-2-Clause` | `https://github.com/pypa/packaging` |
| Hatchling | build-system | `MIT` | `https://github.com/pypa/hatch` |
| ijson | optional (`streaming`) | `BSD-3-Clause` | `https://github.com/ICRAR/ijson` |
| pytest | optional (`dev`) | `MIT` | `https://github.com/pytest-dev/pytest` |
| types-PyYAML | optional (`dev`) | `Apache-2.0` | `https://github.com/python/typeshed/tree/main/stubs/PyYAML` |
| mypy | optional (`dev`) | `MIT` | `https://github.com/python/mypy` |
| Ruff | optional (`dev`) | `MIT` | `https://github.com/astral-sh/ruff` |
