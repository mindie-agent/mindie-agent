# Feature composition and topology decisions for tuning agents

[中文](README.md) · [Python API](../../../mindie_agent/feature_design/api.py) · [Input contract](../../../mindie_agent/feature_design/domain.py) · [Lean checker](../../../formal/FeatureDesign/Checker.lean)

Fix the problem and candidate domain before reading `joint.can` and `fixed[i].must`. In the example below, a full local Engram replica exceeds die capacity. Survivors fetch rows from the host or distribute the table over DP ranks. Overlapping the shared expert can enter the confirmed frontier only after its independent service is established.

## Start with one request

Save this example as `request.json`. Omitting `--input` or `--output` selects standard input or output. `--verify` sends the verdict to standard error and exits nonzero on failure. Verification defaults to 900 seconds. Set `--lean-timeout` or the Python `timeout` argument for a larger domain. Solving alone needs no Lean installation, inference framework or device runtime.

```json
{
  "schema": "feature-design/2",
  "model": "deepseek-v4.1-flash",
  "hardware": {
    "devices": 32, "hbm_bytes": 68719476736, "host_bytes": 1099511627776,
    "mac_per_s": 240000000000000, "hbm_bytes_per_s": 1600000000000,
    "fabric_bytes_per_s": 392000000000, "ingress_bytes_per_s": 32000000000,
    "collective_round_ns": 100
  },
  "precision": {
    "linear": {"bits": 8, "group_size": 128, "scale_bits": 16, "alignment_bytes": 16},
    "expert": {"bits": 4, "group_size": 128, "scale_bits": 16, "alignment_bytes": 16},
    "lookup": {"bits": 8, "group_size": 128, "scale_bits": 16, "alignment_bytes": 16}
  },
  "workload": {
    "batch": 16, "input_tokens": 32768, "output_tokens": 129,
    "accepted_per_mille": 750, "draft_step_ns": 300000, "draft_weight_bytes": 268435456
  },
  "slo": {"ttft_ns": 12000000000, "tpot_ns": 4000000, "prefill_tps": 48000, "decode_tps": 4000},
  "features": {
    "chunk": [2048], "output_tp": [4], "shared_tp": [4], "local_tp": [4], "vocab_tp": [4],
    "overlap": [false, true], "drafts": [0, 2], "lookup": ["hbm", "host", "shard"]
  },
  "search": {
    "mesh": {"tp": [1], "pcp": [1], "pp": [1], "ep": [32], "etp": [1]},
    "bandwidths": ["ingress", "fabric"]
  }
}
```

```bash
python3 -m mindie_agent.feature_design --input request.json --output report.json --certificate Replay.lean --verify
python3 -m mindie_agent.feature_design --catalog --output controls.json
```

```python
import json
from pathlib import Path
from mindie_agent.feature_design.api import solve, emit_lean_certificate, verify_with_lean

report = solve(json.loads(Path("request.json").read_text(encoding="utf-8")))
print(report["joint"]["can"], report["joint"]["must"]["minimal_feature_sets"])
Path("Replay.lean").write_text(emit_lean_certificate(report), encoding="utf-8")
print(verify_with_lean(report))
```

## Describe the model, workload and budget

- `model` accepts a catalog filename stem, `{"catalog":"…","routed":4}` or an anonymous graph. The adapter reads [model_configs](../../../mindie_agent/sim/_data/model_configs) and extracts the language body where applicable. Provide an explicit graph for ambiguous heterogeneous structures. With zero experts the effective nonzero fanout lies in `[max(0,k-z), min(k,E)]`. An unknown fanout uses the lower bound and requests `model.routed`.
- In the [graph](../../../mindie_agent/feature_design/graph.py), `hidden` is the hidden width. `residual` defaults to one hidden stream and counts the full width for multiple streams. Layers are ordered and zero-based. `matrices` specify `role, rows, cols, copies`. Edges share storage by `(owner, kind)`, including a matching edge at the producer. `width` counts elements, `stride` counts tokens per complete row, `limit` bounds window, selection or table reads, and `mac` counts multiply-accumulates per access. `owners` lists alternative sources. `mla` records heads, non-rotary and rotary dimensions, value width, KV and query ranks, and gating. This example reuses one KV tensor and one selection across two consumers.

```json
{
  "hidden": 2048,
  "layers": [
    {"matrices": [{"role": "attention", "rows": 256, "cols": 2048}],
     "edges": [{"kind": "kv", "owner": 0, "width": 256, "limit": 512, "mac": 4096},
               {"kind": "selection", "owner": 0, "width": 512}]},
    {"matrices": [{"role": "output", "rows": 2048, "cols": 2048}],
     "edges": [{"kind": "kv", "owner": 0, "width": 256, "limit": 512, "mac": 4096},
               {"kind": "selection", "owner": 0, "width": 512}]}
  ]
}
```

- `devices` counts dies. `hbm_bytes` is capacity per die. `host_bytes` covers both pools. `mac_per_s` counts multiply-accumulates. `hbm_bytes_per_s` covers reads plus writes, `fabric_bytes_per_s` is effective outbound bandwidth per die and `ingress_bytes_per_s` is the shared host channel's combined rate allocated to each die. `collective_round_ns` is a per-round cost. An omitted optional service is listed in `missing` when used. Known lower bounds can still exclude the plan. Supply 0 for a known zero round cost.
- For each of `linear, expert, lookup, kv, index, c1, c2`, `precision` accepts `BF16, W8, W4, FP8, MXFP4` or a row layout. Round up groups within each row, round payload, scale and zero planes separately to whole bytes, then align to `alignment_bytes`. Defaults are 8 and 16 bits for C1 and C2, and 2 for `activation_bytes`. `expert_bits` and `kv_bits` replace only the bit width, preserving grouping and alignment.
- `batch` counts requests across the pool. `input_tokens` is the logical prompt length. The first output token belongs to TTFT. `output_tokens=1` requests prefill alone. Decode prices a verification block at the longest context. `query_tile` defaults to 128. `reusable_prefix` reduces work only with `reuse`. Specify hot requests per batch with `hot_jobs` or a fraction with `hot_per_mille`.
- SLO times are in ns and throughput is in tokens/s. With the default `simultaneous=true`, colocated service completes one batch in order and requires `P time × P target / P logical tokens + D time × D target / D committed tokens ≤ 1 second`. Separate pools each have one second. Prefill includes the larger of the two busiest prompt-state endpoints. Set `false` to evaluate each phase separately. This schedule excludes queueing, continuously filled pipelines and OS jitter.

## Select a SKU and real weights

This example fixes 32 dies, TP1, PP1, DP32 and EP32. Only the checkpoint varies. Change just `sku` to compare generations.

```json
{
  "model": "deepseek-v4-pro-0813",
  "hardware": {"devices": 32, "sku": "Ascend950DT"},
  "workload": {"batch": 2, "input_tokens": 1024, "output_tokens": 32, "accepted_per_mille": 750},
  "slo": {"ttft_ns": 1000000000000, "tpot_ns": 1000000000},
  "checkpoints": ["Eco-Tech/DeepSeek-V4-Pro-0813-w4a8", "deepseek-ai/DeepSeek-V4-Pro-0813"],
  "features": {},
  "search": {"mesh": {"tp": [1], "pp": [1], "ep": [32], "etp": [1], "pcp": [1], "dcp": [1]}}
}
```

| SKU | W4A8 | FP8 trunk and MXFP4 experts | Decision |
|---|---|---|---|
| `Ascend910B4` | 55.26 GiB exceeds die capacity | Native modes unavailable | No witness in this domain |
| `Ascend910_9362` | 21.215131 ms TPOT | Native modes unavailable | W4A8 required |
| `Ascend950DT` | 8.881887 ms TPOT | 6.951356 ms TPOT, 48.89 GiB | The second checkpoint reduces TTFT, TPOT and HBM |

The values follow from hardware ceilings and the specified DAG. The cross-recipe flag `joint.worth.quality_equivalence_assumed` calls for a separate accuracy check. Bit-width repacking experiments also require confirmation of `equivalent_precision`.

The [hardware reader](../../../mindie_agent/feature_design/hardware.py) checks the [primitive manifest](../../../mindie_agent/sim/_data/primitives/manifest.json) digest and uses die capacity and AIC/AIV counts from [device profiles](../../../mindie_agent/sim/_data/profiles/ascend.json). Other options include `Ascend910_9382`, `Ascend950PR` and the compatible `Ascend950PR_958b`. DT and PR abbreviate 9582 and 9579 respectively. P01–P04 constrain HBM and on-chip transport, P06 supplies K and throughput per mode, P07–P09 provide Vector limits, and P18 and P20 constrain fabric and host DMA. The table gives a zero startup latency floor. Override individual rates, delays or capacities with fields such as `"cube_ops_per_s":{"bf16":320000000000000}`. The report retains `certified`, `overrides` and `counterfactual`.

- The [quantization reader](../../../mindie_agent/feature_design/quantization.py) uses the 90 actual descriptor keys in the [directory](../../../mindie_agent/sim/_data/checkpoints/curated_checkpoints.json). Omitting precision or choosing `"checkpoint":"default"` selects by model and generation. Missing defaults produce `selection_source=standard_bf16`. Descriptor coverage and graph association are separate counts. Some weights lack graphs, and some graphs have only standard recipes.
- Select one `checkpoint` or `precision`, or combine candidate arrays `checkpoints` and `quant_recipes`. With no separate recipe selection, `"checkpoints":"all"` includes all associated weights plus `BF16, W8A8_DYNAMIC, W4A8_DYNAMIC, W4A16, FP8_MXFP4`. Use `"quant_recipes":"all"` alone for those five standards. Real checkpoints reject edits through `kv_bits` or `expert_bits`.
- Look up each layer in `quantization[i].target` or `.draft`, then read the indexed `.layouts` entry. The ledger preserves rule groups, layer exceptions, auxiliary buffers, closed FAQuant intervals, separate index and KV precision, HF one- and two-dimensional block scales, UE8M0, FP4 experts and native float exemptions. Geometry projections require `assume.project_checkpoint_geometry`. See `notes` for undeclared modules and buffer width assumptions.
- `layout=NZ` pads eligible matrices to `align(rows,256/bits) × align(cols,16)` for storage. Each local multiplication issues `2 × align(M,16) × align(N,16) × align(K,cube_k)` operations. Active experts and the last short chunk round independently. All modes share a Cube, so the model adds each operation count divided by its peak. Unsupported native modes are excluded. Set `"execution":"weight_only"` or append `:weight_only` to a candidate for BF16 issue with Vector Cast and on-chip traffic. W4A8 pays for unpacking to INT8 as well.

## Derive prediction and bidirectional iteration costs

The 51 configurations compose through structural fields. Sliding and full attention can use separate head counts, KV groups, widths and gates. Per-layer masks govern experts, hash routing, compression, block selection, region compression and auxiliary inputs. Selected reads and retained history have separate bounds. A zero-width layer input table allocates no weights. Supply an anonymous graph for unresolved structures.

```json
{
  "model": {"catalog": "kimi-k3.1", "draft": "kimi-k3-dspark-block5"},
  "hardware": {"devices": 128, "sku": "Ascend950DT"},
  "workload": {"batch": 2, "input_tokens": 1024, "output_tokens": 8, "accepted_per_mille": 750},
  "slo": {"ttft_ns": 1000000000000, "tpot_ns": 1000000000},
  "checkpoint": "default",
  "features": {"drafts": [5]},
  "search": {"mesh": {"tp": [2], "pp": [2], "cuts": [48], "ep": [64], "etp": [1], "pcp": [1], "dcp": [1]}}
}
```

With no external draft time or MAC input, `derived_draft` indicates derivation from an internal NextN or DSpark head or a supplied subgraph. The bill covers prediction weights, per-step state and communication, feature transfers across target stages and verification. DSpark predicts a parallel block in one launch. NextN runs serial steps. A predictor catalog name alone prices its subgraph. Acceptance remains a workload input.

```json
{
  "model": "hunyuan-video-dit",
  "hardware": {"devices": 8, "sku": "Ascend950DT"},
  "workload": {"batch": 2, "video_tokens": 1024, "text_tokens": 16, "steps": 3, "cfg_branches": 2},
  "slo": {"ttft_ns": 1000000000000},
  "checkpoint": "default",
  "features": {"context": ["ring", "ulysses"]},
  "search": {"mesh": {"tp": [1], "pp": [2], "cuts": [20], "ep": [1], "etp": [1], "pcp": [4], "dcp": [2]}}
}
```

`bidirectional_iterative` charges full quadratic attention for double- and single-stream layers. Use `video_tokens` or `image_tokens` plus `text_tokens`, or provide total `input_tokens`. Each step has `cfg_branches` branches. The `steps` iterations run in sequence with feedback across stages. The example cuts after layer 20. Ring and Ulysses take about 227.89 and 186.81 ms respectively for the entire task. TTFT bounds the whole job. TPOT is zero. Decode, prefix reuse and pool splitting are unavailable.

## Define the search domain and composition rules

Omit `search` to enumerate colocated grids. Each pool satisfies `TP × DP × PCP × PP = dies` and DCP divides TP × PCP. An EP × ETP bank divides the stage width, contains whole TP groups and nests with the TP × DP plane. Arrays restrict any factor. Optional `cuts` lock an existing placement by prefix layer counts. Dynamic programming enforces capacity and minimizes total crossing bytes, breaking ties by peak residency. If capacity is infeasible, first find the smallest attainable peak. Colocated phases share cuts. Replace `search` with the object below to compare two deployments. Omitting `prefill_devices` enumerates every nonempty split. Restrict the factors for large Cartesian products of independent grids.

```json
{
  "deployments": ["colocated", "disaggregated"],
  "mesh": {"tp": [1], "pp": [1], "pcp": [1], "ep": [32]},
  "prefill_devices": [12],
  "prefill": {"tp": [1], "pp": [1], "pcp": [1], "ep": [12]},
  "decode": {"tp": [1], "pp": [1], "pcp": [1], "ep": [20]}
}
```

Omit both `features` and `space.axes` for automatic planning. Use `"space":{"auto":true,"axes":{"chunk":[0,256]}}` to pin one axis and fill in the rest. Explicit `"features":{}` selects only the default policy. The catalog defines finite choices. Local projection widths compare the baseline with the greatest common divisor of dies, hidden width and relevant matrix rows. Chunking compares the baseline with `query_tile`. Drafts compare off with the head limit allowed by the output length. Enumerate other widths and step counts explicitly. Automatic host placement requires positive host capacity and DMA bandwidth.

See `space.statistics` for [planner](../../../mindie_agent/feature_design/planner.py) counts. Graph, workload and device traits collapse irrelevant axes. Optimistic bounds over remaining choices then check weights plus state, compulsory bytes and ordered rounds for an entire block. Screening follows automatic planning by default. Set `space.prune` to control it separately. Each block gives its `multiplicity`. The accounting identity is `structurally_folded = illegal + hardware_excluded + lower_bound_pruned + exact_candidates`. The exact pass reuses equivalent phase problems. Finally, strict four-objective dominance removes inferior witnesses while preserving every tie. This count is post-cost. All survivors still contribute to Must. The number of rows awaiting verification is `certificate_rows`. Large grids, long sequences and many custom axes increase solve and verification time.

Use `solve_summary()` to split a large domain by topology. Supply a caller-managed CPU process pool for parallel execution or omit `executor` to proceed sequentially. Each worker evaluates all declared axes on one topology. The ordered merge preserves necessities including open cases, minimal edit sets and all frontier ties.

```python
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from mindie_agent.feature_design.api import solve_summary, verify_with_lean

if __name__ == "__main__":
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = solve_summary(request, executor=pool)
    print(result["can"], result["must"], result["worth"]["pareto"])
    if result["selected"]:
        print(verify_with_lean(result["selected"]["report"]))
```

In `feature-design/summary/1`, `can.counts` counts compressed records, while `statistics` tracks combinations covered at each stage. Selection prefers witnesses and then minimizes TPOT, TTFT, HBM, host bytes and plan ID in order. If all survivors are open, `selected` preserves the best conditional point and its missing premises. It is empty if every option is excluded. The outer `plan` retains the original ID. The rebuilt single-point ledger in `selected.report` uses ID 0. The Lean call above verifies that point only. Use `solve()` for a full-domain audit, per-row gaps or switching thresholds.

Explicit `features` defines a Cartesian product. The first value on each axis and the first deployment form the edit baseline. Missing axes use [Policy](../../../mindie_agent/feature_design/domain.py) defaults. `space` preserves the enumeration order. The [declarative catalog](../../../mindie_agent/feature_design/_data/controls.json) includes the full rules behind these examples.

| Axis | Mathematical effect and engineering mapping |
|---|---|
| `local_tp, output_tp, shared_tp, vocab_tp` | Shard input, output, shared expert and vocabulary projections. The first three map to `qkv_iproj_tensor_parallel_size, oproj_tensor_parallel_size, shared_expert_tensor_parallel_size` under `additional_config.finegrained_tp_config`. Vocabulary partitioning covers both embedding and lmhead. Zero for input, output or vocabulary inherits global TP. |
| `lookup=hbm/host/shard, lookup_tp` | Replicate the table, fetch host rows or shard across DP. See `additional_config.engram_config.cpu_offload` and `embedding_across_dp`. The default shard group covers all DP ranks. PLE requires adaptation. |
| `kv=resident/offload/hisparse, weight_offload` | Retain KV, restore full history or restore selected rows. Keep selectors and indices on device. Charge weights, lookup rows, KV refill and writeback to the shared host port. Adapt `--attention-config` and `--kv-transfer-config` for HiSparse. |
| `mla=expand/decode/absorb` | Expand, absorb on decode only or absorb on both phases. Mixed colocated service stores both forms. The `additional_config.enable_mlapo` hint requires checking matrix layout and lifetime. |
| `prepare=resident/online, chunk, reuse` | Keep prepared matrices or convert per chunk. Map chunking to `--enable-chunked-prefill` and `--max-num-batched-tokens`. Derive the full batch limit from the per-request chunk size. Prefix hits reduce suffix work. |
| `eplb, hot_copies` | Adjust peak hot and cold work and replica slots. See `--enable-eplb` and `--eplb-config`. |
| `overlap, comm_overlap, dual_batch, mega_moe` | Shared-expert streams, tiled transfers, two microbatches and fused ownership. `additional_config.multistream_overlap_shared_expert` conflicts with a MegaMoE kernel that owns the shared output. `VLLM_DISABLE_SHARED_EXPERTS_STREAM=0` is an alternative. |
| `drafts` and pool splitting | `--speculative-config` specifies the MTP draft count. P/D needs matching `--kv-transfer-config` producer and consumer endpoints. |
| Weights, cache and chip | `--model`, `--quantization ascend` and `--quantization-config` identify the weights and layer rules. Uniform C8 uses `--kv-cache-dtype int8`. Mixed caches use `auto` and a per-owner adapter table. Check `additional_config.fp8_mode`, NZ, Vector and SKU requirements. |
| Draft, block sparsity and context | `--speculative-config` carries the model, block size and target indices. `--attention-config` carries layer groups, candidate blocks and local windows. Ring and Ulysses require adaptation. |

The [snapshot sources](../../../THIRD_PARTY_NOTICES.md) cover 5,750 sites including 1,861 declarations. Counts for environment variables, CLI, `additional_config`, config fields and extension references are 686, 992, 237, 3,438 and 397. The 70 primitives and their conditions describe effects, resources, prerequisites and conflicts. `generic` identifies a general mechanism, `needs_adapter` flags an engineering check, and `implementation.*` describes implementation work. `bind` supplies a remaining parameter description. `alternative` marks a substitute. References, diagnostics and retired items retain provenance. Backend version support does not filter the mathematical search.

## Read the ledger and decisions

The [algebra](../../../mindie_agent/feature_design/algebra.py) interns matrix blocks, jobs and layer bills. `ledger.term_columns` and `ledger.work_columns` define the order of `terms` and job `work` respectively. Reconcile the original multiply-accumulates with `raw_mac`. Inspect `effective_cube_ops`, `cube_ticks`, `dequant_bytes` and transport bytes for padding loss and bottlenecks. `ledger.storage` preserves per-layer weights and state. `ledger.layers` records device weights, cache, host weights, host cache, workspace, final state, prompt state, and job ID. `ledger.routing` records routing inputs, peaks, touched slots and packets per microbatch. Stage intervals are half open.

- Default precedence is projection, selection, refill, attention, reduction, dispatch, routed compute and combine. An arithmetic kernel can use MAC and HBM together. A parallel join takes the maximum of the branch times and each shared port's aggregate work time. Confirm `independent_shared, independent_tiles, dual_batch_service` as applicable. PCP exchanges new history across query stripes and forwards boundary states for recurrent layers. Two microbatches share immutable tables. Traffic uses the busiest die in a group. Ring AllReduce pays `2(w−1)` rounds and each All-to-All pays `w−1`. Routing assumes balanced source/destination incidence, one vector per remote job and evenly divided hot copies. Switch contention is outside the model.
- MLA changes per-position-pair work from `heads × (rope + nope + value)` to `heads × (rope + 2 × rank)`. The same transformation updates Q, KV expansion, O, activation traffic and residency. A gate between V and O preserves a separate V projection. KPool treats incomplete tails separately. `sparse_union_per_mille` controls incremental verification rows. With external pricing each draft step takes the larger of `draft_step_ns` and its declared MAC and weight service. `accepted_per_mille` is mean acceptance per draft position. Strict gain requires total verification time below baseline time multiplied by the effective committed count.
- The [pipeline solver](../../../mindie_agent/feature_design/topology.py) charges each `(producer,kind,cut)` once. For full writer masks, nearest writers give the existence bound. Assigning earliest unused writers in reverse reader order gives the worst case. Arbitrarily restricted sources use a conservative envelope with `exact_source_bounds=false`. `source_bounds` includes robust cuts and violations. Use `assume=["nearest_full_index"]` only after confirming this rule.
- **Can** assigns each `plans[id]` a `witness`, `open` or `excluded` status. These correspond to satisfying the mathematical constraints, outstanding premises, and structural conflicts or violated inequalities. `missing` names required evidence. `reduce_by=[numerator,denominator]` is `(demand−limit)/demand`. `tps_upper` is a rational logical token rate. `window_capacity_tps` holds the opposite target constant and tests only the service window.
- **Must** fixes a grid in `fixed` and joins the declared domain in `joint`. Open rows participate in common settings, minimum levels and inclusion-minimal edits. `forced_mechanisms` only reports axes that varied. An empty survivor set yields common gaps and the least possible maximum reduction. `vllm_feature_mapping` and `operator_and_system_targets` refer to concrete plans.
- **Worth** filters confirmed witnesses by strict Pareto dominance on per-die HBM, total host memory, TTFT and effective TPOT. At a common workload the latter two also determine throughput ceilings. The capacity curve tracks the first and strictly faster decode solutions with these fixed cuts. Request `hbm, fabric, ingress` in `search.bandwidths`. Bandwidth and round thresholds test adjacent integers against deadlines and shared windows with all other inputs fixed. `-1` means that relaxing this resource alone cannot meet the time target. `mtp` gives the minimum accepted count and per-mille threshold for strict gain.

## Reproduction and certificate scope

```bash
(cd formal && lake build && lake env lean AxiomCheck.lean)
lean -s131072 Replay.lean
MINDIE_REQUIRE_LEAN=1 python3 -m pytest -q tests/test_feature_design.py
```

The [pressure tests](../../../tests/test_feature_design.py) use the example's engineering budget. GLM-5.3 uses 64 dies and the others 32. Qwen uses a 128 Ki prompt and 48 s TTFT. The others use 32 Ki and 12 s. All require 4 ms TPOT with simultaneous 48k prefill and 4k decode tokens/s. Hardware peaks, draft service, hit rates and confirmed concurrency are inputs. This table covers only the tested TP1, DP=EP, PP1 feature domains.

| Model | Witness / open / excluded | Decision |
|---|---|---|
| DeepSeek V4.1 Flash | 4 / 4 / 4 | Shard Engram or use the host. Host with two drafts needs 539‰ for strict gain. |
| Kimi K3.1 | 0 / 0 / 16 | Every combination exceeds the decode HBM budget. The common reduction bound is about 69.92%. |
| GLM-5.3 | 0 / 0 / 32 | Even the best shared window needs about 2.60% reduction. At 44k both witnesses require absorption, O16, shared overlap and four drafts. |
| GLM-5.3 Flash | 2 / 2 / 8 | Decode absorption and two drafts are mandatory. Absorption in both phases reaches the confirmed frontier. |
| Qwen4-35B-A3B | 6 / 6 / 0 | PLE can be resident, sharded or on the host. In a separate host PLE case without drafts, HiSparse and resident KV switch near 1.59 and 4.09 GiB. |

The automatic pool experiment keeps the DeepSeek budget and raises the prefill target to 100k. It uses host lookup, no drafts and independent shared experts. Restrict only TP, PCP, ETP and PP to 1 in each of `mesh`, `prefill` and `decode`. Allow both deployments and omit `prefill_devices`. All 31 nonempty splits plus colocation yield 439 candidates. All six witnesses require 12P/20D. Prefill EP can be 6 or 12 and decode EP can be 5, 10 or 20.

The [exporter](../../../mindie_agent/feature_design/certificate.py) emits standalone Lean 4.14.0 source. Kernel reduction via `by decide` checks meshes, coverage, packing and matrix costs, routed work, serial and parallel ledgers, crossings, optimal contiguous cuts, handoff, SLOs, reduction fractions, necessities, minimal edits, frontiers and thresholds. The kernel also checks mode admission, tile and tail rounding, rational time on a shared Cube, Vector unpacking, layer bindings and caches, lower-bound exclusions of mixed-radix suffixes and grouped Pareto merging. Each theorem's `#print axioms` permits only `propext`, `Classical.choice` and `Quot.sound`. Tests require kernel rejection of altered modes, peaks, exemptions, cache, alignment, Cast, exclusions and statistics.

The premises include graph extraction, structural applicability, raw tensor shapes, non-matrix access counts, operator dependencies and service assumptions. The certificate cannot establish backend implementation, observed latency or accuracy. Changes in quantization width require separate `equivalent_precision` evidence. Confirm only supported premises in `assume`.

## Hardware quantiles and stochastic demand

Point requests retain `feature-design/2`. Specify `feature-design/3`, an `envelope` or a distribution to request intervals. For an existing point request with an SKU, use `solve_envelope` or CLI `--envelope`. An overridden peak cannot borrow a measured distribution.

```python
from mindie_agent.feature_design.api import solve, verify_with_lean

q = dict(
    schema="feature-design/3", model="glm-5.3",
    hardware=dict(sku="Ascend910_9382", devices=32),
    search=dict(mesh=dict(tp=[1], dp=[32], ep=[32], pp=[1])),
    envelope=dict(rate_quantile="p05", latency_quantile="p95", tail_risk="1e-2"),
    workload=dict(batch=32, input_tokens=8192, output_tokens=128,
                  routing=dict(model="hotspot", hot_per_mille=180),
                  accepted_per_mille=[800, 950], prefix_hit_per_mille=[100, 700],
                  sparse_union_per_mille=[50, 800]),
    features=dict(reuse=[True], eplb=[True], hot_copies=[4], drafts=[2]),
    slo=dict(ttft_ns=3000000000, tpot_ns=100000000),
)
report = solve(q)
print(report["joint"]["can"], report["plans"][0]["thresholds"])
print(verify_with_lean(report))
```

The [hardware adapter](../../../mindie_agent/feature_design/hardware.py) checks each table digest. Every tier prices the same placement. The service model charges one P18 startup per ordered communication round, one P06 barrier per Cube leaf and one P20 synchronization per D2H leaf. These are testable assumptions. Empirical rates round down and delays round up. The physical tier retains certified integer peaks and latency floors. Rate choices are p05 and p50. Latency choices are p50, p95 and p99. P18 defaults to the table service. Set `fabric_scope` to `d2d_intra_node` or `d2d_intra_package` for a scoped service. Missing startup measurements stay unknown. The default `active_cast_aivs` includes every AIV on the die. A smaller count conditions the entire comparison on that limit.

The [tail calculations](../../../mindie_agent/feature_design/tails.py) use integers and rational numbers. Risk per step defaults to 10 per mille. Set `tail_risk_per_mille` or give `tail_risk` as an exact decimal or fraction string. Routing and acceptance split the budget equally when both are present. Each phase is assessed separately.

- `routing.model=uniform` or `hotspot` assumes independent assignments. With hotspot mixture mass h, c copies and EP width e, the busiest rank has probability at most h/c+(1−h)/e. EPLB can reduce this to max(1/e,h/c) if it redistributes cold traffic. For n trials the falling factorial ratio (n)ₘ pᵐ/(k)ₘ bounds the chance of at least k hits, with m capped at 256. Allocate risk over waves, microbatches, chunks, expert banks and ranks by a union bound. Cap hits at n. The central scenario rounds up the largest mean. Correlated top-k selection and bursts require validation of this law.
- Scalar `accepted_per_mille` preserves the mean fraction of draft positions committed. An interval specifies conditional success per position until the first rejection. Position j succeeds with probability pʲ. Under independence across requests, bounding failures by prefix gives a lower bound on batch-average commits. The central scenario sums geometric terms at the interval midpoint. The physical tier keeps every possible commit. `commits.expected` gives the two expected values.
- Sparse union and prefix hits accept closed per-mille intervals. With `reuse`, at least the final prompt position remains. Chunk ends and query stripes can break endpoint monotonicity. Evaluate their extrema over integer per-mille values and the midpoint.

## Reading interval decisions and proofs

Each entry in `plans[i].points` for `optimistic / median / conservative` identifies the roots, capacities, commits and times. If a used lane lacks a full distribution, empirical `timing=null`. Only `conditional_at_missing_floors` shows the calculation holding the unknown service at its physical bound. A p50 alone, an unsealed high CV or an unmeasured lane cannot establish a complete band. Hardware measurements are marginal quantiles. Robustness is conditional on all relevant services meeting their stated levels together. Workload risk excludes service failures. Neither empirical scenario is a measured end-to-end quantile.

| Plan status | Decision |
|---|---|
| `excluded` | The physical tier exceeds an SLO or capacity with conditional violation probability 1. Structural conflicts, unsupported modes and screening have separate reasons. |
| `open` | The physical tier passes while a premise or an active calibration is missing. |
| `quantile_sensitive` | The physical tier passes and the conservative tier fails. |
| `robust_witness` | Every required premise and distribution is present and the conservative tier passes. |

For each fixed grid and the joint domain, Must covers all surviving choices and separately the robust subset. Worth exposes optimistic and robust frontiers. `thresholds.single_lane` holds other conservative services fixed and reports a minimum integer rate, percentage of peak or maximum delay. `joint_recovery_per_mille` is the least common movement from conservative service toward peak. If repair requires multiple lanes, `joint_lanes` lists one set whose members are individually necessary given the others. MTP uses `minimum_per_mille` for strict gain and `minimum_slo_per_mille` for feasibility. A threshold of 1001 means no value in range works.

The [interval theorem](../../../formal/FeatureDesign/Interval.lean) orders arbitrary serial and parallel expressions when work, rounds and latency increase weakly and positive rates decrease weakly. The [tails](../../../formal/FeatureDesign/Tails.lean), [routing](../../../formal/FeatureDesign/Routing.lean) and [selection](../../../formal/FeatureDesign/Selection.lean) checkers cover moments, risk allocation, grouped padding, traffic, domain coverage, timing, verdicts and adjacent threshold values. Raw workload, graph structure, external premises and calibration applicability remain inputs.

## Reconciling device windows and exporting calibration work

The [bridge](../../../mindie_agent/integrations/feature_trace_reconcile.py) uses the Profiler reader, event classification and collective deduplication. Use zero-based data `rows`, device `time_ns` or numeric native `steps`. All windows and layer ranges are half-open and select one device. This example isolates the independent 16K capture. The SKU suffix, PP3 placement and layer index are conditional projections.

```python
from pathlib import Path
from mindie_agent.integrations.api import TraceWindow, reconcile_feature_trace, verify_feature_trace
from mindie_agent.feature_design.api import calibration_workorders, workorders_markdown

csv = Path("tests/profiler/fixtures/attention_cache_contracts/a5_kimi_mla31.csv")
q = dict(model="kimi-k3", checkpoint="Eco-Tech/Kimi-K3-w4a8",
         hardware=dict(sku="Ascend950DT_9582", devices=24),
         search=dict(mesh=dict(tp=[8], pp=[3], dp=[1], ep=[8], etp=[1], pcp=[1], dcp=[1])),
         workload=dict(batch=1, input_tokens=16384, output_tokens=2),
         features=dict(mla=["decode"]), slo=dict(ttft_ns=1200000000000, tpot_ns=5000000000))
window = TraceWindow("decode", "rows", 1, 2, "excerpt", 3, 4)
trace = reconcile_feature_trace(csv, q, window, plan_id=0)
print(verify_feature_trace(csv, q, window, trace))
orders = calibration_workorders([trace], inventory_skus=["Ascend950DT_9582"])
print(workorders_markdown(orders))
```

An `excerpt` compares matched slices and assigns empty time to unobserved coverage. Only complete contiguous `layers` or a `phase` can identify internal launch gap candidates. Compare full kernel durations and charge overlap once to the earliest starting event. Clipped rows, partial matches and unresolved grouped excess cannot establish single-primitive degradation. Check the host timeline before attributing a device gap to synchronization or launch.

The [reconciliation proof](../../../formal/FeatureDesign/Residual.lean) checks clipping, exclusive time, classification and conservation. Wall time equals uncovered time, internal gaps, fragmentation or copy tax, exposed single-kernel overrun and remaining busy time. A shortfall below the physical floor raises a separate alert without reducing busy time. The Kimi row took 23,872 ns. The absorbed projection has a 5,203 ns conservative cost. Expansion has a 55,058 ns floor, prompting checks of layout, visible history and residency. `verify_feature_trace` first replays the original capture and request.

`mindie-calibration-workorder/1` groups evidence by SKU, primitive, metric and bound kind. P21 through P24 propose strided sparse gathers, multistream contention, message regimes and ragged expert dispatch. Each task records shapes, strides, message sizes, concurrent pipes, units and linked decision IDs. CLI `--workorders workorders.json --workorders-md workorders.md` exports decision triggers and SKU inventory gaps. Preserve raw samples and controls per cell, independently establish the physical bound, then replay the linked choices. Export leaves the primitive tables intact.

## Calibration overlays and order across regimes

The loader discovers `mindie_agent/feature_design/_data/calibration_overlays/*.json` by SKU. Set `envelope.calibration_overlay` to one file or use `base` to replay the original table. An explicit file must match the requested SKU. The loader checks `mindie-calibration-overlay/1`, the UTC timestamp, provenance and digest syntax, units, sample counts, quantile order and primitive geometry. It rejects duplicate keys, duplicate regimes and nonfinite values. The certificate retains the original JSON and its digest. The capture owner supplies evidence for the raw samples and the lease.

```python
from pathlib import Path
from mindie_agent.feature_design.api import quantile_envelope

sku = "Ascend910_9362"
original = quantile_envelope(sku, overlay="base")
table = quantile_envelope(sku, overlay=Path("samples.json"))
assert all(a.optimistic == b.optimistic for a, b in zip(original.lanes, table.lanes, strict=True))
```

Supplements fill missing empirical bands only. Measured lanes, physical peaks and the `excluded` set stay fixed. P21 discounts only the selected reads. P22 matches the concurrent pipes and solo duration, scales the longest branch and retains the shared resource constraint. P23 matches the collective, rank count, fabric and message size. A whole-message time that includes startup competes with the base cost through a maximum. P24 charges only the nonnegative excess over a uniform grouped run for ragged expert groups. When median and tail workloads enter different regimes, price both at conservative service levels and keep the maximum. A measurement from a different bin cannot establish coverage beyond the sampled range.

The [calibration proof](../../../formal/FeatureDesign/Calibration.lean) establishes interval order, hard-bound invariance, closure of the last missing premise, workorder contraction and nonincreasing unexplained residuals. The `closure` record lists status counts, resolved plans and outstanding metrics. Unconfirmed structural assumptions keep a plan `open`. Each charge retains `baseline_theory` and `theory`. Missing service leaves the exposed excess above the physical floor unexplained. A measured single kernel uses the exposed excess above the conservative endpoint. The difference, `resolved_ns`, stays separate from the wall-time partition. Completed metrics and matched probes leave the queue. Uncovered geometries remain pending.

The [corpus matrix](../../../tests/feature_design/trace_matrix.py) partitions 44 device CSVs into 112 disjoint row windows. A separate step summary has no operator rows. Model identity, SKU suffix and deployment are conditional projections for anonymous captures. Each replay reads the source again and checks the digest, normalization, event partition and wall-time conservation before Lean 4.14.0 verification. Version 3 of `controls.json` stores column dictionaries and shared DEFLATE tables. A canonical digest over every field of all 5,750 controls checks lossless decoding.
