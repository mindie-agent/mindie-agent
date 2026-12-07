# MindIE-Sim Closure Specification and Formal Contracts

[中文](./mindie-sim-closure-spec.md) · [MindIE-Sim Architecture](./mindie-sim.en.md) · [Architecture](../architecture.md) · [Verification](../verification.md) · [Glossary](../glossary.md)

This specification defines the single cross-four-end mechanical closure contract (`Lean 4 theorems`, `bilingual spec`, `Python production contracts`, and `independent oracles + lock tests`) for `mindie_agent/sim` and `mindie_agent/profiler/reconcile`. All `34` governed invariants are keyed by unique `INV-*` identifiers.

---

## 1. Single-Root Causal Pipeline and Six Anti-Split-Brain Theorems

Let raw inputs be `X = (ModelSpec, RawCheckpointHeader, Hardware, Stack, StepRequest)` and deterministic runtime scenario context be `z`. Simulation across the repository is constrained to a single bypass-free composite mapping:

1. **Theorem 1 (Total-Typing Algebraic Closure)**: All modules in `mindie_agent/sim` are governed by `LOCKED_TOTAL_TYPED_DIRS` and `TT01–TT08`; untyped operator `.metadata` string bags and `field(compare=False)` hidden sidecars are forbidden.
2. **Theorem 2 (Source Obligation Conservation and Producer-Port Closure)**: Independently of `frontend/` node generators, `(X, z, E)` constructs a source parameter and state-effect obligation ledger `Lambda`, asserting `obligations(G0) == Lambda` (including per-layer `bias`/`scale`, persistent weight/KV buffers, and unread KV state writes) and rejecting dangling producer ports.
3. **Theorem 3 (Single Writer per Step Coordinate)**: Each `(scope, layer, projection_or_expert, port, feature)` coordinate has a single writer `ResolvedStepEnvironment`; downstream consumers receive read-only projections with coordinate-level consistency verification.
4. **Theorem 4 (Single Typed Logical Graph and Transformation Witnesses)**: Graph rewrites and `legalize_physical_plan` must verify role-tagged external port bijections, operator algebraic laws (including transpose and reduction order), affine address validity, and ABI contiguity/stridedness.
5. **Theorem 5 (Sealed Plan Contract and Cross-Process Byte-Only Replay)**: Complete execution bindings, static residency, and actual `LeafExecutionProgram` objects are sealed into `PhysicalKernelPlan`; `evaluator` reads no unsealed external state `Z`, reproduces identical `receipt_sha256` from declared plan fields/bytes alone, and is anchored by independent oracles.
6. **Theorem 6 (Single Receipt Constructor and Observation Invariance)**: `EvaluatedOriginReceipt` is produced only by the single evaluation throat, with all SDK/CLI/Export views acting as pure read-only projections; replacing any `Obs` row leaves the predicted nominal graph, ABI verdict, and `(P.sha256, R.sha256)` strictly invariant.

---

## 2. Four-End Mechanical Linkage Contract (INV-* Primary Key)

Every `INV-*` primary key must stay synchronized across all four ends:

- **Lean formalization** groups 73 historical and 210 Wave 5C2 theorems into 283 closure theorems. The axiom target checks all 283 alongside 37 core theorems on Lean 4.14.0 and requires zero `sorryAx` and zero custom axioms. [Axiom checks](../../formal/AxiomCheck.lean)
- **Bilingual Specification**: This document and `docs/architecture/mindie-sim-closure-spec.md` must share exact 1:1 `##` H2 counts and the exact same ordered `34` `### INV-*` sections, contain zero local machine absolute paths, and use only RFC 5737 / `.example` placeholders.
- **Python Production Contracts**: Owned by real production modules and qualified symbols with target closure wave `closes_in` registered in `tests/sim/spec_oracle/closure_manifest.json`; closed waves must carry explicit `INV-*` tags in production owner source and have zero unlocked files remaining in their wave slice.
- **Independent Oracles and Lock Tests**: `tests/sim/spec_oracle/oracles.py` uses Python stdlib only for decoupled reference calculations, and `tests/sim/runtime/test_formal_lean_locks.py` enforces four-end bijection, real oracle invocation, and schema-matched red-to-green monotonic ratchets.

---

## 3. Thirty-Four Formal Closure Invariants (INV-*)

### INV-SCALE-SPAN

- **Inputs and Units**: Global 1D tensor half-open interval `[lo, hi)` (element index, `Nat`) and global pre-sharding group width `g` (elements per group, `Nat`).
- **Mathematical Rule**: For `lo < hi` and `0 < g`, covered global quantization groups correspond bijectively to `[lo / g, (hi - 1) / g]` with cardinality `(hi - 1) / g - lo / g + 1`; unaligned translation changes covered group counts, forbidding span-length-only formulas.
- **Lean Theorems**: `quotient_image_interval`, `scale_group_enumeration`, `scale_group_cardinality`, `globalScaleGroups_empty`, `scale_group_translation`, `unaligned_translation_changes_count`.
- **Production Owner and Test**: `mindie_agent.sim.ir.linear_sharding:derive_reshard` · `oracle_global_scale_groups` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_scale_span`.
- **Measured Baseline and Closure Wave**: Span `[3, 7)` (`g = 4`) crosses two groups (`6 B` wire traffic), whereas baseline drops start offset (`5 B`); closes in `5B2`.

### INV-POINTWISE-GATE

- **Inputs and Units**: Threshold percentage `limit_pct` and unrounded `(predicted, observed)` pairs.
- **Mathematical Rule**: Pointwise bounds imply the aggregate sum bound, whereas aggregate mean pass never implies pointwise compliance; `(0, 0)` evaluates uniformly to measurable `0.0%` across all gate helpers.
- **Lean Theorems**: `pointwise_implies_sum_bound`, `aggregate_converse_fails`.
- **Production Owner and Test**: `mindie_agent.profiler.reconcile.law5_and_waterfall:grade_accuracy` · `oracle_pointwise_gate` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pointwise_gate`.
- **Measured Baseline and Closure Wave**: Nine `0%` points plus one `7%` outlier pass the `6%` tier via `0.7%` mean, while `effective_ape_pct(0.0, 0.0)` raises an invalid-duration error; closes in `5A`.

### INV-WINDOW-GROUP

- **Inputs and Units**: Time-ordered observed kernel records keyed by stream/step window identifiers.
- **Mathematical Rule**: Adjacent prefix run counts never exceed full-sequence key counts and are strictly smaller whenever the target key reappears after an interleaved key; completeness holds iff step metadata is non-empty and all boundary flags hold.
- **Lean Theorems**: `prefix_count_le_full`, `prefix_count_strict_iff_reappearance`, `window_complete_iff`.
- **Production Owner and Test**: `mindie_agent.profiler.reconcile.layers:select_scoped_window` · `oracle_select_window` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_window_group`.
- **Measured Baseline and Closure Wave**: Interleaved `A1, B1, A2` truncates to `1` record, and empty step metadata vacuously reports `complete`; closes in `5A`.

### INV-PLAN-IDENTITY

- **Inputs and Units**: Layer-indexed role obligations `{(layer_idx, role)}`.
- **Mathematical Rule**: Layer-indexed obligation encoding is injective; moving an obligation from layer `l0` to `l1 != l0` changes the canonical obligation ledger and checkpoint digest.
- **Lean Theorems**: `layer_indexed_injectivity`, `moving_layer_obligation_changes_ledger`.
- **Production Owner and Test**: `mindie_agent.sim.catalog.checkpoint_reader:read_modelslim_description_mapping` · `oracle_layer_obligation_ledger` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_plan_identity`.
- **Measured Baseline and Closure Wave**: Relocating `input_layernorm.bias` from layer `0` to layer `1` yields equal mappings (`bias_layer0_eq_layer1 = true`); closes in `5A`.

### INV-CONSERVATION-PHANTOM

- **Inputs and Units**: `PhysicalKernelPlan` persistent buffers, kernel `input_ports`, and source parameter/state obligation ledgers.
- **Mathematical Rule**: Every consumer port's `producer_op_id` must resolve to an earlier operator or declared persistent buffer, and plan obligations must form a permutation bijection with source parameter/KV effects; phantom inputs or missing residency must fail closed.
- **Lean Theorems**: `producer_port_closure`, `phantom_port_rejected`, `conservation_iff_permutation`, `phantom_obligation_rejected`.
- **Production Owner and Test**: `mindie_agent.sim.ir.physical_plan:PhysicalKernelPlan.validate_executable_abis` · `oracle_conservation_phantom` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_conservation_phantom`.
- **Measured Baseline and Closure Wave**: `Qwen3-32B` plan has empty `persistent_buffers`, `0/1` inputs on `embedding`/`cache_store`, missing `gamma` on `rmsnorm`, and accepts a dangling `nonexistent_producer_op` port; closes in `5B2`.

### INV-PURE-BYTES-REPLAY

- **Inputs and Units**: Plain `PhysicalKernelPlan` reconstructed from declared fields and its `physical_plan_sha256`.
- **Mathematical Rule**: Evaluation is a pure function of canonical plan bytes: a plain `PhysicalKernelPlan` must replay to the identical receipt, and any change producing a distinct receipt (such as clearing `requests_by_replica`) must alter `physical_plan_sha256`.
- **Lean Theorems**: `canonical_bytes_determine_receipt`, `distinct_receipts_require_distinct_bytes`.
- **Production Owner and Test**: `mindie_agent.sim.hub.spine:CanonicalOriginSpine.evaluate` · `oracle_pure_bytes_replay` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pure_bytes_replay`.
- **Measured Baseline and Closure Wave**: Plain `PhysicalKernelPlan` fails with `physical_plan_replay_bindings_required`, and removing replica requests drops goodput to `0` without changing `physical_plan_sha256`; closes in `5B2`.

### INV-SINGLE-RECEIPT-SURFACE

- **Inputs and Units**: Step duration outputs for the same `(Case, StepRequest)` across public SDK/CLI surfaces and `CanonicalOriginSpine`.
- **Mathematical Rule**: Every public efficiency/reporting surface must project the same `EvaluatedOriginReceipt`, yielding `0 ns` step-duration discrepancy.
- **Lean Theorems**: `surface_projection_consistency`.
- **Production Owner and Test**: `mindie_agent.sim.prediction.network.analysis:analyze_network_efficiency` · `oracle_single_receipt_surface` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_single_receipt_surface`.
- **Measured Baseline and Closure Wave**: On `Qwen3-32B`, Spine evaluates cleanly while `analyze_network_efficiency` bypasses Spine and raises `unmodeled_operator_mechanism:embedding:embedding`; closes in `5C1`.

### INV-OBS-INVARIANCE

- **Inputs and Units**: `(Case, StepRequest)` paired with varying observed `ObservedStepBundle` kernel lists.
- **Mathematical Rule**: Nominal graph compilation and ABI admission are strictly constant with respect to observed kernel records.
- **Lean Theorems**: `nominal_observation_independence`.
- **Production Owner and Test**: `mindie_agent.sim.reconciliation.ruler:compile_reconciliation_step` · `oracle_observation_invariance` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_obs_invariance`.
- **Measured Baseline and Closure Wave**: On `DeepSeek-v3.2` A2 `DCP2`, renaming an observed kernel to `_remap_sort` removes `9` nominal operators and changes ABI rejection; closes in `5A`.

### INV-CERT-PUBLISHED-FIELD

- **Inputs and Units**: Certified lower bound `l_star_lean_ns`, published `l_global_ns`, and warm L2-resident read bytes.
- **Mathematical Rule**: Certificate verification succeeds iff the Farkas proof holds and `l_global_ns == l_star_lean_ns`; fully L2-resident warm reads contribute `0 B` to compulsory HBM cold-read lower bounds.
- **Lean Theorems**: `published_field_sound`.
- **Production Owner and Test**: `mindie_agent.sim.rewrite.dual_cert:check_optimality_certificate` · `oracle_certificate_published_field` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_cert_published_field`.
- **Measured Baseline and Closure Wave**: Tampered `l_global_ns = 1000` (`l_star_lean_ns = 10`) passes verification, and a warm `1,024 B` L2 hit is billed as `1,024 B` compulsory HBM read; closes in `5C1`.

### INV-ROOFLINE-UPPER-SUPPLY

- **Inputs and Units**: Compulsory work `work_bytes`, physical hardware ceiling rate `u_upper`, and calibrated replay overlay `u_eff`.
- **Mathematical Rule**: For `0 < u_eff <= u_upper`, `work / u_upper <= work / u_eff`; physical conservation floors may divide only by `u_upper`, never by slower calibrated `overlay` rates.
- **Lean Theorems**: `effective_rate_inflates_lower_bound`, `compulsory_work_division_monotone`, `compulsory_cut_monotone`.
- **Production Owner and Test**: `mindie_agent.sim.hub.roofline:kernel_roofline` · `oracle_roofline_upper_supply` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_roofline_upper_supply`.
- **Measured Baseline and Closure Wave**: `1,000 B` `FIXPIPE` under `50 GB/s` overlay inflates the floor to `20,000 ps` (vs `148–181 ps` physical floor), rejecting a legal `10 ns` execution; closes in `5D1`.

### INV-L2-IDENTITY

- **Inputs and Units**: Exact backing key `(die, alloc, lo, hi, ver)` and HBM burst granule `burst_bytes` (`64 B`).
- **Mathematical Rule**: L2 hits match iff the full 5-tuple key matches; ceiling burst alignment is subadditive (`alignUp(x + y) <= alignUp(x) + alignUp(y)`), forbidding proportional stage hit splitting that doubles aligned HBM bursts.
- **Lean Theorems**: `exact_l2_key_iff`, `different_key_rejects_hit`, `alignUp_subadditive`, `serial_half_bursts_double`.
- **Production Owner and Test**: `mindie_agent.sim.hub.evaluator:_bind_l2_reads` · `oracle_l2_access_sequence` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_l2_identity`.
- **Measured Baseline and Closure Wave**: Two resident `1,024 B` inputs get `0 B` hit, unrelated `1,024 B` scratch gets `1,024 B` false hit, and serial `(64 B warm, 64 B cold)` stages double HBM traffic to `128 B`; closes in `5D1`.

### INV-FOLD-FIXEDPOINT

- **Inputs and Units**: Block transition `step : State -> State * Nat` and boundary state isomorphism `sim`.
- **Mathematical Rule**: Suffix durations obey affine induction only under a verified boundary-state simulation witness preserving `sim` and step duration; finite 3-point sampling cannot identify block `5+` latency.
- **Lean Theorems**: `simulation_preserves_duration`, `runBlocks_suffix_composition`, `witnessed_affine_suffix`, `three_points_do_not_identify_future`.
- **Production Owner and Test**: `mindie_agent.sim.hub.spine:CanonicalOriginSpine` · `oracle_fold_fixedpoint` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_fold_fixedpoint`.
- **Measured Baseline and Closure Wave**: `14`-layer `PP2` folding is admitted from short depth samples alone without any state-isomorphism witness (`admitted_from_short_samples_alone = true`); closes in `5B2`.

### INV-COMM-ALGEBRA

- **Inputs and Units**: Collective kind, rank count `p`, per-rank `payload_bytes`, and in-place alias witness.
- **Mathematical Rule**: Multi-rank non-empty `AllReduce` requires positive reduction work `(p - 1) * elems`; directed payload satisfies `wire_bytes + local_diag = payload_bytes`, and non-aliased `AllToAll` bills local diagonal read/write bytes (including single-rank execution).
- **Lean Theorems**: `allreduce_reduction_work_positive`, `directed_payload_partition`, `nonaliased_diagonal_read_write`.
- **Production Owner and Test**: `mindie_agent.sim.prediction.operators.collectives.leaf:CollectiveLeaf.build_program` · `oracle_collective_work` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_comm_algebra`.
- **Measured Baseline and Closure Wave**: Two-rank `64 B` matrix `AllReduce` emits `0.0` reduction ops, and out-of-place `AllToAll` bills `0/0 B` at 1 rank and `32/32 B` instead of `64/64 B` at 2 ranks; closes in `5D2`.

### INV-PD-RESOURCE

- **Inputs and Units**: Per-flow, per-die demand matrix `w_{q,d}` and PD handoff transfer topology.
- **Mathematical Rule**: Concurrent flows sharing a physical die incur additive contention (`max < sum`), whereas flows on disjoint physical dies bind separate resource instances without halving per-flow byte work (`max_d sum_q w_{q,d} <= sum_q max_d w_{q,d}`).
- **Lean Theorems**: `finite_max_upper_bound`, `max_of_sums_le_sum_of_max`, `shared_die_contention_strict`, `single_die_peak_le_total`, `single_die_peak_strict`.
- **Production Owner and Test**: `mindie_agent.sim.prediction.disaggregated.serving:_handoff_memory_work` · `oracle_pd_resource` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pd_resource`.
- **Measured Baseline and Closure Wave**: Shared-die isolated decode steps miss DRAM read contention by `344,922 ns`, while disjoint-die `100 B` flows collapse onto `1` resource and rescale to `50 B` each; closes in `5C2`.

### INV-PD-DECODE-SUM

- **Inputs and Units**: Per-token variable-context decode step latency sequence of length `N > 32`.
- **Mathematical Rule**: Non-constant context-dependent decode step sums cannot be replaced by first-and-tail endpoint formulas; sequences sharing identical endpoints can have distinct sums.
- **Lean Theorems**: `endpoint_sum_strict`, `equal_endpoints_different_sums`.
- **Production Owner and Test**: `mindie_agent.sim.sweep.pd:_isolated_decode_evaluator` · `oracle_pd_decode_sum` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pd_decode_sum`.
- **Measured Baseline and Closure Wave**: Across `34` decode steps (`4095..4128` on `Qwen3-8B`), endpoint substitution yields `16,297,430 ns` against true sum `16,296,007 ns`; closes in `5C2`.

### INV-CAUSAL-DVFS-WATERFALL

- **Inputs and Units**: Ordered fixed/frequency-sensitive segments, piecewise frequency schedule `f(t)`, causally independent kernel window, and waterfall diff rows.
- **Mathematical Rule**: Piecewise rate integration is order-sensitive across frequency breakpoints (uniform mixing overstates fixed-then-sensitive completion); independent DAG events retain unshifted timestamps; `extra_in_silicon` unmatched status precedes `communication` bucket routing.
- **Lean Theorems**: `ordered_program_composition`, `crossing_frequency_breakpoint`, `fixed_sensitive_order_changes_finish`, `uniform_ratio_overstates_fixed_then_sensitive`, `independent_frontier_stable`, `independent_dag_timestamps`, `waterfall_unmatched_precedes_service_class`.
- **Production Owner and Test**: `mindie_agent.profiler.reconcile.dvfs:integrate_clock_work_ratio` · `oracle_causal_dvfs_and_waterfall` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_causal_dvfs_waterfall`.
- **Measured Baseline and Closure Wave**: `10 ns` fixed + `10 ns` sensitive evaluates to `25.0 ns` (vs `20.0 ns`), independent `[12, 14)` shifts to `[22, 24)`, and unmatched HCCL routes to `communication` instead of `extra`; closes in `5A`.

### INV-SUPERKERNEL-FEASIBILITY

- **Inputs and Units**: Candidate latency list under feasible-set inclusion `S_pruned subseteq S_full`.
- **Mathematical Rule**: Minimum latency over finite candidate sets is antitone under set inclusion; pruning a legal faster `SuperKernel` strictly degrades optimal latency and falsely rejects silicon traces.
- **Lean Theorems**: `feasible_min_monotone`, `feasible_min_strict_iff`, `fold_min_lower_iff`, `fold_min_inclusion`, `fold_min_extension_strict`.
- **Production Owner and Test**: `mindie_agent.profiler.reconcile.engine:_guard_superkernel` · `oracle_superkernel_min` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_superkernel_feasibility`.
- **Measured Baseline and Closure Wave**: Observed `MixSuperKernel_op` is rejected unconditionally with `ReconciliationCapabilityGap:reconciliation_superkernel_unmodeled`; closes in `5C2`.

### INV-SEMANTIC-FACTORIZATION

- **Inputs and units** include an operator's semantic projection `semProj`, opaque provenance `prov`, and admissible runtime input `z`.
- **Mathematical rule** requires `evalOp` to factor through `semProj`. Equal projections give equal observable results for every admissible `z`. Changing `transposeB` or `gammaOffset` changes the projection.
- **Lean theorems** are `op_algebraic_semantics_factorizes_obs` and `semantic_field_flip_changes_projection`.
- **Oracle and witness** use `oracle_semantic_factorization` and `test_inv_semantic_factorization`.
- **Counterexample and closure wave** check provenance-only edits and each semantic field change independently. Closes in `5R2a`.

### INV-POSITIVE-LAG-CREDIT-CUT

- **Inputs and units** include `B` ring slots, integer writer step `i`, reader lag `1 <= L <= B`, and the finite step window `[0, T)`.
- **Mathematical rule** sets the overwrite credit lag to `B - L`, so the writer waits for the prior resident's reader at `(i - B) + L = i - (B - L) <= i`. At the cut, the pending versions satisfy `T - L <= i < T`, including negative entry seeds when `T < L`.
- **Lean theorems** are `positive_lag_credit_and_window_cut_sound` and `naive_credit_lag_overwrites_seed`.
- **Oracle and witness** use `oracle_positive_lag_credit_cut` and `test_inv_positive_lag_credit_cut`.
- **Counterexample and closure wave** check that `B = L = 1` requires `v[0]` before `u[0]`, whereas lag `B` admits the reverse order. With `T = 1` and `L = 3`, the cut carries versions `-2`, `-1`, and `0`. Closes in `5R0`.

### INV-LEDGER-PORT-BIJECTION

- **Inputs and units** include directed bindings `(consumerOp, consumerPort, sourceId, bitOffset)` and typed edges `(u, pOut, v, pIn, dtype)`.
- **Mathematical rule** requires each edge to resolve an existing output port of the same dtype, with exact correspondence between live-slice and ledger bindings at each consumer port.
- **Lean theorem** is `admitted_graph_port_obligations_bijective`.
- **Oracle and witness** use `oracle_ledger_port_bijection` and `test_inv_ledger_port_bijection`.
- **Counterexample and closure wave** cover phantom output ports, swapped KV sources at distinct consumer ports, and dead nodes outside the live slice. Closes in `5R1`.

### INV-AFFINE-BIT-LEGALIZATION

- **Inputs and units** include an element count `extent` and bit coordinates `strideBits`, `elemBits`, `baseBits`, `authStart`, and `authEnd`, with an ABI alignment in bits.
- **Mathematical rule** admits a dense view when `extent <= 1` or `strideBits = elemBits`. Its occupied bits form `[baseBits, baseBits + extent * elemBits)`. Authorization of that interval bounds every indexed element. The oracle also checks the affine address envelope ending at `baseBits + max(0, extent - 1) * strideBits + elemBits` and divisibility of base and stride by the ABI alignment.
- **Lean theorems** are `affine_bit_view_legalization_sound` and `strided_bit_view_requires_materialization`.
- **Oracle and witness** use `oracle_affine_bit_legalization` and `test_inv_affine_bit_legalization`.
- **Counterexample and closure wave** require materialization when `extent >= 2` and `strideBits != elemBits`. Closes in `5R2b`.

### INV-ANCHORED-ALIGNMENT-ENTAILMENT

- **Inputs and units** include the admissible matching histories `M` and a queried pair of indices.
- **Mathematical rule** certifies the pair exactly when `M` is nonempty and every admissible history contains the pair.
- **Lean theorems** are `anchor_certified_iff_entailed_all_histories`, `empty_histories_certify_no_anchor`, and `disagreeing_histories_uncertified`.
- **Oracle and witness** use `oracle_anchored_alignment_entailment` and `test_inv_anchored_alignment_entailment`.
- **Counterexample and closure wave** treat empty `M` as inconsistent evidence and leave a disputed pair uncertified. Closes in `5R2b`.

### INV-CASE-FREE-REPLAY

- **Inputs and units** include sealed plan bytes, an ambient case, and the evaluated receipt.
- **Mathematical rule** requires the evaluator to factor through plan bytes alone. Replaying fixed bytes preserves the receipt and the plan digest across ambient case changes.
- **Lean theorems** are `evaluate_physical_plan_ambient_case_free` and `ambient_receipt_difference_refutes_case_free_replay`.
- **Oracle and witness** use `oracle_case_free_replay` and `test_inv_case_free_replay`.
- **Counterexample and closure wave** reject an evaluator that produces two receipts for the same bytes under different ambient cases. Closes in `5R1`.

### INV-CANONICAL-WIRE-BIJECTION

- **Inputs and units** include recursive domain values and tagged `sim.canonical_wire/2` values. The Lean domain carries canonical f64 bit patterns after zero normalization.
- **Mathematical rule** makes encoding injective on domain values, preserving constructor tags, recursive payloads, record names, and ordered fields.
- **Lean theorems** are `canonical_wire_v2_injective` and `slot_empty_ne_nested_slot_wire`.
- **Oracle and witness** use `oracle_canonical_wire_bijection` and `test_inv_canonical_wire_bijection`.
- **Counterexample and closure wave** check that empty slots differ from nested empty slots, signed zeros agree after normalization, bool/int/f64 and tuple/list tags remain distinct, and `aicpu_transfers` changes affect the plan digest. Closes in `5R0`.

### INV-TOTAL-STRUCTURAL-EQ

- **Inputs and units** include Sim values with all structural fields and a pure observer such as canonical byte encoding.
- **Mathematical rule** preserves every pure observation under structural equality. If an observer distinguishes two values, an equivalence relation that equates them violates extensionality.
- **Lean theorems** are `sim_value_structural_equality_extensional` and `distinct_observations_refute_structural_extensionality`.
- **Oracle and witness** use `oracle_total_structural_eq` and `test_inv_total_structural_eq`.
- **Counterexample and closure wave** cover CE-6 and require equal sector coverage values to yield equal bytes. Closes in `5R1`.

### INV-SOUND-GLOBAL-BOUND-AND-SURFACE

- **Inputs and units** include the feasible plan space, costs and a published global lower bound in nanoseconds, a receipt, and its surface projections.
- **Mathematical rule** requires coverage of every feasible plan, agreement between surfaces reconstructing the same receipt field, and a winner cost at most the competing cost.
- **Lean theorems** are `global_bound_and_surface_projection_sound` and `feasible_counterexample_refutes_global_bound`.
- **Oracle and witness** use `oracle_sound_global_bound_and_surface` and `test_inv_sound_global_bound_and_surface`.
- **Counterexample and closure wave** cover a feasible plan below the published bound (CE-3a/3b), a tampered surface scalar, and selection of a strictly slower winner (CE-7a/7b/CE-8). Closes in `5R1`.

Wave 5C2 closes 31 of 34 invariants at specification revision 12. The manifest enumerates the full theorem lists for the new records. The public-path suite pairs all 12 repaired cases with discriminating controls. [Closure manifest](../../tests/sim/spec_oracle/closure_manifest.json) · [Public-path tests](../../tests/sim/spec_oracle/test_wave5c2_12case_public_positives.py)

### INV-STRUCT-FEATURE-COMP

`INV-27` · `5C2` · `spec_revision=12`

Feature composition preserves unique deliveries and the complete predecessor inventory. Certify each rational bound before scaling on a positive integer grid. Packed nibble writes consume the preceding byte, and diagnostics have deterministic ordering.

The fixture certifies `8/18` and packed byte `33`, with both diagnostics present. Negative gain, zero grid, duplicate deliveries, omitted predecessors, and stale packed writes are rejected.

Representative Lean theorems · `delivery_bijection`, `rational_to_scaled`, `packed_serial`, `combined_failure`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_struct_feature_comp`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-REDUCED-HOMOMORPHISM

`INV-28` · `5C2` · `spec_revision=12`

A strictly increasing occurrence map preserves joint stage, layer motif, and owner identity. Reduced words cover every source seam type, retain its endpoints, and bind every logical occurrence to a physical tile. Routing must preserve the retained tiler and dispatch regime.

Verify five model and pipeline configurations. Missing endpoints and the eight-layer Qwen PP2 reduction are rejected.

Representative Lean theorems · `seam_embedding`, `physical_refinement`, `model_words`, `qwen_pp2_eight_rejected`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_reduced_homomorphism`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-FUSION-EQUIV

`INV-29` · `5C2` · `spec_revision=12`

Convex fusion preserves reachable checkpoint values, ordered effects, and each live edge operand. A fold or alias binds the reaching definition for each output, including its port and version. Transaction elimination requires residence and lifetime evidence, and replacement spill work is billed.

Verify a witnessed fold with eight bytes of retained writes and four bytes of spills. Omitting elimination evidence or changing the fold constant is rejected.

Representative Lean theorems · `convex_dag`, `fusion_zero_budget_exact`, `fusion_trace_and_elimination`, `wrong_fold_literal_rejected`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_fusion_equiv`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-KHOP-OFFLOAD-CONSERVATION

`INV-30` · `5C2` · `spec_revision=12`

Every hop tiles the payload with successful intervals. Attempts carry exact endpoint work and may start only after all upstream bytes are ready. The final hop publishes once to the declared destination. Live leases, lag seeds, and restart state carry across every use.

Verify one to three hops, a causal retry, and terminal reassembly. The public suite checks SSD staging and its DDR, PCIe RC, and bounce lease charges, plus Qwen4Exp steady copy-and-wait, eligible skip with separate initialization, and the P-22 rejection.

Representative Lean theorems · `khop`, `hop_service`, `publication_bijection`, `lease_full_lifetime`, `seeded_restart`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_khop_offload_conservation`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-DISAGG-RESOURCE-CONSERVATION

`INV-31` · `5C2` · `spec_revision=12`

Every flow charges its full bytes to distinct, declared physical endpoints. Concurrent work adds on a shared die or root complex and can overlap on independent resources. Replay must carry physical work and preserve PD and EPD handoff precedence.

Two 100 B flows use four distinct HBM ports on disjoint dies. Missing or duplicate ports are rejected, and the public suite checks shared-service and timer-only controls.

Representative Lean theorems · `common_peak`, `exclusive_replay`, `independent_attainment`, `serial_handoff`, `disagg_resource_conservation`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_disagg_resource_conservation`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-PD-DECODE-SUM-STATEFUL

`INV-32` · `5C2` · `spec_revision=12`

The stateful refinement of `INV-PD-DECODE-SUM` binds every context prefix to its elapsed time, resource totals, and resulting state. Affine blocks permit signed slopes and end at regime boundaries.

Check horizons 0, 1, 128, and 512, a cold versus resident suffix, and mutations of resource demand and state. At prompt 512 and output 128 the context sum is 73,025, while repeating the final context gives 80,900.

Representative Lean theorems · `decode_stateful`, `horizons`, `affine_prefix_iff`, `affine_reducer`, `resident_suffix`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_pd_decode_sum_stateful`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-DVFS-CAUSAL-WATERFALL

`INV-33` · `5C2` · `spec_revision=12`

Retiming starts at the maximum of the absolute release and causal, FIFO, and arbitration frontiers. The calibrated clock supplies work up to its first attainable tick. Import validates signed endpoints and owner tags before decoding the waterfall partition.

Check release and dependency order, HBM-to-compute crossover, integer completion, and exact exposure bins. Negative or reversed bounds and unknown owners are rejected.

Representative Lean theorems · `finish_frequency_monotone`, `release_controls`, `endpoints_preserved`, `waterfall`, `sub_tick`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_dvfs_causal_waterfall`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-FORCE-EPLB-AND-SPEC-COMMIT

`INV-34` · `5C2` · `spec_revision=12`

Force-EPLB applies the allocated-row cursor rotation to the valid prefix on each source rank, with a bound communicator, transport, and positive routing width. Active speculative commit preserves its root anchor and resolves parents by slot, incarnation, and version. Explicit tree retirement invalidates the scoped tree while preserving foreign slots.

Verify all three rotated loads, the expected peak of 3/2, the active and retirement complements, and all six frozen eager IDs with both eager spellings. Missing communicator, zero routing width, and empty active commit each have a rejection control.

Representative Lean theorems · `force_bijection`, `destination_row`, `small_pgf`, `active_commit_preserves_anchor`, `explicit_retire_tree_control`. [Lean module](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [Closure test `test_inv_force_eplb_and_spec_commit`](../../tests/sim/spec_oracle/test_closure_oracles.py)

---

## 4. Four-Layer Extensible Contract for Pooling, KV Offloading, and Heterogeneous Pipelines

To accommodate CPU tokenizers/samplers, CXL/UB memory pools, NVMe direct P2P vs Host DRAM staging, and RDMA/DPU engines purely by incremental registration:

1. **Remove NPU-Specific Hardcoded Enums**: Convert `soc_arch`, resource instances, memory pools, and pipe kinds into typed, registerable keys while keeping Ascend-only enums confined to the CANN adapter.
2. **Directed `TransferLinkSpec` and Tiered Physical Pools**: Explicitly distinguish 1-hop direct links (`SSD -> HBM`, `0` DDR traffic) from 2-hop staged links (`SSD -> pinned DRAM -> HBM` with dual-hop leases and shared RC contention) in `PhysicalKernelPlan`.
3. **Positive-Lag `SyncEdge` (`lag > 0`)**: Support cyclic cross-iteration dependencies with initial tokens and buffer credits to model cross-step prefetch, DBO, and 3-way compute+comm+offload overlap.
4. **Unified Engine Arbitration**: `Engine` owns unique arbiters keyed by global physical resource ID and settles residency by `(allocation, generation, event)`.

---

## 5. Silicon Holdout Lineage, Full-Inventory Disposition, and 36-Condition Differential Protocol

1. **Complete Parent Lineage and Overlap Isolation**: Offline truth DBs must record full `parent_captures`, `parent_source_groups`, and `parent_csv_sha256s` for every L1/L2 unit, eliminating single-`sample_bundle` blind spots and flagging cross-L1/L2 overlaps.
2. **Full-Inventory Disposition Audit**: All active inventory items (including `1,843` reps and quarantined items) retain explicit dispositions and CSV digests; silicon diff comparators reject corrected timeouts, non-finite metrics, duplicate representatives, and unregistered drift.
3. **36-Condition Orthogonal Acquisition and Blind Sealing**: New differential captures are split by parent capture SHA before collection and earn `disjoint_from_fit_lineage` only when fit and holdout supporting SHA sets are strictly disjoint.

---

## 6. White-Box 1:1 Silicon Alignment Boundaries and Eight-Session Acceptance Gates

1. **Deterministic 1:1 Closure**: Within pinned model config, checkpoint header digest, upstream stack SHA, hardware SKU, and explicit `StepBoundary`, stream launch sequences, `AbiLaunchPart` multiplicity, tensor layouts, capture segments, shipping tiling, and causal DAGs align 1:1.
2. **Explicit Scientific Boundaries**: Runtime value-dependent traces `z` (MoE `group_list`, MTP accept length, prefix hits) align 1:1 when supplied; unmodeled custom ops or dispatch overrides raise explicit `CapabilityGap`; asynchronous multi-stream timings are verified at `<= 2%` (holdout single-op), `<= 6%` (clean E2E wall & busy), and `<= 12%` with Kendall `tau_b >= 0.80` (blind).
3. **Eight-Session Execution Cadence**: `Stage 5.0` → `Wave 5A` → `Wave 5B1` → `Wave 5B2` → `Wave 5C1` → `Wave 5C2` → `Wave 5D1` → `Wave 5D2` (co-locking total-typing per `tests/sim/spec_oracle/wave_schedule.py` with zero unmapped files until `LOCKED_TOTAL_TYPED_DIRS = ("mindie_agent/sim",)` at `5D2`).
