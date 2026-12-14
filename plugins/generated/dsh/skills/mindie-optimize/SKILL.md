---
name: mindie-optimize
description: Improve Ascend inference throughput or latency. Use for serving optimization, steady decode, profiling, kernel and framework changes, and validating end-to-end gains.
---

# MindIE-Agent optimization

Optimize the requested **service metric** at the given precision and load. Leave missing SLOs unscored. Apply placement and budget limits to every worker and retry. Lead the final answer with one deployment decision. If quality is unresolved, guard requests regress or gains are only exploratory, keep the baseline and label the patch a candidate for validation.

**Choose your role on every handoff, including resumed runs.** With permission and native workers, coordinate the campaign. If assigned a task, execute only that brief. For a small standalone check or without delegation, work directly and state which results lack independent review.

**Coordinator.** Own the goal, ranking, resources and decisions. Ask for early leads from the launch, load and profile. Start independent workers **together** when inputs are ready. Keep the best implementation moving during a setting trial, build or restart. Delegate the commands below to their owners. Review their evidence, resolve conflicts and decide whether another measurement is worth the cost.

**When results arrive**, give a worker independent of the author the **entire comparison**, including raw logs, baseline, frozen change, criteria and budget. They run Profiler, check execution and quality, compute gains and return a verdict with counterexamples, uncertainty, cost and evidence paths. Split disjoint checks if useful. The coordinator can spot-check a discrepancy. Do not run the same batch in parallel or repeat it after delivery.

**Worker.** Reuse supplied evidence. Report the first useful finding early. Authors self-test. Verifiers can prepare baseline checks and counterexamples during implementation. Return artifacts and any request for additional resources to the coordinator. Only the coordinator assigns work.

**Choose the next action from evidence.** Existing trace or client logs → start below. Missing deployment or trace → [collect only what is missing](#when-inputs-are-missing). A promising patch → [test the actual path](#choose-the-smallest-useful-test) before [service acceptance](#acceptance-for-measured-gains). Use the [task board](#optional-task-board) only for shared or resumable work.

## Start from the available evidence

**Use the installed Profiler in the coordinator's shell.** It sends analysis to the data host. Set `MINDIE_TASK_TARGET` per worker to its registered host or host/container. Use `data_host="${MINDIE_TASK_TARGET:?set the task server}"` and absolute remote paths. Check `host` and `zero_raw_pull`. With only a remote shell tool, verify its target and use the matching installed CLI there, without a second offload. Check `command -v mindie-agent` and subcommand help before using an SDK checkout or writing SQL.

Check both the remote exit status and the command's own result. A successful transport can return an application error. Inspect top-level keys before parsing. A JSON receipt may wrap fields in `payload` while the `--output` file contains the report directly.

Keep Sim, Modeler, builds, tests and retries on that task server. Run commands lacking placement support inside its checkout. Never fall back to the workstation. A running MCP server cannot see a later shell export. Pass the target explicitly or use the CLI, including in headless sessions without interactive MCP approvals. Keep each worker inside its assigned paths. Write coordinator files locally and remote files on their data host.

For steady decode, run missing DB and client inventories concurrently. Use the run directory for `$timings` and `$requests` or a client JSONL file for `$requests`. Use the measured workload name in `$kind`. **Graph replay can reuse `globalTaskId`.** Never join windowed `TASK` rows to all of `TASK_PMU_INFO` on this ID alone. That multiplies counts and mixes intervals. Keep ambiguous counters at group level or skip them.

- **Existing DB**. Run `mindie-agent profiler inventory --target "$data_host" --root "$trace" --phases --decode-requests "$timings" --json` on one rank. Use the directory containing `profile-requests.json` and `clock-pairs.json`. Omit `--decode-requests "$timings"` if missing. Dispatch from `top_variants` and `repeated_sequences` in `variant_window` immediately. The former groups calls by input across callers. The latter exposes many small launches that miss the duration ranking. Load trend and workload are separate. Padding can hide load changes.
- **One client log**. For `requests.jsonl` with timed chunks, run `mindie-agent profiler inventory --target "$data_host" --root "$requests" --request-kind "$kind" --json`. Check lengths, concurrency and `matched_load`. Use `service_metrics` from unprofiled logs for throughput, TTFT and TPOT. Per wave, `chunks_per_s` × `tokens_per_chunk` explains delivery. Verify draft acceptance with engine counters.
- **Two client logs**. Use `mindie-agent profiler compare --target "$data_host" "$log_a" "$log_b" --request-kind "$kind" --output "$comparison"` for A/A and A/B. Add `--guard-kind qa` for output agreement. For separately recorded checks add `--guard-logs "$qa_a" "$qa_b"` to select that pair exclusively. Only add `--guard-reference "$labels"` with independent JSONL labels containing `key`, `prompt_sha256` and `answer` for those same requests. Check `guard.lost` and `lost_label_lines` against repeated baselines even at equal scores. Report common-window and whole-wave throughput, TTFT and TPOT together. If an endpoint regresses, isolate when the change runs before discarding the mechanism.
- **Need attribution or confirmation**. For a DB use `mindie-agent profiler analyze --target "$data_host" --root "$trace" --decode-requests "$timings" --skip-db-pmu --hash --group-by kernel --top 80 --output "$report"`. Save stdout as `$receipt` on the coordinator. Use `decode` and `top_kernels` for complete primary and draft cycles. `decode.client_overlap` counts deliveries on the client clock for diagnosis only. Never divide whole-wave tokens by the span of selected device cycles. Omit `--skip-db-pmu` for other sources or when testing a counter-specific hypothesis.
- **Other inputs**. For a measured interval use `mindie-agent profiler analyze --target "$data_host" --root "$trace" --unit ns --window "$begin_ns:$end_ns" --hash --group-by kernel --top 80 --output "$report"`. Keep clocks rank-local. For isolated replays use `mindie-agent profiler analyze --target "$data_host" --root "$trace" --full-range --hash --group-by kernel --top 80 --output "$report"`. On a PMU row limit, keep the window and add `--skip-db-pmu` for timings. Prefer the installed CLI over a separate SDK checkout.
- If timings are unavailable, try `mindie-agent profiler analyze --target "$data_host" --root "$trace" --auto-step --hash --group-by kernel --top 80 --output "$report"`. Native markers take priority. Inferred forwards can omit draft work. Check clipping or unscoped ranks before making quantitative comparisons.

## Decide and dispatch

Trace exposed costs to their callers. Rank changes by plausible **service** gain, confidence, test cost and dependencies. Estimate removable time from count × cost × exposed fraction. Compare it with noise and the goal. Trace the whole chain if one rewrite is too small. Count overlapping savings once. Keep coupled changes together. Refine boundaries only if the decision could change.

- Compare expensive calls with repeated work. When both matter, give each an owner. From `top_kernels[].leading_variant` trace the hot producer and consumer together. From `repeated_sequences` locate the first occurrence in the caller. Combine variants with the same cause. Check for reusable results, redundant materialization, layout changes, or a fused implementation. Verify copies and dependencies before counting savings.
- Give each worker one falsifiable hypothesis or verification task. For independent performance leads, start implementation and small tests alongside measurement. Ask for a runnable change or evidence to stop. Never nest model CLIs.
- For dispatch inputs, preview `mindie-agent exp task plan --target "$data_host" --from-analysis "$receipt" --baseline "$source_digest" --config-key "$key" --top 4 --json`. This checks the report hash and surfaces leading variants, calls and section costs. Use the true `sha256:<hex>` source identity. Without one, read the cited C7 `variant_inputs` on the data host directly. A preview creates no claims.
> Check [hypothesis] with [config, baseline, host, report, shape, dtype, layout, load]. Try [smallest test] within [scope]. Stop at [criterion]. Report first evidence early. Send device requests with expected card-seconds.

- Give DB workers the report first. Include the graph replay warning in their brief. A time filter on `TASK` alone cannot disambiguate PMU rows. If the mapping is uncertain, omit those counters. Never load the amplified join into memory.
- Share replays and isolate writes. A broken tool blocks only its consumers. Recover each delivery before retiring the worker. Refill freed slots with the best ready lead or verification. Recall a dependent worker when its input arrives. If only a result is pending, wait for readiness, failure or a deadline so a fast finish releases resources promptly.
- Compare **original and changed callers** on identical inputs. Check the tensors actually returned to the kernel. A cache hit can return a view with different strides from the supplied buffer. Exercise first use and reuse, padding, and a case outside the fast path. Check which outputs the next caller reads. Stop on unintended routing or numerical differences. Identify whether the deployment can trigger the mismatch and guard unsupported cases with the original path.
- For workflow evaluation track first dispatch, first supported decision, first runnable service comparison, first verified gain, task success and total card-seconds. Separate negative results from blocked trials.
- **Codex** — Keep the parent active and collect each child by ID. Use one level.
- **DSH** — Use available native tools. In headless mode check outstanding jobs with bounded waits before ending the parent.
- **Antigravity** — For Swarm, verify member IDs and files even on successful exit. Save the parent ID and use `--conversation` after interruption. Removing a member can delete its checkout.

## Choose the smallest useful test

- Compare calls per primary and time per call separately. Trace who issued extra work. At fixed shape and count, check the input distribution and neighboring operations. A trace or code check can reject a change. Use SQL only for missing evidence. Avoid rewriting built-in analyses.
- Inspect `variant_inputs` for shape, dtype, format and counts. If a variant breakdown is missing, rerun with `--group-by variant` and a new output. `hotspot_count` is the number retained under `--top`.
- Use `mindie-agent profiler kernels --target "$data_host" --root "$trace" --output-dir "$catalog"` for a capture-wide catalogue. To reuse captured timings, replace `--root` with `--manifest` binding the actual hardware, software environment, capture group and split. Check `cost_variants` and `gap_reasons`. Keep held-out data separate.
- For one DB interval use `mindie-agent profiler correlate --target "$data_host" --root "$trace" --unit ns --window "$begin_ns:$end_ns" --kernel-name "$kernel" --output "$calls"`. Check selected, matched and ambiguous counts before naming the caller. To check a specific pattern run `mindie-agent profiler sql --target "$data_host" --db "$db" --query "$query" --output "$rows"`. The receipt counts result rows. SQL rows and call stacks stay on the host. Same-stream adjacency alone cannot prove a dependency.
- For DB suggestions based on timings and shapes, run `mindie-agent profiler advisor --target "$data_host" --root "$trace" --unit ns --window "$begin_ns:$end_ns" --skip-db-pmu --output "$advice"`. Omit `--skip-db-pmu` for other sources or when counters matter. Check the cited events and overlap before estimating savings.
- For two reports use `mindie-agent profiler compare --target "$data_host" "$before" "$after" --diff-mode strict --output "$comparison"`. Investigate `first_reason` on `not_comparable`. Keep the source format fixed when measuring gaps. DB traces may include copies absent from kernel CSV.
- Submit incremental builds early. Reuse compatible caches with isolated writers. Replay the shape sequence, queue mode and captured graph. Verify the loaded bytes. Confirm the changed branch with a counter or separate trace before crediting it. Recheck the combined path after layout or precision dispatch.
- When ranking is uncertain, use Sim and Modeler alongside small tests on the task server. Match the exact device SKU, model, quantization, layout, per-rank shapes and routing. Verify what hardware aliases and checkpoint presets resolve to.
- **Independent bounds.** Use `mindie_agent.sim.evaluate_formula_kernel(spec, sku)` for explicit operations and tensor traffic without a serving version. State which intermediates reach HBM. For a whole ideal step import `sdk` from `mindie_agent.sim.public`, call `sdk.compose_case(model, sku, options={**opts, "runtime_stack": "ideal-target"})`, then `sdk.evaluate_step(case, request)`. If an ideal operation is missing, keep the supported bounds and continue measuring.
- **Deployed path.** Sim needs the matching runtime stack, graph, speculative work and request contexts to predict this deployment. With `sdk.evaluate_modeling(case, request)`, attribution and bounds describe work issued by that plan. Check the physical plan before transferring conclusions. Use `sdk.compare_modeling` for controlled alternatives when available. Label mismatched replays as hypotheses. Report what changed the order and verify gains at the service.
- For speculation, useful tokens per cycle must grow faster than cycle cost. Compare candidate/base ratios at the same load. Near break-even, measure acceptance and scheduling before trusting the ranking. Client chunks can span cycles.
- For fusion, try selected weights or a short subgraph. Include the first downstream decision sensitive to rounding, such as logical Top-K IDs and weights. Separate one-off work like logits from repeated layers before projecting to the full model. Preserve layer types and frequencies. Check the loader, index and quantization metadata before using `dbg slim-moe`.
- For MoE, trace rows through the gate, padding, TP split, dispatch and expert groups. Verify actual kernel inputs even when framework shapes are absent. Replicated gate rows can feed sharded dispatch. A local row sweep cannot establish redundant work or collective cost.
- Forced balance is a timing reference only. Check the nonempty expert count, peak rows and placement. To isolate skew, keep total rows and active expert IDs fixed. Preserve per-expert counts for grouped matmul and source-to-destination routing for communication. Test the real peer group and check the slowest rank. For service tests disable forced routing and use the deployment EPLB policy.
- Before replay, match activation, weight, scales and layouts separately. For A5 FP8 × MXFP4 grouped matmul use a `mindie-bench-plan/2` case with `dtypes.input=fp8_e4m3`, `dtypes.weight=mxfp4`, `dtypes.output=bf16`, `layouts.weight=FRACTAL_NZ` and explicit `per_expert_token_counts`. Check it with `mindie-agent profiler bench run-plan --plan "$plan_file" --campaign-dir "$store" --dry-run` on the worker. Check actual dispatch and numerical output on the leased target.
- If the baseline loses the symptom, revisit the test. A direct call can bypass dispatch. A substitute implementation checks only the assumptions it models. Check each exit status in a batch. Use a bounded service comparison when service interactions matter. Only service measurements establish service gains.

## When inputs are missing

- **No usable launch**. Start from a measured run on the same target or one compatible vLLM-Ascend recipe. Check `docs/source/tutorials/models/`, `recipes/models/` and `recipes/overlays/` at a known revision. Check overlay, base, hardware and actual execution paths. SIT shows what ran. For KB use `kb_query(query=..., intent="reference")` and `kb_explain`. Respect `ready_to_apply=false`.
- Retain checkpoint, precision, parsers and supported speculative method. Check memory headroom and a representative request. Share source and settings under one non-secret `config_key`. Revisit a setting on request or evidence.
- **Raw torch_npu files only**. If the serving adapter deferred parsing, release the card first. Run `mindie-agent profiler export-raw --target "$cpu_host" --root "$raw" --db-only --cpu-only` on a host or container with access to the files, matching torch_npu and CANN devlib. Query the DB there. Skip the export if a DB exists.
- **No trace**. Before loading weights, check the server and worker. For compatible vLLM builds pass `--profiler-config` with `profiler="torch"` and `torch_profiler_dir` at launch. A legacy `VLLM_TORCH_PROFILER_DIR` alone can leave routes disabled. Check `/start_profile` and `/stop_profile` in the startup log or route list. Verify worker support for iteration limits, shape capture and DB export. Save unprofiled timings separately.
- **Steady decode**. On a dedicated warmed service wrap the streaming client on the trace host. Use a fresh timing directory. Call `on_chunk(request_id)` for each token-bearing chunk and join the streams before leaving the block. For non-streaming batches use DB phases. Never substitute request start and end for token arrivals or manufacture clock pairs.

```python
from mindie_agent.profiler import capture_decode_requests, record_decode_requests

with capture_decode_requests(
    timings, endpoint=url, profile_dir=trace, expected_requests=len(requests), max_iterations=12,
) as on_chunk:
    stream_concurrently_and_join(requests, on_chunk)  # existing client
```

When exact counts are available, call `on_chunk(request_id, token_count=len(new_token_ids))` for each token-bearing chunk. The helper above requires iteration limits. For separate capture control use `with record_decode_requests(timings, expected_requests=len(requests)) as on_chunk:` around the same client. This writes both timing files. Start with `mindie-agent profiler capture http start --endpoint "$url" --max-iterations 12 --receipt "$control"`. If the worker lacks the limit, omit it and arrange a short timed stop. Close with `mindie-agent profiler capture http stop --endpoint "$url" --receipt "$control"`. Check both receipts and actual phase coverage. An early short capture can contain only prefill.

## Hardware experiments

Prefer the existing harness. Match its driver digest or effective argv to the baseline log. Check that the proposed options reach the actual server. Keep settings fixed for implementation comparisons. Test a justified setting separately. Reuse compatible A/A evidence.

Assign one launcher per run, including any retry. A new source or graph can miss the baseline cache. Estimate startup, warmup, measurement and drain from comparable runs. Check both the card-seconds left after reservations and the shortest effective command timeout. Protect a repeat of the leader. If a full run cannot finish, stop further submissions and use smaller checks or the best complete result.

Before requesting a card, dry-run the command or inspect its expansion on the task server. Trace where the driver writes results and where the service writes its own log. Verify the interpreter and paths **inside** each mount. Apply the delivered patch to a clean copy and check rollback. If quoting a digest, compute it from the exact file named in the request. Send one runnable change with a stop condition. Mark superseded requests. Queue independent work only if room remains for confirmation.

For `exp` reuse the coordinator ledger (`MINDIE_EXP_LEDGER`). The campaign target `$ratio` is a speedup factor. Disclose any experimental threshold. The default of 1.05 is not a user SLO.

- `mindie-agent exp init --campaign "$campaign" --goal "$goal" --metric-name "$metric" --unit "$unit" --direction maximize --min-speedup "$ratio" --max-runs "$runs" --max-card-seconds "$budget" --json`
- Optional `exp screen-import` accepts an existing `sim-screen-result/1`, including a `mindie.result/1` wrapper. Match source and config when proposing with `--candidate-id`. Predictions never count as measurements.

Prefer the deployment runner and lease manager. Otherwise set `$launch` to a target script that runs one arm with fixed inputs, saves client logs and drains its processes. Check active leases and per-device processes before retrying. A container may expose every device. Verify visibility inside the leased runtime before loading weights. Check loaded code, settings and cache isolation.

- `mindie-agent exp propose --campaign "$campaign" --repo "$repo" --config-key "$key" --hypothesis "$hypothesis" --json`
- `mindie-agent exp gate --campaign "$campaign" --exp-id "$exp_id" --slots "$slots" --duration-seconds "$seconds" --json`
- After a successful `submit`, run the scheduled arm on its assigned devices, e.g. `mindie-agent lease run "$host" --devices "$devices" --count "$slots" --timeout "$seconds" --json -- bash "$launch" "$run_id"`. Reserve the full duration and slot count covered by the proposal. Check `drained_clean` and `released` after every attempt.

Use the same devices for both arms. Disable profiling for timings. For separate diagnostics use `mindie-agent lease acquire "$host" --count "$slots" --json`. Check the active lease and save its nested `receipt` on the target as `lease.json`. Run `mindie profiler capture --lease-file lease.json -- "$replay"` there. After draining, including failures, run `mindie-agent lease release "$lease_id" --json` on the coordinator.

Collect raw evidence. Include proposal fingerprint, hypothesis, `baseline_source_digest`, `workload_id`, `run_ids`, `card_seconds`, `run_status`, oracle and guards in `mindie-exp-record/1`. Supply inline `trials` or one `mindie-bench-pr-ab/1` via `--pr-ab-file`.

- `mindie-agent exp record --campaign "$campaign" --exp-id "$exp_id" --evidence-file "$evidence" --json`
- `mindie-agent exp verify --campaign "$campaign" --exp-id "$exp_id" --json`
- `mindie-agent exp status --campaign "$campaign" --json`
- `mindie-agent exp export --campaign "$campaign" --format jsonl --output ledger.jsonl`

## Acceptance for measured gains

For a team, the verifier owns this section. The coordinator supplies the agreed criteria and acts on the returned evidence.

- Freeze baseline, weights, runtime, workload, stated SLO, correctness oracle and held-out requests. Repeat the unprofiled baseline to check output stability and noise. For `exp` verification check `compile_ok`, `oracle_passed` and `hidden_input_summary.generalization_ok`. For native code verify the actual loaded bytes and SHA-256. Preserve redaction.
- Screen with one bounded pair when warranted. For a supported candidate default to six independent held-out pairs, three AB and three BA. Waves within one process are repeated observations. Record block, order, values, statuses, sources, run IDs, evidence hashes, configuration, workload, metric, direction and unit. Keep settings-only comparisons separate from the source-change gate. Reject throttled trials and reused evidence.
- Use the agreed estimator. The `exp` gate requires a paired median above noise meeting the target and `ci_lower_ratio > 1.0`. Its exact one-sided 95% sign-test lower bound for **six independent pairs** is the smallest speedup ratio. Use candidate/baseline for throughput and the inverse for latency. If the bound fails, report the observation as inconclusive. A bootstrap interval cannot replace this test.
- For LLM quality, prefer an existing task evaluator with matched examples, prompts, decoding and time limits. Identical outputs can still be wrong. Check client errors even on exit 0. Some evaluators score timeouts as empty answers. Report completion, invalid answers and score separately. A deadline-limited score measures the service. Use a complete run to compare model accuracy.
- Label unpaired medians as screening. When per-example labels are available, identify answers lost against the baseline. Without independent labels, leave correctness open. Check whole-wave latency, guard workloads and workspace. Measure compatible changes together. Isolate individual effects before crediting them.
- Preserve the first causal error and launch arguments. Distinguish failed trials from rejected hypotheses. Report a deployable command or patch, rollback, verdict, scope, wall time, time to first verified gain, card-seconds and missing evidence. Stop on success, exhausted budget or no viable ideas.

## Optional task board

Use `exp task` for resumable handoffs, shared ownership or queued dependencies. Keep existing assignments on their board. A hardware campaign does not require task registration. Choose the commands relevant to the handoff.

**Custom task.** Use a unique ID and stable owner. Exact `--scope` matches serialize claims. `--depends-on` means delivery only. Check any required verdict separately. Use `payload.attempt` from the claim. A repeated claim can return a live attempt. Check before spawning.

- `mindie-agent exp task add --campaign "$campaign" --task "$task" --brief "$brief" --scope "$scope" --json`
- `mindie-agent exp task claim --campaign "$campaign" --task "$task" --owner "$worker" --ttl 900 --json`

**Ranked plan.** Repeat the preview command with `--campaign "$campaign" --pick 3 --pick 1 --enqueue` to dispatch positions 3 then 1. Omit the picks to take every position. Use the returned `payload.plan_id` of the selected plan. For several leads with one cause, write one custom task instead.

- `mindie-agent exp task next --campaign "$campaign" --plan "$plan" --owner "$worker" --max-active 2 --ttl 900 --json`

Only a fresh `payload.state=claimed` starts a ranked worker. Read `payload.task.task_id` and `payload.task.attempt`. Inspect `resume` or `reconcile`. Wait for capacity or dependencies on `capacity` or `blocked`. `complete` means all tasks submitted. Coordinate concurrency across plans and direct claims.

**Delivery.** Renew before expiry. Submit a patch, test or review up to 8 MiB with pointers to larger evidence. Recover outside the worker checkout and verify SHA-256 before retirement. Give the verifier a separate scope and a read-only copy. Submission records delivery. The coordinator decides acceptance.
- `mindie-agent exp task renew --campaign "$campaign" --task "$task" --owner "$worker" --attempt "$attempt" --ttl 900 --json`
- `mindie-agent exp task submit --campaign "$campaign" --task "$task" --owner "$worker" --attempt "$attempt" --file "$artifact" --json`
- `mindie-agent exp task recover --campaign "$campaign" --task "$task" --output "$new_path" --json`

**Recovery.** Retain the goal, facts, active tasks, candidates and rejection reasons. Inspect `plan_ids`, attempts and evidence. Verify truncated output using `spill.path` and `spill.sha256`. For registered tasks verify the live claim before dispatch. Requeue only after the old worker and jobs have stopped. Recheck stale results against the current baseline.

- `mindie-agent exp task list --campaign "$campaign" --compact --json`
- `mindie-agent exp task list --campaign "$campaign" --plan "$plan" --json`
- `mindie-agent exp task list --campaign "$campaign" --task "$task" --json`
- `mindie-agent exp task requeue --campaign "$campaign" --task "$task" --owner "$worker" --attempt "$attempt" --confirmed-stopped --json`
