---
name: mindie-agent
description: Default-on Ascend NPU AI engineering MCP & CLI substrate (incl. CANN
  op-ABI inspect-op-abi).
disable-slash-command: true
---
# MindIE Agent — Ascend NPU Engineering Routing

Use local tools for local files. Bind `MINDIE_TASK_TARGET` per worker to an authorized host or host/container. Keep heavy work, Sim and retries there. Verify the execution host. Never guess targets from a chip name.

1. **Remote files** — Use MCP `remote_read_file`/`remote_write_file`/`remote_edit_file`/`remote_apply_patch`/`remote_find_by_name`/`remote_grep_search`/`remote_list_dir` with a registered alias, configured default or `[user@]host:port[/container][:cwd]`.
2. **Remote jobs** — Use `remote_run_command` & `remote_manage_task`. Check pending jobs before retrying. Destructive actions require `confirm=true`. Respect denials. Without MCP use the CLI.
3. **Ascend knowledge** — For CANN, vLLM-Ascend, xLLM, AscendC or MindIE-SD, try `kb_query` with the API, symptom, `navigation_only=true` and `token_budget=2000`. For background use `intent="reference"`. For alternatives use `mode="explore"`. Use `kb_explain` with one pinned ref at a time, `refs=["id@REV"]`. Follow `continuation_hint`. Check applicability.
4. **Cluster** — Use `mindie-agent {host,probe,container,lease} ... --json` for availability and leases.
5. **Diagnostics** — Use `mindie-agent {diag,check,debug} ... --json` for preflight and triage.
6. **Optimization** — Compose atomic primitives `mindie-agent {check,sim,profiler,kernel,exp}` directly. Load `mindie-swarm` only when the user explicitly invokes `/mindie-swarm` or `$mindie-swarm` for an autonomous multi-agent optimization swarm. Never join `TASK_PMU_INFO` on `globalTaskId` alone.
7. **Recovery** — Check `--help` or `--schema --json` before guessing flags. Reconcile uncertain writes (exit 11). Distill milestones with `mindie-agent kb distill`.
