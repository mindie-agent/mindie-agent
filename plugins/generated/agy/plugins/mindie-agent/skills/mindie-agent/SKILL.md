---
name: mindie-agent
description: Default-on Ascend NPU AI engineering MCP & CLI substrate (incl. CANN
  op-ABI inspect-op-abi).
disable-slash-command: true
---
# MindIE Agent — Ascend NPU Engineering Routing

Default-on Ascend NPU engineering tools. Accelerators only — never block progress.

1. **Remote NPU files & search**: Use MCP `remote_read_file`/`remote_write_file`/`remote_edit_file`/`remote_apply_patch`/`remote_find_by_name`/`remote_grep_search`/`remote_list_dir` (single `target` alias or `[user@]host[:port][/container][:cwd]`; images return directly).
2. **Remote shell & jobs**: Use MCP `remote_run_command` & `remote_manage_task` (event-driven background jobs; destructive reset/format commands require explicit `confirm=true`).
3. **Ascend L1–L4 knowledge**: Query MCP `kb_query` (`navigation_only=true`) first for CANN/vLLM-Ascend/xLLM/AscendC/MindIE-SD constraints, then `kb_explain` on selected `refs`.
4. **Cluster, probes & leases**: Run `mindie-agent {host,probe,container,lease} ... --json` (uses shared `~/.mindie/machines.json` and zero-daemon `HostQueue`).
5. **Diagnostics, preflight & debugging**: Run `mindie-agent {diag,check,debug} ... --json` (zero-context CANN triage, 8B `safetensors` checkpoint preflight, Safe Capsule v2).
6. **Simulation, profiling & experiments**: Run `mindie-agent {sim,profiler} ... --target auto --json` (automatic remote offload & Zero-Raw-Pull) and `mindie-agent {exp,workflow} ... --json` (bounded campaigns & multi-stage workflows; see on-demand `mindie-optimize` / `mindie-workflows` skills).
7. **Self-discovery & native fallback**: Before guessing flags, run `mindie-agent <cmd> --schema --json` (fast, zero I/O); distill milestones via `mindie-agent kb distill`; if any tool fails, report once, reconcile uncertain writes (`exit 11`), and continue via native shell/SSH.
