/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import { resolveDataDirs, resolveStableEntry } from "./paths.mjs";

const DEFAULT_ENV = {
  PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8", PYTHONDONTWRITEBYTECODE: "1",
  GIT_TERMINAL_PROMPT: "0", GCM_INTERACTIVE: "never",
};

function dedupePathValue(values, isWin) {
  const sep = isWin ? ";" : ":", seen = new Set(), out = [];
  for (const raw of values) for (const seg of String(raw).split(sep)) {
    const part = seg.trim(), key = isWin ? part.toLowerCase() : part;
    if (part && !seen.has(key)) { seen.add(key); out.push(part); }
  }
  return out.join(sep);
}

export function normalizeEnvPath(baseEnv = process.env, overrides = {}, opts = {}) {
  const isWin = (opts.platform ?? process.platform) === "win32", strips = opts.stripPrefixes ?? [];
  const drop = (k) => strips.some((p) => (isWin ? k.toUpperCase().startsWith(p.toUpperCase()) : k.startsWith(p)));
  const isPath = (k) => (isWin ? k.toLowerCase() === "path" : k === "PATH");
  const out = {}, winKeys = new Map(), basePaths = [], overPaths = [];
  for (const [k, v] of Object.entries(baseEnv ?? {})) {
    if (v === undefined || drop(k)) continue;
    if (isPath(k)) { basePaths.push(String(v)); continue; }
    if (isWin) winKeys.set(k.toLowerCase(), k);
    out[k] = String(v);
  }
  for (const [k, v] of Object.entries(overrides ?? {})) {
    if (drop(k)) continue;
    if (isPath(k)) { if (v === undefined) { basePaths.length = 0; overPaths.length = 0; } else overPaths.push(String(v)); continue; }
    if (isWin) {
      const prev = winKeys.get(k.toLowerCase());
      if (prev && prev !== k) delete out[prev];
      if (v === undefined) { winKeys.delete(k.toLowerCase()); delete out[k]; continue; }
      winKeys.set(k.toLowerCase(), k);
    } else if (v === undefined) { delete out[k]; continue; }
    out[k] = String(v);
  }
  const merged = dedupePathValue(overPaths.length ? overPaths : basePaths, isWin);
  if (merged) out.PATH = merged;
  for (const [k, v] of Object.entries(DEFAULT_ENV)) {
    if (!(isWin ? winKeys.has(k.toLowerCase()) : Object.hasOwn(out, k)) && !drop(k)) out[k] = v;
  }
  return out;
}

export function buildSpawnOptions(command, opts = {}) {
  if (/\.(cmd|bat)$/i.test(String(command))) throw new Error("Refusing shell batch wrapper on Windows (Node EINVAL / console flash risk)");
  const platform = opts.platform ?? process.platform;
  const env = normalizeEnvPath(opts.env ?? process.env, {}, { platform, stripPrefixes: opts.stripEnvPrefixes });
  return { cwd: opts.cwd, env, stdio: opts.stdio ?? "pipe", windowsHide: true, shell: false, detached: opts.background ? platform !== "win32" : false };
}

export function spawnWindowless(command, args = [], opts = {}) {
  const child = spawn(command, [...args], buildSpawnOptions(command, opts));
  child.on("error", (e) => opts.onError?.(e));
  if (opts.background) child.unref();
  return child;
}

export function maybeTriggerAsyncUpdate(opts = {}) {
  try {
    const env = opts.env ?? process.env, platform = opts.platform ?? process.platform;
    if (String(env.MINDIE_OFFLINE ?? "").trim() === "1") return { triggered: false, reason: "offline" };
    if (String(env.MINDIE_DISABLE_UPDATE_CHECK ?? "").trim() === "1") return { triggered: false, reason: "disabled" };
    const dirs = opts.dataDirs ?? resolveDataDirs(env, platform);
    const minIntervalMs = opts.minIntervalMs ?? 24 * 3600 * 1000, nowMs = opts.nowMs ?? Date.now();
    if (fs.existsSync(dirs.updateStateFile)) {
      try {
        const { last_check_epoch, next_retry_after_epoch, consecutive_failures } = JSON.parse(fs.readFileSync(dirs.updateStateFile, "utf8"));
        if (![last_check_epoch, next_retry_after_epoch].every((epoch) => Number.isFinite(epoch) && epoch >= 0)) return { triggered: false, reason: "throttled" };
        const nextCheckMs = consecutive_failures > 0 ? next_retry_after_epoch * 1000 : Math.max(next_retry_after_epoch * 1000, last_check_epoch * 1000 + minIntervalMs);
        if (nowMs < nextCheckMs) return { triggered: false, reason: "throttled" };
      } catch { return { triggered: false, reason: "throttled" }; }
    }
    if (opts.hasActiveWork?.()) return { triggered: false, reason: "active_work" };
    const entry = resolveStableEntry({ dataDirs: dirs, platform, env });
    if (!entry.exists) return { triggered: false, reason: "missing_entry" };
    spawnWindowless(entry.command, [...entry.args, "update", "check", "--quiet"], { background: true, stdio: "ignore", platform, env });
    return { triggered: true, reason: "spawned" };
  } catch { return { triggered: false, reason: "error" }; }
}
