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

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const name = "mindie-agent";
export const inject = ["agents"];
export const STRIP_ENV_PREFIXES = ["CLAUDE_", "CODEX_"];
export const TOOL_TIMEOUT_MS = 660000;
const DEFAULT_COMMAND = "${MINDIE_DATA_HOME}/current/mindie_shim.py";
const DEFAULT_ARGS = ["mcp", "serve", "--surface", "all", "--host", "dsh"];
const STATIC_ENV = {"GCM_INTERACTIVE": "never", "GIT_TERMINAL_PROMPT": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"};

function resolveDataHome(env = process.env, platform = process.platform) {
  const isWin = platform === "win32";
  const home = (isWin ? env.USERPROFILE || (env.HOMEDRIVE && env.HOMEPATH && env.HOMEDRIVE + env.HOMEPATH) : env.HOME) || os.homedir();
  const paths = isWin ? path.win32 : path.posix;
  const override = env.MINDIE_DATA_HOME;
  if (override === "~") return home;
  if (override?.startsWith("~/") || (isWin && override?.startsWith("~\\"))) {
    return paths.join(home, override.slice(2));
  }
  if (override) return override;
  if (isWin) {
    return paths.join(env.LOCALAPPDATA || paths.join(home, "AppData", "Local"), "mindie-agent");
  }
  return paths.join(env.XDG_DATA_HOME || paths.join(home, ".local", "share"), "mindie-agent");
}

function resolveWinPython(dataHome, env = process.env) {
  const cands = [];
  for (const lf of [path.win32.join(dataHome, "current", "launcher.json"), path.win32.join(dataHome, "bin", "mindie-agent.launcher.json")]) {
    try {
      const parsed = JSON.parse(fs.readFileSync(lf, "utf8"));
      if (parsed && typeof parsed.python === "string" && parsed.python) cands.push(parsed.python);
    } catch {}
  }
  cands.push(path.win32.join(dataHome, "current", "python.exe"));
  for (const dir of String(env.PATH || env.Path || "").split(";")) {
    if (dir) cands.push(path.win32.join(dir, "python.exe"));
  }
  for (const c of cands) {
    try {
      const st = fs.lstatSync(c);
      if (st.size === 0 && /[\\/]windowsapps[\\/]/i.test(c)) continue;
      if (fs.statSync(c).size > 0) return c;
    } catch {}
  }
  return cands[0];
}

function buildCleanEnv(env = process.env) {
  const clean = { ...STATIC_ENV };
  for (const key of Object.keys(env || {})) {
    if (STRIP_ENV_PREFIXES.some((prefix) => key.startsWith(prefix))) {
      clean[key] = "";
    }
  }
  return clean;
}

export function buildDshServerSpec(env = process.env, platform = process.platform) {
  const dataHome = resolveDataHome(env, platform);
  let command = DEFAULT_COMMAND.replace("${MINDIE_DATA_HOME}", dataHome);
  let args = DEFAULT_ARGS.map((tok) => tok.replace("${MINDIE_DATA_HOME}", dataHome));
  if (platform === "win32" && /\.py$/i.test(command)) {
    args = ["-B", "-X", "utf8", command, ...args];
    command = resolveWinPython(dataHome, env);
  }
  return {
    serverName: "mindie-agent",
    transport: "stdio",
    command,
    args,
    env: buildCleanEnv(env),
    toolCallTimeoutMs: TOOL_TIMEOUT_MS,
    failOnStartupError: false,
  };
}

function logDshError(ctx, stage, err) {
  const msg = err instanceof Error ? err.message : String(err);
  const logger = typeof ctx?.logger === "function" ? ctx.logger(name) : ctx?.logger;
  if (typeof logger?.error === "function") {
    logger.error(`[${name}] ${stage} failed: ${msg}`, err);
    return;
  }
  if (typeof logger?.warn === "function") {
    logger.warn(`[${name}] ${stage} failed: ${msg}`, err);
    return;
  }
  console.error(`[${name}] ${stage} failed: ${msg}`, err);
}

export async function apply(ctx, config = {}) {
  let mcpPlugin;
  try {
    mcpPlugin = config?.mcpPluginUrl
      ? await import(config.mcpPluginUrl)
      : await import("@deepseek-ai/dsh-mcp-client");
  } catch (err) {
    logDshError(ctx, "import", err);
    throw err;
  }
  const spec = buildDshServerSpec(process.env, process.platform);
  const mounted = new Map();
  const attach = async (agent) => {
    const sessionId = agent?.session?.id;
    if (!sessionId || mounted.has(sessionId) || typeof agent?.ctx?.plugin !== "function") return;
    const fiber = await agent.ctx.plugin(mcpPlugin, spec);
    mounted.set(sessionId, fiber);
    if (typeof fiber?.await === "function") await fiber.await();
  };
  const detach = async (agent) => {
    const sessionId = agent?.session?.id;
    const fiber = mounted.get(sessionId);
    if (!fiber) return;
    mounted.delete(sessionId);
    await fiber?.dispose?.();
  };
  const existing = typeof ctx?.agents?.list === "function" ? ctx.agents.list() : [];
  for (const agent of existing) {
    try {
      await attach(agent);
    } catch (err) {
      logDshError(ctx, "attach", err);
      throw err;
    }
  }
  if (typeof ctx?.on === "function") {
    ctx.on("agent/created", ({ agent }) => {
      return attach(agent).catch((err) => { logDshError(ctx, "attach", err); });
    });
    ctx.on("agent/disposed", ({ agent }) => {
      detach(agent).catch((err) => { logDshError(ctx, "detach", err); });
    });
  }
  if (typeof ctx?.effect === "function") {
    ctx.effect(() => async () => {
      for (const [sessionId, fiber] of mounted) {
        mounted.delete(sessionId);
        try {
          await fiber?.dispose?.();
        } catch (err) {
          logDshError(ctx, "dispose", err);
        }
      }
    });
  }
}

export default { name, inject, apply, buildDshServerSpec };
