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

import { lstatSync, readFileSync, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_SKILL_PATH = path.join(__dirname, "skills", "mindie-agent", "SKILL.md");
const DEFAULT_COMMAND = "${MINDIE_DATA_HOME}/current/mindie_shim.py";
const DEFAULT_ARGS = ["mcp", "serve", "--surface", "all", "--host", "oc"];
const STATIC_ENV = {"GCM_INTERACTIVE": "never", "GIT_TERMINAL_PROMPT": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"};
export const TOOL_TIMEOUT_MS = 660000;

let _cachedPath = null;
let _cachedMtimeMs = -1;
let _cachedSkill = "";

export function readSkillCached(skillPath = DEFAULT_SKILL_PATH) {
  try {
    const mtimeMs = statSync(skillPath).mtimeMs;
    if (_cachedPath === skillPath && _cachedMtimeMs === mtimeMs) {
      return _cachedSkill;
    }
    _cachedSkill = readFileSync(skillPath, "utf8");
    _cachedPath = skillPath;
    _cachedMtimeMs = mtimeMs;
    return _cachedSkill;
  } catch {
    return _cachedPath === skillPath ? _cachedSkill : "";
  }
}

export function resolveDataHome(env = process.env, platform = process.platform) {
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
      const parsed = JSON.parse(readFileSync(lf, "utf8"));
      if (parsed && typeof parsed.python === "string" && parsed.python) cands.push(parsed.python);
    } catch {}
  }
  cands.push(path.win32.join(dataHome, "current", "python.exe"));
  for (const dir of String(env.PATH || env.Path || "").split(";")) {
    if (dir) cands.push(path.win32.join(dir, "python.exe"));
  }
  for (const c of cands) {
    try {
      const st = lstatSync(c);
      if (st.size === 0 && /[\\/]windowsapps[\\/]/i.test(c)) continue;
      if (statSync(c).size > 0) return c;
    } catch {}
  }
  return cands[0];
}

export function buildMcpServerConfig(env = process.env, platform = process.platform) {
  const dataHome = resolveDataHome(env, platform);
  let command = DEFAULT_COMMAND.replace("${MINDIE_DATA_HOME}", dataHome);
  let args = DEFAULT_ARGS.map((tok) => tok.replace("${MINDIE_DATA_HOME}", dataHome));
  if (platform === "win32" && /\.py$/i.test(command)) {
    args = ["-B", "-X", "utf8", command, ...args];
    command = resolveWinPython(dataHome, env);
  }
  return {
    command,
    args,
    timeout: TOOL_TIMEOUT_MS,
    env: { ...STATIC_ENV },
  };
}

export function buildV2McpServerConfig(env = process.env, platform = process.platform) {
  const cfg = buildMcpServerConfig(env, platform);
  return {
    type: "local",
    command: [cfg.command, ...cfg.args],
    enabled: true,
    timeout: { startup: cfg.timeout, catalog: cfg.timeout, execution: cfg.timeout },
    environment: cfg.env,
  };
}

export const Plugin = Object.freeze({
  define(spec) {
    return Object.freeze({ ...spec });
  },
});

function applyOpenCodeV2Setup(ctx, opts, skillPath) {
  const srv = buildV2McpServerConfig(opts.env, opts.platform);
  if (ctx?.mcp && typeof ctx.mcp.transform === "function") {
    ctx.mcp.transform((editor) => {
      if (editor && typeof editor.set === "function") {
        editor.set("mindie-agent", srv);
      }
    });
  }
  if (ctx?.editor && typeof ctx.editor.set === "function") {
    ctx.editor.set("mcp.servers.mindie-agent", srv);
    const skill = readSkillCached(skillPath);
    if (skill) {
      ctx.editor.set("skills.mindie-agent", skill);
    }
  }
}

export function defineOpenCodeV2Plugin(pluginApi = Plugin, opts = {}) {
  const skillPath = opts.skillPath || DEFAULT_SKILL_PATH;
  const api = opts?.Plugin && typeof opts.Plugin.define === "function" ? opts.Plugin : pluginApi;
  return api.define({
    id: "mindie-agent",
    name: "mindie-agent",
    apiVersion: 2,
    hooksCount: 0,
    setup(ctx) {
      applyOpenCodeV2Setup(ctx, opts, skillPath);
    },
  });
}

export function createOpenCodeV2Plugin(opts = {}) {
  return defineOpenCodeV2Plugin(Plugin, opts);
}

export function createOpenCodePlugin(opts = {}) {
  return defineOpenCodeV2Plugin(Plugin, opts);
}

export const pluginV2 = defineOpenCodeV2Plugin(Plugin);
export default pluginV2;
