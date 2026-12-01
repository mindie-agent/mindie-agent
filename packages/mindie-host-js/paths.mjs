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

const stripExt = (p) => p.replace(/^\\\\\?\\UNC\\/i, "\\\\").replace(/^\\\\\?\\/, "");
const isWslEnv = () => {
  if (process.env.WSL_DISTRO_NAME) return true;
  try { return /microsoft/i.test(fs.readFileSync("/proc/version", "utf8")); } catch { return false; }
};
const hasPeMagic = (fp) => {
  let fd;
  try { fd = fs.openSync(fp, "r"); const b = Buffer.alloc(2); return fs.readSync(fd, b, 0, 2, 0) === 2 && b[0] === 0x4d && b[1] === 0x5a; }
  catch { return false; } finally { if (fd !== undefined) fs.closeSync(fd); }
};
export function normalizeWinPath(rawPath, platform = process.platform) {
  const pMod = platform === "win32" ? path.win32 : path.posix;
  let value = String(rawPath ?? "");
  if (value === "~") value = os.homedir();
  else if (value.startsWith("~/") || value.startsWith("~\\")) value = pMod.join(os.homedir(), value.slice(2));
  let resolved = pMod.resolve(stripExt(value)), cur = resolved;
  const tail = [];
  while (cur && !fs.existsSync(cur)) {
    const parent = pMod.dirname(cur);
    if (parent === cur) break;
    tail.unshift(pMod.basename(cur));
    cur = parent;
  }
  if (cur && fs.existsSync(cur)) {
    try { const real = stripExt(fs.realpathSync.native(cur)); resolved = tail.length ? pMod.join(real, ...tail) : real; } catch {}
  }
  return stripExt(resolved);
}
export function isSubpath(child, root, platform = process.platform) {
  const c = normalizeWinPath(child, platform), r = normalizeWinPath(root, platform);
  const pMod = platform === "win32" ? path.win32 : path.posix;
  if (platform === "win32" && (c.match(/^[a-z]:/i)?.[0]?.toLowerCase() ?? "") !== (r.match(/^[a-z]:/i)?.[0]?.toLowerCase() ?? "")) return false;
  const rel = pMod.relative(r, c);
  return rel === "" || (!rel.startsWith("..") && !pMod.isAbsolute(rel));
}
export function resolveDataDirs(env = process.env, platform = process.platform) {
  const isWin = platform === "win32", pMod = isWin ? path.win32 : path.posix;
  const home = isWin ? env.USERPROFILE || (env.HOMEDRIVE && env.HOMEPATH ? `${env.HOMEDRIVE}${env.HOMEPATH}` : "") || env.HOME || os.homedir() : env.HOME || os.homedir();
  const dataHome = env.MINDIE_DATA_HOME || (isWin ? pMod.join(env.LOCALAPPDATA || pMod.join(home, "AppData", "Local"), "mindie-agent") : pMod.join(env.XDG_DATA_HOME || pMod.join(home, ".local", "share"), "mindie-agent"));
  const runtimeDir = pMod.join(dataHome, "runtime");
  const cacheHome = env.MINDIE_CACHE_HOME?.trim().replace(/^~(?=$|[\\/])/, () => home) || pMod.join(dataHome, "cache");
  return {
    configHome: env.MINDIE_CONFIG_HOME || pMod.join(home, ".mindie"), dataHome, runtimeDir,
    stablePython: isWin ? pMod.join(dataHome, "current", "python.exe") : pMod.join(dataHome, "current", "bin", "python"),
    stableShim: pMod.join(dataHome, "current", "mindie_shim.py"),
    stableBin: isWin ? pMod.join(dataHome, "bin", "mindie-agent.cmd") : pMod.join(dataHome, "bin", "mindie-agent"),
    updateStateFile: pMod.join(cacheHome, "update-state.json"),
  };
}
export function filterFakeBinaries(candidates, platform = process.platform, opts = {}) {
  const isWin = platform === "win32", isWsl = opts.isWsl ?? (platform === "linux" && isWslEnv()), out = [];
  for (const cand of candidates ?? []) {
    if (typeof cand !== "string" || !cand) continue;
    let st, lst;
    try { lst = fs.lstatSync(cand); st = lst.isSymbolicLink() ? fs.statSync(cand) : lst; } catch { continue; }
    if (!st.isFile() || st.size === 0 || (isWin && /[\\/]windowsapps[\\/]/i.test(cand) && (st.size === 0 || lst.size === 0))) continue;
    if (!isWin) {
      try { fs.accessSync(cand, fs.constants.X_OK); } catch { continue; }
      if (isWsl && (/^\/mnt\/[a-z]\//i.test(cand) || hasPeMagic(cand))) continue;
    }
    out.push(cand);
  }
  return out;
}
export function resolveStableEntry(opts = {}) {
  const platform = opts.platform ?? process.platform, env = opts.env ?? process.env, pMod = platform === "win32" ? path.win32 : path.posix;
  const dirs = opts.dataDirs ?? resolveDataDirs(env, platform), { stableShim, stableBin, stablePython, dataHome } = dirs;
  if (/(?:^|[\\/])(?:runtimes|generations)[\\/]/i.test(`${stableShim}|${stableBin}|${stablePython}`)) throw new Error("Stable entry must never target generational runtimes/");
  const normFs = (p) => (platform === "win32" && process.platform !== "win32" ? p.replace(/\\/g, "/") : p);
  const exists = (p) => fs.existsSync(p) || (platform === "win32" && process.platform !== "win32" && fs.existsSync(normFs(p)));
  const readPy = (fp) => { try { const p = JSON.parse(fs.readFileSync(normFs(fp), "utf8"))?.python; return typeof p === "string" && p ? [p] : []; } catch { return []; } };
  if (platform === "win32") {
    const lCands = [...readPy(pMod.join(dataHome, "current", "launcher.json")), ...readPy(pMod.join(dataHome, "bin", "mindie-agent.launcher.json"))];
    const pathCands = (env.PATH || env.Path || "").split(";").filter(Boolean).flatMap((d) => ["python.exe", "python3.exe"].map((n) => pMod.join(d, n)));
    const py = filterFakeBinaries([...lCands, stablePython, ...(opts.pythonCandidates ?? []), ...pathCands].map(normFs), "win32")[0] ?? stablePython;
    const shimOk = exists(stableShim);
    return { command: py, args: shimOk ? ["-B", "-X", "utf8", stableShim] : ["-B", "-X", "utf8", "-m", "mindie_agent"], shimPath: stableShim, binPath: stableBin, stablePython, exists: exists(py) && (shimOk || py === stablePython) };
  }
  const lPy = readPy(pMod.join(dataHome, "current", "launcher.json")).find(exists);
  if (lPy && exists(stableShim)) return { command: lPy, args: ["-B", "-X", "utf8", stableShim], shimPath: stableShim, binPath: stableBin, stablePython, exists: true };
  for (const [cmd, args] of [[stableShim, []], [stableBin, []], [stablePython, ["-B", "-X", "utf8", "-m", "mindie_agent"]]]) {
    if (exists(cmd)) return { command: cmd, args, shimPath: stableShim, binPath: stableBin, stablePython, exists: true };
  }
  return { command: stableShim, args: [], shimPath: stableShim, binPath: stableBin, stablePython, exists: false };
}
