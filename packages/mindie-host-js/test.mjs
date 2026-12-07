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

import assert from "node:assert/strict";
import childProcess from "node:child_process";
import fs from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildSpawnOptions,
  filterFakeBinaries,
  isSubpath,
  maybeTriggerAsyncUpdate,
  normalizeEnvPath,
  normalizeWinPath,
  resolveDataDirs,
  resolveStableEntry,
  spawnWindowless,
} from "./index.mjs";

function makeTempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "mindie-host-js-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function stripLicenseHeader(text) {
  return text.replace(
    /^\/\*\n \* Copyright \(c\) Huawei Technologies Co\., Ltd\. \d{4}-\d{4}\. All rights reserved\.\n \* MindIE is licensed under Mulan PSL v2\.\n(?: \* [^\n]*\n){7} \*\/\n\n?/,
    "",
  );
}

test("core JS modules stay strictly under 180 lines total with zero third-party deps", () => {
  const pkgDir = path.dirname(fileURLToPath(import.meta.url));
  const pkg = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
  assert.equal(pkg.type, "module");
  assert.equal(pkg.dependencies, undefined);

  const coreFiles = ["index.mjs", "win_process.mjs", "paths.mjs"];
  let totalLines = 0;
  for (const name of coreFiles) {
    const raw = fs.readFileSync(path.join(pkgDir, name), "utf8");
    assert.ok(!raw.includes("\r\n"), `${name} must use LF line endings`);
    const text = stripLicenseHeader(raw);
    totalLines += text.split("\n").length - (text.endsWith("\n") ? 1 : 0);
  }
  assert.ok(totalLines < 180, `Expected <180 lines total, got ${totalLines}`);
});

test("buildSpawnOptions rejects .cmd/.bat and enforces Windows windowless invariants", () => {
  assert.throws(() => buildSpawnOptions("C:\\Tools\\mindie-agent.cmd"), /batch wrapper/i);
  assert.throws(() => buildSpawnOptions("runner.BAT"), /batch wrapper/i);

  const winBg = buildSpawnOptions("C:\\Python311\\python.exe", {
    platform: "win32",
    background: true,
    env: { Path: "C:\\A;c:\\a", CLAUDE_CODE: "1" },
    stripEnvPrefixes: ["CLAUDE_"],
  });
  assert.equal(winBg.windowsHide, true);
  assert.equal(winBg.shell, false);
  assert.equal(winBg.detached, false);
  assert.equal(winBg.env.PATH, "C:\\A");
  assert.equal(winBg.env.Path, undefined);
  assert.equal(winBg.env.CLAUDE_CODE, undefined);
  assert.equal(winBg.env.PYTHONUTF8, "1");

  const posixBg = buildSpawnOptions("/usr/bin/python3", {
    platform: "linux",
    background: true,
    env: { PATH: "/usr/bin:/usr/bin:/bin" },
  });
  assert.equal(posixBg.windowsHide, true);
  assert.equal(posixBg.shell, false);
  assert.equal(posixBg.detached, true);
  assert.equal(posixBg.env.PATH, "/usr/bin:/bin");

  const posixFg = buildSpawnOptions("/usr/bin/python3", { platform: "darwin", background: false });
  assert.equal(posixFg.detached, false);
});

test("spawnWindowless runs child process with normalized env and stripped prefixes", async () => {
  const child = spawnWindowless(
    process.execPath,
    ["-e", "process.stdout.write(JSON.stringify({utf8:process.env.PYTHONUTF8,io:process.env.PYTHONIOENCODING,claude:process.env.CLAUDE_CODE??null,codex:process.env.CODEX_ID??null}))"],
    {
      env: { ...process.env, CLAUDE_CODE: "1", CODEX_ID: "abc" },
      stripEnvPrefixes: ["CLAUDE_", "CODEX_"],
    }
  );
  let stdout = "";
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk) => { stdout += chunk; });
  const exitCode = await new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", resolve);
  });
  assert.equal(exitCode, 0);
  assert.deepEqual(JSON.parse(stdout), {
    utf8: "1",
    io: "utf-8",
    claude: null,
    codex: null,
  });
});

test("normalizeEnvPath merges Path/PATH case-insensitively on Windows and respects overrides", () => {
  const merged = normalizeEnvPath(
    { Path: "C:\\Python311;C:\\Tools", PATH: "c:\\python311;C:\\Bin", path: "C:\\Tools;C:\\Extra", CLAUDE_FOO: "x" },
    { FOO: "bar" },
    { platform: "win32", stripPrefixes: ["CLAUDE_"] }
  );
  assert.equal(merged.PATH, "C:\\Python311;C:\\Tools;C:\\Bin;C:\\Extra");
  assert.equal(merged.Path, undefined);
  assert.equal(merged.path, undefined);
  assert.equal(merged.CLAUDE_FOO, undefined);
  assert.equal(merged.FOO, "bar");
  assert.equal(merged.GIT_TERMINAL_PROMPT, "0");
  assert.equal(merged.GCM_INTERACTIVE, "never");

  const overridden = normalizeEnvPath(
    { Path: "C:\\Old", CustomKey: "old", PYTHONUTF8: "0" },
    { PATH: "C:\\New;c:\\new", customkey: "new" },
    { platform: "win32" }
  );
  assert.equal(overridden.PATH, "C:\\New");
  assert.equal(overridden.CustomKey, undefined);
  assert.equal(overridden.customkey, "new");
  assert.equal(overridden.PYTHONUTF8, "0");
});

test("normalizeWinPath strips UNC/extended prefixes and resolves realpathSync.native ancestors", (t) => {
  assert.equal(normalizeWinPath("\\\\?\\C:\\Users\\demo\\sub\\..\\work", "win32"), "C:\\Users\\demo\\work");
  assert.equal(normalizeWinPath("\\\\?\\UNC\\filesrv\\share\\sub\\..\\data", "win32"), "\\\\filesrv\\share\\data");
  assert.equal(normalizeWinPath("~"), normalizeWinPath(os.homedir()));

  const tmp = makeTempDir(t);
  const realTarget = path.join(tmp, "real_dir");
  const linkPath = path.join(tmp, "link_dir");
  fs.mkdirSync(realTarget);
  fs.symlinkSync(realTarget, linkPath, process.platform === "win32" ? "junction" : "dir");

  const normalized = normalizeWinPath(path.join(linkPath, "nonexistent", "leaf.txt"));
  const expectedBase = fs.realpathSync.native(realTarget);
  assert.equal(normalized, path.join(expectedBase, "nonexistent", "leaf.txt"));

  assert.equal(isSubpath("c:\\Root\\Sub\\File.txt", "C:\\Root", "win32"), true);
  assert.equal(isSubpath("D:\\Root\\Sub", "C:\\Root", "win32"), false);
  assert.equal(isSubpath("C:\\Other", "C:\\Root", "win32"), false);
});

test("resolveDataDirs aligns Windows and POSIX non-generational paths", () => {
  const winDirs = resolveDataDirs(
    { USERPROFILE: "C:\\Users\\alice", LOCALAPPDATA: "C:\\Users\\alice\\AppData\\Local" },
    "win32"
  );
  assert.equal(winDirs.configHome, "C:\\Users\\alice\\.mindie");
  assert.equal(winDirs.dataHome, "C:\\Users\\alice\\AppData\\Local\\mindie-agent");
  assert.equal(winDirs.stablePython, "C:\\Users\\alice\\AppData\\Local\\mindie-agent\\current\\python.exe");
  assert.equal(winDirs.stableShim, "C:\\Users\\alice\\AppData\\Local\\mindie-agent\\current\\mindie_shim.py");
  assert.equal(winDirs.updateStateFile, "C:\\Users\\alice\\AppData\\Local\\mindie-agent\\cache\\update-state.json");
  assert.ok(!winDirs.stablePython.includes("runtimes") && !winDirs.stablePython.includes("generations"));

  const posixDirs = resolveDataDirs(
    { HOME: "/home/alice", XDG_DATA_HOME: "/var/data" },
    "linux"
  );
  assert.equal(posixDirs.configHome, "/home/alice/.mindie");
  assert.equal(posixDirs.dataHome, "/var/data/mindie-agent");
  assert.equal(posixDirs.stablePython, "/var/data/mindie-agent/current/bin/python");
  assert.equal(posixDirs.stableBin, "/var/data/mindie-agent/bin/mindie-agent");
  assert.equal(posixDirs.updateStateFile, "/var/data/mindie-agent/cache/update-state.json");

  const cacheOverride = resolveDataDirs(
    { HOME: "/home/alice", MINDIE_DATA_HOME: "/var/data/mindie-agent", MINDIE_CACHE_HOME: "~/separate-cache" },
    "linux"
  );
  assert.equal(cacheOverride.updateStateFile, "/home/alice/separate-cache/update-state.json");
});

test("filterFakeBinaries filters WindowsApps 0B stubs, non-execs, and WSL2 MZ/PE binaries", (t) => {
  const tmp = makeTempDir(t);
  const winAppsDir = path.join(tmp, "WindowsApps");
  fs.mkdirSync(winAppsDir);
  const stubZero = path.join(winAppsDir, "python.exe");
  fs.writeFileSync(stubZero, "");
  const realWinBin = path.join(tmp, "python.exe");
  fs.writeFileSync(realWinBin, "real-python-binary");

  assert.deepEqual(
    filterFakeBinaries([stubZero, path.join(tmp, "missing.exe"), realWinBin], "win32"),
    [realWinBin]
  );

  const nonExec = path.join(tmp, "nonexec");
  fs.writeFileSync(nonExec, "#!/bin/sh\nexit 0\n");
  fs.chmodSync(nonExec, 0o644);

  const peBin = path.join(tmp, "win_tool.exe");
  fs.writeFileSync(peBin, Buffer.from([0x4d, 0x5a, 0x90, 0x00]));
  fs.chmodSync(peBin, 0o755);

  const nativeBin = path.join(tmp, "native_tool");
  fs.writeFileSync(nativeBin, "#!/bin/sh\nexit 0\n");
  fs.chmodSync(nativeBin, 0o755);

  const wslCandidates = process.platform === "win32"
    ? [peBin, "/mnt/c/Windows/System32/cmd.exe", nativeBin]
    : [nonExec, peBin, "/mnt/c/Windows/System32/cmd.exe", nativeBin];
  assert.deepEqual(
    filterFakeBinaries(wslCandidates, "linux", { isWsl: true }),
    [nativeBin]
  );
});

test("resolveStableEntry resolves non-generational shim/bin/python and rejects runtimes/", (t) => {
  const tmp = makeTempDir(t);
  const env = { MINDIE_DATA_HOME: tmp, MINDIE_CONFIG_HOME: path.join(tmp, "cfg") };
  const tmpPosix = tmp.replace(/\\/g, "/");
  const linuxEnv = { MINDIE_DATA_HOME: tmpPosix, MINDIE_CONFIG_HOME: path.posix.join(tmpPosix, "cfg") };

  const missing = resolveStableEntry({ env: linuxEnv, platform: "linux" });
  assert.equal(missing.exists, false);
  assert.equal(missing.command, path.posix.join(tmpPosix, "current", "mindie_shim.py"));

  fs.mkdirSync(path.join(tmp, "bin"), { recursive: true });
  fs.writeFileSync(path.join(tmp, "bin", "mindie-agent"), "#!/bin/sh\n");
  const fromBin = resolveStableEntry({ env: linuxEnv, platform: "linux" });
  assert.equal(fromBin.exists, true);
  assert.equal(fromBin.command, path.posix.join(tmpPosix, "bin", "mindie-agent"));

  fs.mkdirSync(path.join(tmp, "current"), { recursive: true });
  fs.writeFileSync(path.join(tmp, "current", "mindie_shim.py"), "#!/usr/bin/env python3\n");
  const fromShim = resolveStableEntry({ env: linuxEnv, platform: "linux" });
  assert.equal(fromShim.exists, true);
  assert.equal(fromShim.command, path.posix.join(tmpPosix, "current", "mindie_shim.py"));

  // Windows never invokes .cmd wrapper; pairs signed python with mindie_shim.py
  const winStub = path.join(tmp, "WindowsApps", "python.exe");
  fs.mkdirSync(path.dirname(winStub), { recursive: true });
  fs.writeFileSync(winStub, "");
  const winRealPy = path.join(tmp, "Python311", "python.exe");
  fs.mkdirSync(path.dirname(winRealPy), { recursive: true });
  fs.writeFileSync(winRealPy, "signed-py");
  const winEntry = resolveStableEntry({
    env,
    platform: "win32",
    pythonCandidates: [winStub, winRealPy],
  });
  assert.equal(winEntry.command, winRealPy);
  assert.ok(!winEntry.command.endsWith(".cmd"));
  assert.equal(winEntry.args[0], "-B");
  assert.ok(winEntry.args.at(-1).endsWith("mindie_shim.py"));

  assert.throws(
    () =>
      resolveStableEntry({
        platform: "linux",
        dataDirs: {
          configHome: tmp,
          dataHome: tmp,
          runtimeDir: path.join(tmp, "runtime"),
          stablePython: path.join(tmp, "runtime", "runtimes", "slot-1", ".venv", "bin", "python"),
          stableShim: path.join(tmp, "current", "mindie_shim.py"),
          stableBin: path.join(tmp, "bin", "mindie-agent"),
          updateStateFile: path.join(tmp, "cache", "update-state.json"),
        },
      }),
    /generational/i
  );
});

test("maybeTriggerAsyncUpdate reads canonical cache state and honors the retry deadline", (t) => {
  const tmp = makeTempDir(t);
  const env = { HOME: tmp, USERPROFILE: tmp, MINDIE_DATA_HOME: tmp, MINDIE_CACHE_HOME: path.join(tmp, "other-cache") };
  const stateFile = path.join(env.MINDIE_CACHE_HOME, "update-state.json");
  fs.mkdirSync(env.MINDIE_CACHE_HOME);

  const lastCheckEpoch = 1_800_000_000;
  const retryEpoch = lastCheckEpoch + 3600;
  const state = {
    schema: "mindie-update-state/1",
    last_check_epoch: lastCheckEpoch,
    channel_cached_at_epoch: lastCheckEpoch,
    consecutive_failures: 0,
    next_retry_after_epoch: 0,
    available_version: null,
    available_revision: null,
    last_error: null,
  };
  const trigger = (nowMs, options = {}) => maybeTriggerAsyncUpdate({ env, nowMs, ...options });
  const throttled = { triggered: false, reason: "throttled" };
  const missingEntry = { triggered: false, reason: "missing_entry" };
  fs.writeFileSync(stateFile, JSON.stringify(state));
  assert.deepEqual(trigger((lastCheckEpoch + 1) * 1000), throttled);
  assert.deepEqual(trigger((lastCheckEpoch + 86_400) * 1000), missingEntry);

  fs.writeFileSync(stateFile, JSON.stringify({
    ...state,
    consecutive_failures: 1,
    next_retry_after_epoch: retryEpoch,
    last_error: "channel unavailable",
  }));
  const retryMs = retryEpoch * 1000;
  assert.deepEqual(trigger(retryMs - 1, { minIntervalMs: 0 }), throttled);
  assert.deepEqual(trigger(retryMs), missingEntry);

  fs.writeFileSync(stateFile, "{corrupt json");
  assert.deepEqual(trigger(retryMs), throttled);

  fs.unlinkSync(stateFile);
  assert.deepEqual(
    trigger(retryMs, { hasActiveWork: () => true }),
    { triggered: false, reason: "active_work" }
  );
  assert.deepEqual(trigger(retryMs), missingEntry);
});

test("spawnWindowless attaches fail-open error handler and line budget stays <180L", async () => {
  let caughtErr = null;
  const child = spawnWindowless("/nonexistent-mindie-binary-xyz-9999", ["--version"], {
    onError: (e) => {
      caughtErr = e;
    },
  });
  assert.ok(child.listenerCount("error") >= 1, "spawnWindowless must attach child.on('error') fail-open listener");
  await new Promise((r) => setTimeout(r, 80));
  assert.ok(caughtErr instanceof Error, "onError callback should receive spawn ENOENT error without crashing process");

  const pkgDir = path.dirname(fileURLToPath(import.meta.url));
  const totalLines = ["index.mjs", "paths.mjs", "win_process.mjs"].reduce(
    (sum, name) => sum + stripLicenseHeader(fs.readFileSync(path.join(pkgDir, name), "utf8")).split(/\r?\n/).length,
    0
  );
  assert.ok(totalLines < 180, `packages/mindie-host-js total business lines ${totalLines} >= 180`);
});

test("maybeTriggerAsyncUpdate honors MINDIE_OFFLINE and MINDIE_DISABLE_UPDATE_CHECK", () => {
  assert.deepEqual(
    maybeTriggerAsyncUpdate({ env: { MINDIE_OFFLINE: "1" } }),
    { triggered: false, reason: "offline" }
  );
  assert.deepEqual(
    maybeTriggerAsyncUpdate({ env: { MINDIE_DISABLE_UPDATE_CHECK: "1" } }),
    { triggered: false, reason: "disabled" }
  );
});

test("maybeTriggerAsyncUpdate spawns the interpreter from the Windows launcher synchronously", (t) => {
  const tmp = makeTempDir(t);
  const current = path.join(tmp, "current");
  fs.mkdirSync(current);
  fs.writeFileSync(path.join(current, "mindie_shim.py"), "# stable shim fixture\n");
  fs.writeFileSync(path.join(current, "launcher.json"), JSON.stringify({ python: process.execPath }));
  const dataDirs = resolveDataDirs({ MINDIE_DATA_HOME: tmp }, "win32");

  const spawnSpy = t.mock.method(childProcess, "spawn");
  syncBuiltinESMExports();
  try {
    const result = maybeTriggerAsyncUpdate({ dataDirs, platform: "win32", env: {} });
    assert.deepEqual(result, { triggered: true, reason: "spawned" });
    assert.equal(spawnSpy.mock.callCount(), 1);
    const { arguments: [command, args, options], result: child } = spawnSpy.mock.calls[0];
    assert.equal(command, process.execPath);
    assert.deepEqual(args, ["-B", "-X", "utf8", dataDirs.stableShim, "update", "check", "--quiet"]);
    assert.equal(options.windowsHide, true);
    assert.ok(child.pid, "the launcher interpreter should be executable");
  } finally {
    spawnSpy.mock.restore();
    syncBuiltinESMExports();
  }
});
