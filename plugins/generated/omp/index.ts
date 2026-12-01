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

import {
  filterFakeBinaries,
  maybeTriggerAsyncUpdate,
  normalizeWinPath,
  resolveDataDirs,
  spawnWindowless,
} from "./vendor/mindie-host-js/index.mjs";

export const MINDIE_OMP_PLUGIN = {
  name: "mindie-agent",
  version: "0.2.0",
  serverName: "mindie-agent",
  toolTimeoutMs: 660000,
  hooksCount: 0,
} as const;

export function resolveOmpRuntime(
  env: Record<string, string | undefined> = process.env,
  platform: NodeJS.Platform = process.platform,
) {
  const dirs = resolveDataDirs(env, platform);
  const validBins = filterFakeBinaries([dirs.stablePython], platform);
  return {
    dataHome: normalizeWinPath(dirs.dataHome, platform),
    configHome: normalizeWinPath(dirs.configHome, platform),
    stablePython: normalizeWinPath(validBins[0] ?? dirs.stablePython, platform),
  };
}

export function launchOmpHelper(
  args: readonly string[],
  env: Record<string, string | undefined> = process.env,
  platform: NodeJS.Platform = process.platform,
) {
  const runtime = resolveOmpRuntime(env, platform);
  return spawnWindowless(runtime.stablePython, args, {
    env,
    platform,
    background: true,
    stdio: "ignore",
  });
}

export function activate(hasActiveWork?: () => boolean) {
  return maybeTriggerAsyncUpdate({
    platform: process.platform,
    hasActiveWork,
  });
}

export default { metadata: MINDIE_OMP_PLUGIN, resolveOmpRuntime, launchOmpHelper, activate };
