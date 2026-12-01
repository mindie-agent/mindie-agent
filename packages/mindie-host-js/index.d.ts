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

import type { ChildProcess, SpawnOptions } from "node:child_process";

export type PlatformId = NodeJS.Platform;

export interface WindowlessSpawnOptions {
  cwd?: string;
  env?: Record<string, string | undefined>;
  stdio?: "ignore" | "pipe" | "inherit";
  background?: boolean;
  platform?: PlatformId;
  stripEnvPrefixes?: readonly string[];
}

export interface MindieDataDirs {
  configHome: string;
  dataHome: string;
  runtimeDir: string;
  stablePython: string;
  stableShim: string;
  stableBin: string;
  updateStateFile: string;
}

export interface FilterBinaryOptions {
  isWsl?: boolean;
}

export interface StableEntryOptions {
  dataDirs?: MindieDataDirs;
  env?: Record<string, string | undefined>;
  platform?: PlatformId;
  pythonCandidates?: readonly string[];
}

export interface StableEntry {
  command: string;
  args: string[];
  shimPath: string;
  binPath: string;
  stablePython: string;
  exists: boolean;
}

export interface AsyncUpdateOptions {
  dataDirs?: MindieDataDirs;
  env?: Record<string, string | undefined>;
  minIntervalMs?: number;
  hasActiveWork?: () => boolean;
  platform?: PlatformId;
  nowMs?: number;
}

export interface AsyncUpdateResult {
  triggered: boolean;
  reason: "throttled" | "active_work" | "missing_entry" | "spawned";
}

export function buildSpawnOptions(
  command: string,
  opts?: WindowlessSpawnOptions
): SpawnOptions;

export function spawnWindowless(
  command: string,
  args?: readonly string[],
  opts?: WindowlessSpawnOptions
): ChildProcess;

export function normalizeEnvPath(
  baseEnv?: Record<string, string | undefined>,
  overrides?: Record<string, string | undefined>,
  opts?: { platform?: PlatformId; stripPrefixes?: readonly string[] }
): Record<string, string>;

export function normalizeWinPath(
  rawPath: string,
  platform?: PlatformId
): string;

export function isSubpath(
  child: string,
  root: string,
  platform?: PlatformId
): boolean;

export function resolveDataDirs(
  env?: Record<string, string | undefined>,
  platform?: PlatformId
): MindieDataDirs;

export function filterFakeBinaries(
  candidates: readonly string[],
  platform?: PlatformId,
  opts?: FilterBinaryOptions
): string[];

export function resolveStableEntry(
  opts?: StableEntryOptions
): StableEntry;

export function maybeTriggerAsyncUpdate(
  opts?: AsyncUpdateOptions
): AsyncUpdateResult;
