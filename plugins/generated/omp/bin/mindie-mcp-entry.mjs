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

import { resolveStableEntry, spawnWindowless } from "../vendor/mindie-host-js/index.mjs";

const entry = resolveStableEntry({ env: process.env, platform: process.platform });
const child = spawnWindowless(entry.command, [...entry.args, "mcp", "serve", ...process.argv.slice(2)], {
  env: process.env,
  platform: process.platform,
  stdio: "inherit",
  onError: (err) => {
    process.stderr.write(JSON.stringify({ schema: "mindie-startup-error/1", error_code: "RUNTIME_MISSING", message: String(err) }) + "\n");
    process.exit(10);
  },
});
child.on("exit", (code) => process.exit(code ?? 1));
