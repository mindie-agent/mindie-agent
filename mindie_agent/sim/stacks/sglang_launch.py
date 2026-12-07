# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static inspection of SGLang launch commands and Kubernetes argument lists."""

from __future__ import annotations

import re
import shlex

from mindie_agent.sim.ir.total_values import JsonObject, JsonValue

_ENTRY = re.compile(r"(?:-m[\s\"',]+sglang\.launch_server|\bsglang[\s\"',]+serve)\b")
_VARIABLE = re.compile(r"\$\{?([A-Za-z_]\w*)\}?")
_FLAGS = {
    "--model-path", "--served-model-name", "--host", "--port", "--tp", "--tp-size", "--dp", "--dp-size",
    "--ep-size", "--context-length", "--mem-fraction-static", "--max-running-requests",
    "--chunked-prefill-size", "--quantization", "--kv-cache-dtype", "--attention-backend",
    "--device", "--nnodes", "--node-rank", "--dist-init-addr", "--model-impl",
}


def matches(source: str) -> bool:
    return bool(_ENTRY.search(source))


def extract(source: str) -> JsonObject:
    joined = re.sub(r"\\\r?\n", " ", source)
    entry = _ENTRY.search(joined)
    if entry is None:
        raise ValueError("SGLang entrypoint missing")
    tail = joined[entry.end():]
    assignments: dict[str, str] = {}
    if re.search(r"^\s*kind:\s*Deployment\b", source, re.M):
        match = re.search(r"^\s*args:\s*(\[[\s\S]*?\]|(?:\n[ \t]+- [^\n]+)+)", tail, re.M)
        tokens = shlex.split(match.groups("")[0].strip("[]").replace(",", " ")) if match else []
        if tokens and tokens[0] == "-":
            tokens = [token for index, token in enumerate(tokens) if index % 2]
        kind = "kubernetes"
    else:
        tokens = shlex.split(tail.partition("\n")[0], comments=True)
        for assignment in re.finditer(
            r"""^\s*(?:export\s+)?([A-Za-z_]\w*)=["']?([^\s;"']+)""", joined[:entry.start()], re.M,
        ):
            key, value = assignment.groups("")
            assignments[key] = value
        kind = "bash"
    facts: JsonObject = {}
    unresolved: set[str] = set()
    unsupported: list[JsonValue] = []
    for index, token in enumerate(tokens):
        if not token.startswith("--"):
            continue
        name, separator, value = token.partition("=")
        if not separator and index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            value = tokens[index + 1]
        if name not in _FLAGS:
            if re.fullmatch(r"--[a-z][a-z0-9-]+", name):
                unsupported.append(name)
            continue
        if variable := _VARIABLE.fullmatch(value):
            value = assignments.get(variable.groups("")[0], value)
        if missing := [match.groups("")[0] for match in _VARIABLE.finditer(value)]:
            unresolved.update(missing)
            facts[name] = "<unresolved>"
        elif name in {"--model-path", "--host", "--dist-init-addr"}:
            public = (name == "--model-path" and re.fullmatch(r"[\w.-]+/[\w.-]+", value)
                      or name == "--host" and value in {"localhost", "0.0.0.0", "127.0.0.1", "::"})
            facts[name] = value if public else "<parameterized>"
        elif re.fullmatch(r"[\w.+/-]+", value) and not value.startswith("/"):
            facts[name] = value
        else:
            facts[name] = True if not value else "<parameterized>"
    unresolved_values: list[JsonValue] = [name for name in sorted(unresolved)]
    return {"source_format": kind, "declared": facts, "unresolved_substitutions": unresolved_values,
            "unsupported_flags": unsupported}
