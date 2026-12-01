# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-dependency deterministic property-based testing engine and domain generators."""

from __future__ import annotations

import os
import random
import zlib
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")
DEFAULT_SEED, DEFAULT_EXAMPLES = 20261130, 50
_SKUS = ("Ascend910B4", "Ascend910B3", "Ascend910B2", "Ascend910_9392", "Ascend910_9382")
_CANN_TAGS = ("8.2.RC1", "8.1.RC1", "8.0.RC3.alpha002", "8.3.0", "8.5.RC1", "9.0.RC1")
_ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_HYPHEN_CHOICES = (
    "publication-check", "model-dir", "step-window", "model-advisor",
    "model-ceiling", "fabric-probe", "screen-import", "offline-bundle", "calibrate-stack",
)


class PropertyFailure(AssertionError):
    """AssertionError carrying deterministic seed, minimal counterexample, and replay hint."""

    def __init__(self, msg: str, *, seed: int, name: str, iteration: int,
                 counterexample: Any, original_counterexample: Any, cause: BaseException) -> None:
        super().__init__(msg)
        self.seed, self.name, self.iteration = seed, name, iteration
        self.counterexample, self.original_counterexample, self.cause = counterexample, original_counterexample, cause


def get_seed(override: int | None = None) -> int:
    raw = os.environ.get("MINDIE_PBT_SEED", "").strip()
    return int(override) if override is not None else (int(raw) if raw else DEFAULT_SEED)


def get_examples(default: int = DEFAULT_EXAMPLES) -> int:
    raw = os.environ.get("MINDIE_PBT_EXAMPLES", "").strip()
    return max(1, int(raw)) if raw else max(1, int(default))


def derive_seed(base_seed: int, name: str) -> int:
    return (base_seed ^ zlib.crc32(name.encode("utf-8"))) & 0xFFFFFFFF


def default_shrink(value: Any) -> Iterator[Any]:
    """Yield smaller deterministic candidates for primitive and container values."""
    if isinstance(value, bool):
        if value:
            yield False
    elif isinstance(value, int) and value != 0:
        yield from sorted({0, int(value / 2), value - 1 if value > 0 else value + 1} - {value}, key=abs)
    elif isinstance(value, float) and value != 0.0:
        yield from (c for c in (0.0, round(value, 2), value / 2.0) if c != value)
    elif isinstance(value, (str, bytes)) and value:
        n = len(value)
        yield value[:0]
        if n > 1:
            yield from (value[: n // 2], value[n // 2 :], *(value[:i] + value[i + 1 :] for i in range(min(n, 8))))
    elif isinstance(value, (list, tuple)) and value:
        ctor, n = (tuple if isinstance(value, tuple) else list), len(value)
        yield ctor()
        if n > 1:
            yield from (ctor(value[: n // 2]), ctor(value[n // 2 :]), *(ctor([*value[:i], *value[i + 1 :]]) for i in range(min(n, 8))))
        yield from (ctor([*value[:i], sub, *value[i + 1 :]]) for i in range(min(n, 5)) for sub in list(default_shrink(value[i]))[:2])
    elif isinstance(value, dict):
        keys = list(value.keys())
        yield from ({kk: vv for kk, vv in value.items() if kk != k} for k in keys[:8])
        yield from ({**value, k: sub} for k in keys[:5] for sub in list(default_shrink(value[k]))[:2])
    elif isinstance(value, (set, frozenset)) and value:
        ctor, items = (frozenset if isinstance(value, frozenset) else set), list(value)
        yield from (ctor(items[:i] + items[i + 1 :]) for i in range(min(len(items), 6)))


def for_all(
    generator: Callable[[random.Random], T], predicate: Callable[[T], Any], *,
    examples: int | None = None, seed: int | None = None, name: str = "",
    shrink: Callable[[T], Iterable[T]] | None = None, max_shrink_steps: int = 48,
) -> None:
    """Run deterministic seeded property checks with greedy counterexample shrinking."""
    base, total = get_seed(seed), get_examples(DEFAULT_EXAMPLES if examples is None else examples)
    prop = name or getattr(predicate, "__name__", "property")
    rng, shrinker = random.Random(derive_seed(base, prop)), shrink or default_shrink
    for idx in range(total):
        sample = generator(rng)
        try:
            if predicate(sample) is False:
                raise AssertionError("Property predicate returned False")
        except Exception as exc:
            minimal, last_exc = sample, exc
            for _ in range(max_shrink_steps):
                for cand in shrinker(minimal):
                    try:
                        if predicate(cand) is False:
                            raise AssertionError("Property predicate returned False")
                    except Exception as sub_exc:
                        minimal, last_exc = cand, sub_exc
                        break
                else:
                    break
            msg = (f"Property {prop!r} failed on iteration {idx}/{total} (seed={base}).\n"
                   f"Minimal counterexample: {repr(minimal)[:400]}\nCause: {type(last_exc).__name__}: {last_exc}\n"
                   f"Replay: MINDIE_PBT_SEED={base} pytest tests/property -k {prop}")
            raise PropertyFailure(msg, seed=base, name=prop, iteration=idx,
                                  counterexample=minimal, original_counterexample=sample, cause=last_exc) from last_exc


def gen_host_alias(rng: random.Random) -> str:
    return f"{rng.choice(('ascend-a2', 'ascend-a3', 'npu-node', 'train-box', 'infer-pod', 'cann-host'))}{rng.choice(('-', '_', '.'))}{rng.randint(1, 99):02d}"


def gen_ssh_config(rng: random.Random) -> dict[str, Any]:
    alias, hostname = gen_host_alias(rng), f"10.{rng.randint(1, 254)}.{rng.randint(0, 254)}.{rng.randint(1, 254)}"
    user, port = rng.choice(("root", "HwHiAiUser", "tester", "ascend_ops")), rng.choice((22, 2222, 22022, 30022))
    pj = f"bastion-{rng.randint(1, 9)}" if rng.random() < 0.6 else None
    pc = f"ssh -W %h:%p jump-{rng.randint(1, 4)}" if (not pj and rng.random() < 0.4) else None
    id_file = rng.choice(("/tmp/keys/my key dir/id ed25519", "/tmp/ssh keys/ascend key", "/tmp/plain/id_ed25519"))
    lines = [f"# ssh {alias}", f"Host {alias}", f"  HostName {hostname}", f"  User {user}", f"  Port {port}",
             f'  IdentityFile "{id_file}"', *([f"  ProxyJump {pj}"] if pj else []), *([f"  ProxyCommand {pc}"] if pc else [])]
    return {"alias": alias, "hostname": hostname, "user": user, "port": port, "proxy_jump": pj, "proxy_command": pc, "identity_file": id_file, "config_text": "\n".join(lines) + "\n"}


def gen_cann_version_cfg(rng: random.Random) -> dict[str, Any]:
    tag = rng.choice(_CANN_TAGS)
    build = f"{tag.split('.')[0]}.{rng.randint(0, 5)}.0.0.{rng.randint(100, 999)}"
    comments = [f"# version: {rng.randint(1, 3)}.{rng.randint(0, 9)}", f"# format_version={rng.randint(1, 9)}.0", "# ascend-toolkit"]
    rng.shuffle(comments)
    body = [*comments[: rng.randint(1, 3)], f"compiler_version=[{build}:{tag}]", f"runtime_running_version=[{build}:{tag}]", f"opp_version=[{build}:{tag}]"]
    return {"expected_tag": tag, "build": build, "content": "\n".join(body) + "\n"}


def gen_win_or_posix_path(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(("posix", "win_drive", "win_extended", "win_unc"))
    segs = [rng.choice(("models", "qwen3-32b", "测试 路径", "dir#1%20", "cache_v2", "my project", "ascend")) for _ in range(rng.randint(2, 5))]
    prefix = {"posix": "/", "win_drive": "C:\\", "win_extended": "\\\\?\\C:\\", "win_unc": "\\\\filesrv\\share\\"}[kind]
    return {"kind": kind, "path": prefix + ("/" if kind == "posix" else "\\").join(segs), "segments": segs, "has_cjk": any("测" in s for s in segs), "has_spaces": any(" " in s for s in segs)}


def gen_mcp_params(rng: random.Random) -> dict[str, Any]:
    return {"action": rng.choice(("model-advisor", "model-ceiling", "profile-capture", "calibrate-stack")), "bool_str": rng.choice(("false", "0", "no", "off", "False", "FALSE")),
            "sku": rng.choice(_SKUS), "unknown_key": f"bogus_param_{rng.randint(1, 999)}", "structured_val": {"shapes": [[rng.randint(1, 8), rng.choice((128, 512, 2048))]], "tags": ["a", "b"]}}


def gen_dsh_yaml(rng: random.Random) -> dict[str, Any]:
    style, uid = rng.choice(("flow_list", "block_list", "top_mapping", "empty")), f"user-plugin-{rng.randint(1, 99)}"
    tpl = {"flow_list": f"[{{insert: [{{id: {uid}, name: '@user/{uid}'}}]}}]\n", "empty": "",
           "block_list": f"- insert:\n    - id: {uid}\n      name: '@user/{uid}'\n", "top_mapping": f"plugins:\n  - id: {uid}\n    name: '@user/{uid}'\n"}
    return {"style": style, "yaml_text": tpl[style], "existing_ids": [] if style == "empty" else [uid]}


def gen_calibration_bundle(rng: random.Random) -> dict[str, Any]:
    sku = rng.choice(_SKUS)
    return {"sku": sku, "other_sku": rng.choice([s for s in _SKUS if s != sku]), "compute_scale": round(rng.uniform(0.6, 1.8), 3),
            "hbm_scale": round(rng.uniform(0.6, 1.8), 3), "sample_count": rng.choice((0, 0, rng.randint(1, 20))),
            "families": rng.sample(("matmul", "attention", "moe", "allreduce", "rmsnorm"), k=rng.randint(1, 3))}


def gen_pd_topology(rng: random.Random) -> dict[str, Any]:
    ranks, tp_p, tp_d = rng.choice((8, 16)), rng.choice((1, 2, 4)), rng.choice((1, 2, 4))
    p_cnt, d_cnt = rng.randint(1, min(max(1, (ranks - tp_d) // tp_p), 4)), 1
    d_cnt = rng.randint(1, max(1, min((ranks - p_cnt * tp_p) // tp_d, 4)))
    if p_cnt * tp_p + d_cnt * tp_d > ranks:
        p_cnt, d_cnt, tp_p, tp_d = 1, 1, 2, 2
    return {"ranks_per_node": ranks, "prefill_instances": p_cnt, "decode_instances": d_cnt, "tp_p": tp_p, "tp_d": tp_d, "base_port": rng.randrange(18000, 48000, 100)}


def gen_lease_state(rng: random.Random) -> dict[str, Any]:
    num_dies = rng.choice((4, 8, 16))
    ops = [{"op": rng.choice(("acquire", "acquire", "renew", "expire", "release", "stale_fence")), "holder": f"job-{rng.randint(1, 4)}",
            "count": rng.randint(1, max(1, num_dies // 2)), "ttl_s": rng.randint(30, 180), "advance_s": rng.randint(10, 240), "step": i} for i in range(rng.randint(4, 14))]
    return {"num_dies": num_dies, "ops": ops}


def gen_ram_swap_snapshot(rng: random.Random) -> dict[str, Any]:
    mem_total, swap_total = rng.choice((8192, 16384, 32768, 65536)), rng.choice((0, 4096, 8192, 16384))
    swap_used = rng.randint(0, swap_total) if swap_total else 0
    return {"mem_total_mb": mem_total, "mem_avail_mb": rng.randint(512, mem_total), "swap_total_mb": swap_total, "swap_used_mb": swap_used,
            "swap_used_pct": round(100.0 * swap_used / swap_total, 2) if swap_total else 0.0, "budget_mb": rng.choice((2048, 3584, 4096, 8192)),
            "remote_hosts": [{"alias": gen_host_alias(rng), "cpu_cores": rng.choice((32, 64, 128)), "memory_total_mb": rng.choice((65536, 131072, 262144)), "os": "linux"}]}


def gen_secrets_blob(rng: random.Random) -> dict[str, Any]:
    priv_ip, lan_ip = f"10.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}", f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
    rack, doc_ip, ver = f"rack{rng.randint(1, 99):02d}", rng.choice(("192.0.2.10", "198.51.100.25", "203.0.113.42")), rng.choice(_CANN_TAGS)
    api_key, gh_tok = "sk-" + "".join(rng.choices(_ALNUM, k=28)), "ghp_" + "".join(rng.choices(_ALNUM, k=36))
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----"
    text = f"host={rack} ip={priv_ip} peer={lan_ip} key={api_key} tok={gh_tok} doc={doc_ip} loop=127.0.0.1 cann={ver}\n{pem}\n"
    return {"text": text, "must_redact": [priv_ip, lan_ip, rack, api_key, gh_tok, "BEGIN OPENSSH PRIVATE KEY"], "must_preserve": [doc_ip, "127.0.0.1", ver]}


def gen_timeout_budget(rng: random.Random) -> dict[str, Any]:
    inners = [round(rng.uniform(1.0, 120.0), 1) for _ in range(rng.randint(1, 4))]
    grace, valid = round(rng.uniform(3.0, 60.0), 1), rng.random() < 0.5
    outer = sum(inners) + grace + (rng.uniform(0.0, 30.0) if valid else -rng.uniform(0.5, grace + 1.0))
    return {"inner_budgets": inners, "cleanup_grace": grace, "outer_timeout": round(max(0.1, outer), 2), "is_valid": outer >= sum(inners) + grace, "raw_host_timeout": rng.choice((250, 500, 600, 601, 1200, 30000, 660000))}


def gen_cli_flag_fuzz(rng: random.Random) -> dict[str, Any]:
    choices, bad = rng.sample(_HYPHEN_CHOICES, k=rng.randint(2, 5)), f"badcmd{rng.randint(1, 99)}"
    return {"hyphenated_choices": choices, "bad_choice": bad, "argparse_error": f"argument subcommand: invalid choice: '{bad}' (choose from {', '.join(repr(c) for c in choices)})"}
