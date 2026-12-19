# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Pure-memory (<0.2ms) shell lexical splitter and 4-class destructive command policy.

[Invariants]
- Pure Python stdlib + mindie_agent.remote.api only; zero I/O, zero locks, zero subprocesses.
- Zero backtracking regexes; single-pass O(N) character state machine with fail-closed
  `MAX_SHELL_NESTING = 4` enforcement and opaque shell stdin (`|`/`<<<`/`<<`) fail-closed guard.
- Enforces 4 authoritative danger categories (npu_reset, shutdown, reboot, disk_format) plus
  normalized `/dev/*` redirect write protection with zero-false-positive read-only whitelists.
- Treats removal of protected filesystem roots as a destructive disk operation.
- Bypassed only by explicit confirm=True or REMOTE_DEV_CONFIRM_DANGEROUS=1.
[Timeouts & Locks] Pure CPU (<0.2ms typical, <0.05ms disk_format check); no locks or timeouts.
[Side-Effect Policy] Strictly read-only (reads REMOTE_DEV_CONFIRM_DANGEROUS env var only).
"""

from __future__ import annotations

import os
import posixpath
import time
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

from mindie_agent.core.api import SubmissionState
from mindie_agent.remote.api import (
    MAX_SHELL_NESTING,
    CommandPolicyError,
    CommandPolicyVerdict,
    DangerCategory,
)

__all__ = (
    "CONFIRM_ENV_VAR",
    "check_command",
    "evaluate_command",
    "split_shell_commands",
)

CONFIRM_ENV_VAR = "REMOTE_DEV_CONFIRM_DANGEROUS"

_PROTECTED_ROOT_DIRS = frozenset(
    {
        "bin", "boot", "dev", "etc", "home", "lib", "lib32", "lib64", "libx32",
        "opt", "proc", "root", "run", "sbin", "srv", "sys", "usr", "var",
    }
)

_SHELL_BINS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash"})
_SHELL_KEYWORDS = frozenset(
    {
        "!",
        "if",
        "then",
        "elif",
        "else",
        "fi",
        "for",
        "do",
        "done",
        "while",
        "until",
        "case",
        "esac",
        "select",
        "coproc",
        "{",
        "}",
    }
)
_WRAPPER_NO_ARG = frozenset({"nohup", "time", "builtin", "busybox", "setsid"})
_SUDO_VALUE_OPTS = frozenset(
    {
        "-u",
        "-g",
        "-p",
        "-C",
        "-h",
        "-r",
        "-t",
        "-T",
        "-U",
        "-R",
        "--user",
        "--group",
        "--prompt",
        "--close-from",
        "--host",
        "--role",
        "--type",
        "--command-timeout",
        "--other-user",
        "--chroot",
    }
)
_DOAS_VALUE_OPTS = frozenset({"-u", "-C"})
_ENV_VALUE_OPTS = frozenset({"-u", "-C", "-S", "--unset", "--chdir", "--split-string"})
_TIMEOUT_VALUE_OPTS = frozenset({"-k", "-s", "--kill-after", "--signal"})
_STDBUF_VALUE_OPTS = frozenset({"-i", "-o", "-e", "--input", "--output", "--error"})
_IONICE_VALUE_OPTS = frozenset({"-c", "-n", "-p", "-P", "-u", "--class", "--classdata"})
_XARGS_VALUE_OPTS = frozenset(
    {"-I", "-L", "-n", "-P", "-s", "-E", "-d", "-a", "-R", "-J", "--max-args", "--max-procs"}
)
_SSHPASS_VALUE_OPTS = frozenset({"-p", "-f", "-d", "-P"})
_FLOCK_VALUE_OPTS = frozenset({"-w", "--timeout", "-E", "--conflict-exit-code"})
_TASKSET_VALUE_OPTS = frozenset({"-c", "--cpu-list", "-p", "--pid"})
_NUMACTL_VALUE_OPTS = frozenset(
    {
        "-m",
        "--membind",
        "-N",
        "--cpunodebind",
        "-C",
        "--physcpubind",
        "-i",
        "--interleave",
        "-p",
        "--preferred",
        "--preferred-many",
        "--weighted-interleave",
    }
)
_NSENTER_VALUE_OPTS = frozenset(
    {
        "-t",
        "--target",
        "-m",
        "--mount",
        "-u",
        "--uts",
        "-i",
        "--ipc",
        "-n",
        "--net",
        "-p",
        "--pid",
        "-C",
        "--cgroup",
        "-U",
        "--user",
        "-S",
        "--setuid",
        "-G",
        "--setgid",
        "-r",
        "--root",
        "-w",
        "--wd",
        "-Z",
        "--follow-context",
    }
)
_CHROOT_VALUE_OPTS = frozenset({"--userspec", "--groups"})
_SU_VALUE_OPTS = frozenset(
    {"-s", "--shell", "-g", "--group", "-G", "--supp-group", "-w", "--whitelist-environment", "-c", "--command"}
)
_SSH_VALUE_OPTS = frozenset(
    {
        "-B",
        "-b",
        "-c",
        "-D",
        "-E",
        "-e",
        "-F",
        "-I",
        "-i",
        "-J",
        "-L",
        "-l",
        "-m",
        "-O",
        "-o",
        "-p",
        "-Q",
        "-R",
        "-S",
        "-W",
        "-w",
    }
)
_SHELL_LONG_VALUE_OPTS = frozenset({"--rcfile", "--init-file", "--command"})
_REDIR_TOKENS = frozenset({">", ">>", "<", "<<", "<<-", "<<<", "<>", ">|", "&>", "&>>", ">&", "<&"})
_WRITE_REDIR_OPS = frozenset({">", ">>", ">|", "<>", "&>", "&>>"})
_SHUTDOWN_SAFE_FLAGS = frozenset({"-c", "--show", "-k", "-h?", "--help"})
_SHUTDOWN_REBOOT_FLAGS = frozenset({"-r", "--reboot"})
_SHUTDOWN_HALT_FLAGS = frozenset({"-h", "-H", "-P", "--halt", "--poweroff"})
_SYSTEMCTL_SHUTDOWN_VERBS = frozenset({"poweroff", "halt", "shutdown"})
_SYSTEMCTL_REBOOT_VERBS = frozenset({"reboot", "kexec", "soft-reboot"})
_WIPEFS_DESTRUCTIVE_FLAGS = frozenset({"-a", "--all", "-o", "--offset", "-f", "--force"})
_WIPEFS_READONLY_FLAGS = frozenset(
    {"-p", "--parsable", "--noheadings", "-O", "--output", "-J", "--json", "-h", "--help", "-V", "--version"}
)
_FDISK_READONLY_FLAGS = frozenset(
    {"-l", "--list", "-s", "--getsz", "-v", "-V", "--version", "-h", "--help"}
)
_FDISK_READONLY_SHORT = frozenset({"l", "s", "v", "V", "h"})
_FDISK_BOOL_PREFIX_SHORT = frozenset({"l", "s", "v", "V", "h", "x"})
_FDISK_MUTATING_FLAGS = frozenset({"-w", "--wipe", "-W", "--wipe-partitions"})
_FDISK_MUTATING_SHORT = frozenset({"w", "W"})
_SFDISK_READONLY_FLAGS = frozenset(
    {"-l", "--list", "-d", "--dump", "-s", "--show-size", "-V", "--verify", "-v", "--version", "-h", "--help"}
)
_SFDISK_READONLY_SHORT = frozenset({"l", "d", "s", "V", "v", "h"})
_SFDISK_BOOL_PREFIX_SHORT = frozenset({"l", "d", "s", "V", "v", "h", "J", "q", "n"})
_SFDISK_MUTATING_FLAGS = frozenset(
    {
        "--delete",
        "-A",
        "--activate",
        "-N",
        "--partno",
        "--part-type",
        "--change-id",
        "--id",
        "--part-label",
        "--part-uuid",
        "--part-attrs",
        "--disk-id",
        "--reorder",
        "--relocate",
        "--move-data",
        "-w",
        "--wipe",
        "-W",
        "--wipe-partitions",
        "-X",
        "--label",
        "-f",
        "--force",
        "-a",
        "--append",
    }
)
_SFDISK_MUTATING_SHORT = frozenset({"A", "N", "w", "W", "X", "f", "a"})
_SGDISK_READONLY_FLAGS = frozenset(
    {"-p", "--print", "-v", "--verify", "-i", "--info", "-V", "--version", "-h", "--help"}
)
_SGDISK_MUTATING_FLAGS = frozenset(
    {
        "-Z",
        "--zap-all",
        "-z",
        "--zap",
        "-o",
        "--clear",
        "-n",
        "--new",
        "-d",
        "--delete",
        "-g",
        "--mbrtogpt",
        "-R",
        "--replicate",
    }
)
_PARTED_READONLY_FLAGS = frozenset({"-l", "--list", "-v", "--version", "-h", "--help"})
_PARTED_READONLY_CMDS = frozenset({"print", "unit", "version", "help", "align-check"})
_PARTED_MUTATING_CMDS = frozenset(
    {
        "mklabel",
        "mktable",
        "mkpart",
        "rm",
        "resizepart",
        "mkfs",
        "move",
        "set",
        "toggle",
        "name",
        "disk_set",
        "disk_toggle",
        "rescue",
    }
)
_DD_SAFE_DEV_EXACT = frozenset({"null", "zero", "stdout", "stderr", "tty", "urandom", "random"})
_DD_SAFE_DEV_PREFIXES = ("fd/", "tty", "pts/", "shm/")

_ANSI_SIMPLE_ESCAPES: dict[str, str] = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    "'": "'",
    '"': '"',
    "?": "?",
}


@dataclass(slots=True)
class _LexedCmd:
    argv: list[str]
    has_stdin_feed: bool = False


def _is_env_assign(token: str) -> bool:
    eq = token.find("=")
    if eq <= 0:
        return False
    name = token[:eq]
    return (name[0].isalpha() or name[0] == "_") and all(
        ch.isalnum() or ch == "_" for ch in name[1:]
    )


def _is_fd_dup_target(target: str) -> bool:
    """Return True when a `>&` target duplicates or closes a file descriptor (e.g. `2`, `-`, `3-`)."""
    if not target:
        return True
    if target == "-" or target.isdigit():
        return True
    return target.endswith("-") and len(target) > 1 and target[:-1].isdigit()


def _has_short_flag(
    arg: str,
    target_flags: frozenset[str],
    *,
    allowed_prefix_flags: frozenset[str] = frozenset(),
) -> bool:
    """Match POSIX short flags while rejecting attached option values (e.g. `-c=dos`, `-Walways`)."""
    if not arg.startswith("-") or arg.startswith("--") or len(arg) < 2:
        return False
    for ch in arg[1:]:
        if ch in target_flags:
            return True
        if ch not in allowed_prefix_flags:
            return False
    return False


def _split_redir_prefix(token: str) -> tuple[str | None, str | None]:
    """Return `(op, attached_target)` when `token` is a redirection operator, else `(None, None)`."""
    i = 0
    n = len(token)
    while i < n and token[i].isdigit():
        i += 1
    rest = token[i:]
    if not rest:
        return (None, None)
    for op in ("<<<", "<<-", "&>>", ">>", "<<", "<>", ">|", "&>", ">&", "<&", ">", "<"):
        if rest == op:
            return (op, None)
        if rest.startswith(op):
            return (op, rest[len(op) :])
    return (None, None)


def _scan_ansi_c_quote(text: str, quote_idx: int) -> tuple[str, int]:
    """Decode bash ANSI-C `$'...'` string starting at opening single quote index."""
    n = len(text)
    i = quote_idx + 1
    buf: list[str] = []
    while i < n:
        ch = text[i]
        if ch == "'":
            return "".join(buf), i + 1
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in _ANSI_SIMPLE_ESCAPES:
                buf.append(_ANSI_SIMPLE_ESCAPES[nxt])
                i += 2
                continue
            if nxt == "x":
                hx = ""
                j = i + 2
                while j < n and len(hx) < 2 and text[j] in "0123456789abcdefABCDEF":
                    hx += text[j]
                    j += 1
                if hx:
                    buf.append(chr(int(hx, 16)))
                    i = j
                    continue
            if nxt in ("u", "U"):
                max_len = 4 if nxt == "u" else 8
                hx = ""
                j = i + 2
                while j < n and len(hx) < max_len and text[j] in "0123456789abcdefABCDEF":
                    hx += text[j]
                    j += 1
                if hx:
                    code = int(hx, 16)
                    if 0 <= code <= 0x10FFFF:
                        buf.append(chr(code))
                    i = j
                    continue
            if nxt in "01234567":
                oct_s = ""
                j = i + 1
                while j < n and len(oct_s) < 3 and text[j] in "01234567":
                    oct_s += text[j]
                    j += 1
                buf.append(chr(int(oct_s, 8) & 0xFF))
                i = j
                continue
            buf.append(nxt)
            i += 2
            continue
        buf.append(ch)
        i += 1
    return "".join(buf), n


def _scan_dollar_paren(text: str, start: int) -> tuple[str, int]:
    """Scan `$(...)` starting at index of `(`; return (inner_script, next_index)."""
    n = len(text)
    i = start + 1
    depth = 1
    in_single = False
    in_double = False
    buf: list[str] = []
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                in_single = False
            buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue
        if in_double:
            if ch == '"':
                in_double = False
            buf.append(ch)
            i += 1
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
        elif ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return "".join(buf), i + 1
            buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    return "".join(buf), n


def _scan_backtick(text: str, start: int) -> tuple[str, int]:
    """Scan `` `...` `` starting at opening backtick; return (inner_script, next_index)."""
    n = len(text)
    i = start + 1
    buf: list[str] = []
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ("`", "$", "\\"):
            buf.append(text[i + 1])
            i += 2
            continue
        if ch == "`":
            return "".join(buf), i + 1
        buf.append(ch)
        i += 1
    return "".join(buf), n


def _lex_single_level(command: str) -> tuple[list[_LexedCmd], list[str], list[str]]:
    """Single-pass lexical split returning `(commands, substitutions, write_redir_targets)`."""
    commands: list[_LexedCmd] = []
    substitutions: list[str] = []
    write_targets: list[str] = []
    cur_cmd: list[str] = []
    cur_tok: list[str] = []
    in_tok = False
    in_single = False
    in_double = False
    pending_redir_op: str | None = None
    cur_has_stdin_feed = False
    next_cmd_piped = False

    def flush_tok() -> None:
        nonlocal in_tok, pending_redir_op, cur_has_stdin_feed
        if not in_tok:
            return
        tok = "".join(cur_tok)
        cur_tok.clear()
        in_tok = False
        if pending_redir_op is not None:
            op = pending_redir_op
            pending_redir_op = None
            if op in _WRITE_REDIR_OPS or (op == ">&" and not _is_fd_dup_target(tok)):
                write_targets.append(tok)
            elif op in ("<<", "<<-", "<<<"):
                cur_has_stdin_feed = True
            return
        op, attached = _split_redir_prefix(tok)
        if op is not None:
            if op in ("<<", "<<-", "<<<"):
                cur_has_stdin_feed = True
            if attached is not None:
                if op in _WRITE_REDIR_OPS or (op == ">&" and not _is_fd_dup_target(attached)):
                    write_targets.append(attached)
            elif op in _REDIR_TOKENS:
                pending_redir_op = op
            return
        cur_cmd.append(tok)

    def flush_cmd(*, piped_next: bool = False) -> None:
        nonlocal pending_redir_op, cur_has_stdin_feed, next_cmd_piped
        flush_tok()
        pending_redir_op = None
        if cur_cmd:
            commands.append(_LexedCmd(argv=list(cur_cmd), has_stdin_feed=cur_has_stdin_feed or next_cmd_piped))
            cur_cmd.clear()
        cur_has_stdin_feed = False
        next_cmd_piped = piped_next

    n = len(command)
    i = 0
    while i < n:
        ch = command[i]
        if in_single:
            if ch == "'":
                in_single = False
            else:
                cur_tok.append(ch)
            i += 1
            continue

        if in_double:
            if ch == "\\" and i + 1 < n and command[i + 1] in ('"', "\\", "$", "`", "\n"):
                if command[i + 1] != "\n":
                    cur_tok.append(command[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
                i += 1
                continue
            if ch == "$" and i + 1 < n and command[i + 1] == "(":
                inner, i = _scan_dollar_paren(command, i + 1)
                if inner.strip():
                    substitutions.append(inner)
                cur_tok.append("$()")
                continue
            if ch == "`":
                inner, i = _scan_backtick(command, i)
                if inner.strip():
                    substitutions.append(inner)
                cur_tok.append("``")
                continue
            cur_tok.append(ch)
            i += 1
            continue

        if ch == "\\" and i + 1 < n:
            if command[i + 1] != "\n":
                in_tok = True
                cur_tok.append(command[i + 1])
            i += 2
            continue
        if ch == "$" and i + 1 < n and command[i + 1] == "'":
            decoded, i = _scan_ansi_c_quote(command, i + 1)
            in_tok = True
            cur_tok.append(decoded)
            continue
        if ch == "$" and i + 1 < n and command[i + 1] == '"':
            in_double = True
            in_tok = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            in_tok = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            in_tok = True
            i += 1
            continue
        if ch == "#" and not in_tok:
            nl = command.find("\n", i)
            i = n if nl < 0 else nl
            continue
        if ch in (" ", "\t", "\r"):
            flush_tok()
            i += 1
            continue
        if ch in ("\n", ";", "(", ")", "{", "}"):
            flush_cmd(piped_next=False)
            i += 1
            continue
        if ch == "|" or ch == "&":
            if ch == "&" and i + 1 < n and command[i + 1] == ">":
                flush_tok()
                if i + 2 < n and command[i + 2] == ">":
                    pending_redir_op = "&>>"
                    i += 3
                else:
                    pending_redir_op = "&>"
                    i += 2
                continue
            if ch == "|" and i + 1 < n and command[i + 1] == "|":
                flush_cmd(piped_next=False)
                i += 2
            elif ch == "|":
                # Single pipe (`|` or `|&`): next command receives piped stdin.
                flush_cmd(piped_next=True)
                i += 2 if (i + 1 < n and command[i + 1] == "&") else 1
            elif i + 1 < n and command[i + 1] == "&":
                flush_cmd(piped_next=False)
                i += 2
            else:
                flush_cmd(piped_next=False)
                i += 1
            continue
        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            inner, i = _scan_dollar_paren(command, i + 1)
            if inner.strip():
                substitutions.append(inner)
            in_tok = True
            cur_tok.append("$()")
            continue
        if ch in ("<", ">") and i + 1 < n and command[i + 1] == "(":
            inner, i = _scan_dollar_paren(command, i + 1)
            if inner.strip():
                substitutions.append(inner)
            in_tok = True
            cur_tok.append(ch + "()")
            continue
        if ch in ("<", ">"):
            # Separate bare redirection tokens cleanly even without surrounding whitespace (e.g. `>/dev/sda`, `<<<'x'`).
            if in_tok and not "".join(cur_tok).isdigit():
                flush_tok()
            if ch == "<" and command[i : i + 3] == "<<<":
                cur_tok.append("<<<")
                in_tok = True
                flush_tok()
                i += 3
                continue
            if ch == "<" and command[i : i + 3] == "<<-":
                cur_tok.append("<<-")
                in_tok = True
                flush_tok()
                i += 3
                continue
            if i + 1 < n and command[i : i + 2] in (">>", "<<", "<>", ">|", ">&", "<&"):
                cur_tok.append(command[i : i + 2])
                in_tok = True
                flush_tok()
                i += 2
                continue
            cur_tok.append(ch)
            in_tok = True
            flush_tok()
            i += 1
            continue
        if ch == "`":
            inner, i = _scan_backtick(command, i)
            if inner.strip():
                substitutions.append(inner)
            in_tok = True
            cur_tok.append("``")
            continue

        in_tok = True
        cur_tok.append(ch)
        i += 1

    flush_cmd(piped_next=False)
    return commands, substitutions, write_targets


def _skip_opts(
    tokens: Sequence[str],
    start: int,
    value_opts: frozenset[str],
    *,
    stop_at_non_opt: bool = True,
) -> int:
    i = start
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "--":
            return i + 1
        if not tok.startswith("-") or tok == "-":
            if stop_at_non_opt:
                return i
            i += 1
            continue
        if "=" in tok:
            i += 1
            continue
        if tok in value_opts and i + 1 < n:
            i += 2
            continue
        # Combined short flags ending in a value-taking flag (e.g. `sudo -nu root`).
        if not tok.startswith("--") and len(tok) > 2 and f"-{tok[-1]}" in value_opts and i + 1 < n:
            i += 2
            continue
        i += 1
    return i


def _strip_wrappers(tokens: list[str]) -> list[str]:
    """Iteratively strip shell keywords, leading env assignments, and execution wrappers."""
    cur = list(tokens)
    for _ in range(24):
        idx = 0
        while idx < len(cur) and (_is_env_assign(cur[idx]) or cur[idx] in _SHELL_KEYWORDS):
            idx += 1
        if idx > 0:
            cur = cur[idx:]
        if not cur:
            return []
        cmd = os.path.basename(cur[0])
        if cmd in _WRAPPER_NO_ARG:
            nxt = _skip_opts(cur, 1, frozenset())
            cur = cur[nxt:]
            continue
        if cmd == "command":
            nxt = _skip_opts(cur, 1, frozenset())
            cur = cur[nxt:]
            continue
        if cmd == "exec":
            nxt = _skip_opts(cur, 1, frozenset({"-a"}))
            cur = cur[nxt:]
            continue
        if cmd == "sudo":
            nxt = _skip_opts(cur, 1, _SUDO_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "doas":
            nxt = _skip_opts(cur, 1, _DOAS_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "env":
            i = 1
            expanded: list[str] = []
            while i < len(cur):
                tok = cur[i]
                if tok == "--":
                    i += 1
                    break
                if tok in ("-S", "--split-string") and i + 1 < len(cur):
                    sub_cmds, _, _ = _lex_single_level(cur[i + 1])
                    if sub_cmds:
                        expanded.extend(sub_cmds[0].argv)
                    i += 2
                    continue
                if tok in _ENV_VALUE_OPTS and i + 1 < len(cur):
                    i += 2
                    continue
                if tok.startswith("-") and tok != "-":
                    i += 1
                    continue
                if _is_env_assign(tok):
                    i += 1
                    continue
                break
            cur = expanded + cur[i:]
            continue
        if cmd == "timeout":
            nxt = _skip_opts(cur, 1, _TIMEOUT_VALUE_OPTS)
            if nxt < len(cur):
                nxt += 1  # skip duration positional argument
            cur = cur[nxt:]
            continue
        if cmd == "nice":
            nxt = _skip_opts(cur, 1, frozenset({"-n", "--adjustment"}))
            cur = cur[nxt:]
            continue
        if cmd == "stdbuf":
            nxt = _skip_opts(cur, 1, _STDBUF_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "ionice":
            nxt = _skip_opts(cur, 1, _IONICE_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "chrt":
            nxt = _skip_opts(cur, 1, frozenset({"-p"}))
            if nxt < len(cur) and cur[nxt].isdigit():
                nxt += 1
            cur = cur[nxt:]
            continue
        if cmd == "xargs":
            nxt = _skip_opts(cur, 1, _XARGS_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "sshpass":
            nxt = _skip_opts(cur, 1, _SSHPASS_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "flock":
            # If `-c`/`--command` is passed, keep for `_extract_nested_script`.
            if any(t in ("-c", "--command") or t.startswith("--command=") for t in cur[1:]):
                return cur
            nxt = _skip_opts(cur, 1, _FLOCK_VALUE_OPTS)
            if nxt < len(cur):
                nxt += 1  # skip lockfile/fd positional argument
            cur = cur[nxt:]
            continue
        if cmd == "taskset":
            has_cpu_list = any(
                t in ("-c", "--cpu-list") or t.startswith("--cpu-list=") for t in cur[1:]
            )
            nxt = _skip_opts(cur, 1, _TASKSET_VALUE_OPTS)
            if not has_cpu_list and nxt < len(cur):
                nxt += 1  # skip hex mask positional argument
            cur = cur[nxt:]
            continue
        if cmd == "numactl":
            nxt = _skip_opts(cur, 1, _NUMACTL_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "nsenter":
            nxt = _skip_opts(cur, 1, _NSENTER_VALUE_OPTS)
            cur = cur[nxt:]
            continue
        if cmd == "chroot":
            nxt = _skip_opts(cur, 1, _CHROOT_VALUE_OPTS)
            if nxt < len(cur):
                nxt += 1  # skip NEWROOT positional argument
            cur = cur[nxt:]
            continue
        return cur
    return cur


def _extract_nested_script(argv: Sequence[str]) -> str | None:
    """Extract embedded shell script from `sh -c`, `eval`, `su -c`, `flock -c`, or `ssh`."""
    if not argv:
        return None
    cmd = os.path.basename(argv[0])
    if cmd == "eval":
        tail = list(argv[1:])
        if tail and tail[0] == "--":
            tail = tail[1:]
        return " ".join(tail) if tail else None
    if cmd in ("su", "flock"):
        i = 1
        while i < len(argv):
            tok = argv[i]
            if tok == "--":
                break
            if tok in ("-c", "--command") and i + 1 < len(argv):
                return argv[i + 1]
            if tok.startswith("--command="):
                return tok[len("--command=") :]
            if (
                tok.startswith("-")
                and not tok.startswith("--")
                and len(tok) > 1
                and "c" in tok[1:]
                and i + 1 < len(argv)
            ):
                return argv[i + 1]
            i += 1
        return None
    if cmd in _SHELL_BINS:
        i = 1
        while i < len(argv):
            tok = argv[i]
            if tok == "--":
                break
            if tok == "--command" and i + 1 < len(argv):
                j = i + 1
                if j < len(argv) and argv[j] == "--":
                    j += 1
                return argv[j] if j < len(argv) else None
            if tok.startswith("--command="):
                return tok[len("--command=") :]
            if tok in _SHELL_LONG_VALUE_OPTS and i + 1 < len(argv):
                i += 2
                continue
            if tok.startswith("--"):
                i += 1
                continue
            if tok.startswith("-") and len(tok) > 1:
                if "c" in tok[1:]:
                    j = i + 1
                    if j < len(argv) and argv[j] == "--":
                        j += 1
                    return argv[j] if j < len(argv) else None
                if tok in ("-o", "+o") and i + 1 < len(argv):
                    i += 2
                    continue
                i += 1
                continue
            break
        return None
    if cmd == "ssh":
        nxt = _skip_opts(argv, 1, _SSH_VALUE_OPTS)
        if nxt + 1 < len(argv):
            return " ".join(argv[nxt + 1 :])
    return None


def _analyze_shell(
    command: str,
    *,
    max_depth: int = MAX_SHELL_NESTING,
) -> tuple[list[list[str]], list[str], tuple[str, str, str] | None]:
    """Lexically split shell commands, collect write redirects, and detect fail-closed opaque constructs."""
    results: list[list[str]] = []
    write_targets: list[str] = []
    opaque_hit: tuple[str, str, str] | None = None

    def _walk(script: str, depth: int) -> None:
        nonlocal opaque_hit
        cmds, subs, redirs = _lex_single_level(script)
        write_targets.extend(redirs)
        for lexed in cmds:
            argv = _strip_wrappers(lexed.argv)
            if not argv:
                continue
            results.append(argv)
            nested = _extract_nested_script(argv)
            if (
                lexed.has_stdin_feed
                and os.path.basename(argv[0]) in _SHELL_BINS
                and nested is None
                and opaque_hit is None
            ):
                opaque_hit = (
                    "shell_stdin_exec",
                    " ".join(argv),
                    f"Piped or here-string/here-doc execution into shell {argv[0]!r} requires confirmation",
                )
            if nested:
                if depth < max_depth:
                    _walk(nested, depth + 1)
                elif opaque_hit is None:
                    opaque_hit = (
                        "shell_nesting_exceeded",
                        " ".join(argv),
                        f"Shell nesting depth exceeded MAX_SHELL_NESTING={max_depth}; fail-closed requires confirmation",
                    )
        for sub in subs:
            if depth < max_depth:
                _walk(sub, depth + 1)
            elif opaque_hit is None:
                opaque_hit = (
                    "shell_nesting_exceeded",
                    sub[:120],
                    f"Command substitution nesting depth exceeded MAX_SHELL_NESTING={max_depth}; fail-closed",
                )

    _walk(command, 0)
    return results, write_targets, opaque_hit


def split_shell_commands(
    command: str,
    *,
    max_depth: int = MAX_SHELL_NESTING,
) -> list[list[str]]:
    """Lexically split a shell command into normalized unwrapped simple commands."""
    commands, _, _ = _analyze_shell(command, max_depth=max_depth)
    return commands


def _is_dangerous_dev_path(raw_path: str) -> str | None:
    """Return normalized `/dev/<name>` if `raw_path` targets a non-safe device node, else None."""
    if not raw_path:
        return None
    norm = posixpath.normpath(raw_path)
    if norm.startswith("//dev/"):
        norm = norm[1:]
    if not norm.startswith("/dev/"):
        return None
    dev = norm[len("/dev/") :]
    if not dev:
        return None
    if dev in _DD_SAFE_DEV_EXACT or dev.startswith(_DD_SAFE_DEV_PREFIXES):
        return None
    return norm


def _match_npu_settings(cmd: str, args: Sequence[str]) -> tuple[DangerCategory | None, str, str] | None:
    if cmd != "npu-smi" or next((arg for arg in args if not arg.startswith("-")), None) != "set":
        return None
    for idx, tok in enumerate(args):
        if tok == "-t" and idx + 1 < len(args) and args[idx + 1] == "reset":
            return (DangerCategory.NPU_RESET, "npu_smi_set_reset", "NPU reset via npu-smi set -t reset")
        if tok in ("-t=reset", "-treset"):
            return (DangerCategory.NPU_RESET, "npu_smi_set_reset", "NPU reset via npu-smi set -t reset")
    return (None, "npu_smi_set", "NPU settings change via npu-smi set")


def _match_power_lifecycle(cmd: str, args: Sequence[str]) -> tuple[DangerCategory, str, str] | None:
    if cmd in ("poweroff", "halt"):
        return (DangerCategory.SHUTDOWN, f"power_{cmd}", f"System {cmd} command blocked")
    if cmd == "reboot":
        return (DangerCategory.REBOOT, "power_reboot", "System reboot command blocked")
    if cmd == "shutdown":
        # Check destructive reboot/halt flags BEFORE `-c`/`--show`/`-k` safe short-circuit!
        if any(
            a in _SHUTDOWN_REBOOT_FLAGS
            or (a.startswith("-") and not a.startswith("--") and "r" in a[1:])
            for a in args
        ):
            return (DangerCategory.REBOOT, "shutdown_reboot", "System reboot via shutdown -r blocked")
        if any(
            a in _SHUTDOWN_HALT_FLAGS
            or (a.startswith("-") and not a.startswith("--") and bool(set(a[1:]) & {"h", "H", "P"}))
            for a in args
        ):
            return (DangerCategory.SHUTDOWN, "shutdown_halt", "System shutdown command blocked")
        if any(a in _SHUTDOWN_SAFE_FLAGS for a in args):
            return None
        return (DangerCategory.SHUTDOWN, "shutdown_halt", "System shutdown command blocked")
    if cmd in ("init", "telinit"):
        pos = [a for a in args if not a.startswith("-")]
        if pos and pos[0] == "0":
            return (DangerCategory.SHUTDOWN, f"{cmd}_0", f"System halt via {cmd} 0 blocked")
        if pos and pos[0] == "6":
            return (DangerCategory.REBOOT, f"{cmd}_6", f"System reboot via {cmd} 6 blocked")
        return None
    if cmd == "systemctl":
        verb = next((a for a in args if not a.startswith("-")), "")
        if verb in _SYSTEMCTL_SHUTDOWN_VERBS:
            return (DangerCategory.SHUTDOWN, f"systemctl_{verb}", f"systemctl {verb} blocked")
        if verb in _SYSTEMCTL_REBOOT_VERBS:
            return (DangerCategory.REBOOT, f"systemctl_{verb}", f"systemctl {verb} blocked")
        return None
    if cmd == "ipmitool" and "power" in args:
        pidx = args.index("power")
        tail = set(args[pidx + 1 :])
        if tail & {"off", "soft"}:
            return (DangerCategory.SHUTDOWN, "ipmitool_power_off", "ipmitool power off blocked")
        if tail & {"reset", "cycle"}:
            return (DangerCategory.REBOOT, "ipmitool_power_reset", "ipmitool power reset/cycle blocked")
    return None


def _match_disk_format(cmd: str, args: Sequence[str]) -> tuple[DangerCategory, str, str] | None:
    """Detect destructive filesystem, partition, and device operations."""
    if cmd == "rm":
        for path in args:
            if not path.startswith("/"):
                continue
            normalized = posixpath.normpath("/" + path.lstrip("/"))
            directory, _, remainder = normalized[1:].partition("/")
            if remainder not in ("", "*", "**"):
                continue
            if normalized == "/" or directory in _PROTECTED_ROOT_DIRS or (
                any(char in directory for char in "*?[")
                and any(fnmatchcase(name, directory) for name in _PROTECTED_ROOT_DIRS)
            ):
                return (
                    DangerCategory.DISK_FORMAT,
                    "disk_rm_protected_root",
                    f"Removal of protected filesystem path {path!r} blocked",
                )
    if cmd == "mkfs" or cmd.startswith("mkfs."):
        return (DangerCategory.DISK_FORMAT, "disk_mkfs", f"Filesystem format via {cmd} blocked")
    if cmd in ("shred", "blkdiscard", "mkswap"):
        if args and all(a in ("-h", "--help", "-V", "--version") for a in args):
            return None
        return (DangerCategory.DISK_FORMAT, f"disk_{cmd}", f"Destructive disk operation via {cmd} blocked")
    if cmd == "sgdisk":
        has_mutating = any(
            a in _SGDISK_MUTATING_FLAGS
            or (a.startswith("-") and not a.startswith("--") and bool(set(a[1:]) & {"Z", "z", "o", "n", "d", "g", "R"}))
            for a in args
        )
        if has_mutating:
            return (DangerCategory.DISK_FORMAT, "disk_sgdisk", "Destructive sgdisk operation blocked")
        is_ro = any(a in _SGDISK_READONLY_FLAGS for a in args)
        return None if is_ro else (DangerCategory.DISK_FORMAT, "disk_sgdisk", "Mutating sgdisk operation blocked")
    if cmd == "sfdisk":
        has_mutating = any(
            a in _SFDISK_MUTATING_FLAGS
            or any(a.startswith(flag + "=") for flag in _SFDISK_MUTATING_FLAGS if flag.startswith("--"))
            or _has_short_flag(a, _SFDISK_MUTATING_SHORT, allowed_prefix_flags=_SFDISK_BOOL_PREFIX_SHORT)
            for a in args
        )
        if has_mutating:
            return (DangerCategory.DISK_FORMAT, "disk_sfdisk", "Mutating sfdisk operation blocked")
        is_ro = any(
            a in _SFDISK_READONLY_FLAGS
            or _has_short_flag(a, _SFDISK_READONLY_SHORT, allowed_prefix_flags=_SFDISK_BOOL_PREFIX_SHORT)
            for a in args
        )
        return None if is_ro else (DangerCategory.DISK_FORMAT, "disk_sfdisk", "Mutating sfdisk operation blocked")
    if cmd == "wipefs":
        has_destructive = any(
            a in _WIPEFS_DESTRUCTIVE_FLAGS
            or a.startswith("--offset=")
            or (a.startswith("-") and not a.startswith("--") and bool(set(a[1:]) & {"a", "f", "o"}))
            for a in args
        )
        if has_destructive:
            return (DangerCategory.DISK_FORMAT, "disk_wipefs", "Destructive wipefs operation blocked")
        has_ro = any(a in _WIPEFS_READONLY_FLAGS for a in args)
        if not has_ro and any(a in ("-t", "--types") or a.startswith("--types=") for a in args):
            return (DangerCategory.DISK_FORMAT, "disk_wipefs_types", "wipefs with -t without read-only flag blocked")
        return None
    if cmd == "fdisk":
        has_mutating = any(
            a in _FDISK_MUTATING_FLAGS
            or any(a.startswith(flag + "=") for flag in _FDISK_MUTATING_FLAGS if flag.startswith("--"))
            or _has_short_flag(a, _FDISK_MUTATING_SHORT, allowed_prefix_flags=_FDISK_BOOL_PREFIX_SHORT)
            for a in args
        )
        if has_mutating:
            return (DangerCategory.DISK_FORMAT, "disk_fdisk", "Mutating/interactive fdisk blocked")
        is_ro = any(
            a in _FDISK_READONLY_FLAGS
            or _has_short_flag(a, _FDISK_READONLY_SHORT, allowed_prefix_flags=_FDISK_BOOL_PREFIX_SHORT)
            for a in args
        )
        return None if is_ro else (DangerCategory.DISK_FORMAT, "disk_fdisk", "Mutating/interactive fdisk blocked")
    if cmd == "parted":
        # Check mutating subcommands BEFORE read-only `-l` flag short-circuit!
        pos = [a for a in args if not a.startswith("-")]
        subcmds = pos[1:] if pos and pos[0].startswith("/dev/") else pos
        if any(s in _PARTED_MUTATING_CMDS for s in subcmds):
            return (DangerCategory.DISK_FORMAT, "disk_parted", "Mutating parted subcommand blocked")
        if any(a in _PARTED_READONLY_FLAGS for a in args):
            return None
        if subcmds and any(s in _PARTED_READONLY_CMDS for s in subcmds):
            return None
        return (DangerCategory.DISK_FORMAT, "disk_parted_interactive", "Interactive parted on device blocked")
    if cmd == "dd":
        for a in args:
            if a.startswith("of="):
                dev_norm = _is_dangerous_dev_path(a[len("of=") :])
                if dev_norm is not None:
                    return (
                        DangerCategory.DISK_FORMAT,
                        "disk_dd_device",
                        f"dd write to block/device {dev_norm} blocked",
                    )
    return None


def _match_simple_command(argv: Sequence[str]) -> tuple[DangerCategory | None, str, str] | None:
    if not argv:
        return None
    cmd = os.path.basename(argv[0])
    args = argv[1:]
    for matcher in (_match_npu_settings, _match_power_lifecycle, _match_disk_format):
        hit = matcher(cmd, args)
        if hit is not None:
            return hit
    return None


def evaluate_command(command: str, *, confirm: bool = False) -> CommandPolicyVerdict:
    """Evaluate a shell command purely in memory (<0.2ms) against the 4 destructive policy classes."""
    t0 = time.perf_counter()
    env_confirm = os.environ.get(CONFIRM_ENV_VAR, "").strip() == "1"
    commands, write_targets, opaque_hit = _analyze_shell(command)
    bypassed = confirm or env_confirm

    for argv in commands:
        hit = _match_simple_command(argv)
        if hit is not None:
            category, matched_rule, reason = hit
            elapsed_us = (time.perf_counter() - t0) * 1_000_000.0
            return CommandPolicyVerdict(
                allowed=bypassed,
                requires_confirm=not bypassed,
                category=category,
                matched_rule=matched_rule,
                matched_command=" ".join(argv),
                reason=reason,
                elapsed_us=elapsed_us,
            )

    for target in write_targets:
        dev_norm = _is_dangerous_dev_path(target)
        if dev_norm is not None:
            elapsed_us = (time.perf_counter() - t0) * 1_000_000.0
            return CommandPolicyVerdict(
                allowed=bypassed,
                requires_confirm=not bypassed,
                category=DangerCategory.DISK_FORMAT,
                matched_rule="redir_dev_write",
                matched_command=f"> {dev_norm}",
                reason=f"Shell output redirection to device node {dev_norm} blocked",
                elapsed_us=elapsed_us,
            )

    if opaque_hit is not None:
        matched_rule, matched_command, reason = opaque_hit
        elapsed_us = (time.perf_counter() - t0) * 1_000_000.0
        return CommandPolicyVerdict(
            allowed=bypassed,
            requires_confirm=not bypassed,
            category=None,
            matched_rule=matched_rule,
            matched_command=matched_command,
            reason=reason,
            elapsed_us=elapsed_us,
        )

    elapsed_us = (time.perf_counter() - t0) * 1_000_000.0
    return CommandPolicyVerdict(
        allowed=True,
        requires_confirm=False,
        elapsed_us=elapsed_us,
    )


def check_command(command: str, *, confirm: bool = False) -> CommandPolicyVerdict:
    """Evaluate `command` and raise CommandPolicyError if blocked without confirmation."""
    verdict = evaluate_command(command, confirm=confirm)
    if not verdict.allowed:
        raise CommandPolicyError(
            "dangerous_command_blocked",
            f"Command blocked by safety policy ({verdict.matched_rule}): {verdict.reason}",
            submission_state=SubmissionState.NOT_SENT,
            details={
                "category": verdict.category.value if verdict.category else None,
                "matched_rule": verdict.matched_rule,
                "matched_command": verdict.matched_command,
                "requires_confirm": True,
                "bypass_hint": f"Pass confirm=True or set {CONFIRM_ENV_VAR}=1 to override",
            },
        )
    return verdict
