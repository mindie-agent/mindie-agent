# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline properties for non-Sim filesystem, SSH, privacy, and CLI boundaries."""

from __future__ import annotations

import ast
import codecs
import csv
import gzip
import hashlib
import io
import json
import os
import random
import shlex
import shutil
import sqlite3
import stat
import string
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.coord.host_queue_client import load_host_queue_payload
from mindie_agent.coord.machines import load_machines
from mindie_agent.core.io import read_text_utf8_sig, safe_extract_archive
from mindie_agent.core.outcome import (
    Deadline,
    OutcomeState,
    PreconditionError,
    StateCorruptError,
    SubmissionState,
)
from mindie_agent.core.platform import which_native
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.diagnostics.bundle_doctor import build_bundle, has_redaction_findings
from mindie_agent.knowledge.api import DistillProposal, UnitProvenance, UnitTriggers
from mindie_agent.knowledge.distill import redact_proposal_local
from mindie_agent.knowledge.model import freeze_mapping
from mindie_agent.knowledge.state_store import (
    KbStateStore,
    count_unresolved_intents_readonly,
    inspect_db_health,
)
from mindie_agent.profiler.sources.atomic_io import read_regular_bytes, safe_write_bytes
from mindie_agent.remote.api import CommandPolicyError, PathPolicyError, RemoteError
from mindie_agent.remote.auth import (
    compute_auth_id,
    load_auth_profile_for_target,
    save_auth_profile,
)
from mindie_agent.remote.command_policy import check_command, evaluate_command
from mindie_agent.remote.ops_patch import apply_patch_local
from mindie_agent.remote.ssh_pool import render_shell_ssh_cmd, resolve_ssh_command_for_machine
from mindie_agent.remote.target import (
    build_ssh_argv,
    parse_explicit_endpoint,
    parse_ssh_config,
    resolve_target,
)
from tests.property._pbt import for_all

pytestmark = pytest.mark.tier1

ArchiveKind = Literal["zip", "tar"]
LinkKind = Literal["symlink", "hardlink"]
_BOM = codecs.BOM_UTF8


def _tag(rng: random.Random) -> str:
    return f"{rng.randrange(1 << 32):08x}"


def _filename(rng: random.Random) -> str:
    return f"{rng.choice(('测试', '資料', '노드', 'café', '模型 文件'))}-{_tag(rng)}"


def _payload(rng: random.Random) -> bytes:
    body = f"记录 {_filename(rng)}".encode()
    return rng.choice((b"", _BOM)) + body + rng.choice((b"\n", b"\r\n"))


def _symlink(link: Path, target: Path, *, directory: bool) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows account lacks filesystem symlink privileges")
        raise


def _tree(root: Path) -> dict[str, tuple[int, int, int, int, bytes | str | None]]:
    """Include directory metadata so a transient create/unlink also changes the snapshot."""
    state = {}
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        content = None
        if stat.S_ISLNK(info.st_mode):
            content = os.readlink(path)
        elif stat.S_ISREG(info.st_mode):
            content = path.read_bytes()
        state[path.relative_to(root).as_posix()] = (
            info.st_mode, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, content,
        )
    return state


@dataclass(frozen=True, slots=True)
class ArchiveMember:
    name: str
    content: bytes = b""
    link: tuple[LinkKind, str] | None = None


def _write_archive(path: Path, kind: ArchiveKind, members: tuple[ArchiveMember, ...]) -> None:
    if kind == "tar":
        with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
            for entry in members:
                member = tarfile.TarInfo(entry.name)
                if entry.link is None:
                    member.size = len(entry.content)
                    archive.addfile(member, io.BytesIO(entry.content))
                else:
                    link_kind, member.linkname = entry.link
                    member.type = tarfile.SYMTYPE if link_kind == "symlink" else tarfile.LNKTYPE
                    archive.addfile(member)
    else:
        with zipfile.ZipFile(path, "w") as archive:
            for entry in members:
                member = zipfile.ZipInfo(entry.name)
                content = entry.content
                if entry.link is not None:
                    link_kind, target = entry.link
                    assert link_kind == "symlink"
                    member.create_system = 3
                    member.external_attr = (stat.S_IFLNK | 0o777) << 16
                    content = target.encode("utf-8")
                archive.writestr(member, content)


def _archive_case(rng: random.Random) -> tuple[str, str, bytes, str, str]:
    return _filename(rng), _filename(rng), _payload(rng), rng.choice(("/", "\\")), rng.choice(string.ascii_letters)


@pytest.mark.parametrize("kind", ("tar", "zip"))
def test_pbt_archive_members_stay_inside_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: ArchiveKind,
) -> None:
    monkeypatch.chdir(tmp_path)

    def check(sample: tuple[str, str, bytes, str, str]) -> None:
        directory, leaf, payload, separator, drive = sample
        with tempfile.TemporaryDirectory(dir=tmp_path) as work:
            case = Path(work).resolve()
            dest = case / "extract"
            dest.mkdir()
            outside = case / "outside"
            outside.mkdir()
            canary = outside / leaf
            canary.write_bytes(b"outside canary")
            archive = case / f"capture.{kind}"
            good = ArchiveMember(f"{directory}/\ufeff{leaf}", payload)
            drive_prefix = case.drive or f"{drive}:"
            drive_absolute = canary.as_posix() if case.drive else f"{drive_prefix}{separator}{leaf}"
            drive_relative = f"{drive_prefix}{case.name}/{outside.name}/{leaf}" if case.drive else f"{drive_prefix}{leaf}"
            unsafe = [
                (ArchiveMember(separator.join(("..", "outside", leaf)), payload), "ARCHIVE_PATH_TRAVERSAL"),
                (ArchiveMember(canary.as_posix(), payload), "ARCHIVE_ABSOLUTE_PATH"),
                (ArchiveMember(drive_absolute, payload), "ARCHIVE_ABSOLUTE_PATH"),
                (ArchiveMember(drive_relative, payload), "ARCHIVE_ABSOLUTE_PATH"),
                (ArchiveMember(f"{directory}/NUL.txt", payload), "ARCHIVE_WINDOWS_DEVICE_NAME"),
                (ArchiveMember(f"{directory}/{leaf}.", payload), "ARCHIVE_RESERVED_NAME"),
            ]
            link_code = "ARCHIVE_UNSAFE_ENTRY" if kind == "tar" else "ARCHIVE_SYMLINK_FORBIDDEN"
            unsafe.append((ArchiveMember(directory, link=("symlink", f"../outside/{leaf}")), link_code))
            if kind == "tar":
                unsafe.append((ArchiveMember(directory, link=("hardlink", canary.as_posix())), link_code))
            for member, error_code in unsafe:
                _write_archive(archive, kind, (good, member))
                before = _tree(case)
                with pytest.raises(PreconditionError) as caught:
                    safe_extract_archive(archive, dest)
                assert caught.value.error_code == error_code
                assert _tree(case) == before

            _write_archive(archive, kind, (good,))
            output = dest / good.name
            assert safe_extract_archive(archive, dest, max_uncompressed_bytes=len(payload)) == (output,)
            assert output.read_bytes() == payload
            assert tuple(p for p in dest.rglob("*") if p.is_file()) == (output,)
            assert canary.read_bytes() == b"outside canary"

    for_all(_archive_case, check, examples=16, name="archive_members_stay_inside_root", max_shrink_steps=0)


@pytest.mark.parametrize("kind", ("tar", "zip"))
def test_pbt_archive_preexisting_symlink_parent(tmp_path: Path, kind: ArchiveKind) -> None:
    def check(sample: tuple[str, str, bytes, str, str]) -> None:
        directory, leaf, payload, separator, _ = sample
        with tempfile.TemporaryDirectory(dir=tmp_path) as work:
            case = Path(work).resolve()
            dest = case / "extract"
            outside = case / "outside"
            dest.mkdir()
            outside.mkdir()
            _symlink(dest / directory, outside, directory=True)
            archive = case / f"capture.{kind}"
            _write_archive(archive, kind, (ArchiveMember(f"{directory}{separator}{leaf}", payload),))
            before = _tree(case)
            with pytest.raises(PreconditionError) as caught:
                safe_extract_archive(archive, dest)
            assert caught.value.error_code == "ARCHIVE_PATH_TRAVERSAL"
            assert _tree(case) == before

    for_all(_archive_case, check, examples=12, name="archive_preexisting_symlink_parent", max_shrink_steps=0)


@dataclass(frozen=True, slots=True)
class PatchCase:
    leaf: str
    hop: str
    depth: int
    marker: str
    unified: bool


def _patch_case(rng: random.Random) -> PatchCase:
    return PatchCase(_filename(rng), _filename(rng), rng.randint(1, 4), _tag(rng), rng.choice((True, False)))


def _update_patch(path: str, old: str, new: str, *, unified: bool) -> str:
    if unified:
        return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{old}\n+{new}\n"
    return f"*** Begin Patch\n*** Update File: {path}\n@@\n-{old}\n+{new}\n*** End Patch\n"


def test_pbt_patch_realpath_containment(tmp_path: Path) -> None:
    def check(sample: PatchCase) -> None:
        with tempfile.TemporaryDirectory(dir=tmp_path) as work:
            case = Path(work).resolve()
            root = case / "workspace"
            outside = case / "workspace-sibling"
            locks = case / "locks"
            nested = root / "nested"
            nested.mkdir(parents=True)
            outside.mkdir()
            old, new = f"before {sample.marker}", f"修改 {sample.marker}"
            canary = outside / sample.leaf
            canary.write_bytes(f"{old}\n".encode())
            local = nested / sample.leaf
            local.write_bytes(f"{old}\n".encode())
            _symlink(root / "outside-hop", outside, directory=True)
            last = root / "outside-hop"
            for index in range(sample.depth):
                link = nested / f"{sample.hop}-{index}"
                _symlink(link, last, directory=True)
                last = link
            _symlink(root / "in-root-hop", nested, directory=True)
            _symlink(root / "leaf-link", canary, directory=False)

            def apply(text: str) -> None:
                apply_patch_local(text, root=str(root), lock_dir=locks)

            before = _tree(case)
            paths = (
                f"../{outside.name}/{sample.leaf}",
                f"nested/../outside-hop/{sample.leaf}",
                f"{last.relative_to(root).as_posix()}/{sample.leaf}",
            )
            for path in paths:
                with pytest.raises(PathPolicyError) as caught:
                    apply(_update_patch(path, old, new, unified=sample.unified))
                assert caught.value.code == "path_outside_root"
                assert caught.value.submission_state is SubmissionState.NOT_SENT
                assert _tree(case) == before
            missing = f"{last.relative_to(root).as_posix()}/new/subdir/{sample.leaf}"
            blocked_writes = (
                f"*** Begin Patch\n*** Add File: {missing}\n+{new}\n*** End Patch\n",
                f"*** Begin Patch\n*** Update File: nested/{sample.leaf}\n*** Move to: {missing}\n*** End Patch\n",
            )
            for patch in blocked_writes:
                with pytest.raises(PathPolicyError) as caught:
                    apply(patch)
                assert caught.value.code == "path_outside_root"
                assert _tree(case) == before

            before_roots = _tree(root), _tree(outside)
            with pytest.raises(PathPolicyError) as caught:
                apply(_update_patch("leaf-link", old, new, unified=sample.unified))
            assert caught.value.code == "refuse_overwrite_symlink"
            assert (_tree(root), _tree(outside)) == before_roots

            apply(_update_patch(f"in-root-hop/{sample.leaf}", old, new, unified=sample.unified))
            assert local.read_bytes() == f"{new}\n".encode()
            assert canary.read_bytes() == f"{old}\n".encode()

    for_all(_patch_case, check, examples=16, name="patch_realpath_containment")


def _atomic_case(rng: random.Random) -> tuple[str, int, bytes, bytes]:
    return _filename(rng), rng.randint(1, 4), _BOM + _payload(rng).removeprefix(_BOM), _payload(rng)


def test_pbt_profiler_atomic_write_with_tmpdir_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def check(sample: tuple[str, int, bytes, bytes]) -> None:
        leaf, depth, initial, replacement = sample
        with tempfile.TemporaryDirectory(dir=tmp_path) as work, monkeypatch.context() as env:
            case = Path(work).resolve()
            real = case.joinpath("private", "var", *(f"目录-{n}" for n in range(depth)))
            real.mkdir(parents=True)
            alias = case / "var"
            _symlink(alias, real, directory=True)
            for key in ("TMPDIR", "TEMP", "TMP"):
                env.setenv(key, str(alias))
            env.setattr(tempfile, "tempdir", None)
            spelling = Path(tempfile.gettempdir())
            assert spelling.resolve() == real
            target = real / leaf

            before = _tree(case)
            assert safe_write_bytes(spelling / leaf, initial) is False
            assert _tree(case) == before

            # On macOS exercise the actual trusted alias, when the pytest root is under it.
            for name in ("var", "tmp", "etc") if sys.platform == "darwin" else ():
                private = Path("/private") / name
                if real.is_relative_to(private) and (Path("/") / name).resolve() == private:
                    target = Path("/") / name / real.relative_to(private) / leaf
                    break
            assert safe_write_bytes(target, initial, exclusive=True) is True
            assert read_regular_bytes(target) == initial
            first_inode = target.stat().st_ino
            assert safe_write_bytes(target, replacement, exclusive=True) is False
            assert target.read_bytes() == initial
            assert target.stat().st_ino == first_inode
            assert safe_write_bytes(target, replacement) is True
            assert target.stat().st_ino != first_inode
            assert read_regular_bytes(target) == replacement
            assert (real / leaf).read_bytes() == replacement
            assert read_text_utf8_sig(target) == replacement.decode("utf-8-sig").replace("\r\n", "\n")
            assert tuple(real.iterdir()) == (real / leaf,)
            assert set(_tree(case)) == {*before, (real / leaf).relative_to(case).as_posix()}

    for_all(_atomic_case, check, examples=16, name="profiler_atomic_write_with_tmpdir_alias", max_shrink_steps=0)


@dataclass(frozen=True, slots=True)
class SshCase:
    label: str
    port: int
    identity_name: str
    marker: str


def _ssh_case(rng: random.Random) -> SshCase:
    return SshCase(f"node-{_tag(rng)}", rng.randint(1, 65535), _filename(rng), _tag(rng))


def test_pbt_ssh_target_and_shell_argument_boundaries(tmp_path: Path) -> None:
    def check(sample: SshCase) -> None:
        host = f"{sample.label}.example.invalid"
        user = f"user-{sample.marker}"
        key = str(tmp_path / f"{sample.identity_name} key")
        target = parse_explicit_endpoint(f"{user}@{host}:{sample.port}")
        target = replace(target, identity_file=key)
        command = shlex.join(("printf", "%s", f"{sample.marker} ; | $() `\n"))
        ssh_bin = "ssh"
        baseline = build_ssh_argv(target, command, ssh_bin=ssh_bin)
        assert baseline[-7:] == ("-l", user, "-p", str(sample.port), "--", host, command)
        assert baseline[baseline.index("-i") + 1] == key
        for fragment in (";", "|", "$()", "`", "'", '"'):
            for field in ("host", "user"):
                value = f"{sample.label}{fragment}{sample.marker}"
                mutated = replace(target, **{field: value})
                argv = build_ssh_argv(mutated, command, ssh_bin=ssh_bin)
                assert shlex.split(render_shell_ssh_cmd(mutated, command, ssh_bin=ssh_bin)) == list(argv)
                expected_tail = list(baseline[-7:])
                expected_tail[5 if field == "host" else 1] = value
                assert argv[:-7] == baseline[:-7]
                assert argv[-7:] == tuple(expected_tail)

        for value in (f"-oProxyCommand={sample.marker}", f"{host}\n{sample.marker}", f"{host}\t{sample.marker}"):
            for field in ("host", "user", "proxy_jump"):
                with pytest.raises(RemoteError) as caught:
                    build_ssh_argv(replace(target, **{field: value}), command, ssh_bin=ssh_bin)
                assert caught.value.code == "invalid_ssh_argument"
                assert caught.value.submission_state is SubmissionState.NOT_SENT
        for port in ("0", str(65536 + sample.port), f"{sample.port};{sample.marker}"):
            with pytest.raises(RemoteError) as caught:
                parse_explicit_endpoint(f"{user}@{host}:{port}")
            assert caught.value.code == "invalid_target_port"
            assert caught.value.submission_state is SubmissionState.NOT_SENT

    for_all(_ssh_case, check, examples=24, name="ssh_target_and_shell_argument_boundaries")


@pytest.mark.skipif(shutil.which("ssh") is None, reason="OpenSSH client not installed in test container")
def test_pbt_ssh_config_proxy_command_stays_in_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def check(sample: SshCase) -> None:
        with tempfile.TemporaryDirectory(dir=tmp_path) as work, monkeypatch.context() as env:
            case = Path(work)
            config = case / sample.identity_name
            env.setenv("MINDIE_SSH_CONFIG", str(config))
            host = f"{sample.label}.example.invalid"
            proxy = f"ssh -W %h:%p bastion-{sample.marker}.example.invalid"
            config.write_bytes(_BOM + (
                f"Host {sample.label}\r\n  HostName {host}\r\n  User ops\r\n"
                f"  Port {sample.port}\r\n  ProxyCommand {proxy}\r\n"
            ).encode())
            assert parse_ssh_config(ssh_config_path=config)[sample.label]["proxycommand"] == proxy
            target = resolve_target(sample.label, ssh_config_path=config, machines_path=case / "missing.json")
            assert (target.host, target.user, target.port, target.alias) == (host, "ops", sample.port, sample.label)
            argv = build_ssh_argv(target, "true", ssh_bin="ssh")
            assert argv[1:3] == ("-F", str(config))
            assert argv[-7:] == ("-l", "ops", "-p", str(sample.port), "--", sample.label, "true")
            assert all("ProxyCommand" not in arg and proxy not in arg for arg in argv)

    for_all(_ssh_case, check, examples=12, name="ssh_config_proxy_command_stays_in_config")


@pytest.mark.parametrize(
    ("command", "args", "category", "rule"),
    (
        ("reboot", (), "reboot", "power_reboot"),
        ("poweroff", (), "shutdown", "power_poweroff"),
        ("npu-smi", ("set", "-t", "reset"), "npu_reset", "npu_smi_set_reset"),
        ("mkfs", ("/dev/pbt-canary",), "disk_format", "disk_mkfs"),
    ),
)
def test_pbt_command_policy_denies_wrapped_destructive_intent(
    command: str, args: tuple[str, ...], category: str, rule: str,
) -> None:
    def generate(rng: random.Random) -> tuple[str, str]:
        token = rng.choice((command, f"'{command}'", f'"{command}"', shlex.quote(f"/sbin/{command}")))
        wrapper = rng.choice(("command", "env", "exec", ""))
        spacing = rng.choice((" ", "\t", "  "))
        prefix = f"printf %s {_tag(rng)}"
        shell_text = rng.choice(("{0}", f"{prefix} && {{0}}", f"{prefix}\n{{0}}", f"{prefix} | {{0}}"))
        wrapped = spacing.join(part for part in (wrapper, token, *args) if part)
        return shell_text.format(wrapped), shell_text.format(shlex.join(("printf", "%s", " ".join((command, *args)))))

    def check(sample: tuple[str, str]) -> None:
        raw_command, benign = sample
        assert evaluate_command(benign).allowed is True
        verdict = evaluate_command(raw_command)
        assert verdict.allowed is False and verdict.requires_confirm is True
        assert verdict.category is not None and verdict.category.value == category
        assert verdict.matched_rule == rule
        with pytest.raises(CommandPolicyError) as caught:
            check_command(raw_command)
        assert caught.value.code == "dangerous_command_blocked"
        assert caught.value.submission_state is SubmissionState.NOT_SENT
        assert caught.value.details["category"] == category
        assert caught.value.details["matched_rule"] == rule

    for_all(generate, check, examples=16, name="command_policy_denies_wrapped_destructive_intent", max_shrink_steps=0)


@dataclass(frozen=True, slots=True)
class PrivacyCase:
    marker: str
    lines: tuple[str, ...]
    secrets: tuple[str, ...]
    doc_ip: str


def _privacy_case(rng: random.Random) -> PrivacyCase:
    def token() -> str:
        return "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(24, 38)))

    api_key, pat, password, bearer, private_key = token(), "ghp_" + token(), token() + "!", token(), token()
    internal = f"10.{rng.randint(20, 240)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}"
    public = f"{rng.choice((1, 8, 9))}.{rng.randint(10, 250)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}"
    label = rng.choice(("OPENSSH PRIVATE KEY", "RSA PRIVATE KEY", "PRIVATE KEY"))
    lines = [
        f"X-API-Key: {api_key}",
        f"git token {pat}",
        f"{rng.choice(('password', 'passwd', '密码'))}={password}",
        f"Authorization: Bearer {bearer}",
        f"-----BEGIN {label}-----\n{private_key}\n-----END {label}-----",
        f"peer {internal}",
        f"{rng.choice(('rank_ip', 'master_addr', 'host_ip'))}={public}",
    ]
    rng.shuffle(lines)
    return PrivacyCase(
        f"采集记录 {_tag(rng)}", tuple(lines), (api_key, pat, password, bearer, private_key, internal, public),
        f"203.0.113.{rng.randint(1, 254)}",
    )


def _assert_private_output(text: str, sample: PrivacyCase) -> None:
    assert sample.marker in text
    assert sample.doc_ip in text
    for secret in sample.secrets:
        assert secret not in text
    assert "PRIVATE KEY-----" not in text


def test_pbt_diag_bundle_and_kb_proposal_redact_every_sensitive_leaf(tmp_path: Path) -> None:
    def check(sample: PrivacyCase) -> None:
        banner = f"{sample.marker} docs {sample.doc_ip}"
        text = "\n".join((banner, *sample.lines)) + "\n"
        nested = {"records": [{"text": line} for line in sample.lines], "title": banner, "attempt": 3}
        assert has_redaction_findings(text)
        with tempfile.TemporaryDirectory(dir=tmp_path) as work:
            case = Path(work)
            attachment = case / "证据.log"
            triage = case / "triage.json"
            bundle = case / "bundle.json"
            attachment.write_bytes(text.encode())
            triage.write_text(json.dumps({"schema": "mindie-triage/2", "metadata": nested}), encoding="utf-8")
            receipt, serialized = build_bundle(
                logs_root=case / "logs", include_files=(attachment,), from_triage=triage, output_path=bundle,
            )
            assert receipt.attachments_included == 1 and receipt.triage_included is True
            assert bundle.read_bytes() == serialized.encode()
            doc = json.loads(serialized)
            attachment_entry, = doc["attachments"]
            triage_entry, = doc["triage_reports"]
            _assert_private_output(attachment_entry["content"], sample)
            cleaned_nested = triage_entry["report"]["metadata"]
            assert cleaned_nested["title"] == banner and cleaned_nested["attempt"] == 3
            assert len(cleaned_nested["records"]) == len(sample.lines)
            _assert_private_output(json.dumps(cleaned_nested, ensure_ascii=False), sample)
            _assert_private_output(serialized, sample)
            assert has_redaction_findings(doc) is False

        proposal = DistillProposal(
            unit_id="unit-pbt-privacy", node_path="vllm-ascend", tier="L2", category="sop",
            evidence_strength="reproduced_empirical", title=banner, summary=sample.lines[0],
            conditions=freeze_mapping(nested), triggers=UnitTriggers(error_signatures=sample.lines),
            inherits_from=(), provenance=UnitProvenance(source_type="incident_log", source_locator="capture.log"),
            body=text,
        )
        redacted, hits, blocked = redact_proposal_local(proposal)
        assert blocked is False and hits >= 3 * len(sample.secrets)
        assert redacted.title == banner and redacted.provenance == proposal.provenance
        _assert_private_output(redacted.body, sample)
        cleaned_conditions = redacted.conditions
        records = cleaned_conditions["records"]
        assert len(records) == len(sample.lines)
        assert cleaned_conditions["attempt"] == 3
        _assert_private_output("\n".join((cleaned_conditions["title"], *(row["text"] for row in records))), sample)
        _assert_private_output("\n".join((redacted.title, redacted.summary, *redacted.triggers.error_signatures)), sample)
        repeated, remaining, blocked_again = redact_proposal_local(redacted)
        assert repeated == redacted and remaining == 0 and blocked_again is False

    for_all(_privacy_case, check, examples=16, name="diag_bundle_and_kb_proposal_redact_every_sensitive_leaf")


@pytest.mark.case_timeout(120)
def test_pbt_readonly_cli_and_db_checks_leave_zero_files(
    tmp_path: Path,
    isolate_host_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def generate(rng: random.Random) -> tuple[str, bytes]:
        return _filename(rng), rng.choice((b"", rng.randbytes(rng.randint(80, 320))))

    def check(sample: tuple[str, bytes]) -> None:
        name, corrupt_bytes = sample
        with tempfile.TemporaryDirectory(dir=tmp_path) as work, monkeypatch.context() as env:
            case = Path(work)
            env.chdir(case)
            data = case / name / "data"
            config = case / name / "config"
            diag = data / "diagnostics"
            db = data / "kb" / "kb-state.sqlite3"
            env.setenv("MINDIE_DATA_HOME", str(data))
            env.setenv("MINDIE_CONFIG_HOME", str(config))
            env.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag))

            def inspect(expected: Literal["missing", "ok", "corrupt"]) -> None:
                before = _tree(case), _tree(isolate_host_environment)
                rc = cli_main(["doctor", "--json"])
                doctor = json.loads(capsys.readouterr().out)
                assert doctor["schema"] == "mindie-doctor-report/1", doctor
                assert rc == doctor["exit_code"]
                sqlite_check, = (item for item in doctor["checks"] if item["name"] == "sqlite")
                if expected == "corrupt":
                    assert sqlite_check["status"] == "fail" and sqlite_check["error_code"] == "SQLITE_UNHEALTHY"
                else:
                    assert sqlite_check["status"] == "ok"
                    assert ("kb=ok" if expected == "ok" else "kb=not_initialized") in sqlite_check["details"]
                assert (_tree(case), _tree(isolate_host_environment)) == before

                cli_main(["diag", "status", "--json"])
                assert json.loads(capsys.readouterr().out)["schema"] == "mindie-doctor/1"
                assert (_tree(case), _tree(isolate_host_environment)) == before
                assert inspect_db_health(db)[0] == expected
                if expected == "corrupt":
                    error = sqlite3.DatabaseError if corrupt_bytes else StateCorruptError
                    with pytest.raises(error):
                        count_unresolved_intents_readonly(db)
                else:
                    assert count_unresolved_intents_readonly(db) == (0 if expected == "ok" else None)
                assert (_tree(case), _tree(isolate_host_environment)) == before
                assert all(not db.with_name(db.name + ext).exists() for ext in ("-wal", "-shm"))

            inspect("missing")
            assert not data.exists() and not config.exists()
            KbStateStore(db).initialize()
            assert db.read_bytes()[18:20] == b"\x02\x02"
            inspect("ok")
            directory_mode = stat.S_IMODE(db.parent.stat().st_mode)
            db_mode = stat.S_IMODE(db.stat().st_mode)
            try:
                db.chmod(0o444)
                if os.name != "nt":
                    db.parent.chmod(0o555)
                inspect("ok")
            finally:
                db.parent.chmod(directory_mode)
                db.chmod(db_mode)
            db.write_bytes(corrupt_bytes)
            corrupt_inode = db.stat().st_ino
            inspect("corrupt")
            assert db.stat().st_ino == corrupt_inode and db.read_bytes() == corrupt_bytes

    for_all(generate, check, examples=12, name="readonly_cli_and_db_checks_leave_zero_files", max_shrink_steps=0)


_POST_310_IMPORTS = frozenset(("tomllib", "exceptiongroup"))
_POST_310_MEMBERS = {
    "asyncio": frozenset(("TaskGroup", "Runner", "timeout", "timeout_at")),
    "builtins": frozenset(("ExceptionGroup", "BaseExceptionGroup")),
    "datetime": frozenset(("UTC",)),
    "enum": frozenset(("StrEnum",)),
    "typing": frozenset(("Self", "LiteralString", "Never", "TypeAliasType", "override")),
}


def _post_310_uses(source: ast.AST, path: str) -> list[str]:
    """Spot unavailable imports while permitting explicit remote-runtime fallbacks."""
    guarded_imports = {
        id(statement)
        for node in ast.walk(source) if isinstance(node, ast.Try)
        and any(isinstance(handler.type, ast.Name) and handler.type.id == "ImportError" for handler in node.handlers)
        for statement in node.body
        if isinstance(statement, ast.ImportFrom) and statement.module in {"enum", "builtins"}
    }
    guarded_imports.update(
        id(statement) for node in ast.walk(source)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
        for statement in node.body if isinstance(statement, ast.ImportFrom)
    )
    modules = {name: name for name in _POST_310_MEMBERS}
    violations = []
    for node in ast.walk(source):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _POST_310_IMPORTS:
                    violations.append(f"{path}:{node.lineno}: {alias.name}")
                if root in _POST_310_MEMBERS:
                    modules[alias.asname or root] = root
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            module = node.module or ""
            for alias in node.names:
                guarded = id(node) in guarded_imports and (module, alias.name) in {
                    ("enum", "StrEnum"), ("builtins", "BaseExceptionGroup"),
                }
                if module in _POST_310_IMPORTS or (alias.name in _POST_310_MEMBERS.get(module, ()) and not guarded):
                    violations.append(f"{path}:{node.lineno}: {module}.{alias.name}")
    for node in ast.walk(source):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = modules.get(node.value.id, "")
            if node.attr in _POST_310_MEMBERS.get(module, ()):
                violations.append(f"{path}:{node.lineno}: {module}.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _POST_310_MEMBERS["builtins"]:
            violations.append(f"{path}:{node.lineno}: {node.id}")
    return violations


# Without a 3.10 binary, run the zipapp in an isolated interpreter with the
# newer imports and attributes removed. The AST check still enforces 3.10 grammar.
_RUN_WITH_310_IMPORTS = """
import asyncio, builtins, datetime, enum, importlib.abc, runpy, sys, typing

class RejectNewModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.', 1)[0] in {'tomllib', 'exceptiongroup'}:
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, RejectNewModules())
modules = ((datetime, ('UTC',)), (enum, ('StrEnum',)),
           (builtins, ('ExceptionGroup', 'BaseExceptionGroup')),
           (asyncio, ('TaskGroup', 'Runner', 'timeout', 'timeout_at')),
           (typing, ('Self', 'LiteralString', 'Never', 'TypeAliasType', 'override')))
for module, names in modules:
    for name in names:
        if hasattr(module, name):
            delattr(module, name)
runpy.run_path(sys.argv[1], run_name='__main__')
"""


def test_pbt_host_queue_zipapp_runs_with_python_310_contract(tmp_path: Path) -> None:
    payload = load_host_queue_payload()
    assert payload.sha256 == hashlib.sha256(payload.source_bytes).hexdigest()
    assert payload.size_bytes == len(payload.source_bytes) <= 96 * 1024
    from mindie_agent.coord import host_queue_remote

    source_path = Path(host_queue_remote.__file__)
    source = ast.parse(source_path.read_bytes(), filename=str(source_path), feature_version=(3, 10))
    assert _post_310_uses(source, source_path.name) == []
    with zipfile.ZipFile(io.BytesIO(payload.source_bytes)) as archive:
        assert {"__main__.py", "mindie_agent/coord/host_queue_remote.py"} <= set(archive.namelist())
        for name in archive.namelist():
            if name.endswith(".py"):
                tree = ast.parse(archive.read(name), filename=name, feature_version=(3, 10))
                assert _post_310_uses(tree, name) == []
    script = tmp_path / "host-queue.pyz"
    script.write_bytes(payload.source_bytes)
    flags = ("-I", "-B", "-S")
    python310 = sys.executable if sys.version_info[:2] == (3, 10) else which_native("python3.10")
    if python310 is not None:
        argv = (str(python310), *flags, str(script))
    else:
        argv = (sys.executable, *flags, "-c", _RUN_WITH_310_IMPORTS, str(script))

    def generate(rng: random.Random) -> tuple[str, int, str]:
        return _filename(rng), rng.choice((2, 3, 4)), _tag(rng)

    def check(sample: tuple[str, int, str]) -> None:
        name, version, lease_id = sample
        path = tmp_path / name
        before = _tree(tmp_path)
        request = {"action": "status", "protocol_version": version, "host_state_dir": str(path), "lease_id": lease_id}
        outcome = run_owned(ProcessSpec(
            argv=argv, deadline=Deadline.from_timeout(4.0), cwd=tmp_path,
            stdin_bytes=json.dumps(request, ensure_ascii=False).encode(),
        ))
        assert outcome.outcome is OutcomeState.SUCCEEDED and outcome.exit_code == 0, outcome.stderr.decode()
        assert outcome.stderr == b""
        assert json.loads(outcome.stdout) == {
            "ok": True, "initialized": False, "coordination_epoch": None, "min_protocol_version": 2,
            "leases": [], "ports": [], "compile_slots": [], "host_state_dir": str(path),
        }
        assert _tree(tmp_path) == before

    for_all(generate, check, examples=12, name="host_queue_zipapp_runs_with_python_310_contract", max_shrink_steps=0)


@dataclass(frozen=True, slots=True)
class LegacyCase:
    endpoint: SshCase
    bom: bool
    legacy_names: bool
    profile_form: Literal["legacy", "current"]
    fingerprint: Literal["stored", "public", "private"]
    fallback_layout: Literal["managed", "flat"]


def _legacy_case(rng: random.Random) -> LegacyCase:
    return LegacyCase(
        _ssh_case(rng), rng.choice((True, False)), rng.choice((True, False)), rng.choice(("legacy", "current")),
        rng.choice(("stored", "public", "private")), rng.choice(("managed", "flat")),
    )


def _json_bytes(value: object, *, bom: bool) -> bytes:
    text = json.dumps(value, ensure_ascii=False, indent=2)
    return _BOM + text.replace("\n", "\r\n").encode() + b"\r\n" if bom else text.encode() + b"\n"


def test_pbt_legacy_host_migration_preserves_ssh_key_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def check(sample: LegacyCase) -> None:
        endpoint = sample.endpoint
        with tempfile.TemporaryDirectory(dir=tmp_path) as work, monkeypatch.context() as env:
            config = Path(work).resolve()
            auth = config / "ssh"
            env.setenv("MINDIE_CONFIG_HOME", str(config))
            env.setenv("REMOTE_DEV_AUTH_DIR", str(auth))
            profiles = auth / "profiles"
            profiles.mkdir(parents=True)
            host = f"{endpoint.label}.example.invalid"
            user = f"user-{endpoint.marker}"
            port = endpoint.port
            key = config / f"{endpoint.identity_name} key"
            key_data = f"identity fixture {endpoint.marker}".encode()
            key.write_bytes(key_data + b"\n")
            fingerprint = hashlib.sha256(key_data).hexdigest()
            if sample.fingerprint == "public":
                public = b"ssh-ed25519 " + endpoint.marker.encode() + b" pbt-fixture"
                key.with_suffix(".pub").write_bytes(public + b"\n")
                fingerprint = hashlib.sha256(public).hexdigest()
            elif sample.fingerprint == "stored":
                fingerprint = hashlib.sha256(b"previously recorded fingerprint").hexdigest()
            auth_id = compute_auth_id(host, port, user)
            profile = profiles / f"{auth_id}.json"
            address_fields = {"host": host, "port": port, "user": user}
            verified_at = "2025-01-02T03:04:05+00:00"
            if sample.profile_form == "legacy":
                profile_input = {
                    "schema_version": 1, "auth_ref": auth_id, "target": address_fields,
                    "identity_file": str(key), "verified_at": verified_at, "auth_method": "publickey",
                }
                if sample.fingerprint == "stored":
                    profile_input["identity_sha256"] = fingerprint
            else:
                profile_input = {
                    **address_fields, "auth_id": auth_id, "identity_file": str(key), "identity_sha256": fingerprint,
                    "fallback_mode": "none", "has_stored_secret": False, "verified_at": verified_at,
                }
            profile_bytes = _json_bytes(profile_input, bom=sample.bom)
            profile.write_bytes(profile_bytes)
            legacy_alias = endpoint.label + "-registered"
            explicit_alias = endpoint.label + "-explicit"
            fallback_alias = endpoint.label + "-fallback"
            prefix = "" if sample.legacy_names else "ssh_"
            address = {f"{prefix}{field}": value for field, value in address_fields.items()}
            if sample.legacy_names:
                address["port"] = str(port)
            fallback_host = f"fallback-{endpoint.marker}.example.invalid"
            fallback_key = auth / "keys" / "id_ed25519" if sample.fallback_layout == "managed" else auth / "id_ed25519"
            fallback_key.parent.mkdir(exist_ok=True)
            fallback_key.write_bytes(b"fallback identity fixture\n")
            endpoints = config / "endpoints.json"
            endpoints_bytes = _json_bytes({
                "default_alias": legacy_alias,
                "endpoints": {
                    legacy_alias: {**address, "auth_ref": auth_id},
                    explicit_alias: {**address, "identity_file": str(key)},
                    fallback_alias: {"host": fallback_host, "port": port, "user": user},
                },
            }, bom=sample.bom)
            endpoints.write_bytes(endpoints_bytes)
            machines = config / "machines.json"
            before = _tree(config)
            assert cli_main(["host", "migrate", "--dry-run", "--json"]) == 0
            preview = json.loads(capsys.readouterr().out)
            assert preview["dry_run"] is True and preview["migrated_count"] == 3
            assert _tree(config) == before
            assert cli_main(["host", "migrate", "--json"]) == 0
            receipt = json.loads(capsys.readouterr().out)
            assert receipt["default_alias"] == legacy_alias
            assert set(receipt["migrated_aliases"]) == {legacy_alias, explicit_alias, fallback_alias}
            assert receipt["skipped_invalid"] == []
            assert endpoints.read_bytes() == endpoints_bytes and profile.read_bytes() == profile_bytes
            assert json.loads(machines.read_bytes())["schema_version"] == "mindie-machines/2"
            target = resolve_target(None, machines_path=machines)
            assert target.alias == legacy_alias and target.auth_ref == auth_id
            assert (target.host, target.port, target.user) == (host, port, user)
            normalized = load_auth_profile_for_target(target)
            assert normalized is not None
            assert (normalized.auth_id, normalized.host, normalized.port, normalized.user) == (auth_id, host, port, user)
            assert normalized.identity_file == str(key) and normalized.identity_sha256 == fingerprint
            assert normalized.verified_at == verified_at and normalized.fallback_mode == "none"
            assert normalized.has_stored_secret is False and normalized.password_env_var is None
            explicit = resolve_target(explicit_alias, machines_path=machines)
            assert explicit.identity_file == str(key)
            registry = load_machines(path=machines)
            for alias, expected_host, identity, identities_only in (
                (legacy_alias, host, key, "yes"),
                (explicit_alias, host, key, "yes"),
                (fallback_alias, fallback_host, fallback_key, "no"),
            ):
                record = registry.get(alias)
                assert record is not None
                argv = resolve_ssh_command_for_machine(record, "true", ssh_bin="ssh")
                assert argv[-7:] == ("-l", user, "-p", str(port), "--", expected_host, "true")
                assert argv[argv.index("-i") + 1] == str(identity)
                assert [arg for arg in argv if arg.startswith("IdentitiesOnly=")] == [f"IdentitiesOnly={identities_only}"]
            assert save_auth_profile(normalized) == profile
            assert load_auth_profile_for_target(target) == normalized

    for_all(_legacy_case, check, examples=20, name="legacy_host_migration_preserves_ssh_key_selection")


def test_pbt_kernel_inventory_progress_is_stderr_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def generate(rng: random.Random) -> tuple[tuple[str, int, bool, bool], ...]:
        return tuple(
            (f"kernel_details-{index}-{_filename(rng)}.csv", rng.randint(1, 6), rng.choice((True, False)),
             rng.choice((True, False)))
            for index in range(rng.randint(1, 4))
        )

    def check(sample: tuple[tuple[str, int, bool, bool], ...]) -> None:
        with tempfile.TemporaryDirectory(dir=tmp_path) as work:
            case = Path(work)
            captures = case / "原始采集"
            captures.mkdir()
            names = []
            for index, (name, count, compressed, bom) in enumerate(sample):
                output = io.StringIO(newline="")
                writer = csv.writer(output)
                writer.writerow(("kernel_name", "task_start(us)", "task_time(us)", "OP Type", "Input Shapes"))
                for row in range(count):
                    writer.writerow((f"算子{index}-{row}", index * 100 + row + 1, row + 0.25, "MatMul", "16,32"))
                raw = (_BOM if bom else b"") + output.getvalue().encode()
                filename = name + ".gz" if compressed else name
                names.append(filename)
                (captures / filename).write_bytes(gzip.compress(raw, mtime=0) if compressed else raw)
            before = _tree(captures)
            inventory = case / "inventory"
            rc = cli_main(["profiler", "kernels", "--root", str(captures), "--output-dir", str(inventory), "--json"])
            streams = capsys.readouterr()
            assert rc == 0, (streams.out, streams.err)
            summary = json.loads(streams.out)
            assert summary == json.loads((inventory / "summary.json").read_bytes())
            assert summary["failures"] == [] and summary["npu_jobs_started"] == 0
            assert summary["source_files"] == len(sample)
            assert summary["raw_rows"] == summary["calls"] == sum(count for _, count, _, _ in sample)
            progress = [line for line in streams.err.splitlines() if line.startswith("inventory ")]
            assert progress == [
                f"inventory {index}/{len(names)} {name}: 1 CSV export(s)"
                for index, name in enumerate(sorted(names), start=1)
            ]
            assert _tree(captures) == before

    for_all(generate, check, examples=16, name="kernel_inventory_progress_is_stderr_only", max_shrink_steps=0)
