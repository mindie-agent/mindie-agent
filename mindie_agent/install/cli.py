# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI handlers for `mindie-agent install`, `mindie-agent update`, and `mindie-agent sharing`.

[Role] Implements the three install-subsystem CLI entrypoints registered in
`mindie_agent.cli.main.SUBCOMMAND_ROUTES`:
- `run_install(argv=None) -> int`
- `run_update(argv=None) -> int`
- `run_sharing(argv=None) -> int`
[Invariants]
- Host planning for `install --dry-run` uses the same read-only detection and
  planning as apply, without loading bundle generation or update code.
- `--host all` expands cleanly to all 8 canonical hosts (`codex`, `cc`, `agy`, `dsh`, `kimi`, `wb`, `oc`, `omp`).
- `sharing` manages `$MINDIE_CONFIG_HOME/privacy.json` (`mindie-consent/1`) via `core.consent` and
  never mutates a corrupt (`UNAVAILABLE`) consent file during read-only inspection.
- Emits a single valid UTF-8 JSON object to stdout when `--json` is passed.
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Delegates file locking and subprocess timeouts to `installer`, `updater`, and `core.consent`.
[Side-Effect Policy] Zero side effects on import or `--dry-run`.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

from mindie_agent.core.cli_kit import (
    emit_error_result,
    emit_raw_json,
    reconfigure_stdio_utf8,
    scan_cli_modes,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Any

    from mindie_agent.core.consent import ConsentRecord
    from mindie_agent.core.outcome import ExitCode

__all__ = (
    "run_install",
    "run_sharing",
    "run_uninstall_cli",
    "run_update",
)

_CONSENT_TIERS: tuple[str, ...] = (
    "local-only",
    "local-assist",
    "diag-only",
    "contribute-kb",
    "contribute-all",
)
_VALID_SURFACES: frozenset[str] = frozenset({"all", "remote", "kb", "workflow"})


def _normalize_surface_cli(raw: str) -> str | None:
    parts: list[str] = []
    for piece in str(raw).split(","):
        tok = piece.strip().lower()
        if not tok:
            continue
        if tok not in _VALID_SURFACES:
            return None
        if tok not in parts:
            parts.append(tok)
    return ",".join(parts) if parts else None


def _parse_surface_cli(raw: str) -> str:
    import argparse

    norm = _normalize_surface_cli(raw)
    if norm is None:
        raise argparse.ArgumentTypeError(
            f"invalid --surface choice: {raw!r} (choose from all, remote, kb, workflow or CSV)"
        )
    return norm


def _apply_insecure_tls_opt_in(enabled: bool) -> None:
    if enabled:
        os.environ["MINDIE_INSECURE_TLS"] = "1"
        sys.stderr.write(
            "[WARN] TLS certificate verification disabled via explicit --insecure / MINDIE_INSECURE_TLS=1.\n"
        )


# ---------------------------------------------------------------------------
# 1. `mindie-agent install`
# ---------------------------------------------------------------------------


def _build_install_parser() -> argparse.ArgumentParser:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        prog="mindie-agent install",
        description="Install runtime and hosts.",
    )
    parser.add_argument("--host", action="append", default=[], help="auto|all|CSV")
    parser.add_argument("--dry-run", "--dry", action="store_true", dest="dry_run", help="Dry-run plan")
    parser.add_argument("--wheelhouse-dir", "--wheelhouse", dest="wheelhouse_dir", type=Path, default=None, help="Wheelhouse dir")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Bundle dir")
    parser.add_argument("--corpora", type=Path, default=None, help="Corpora tar")
    parser.add_argument("--ca-bundle", type=Path, default=None, help="PEM CA bundle")
    parser.add_argument("--index-url", default=None, help="PyPI index URL")
    parser.add_argument("--airgap", action="store_true", help="Air-gap mode")
    parser.add_argument("--no-uv", action="store_true", help="Use venv+pip")
    parser.add_argument("--skip-corpora", action="store_true", help="Skip corpora")
    parser.add_argument("--channel-url", default=None, help="Channel URL")
    parser.add_argument("--allow-file-url", action="store_true", help="Allow file://")
    parser.add_argument("--insecure", action="store_true", help="Skip TLS")
    parser.add_argument("--upgrade", action="store_true", help="Upgrade slot")
    parser.add_argument("--no-shell-rc", action="store_true", help="Do not append managed bin to shell RC")
    parser.add_argument("--clean-shadow", action="store_true", help="Uninstall shadowed pip mindie-agent installs")
    parser.add_argument("--privacy", choices=_CONSENT_TIERS, default=None, help="Privacy tier")
    parser.add_argument("--surface", type=_parse_surface_cli, default="all", help="MCP surface")
    parser.add_argument("--non-interactive", action="store_true", help="No prompts")
    parser.add_argument("--data-home", type=Path, default=None, help="Data home")
    parser.add_argument("--config-home", type=Path, default=None, help="Config home")
    parser.add_argument("--json", action="store_true", dest="as_json", help="JSON output")
    return parser


def run_install(argv: Sequence[str] | None = None) -> int:
    """CLI handler for `mindie-agent install`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    from pathlib import Path

    from mindie_agent.core.consent import ConsentTier
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.install.installer import (
        InstallOptions,
        install_mindie_agent,
        parse_host_selection,
    )

    parser = _build_install_parser()
    args = parser.parse_args(raw_argv)
    if args.dry_run:
        from mindie_agent.diagnostics.ring import uninstall_observability_sink

        uninstall_observability_sink()
    as_json = scan_cli_modes(raw_argv)[0]
    privacy_tier = ConsentTier(args.privacy) if args.privacy is not None else None
    bundle_dir = args.bundle_dir
    if bundle_dir is None:
        env_bundle = os.environ.get("MINDIE_BUNDLE_DIR", "").strip()
        if env_bundle:
            bundle_dir = Path(env_bundle)

    options = InstallOptions(
        hosts=tuple(args.host),
        dry_run=bool(args.dry_run),
        wheelhouse_dir=args.wheelhouse_dir,
        channel_url=args.channel_url,
        allow_file_url=bool(args.allow_file_url),
        privacy_tier=privacy_tier,
        surface=args.surface,
        non_interactive=bool(args.non_interactive),
        data_home=args.data_home,
        config_home=args.config_home,
        airgap=bool(args.airgap),
        bundle_dir=bundle_dir,
        corpora_path=args.corpora,
        ca_bundle=args.ca_bundle,
        index_url=args.index_url,
        no_uv=bool(args.no_uv),
        skip_corpora=bool(args.skip_corpora),
        upgrade=bool(args.upgrade),
        no_shell_rc=bool(args.no_shell_rc),
        clean_shadow=bool(args.clean_shadow),
    )
    try:
        parse_host_selection(options.hosts)
        _apply_insecure_tls_opt_in(bool(args.insecure))
        receipt = install_mindie_agent(options)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, read_only=options.dry_run)

    if as_json:
        emit_raw_json(receipt.to_dict())
    else:
        mode = "dry-run" if receipt.dry_run else "install"
        bin_dir = receipt.plan.data_home / "bin"
        path_set = {
            os.path.normcase(os.path.normpath(p))
            for p in os.environ.get("PATH", "").split(os.pathsep)
            if p
        }
        on_path = (
            os.path.normcase(os.path.normpath(str(bin_dir))) in path_set
            or os.path.normcase(os.path.normpath(str(Path.home() / ".local" / "bin"))) in path_set
        )
        cli_alias = bin_dir / ("mindie.cmd" if receipt.plan.platform.value == "win32" else "mindie")
        sys.stdout.write(
            f"mindie-agent {mode} [{receipt.outcome.value}]: {receipt.message}\n"
            f"  selected_hosts: {', '.join(receipt.plan.selected_hosts) or 'none'}\n"
            f"  shim_path: {receipt.plan.shim_path}\n"
            f"  cli_path: {cli_alias}\n"
            f"  elapsed_ms: {receipt.plan.elapsed_ms:.2f}\n"
        )
        if not receipt.dry_run and receipt.shell_rc_updated:
            sys.stdout.write(
                f"  shell_rc: {', '.join(str(p) for p in receipt.shell_rc_updated)}\n"
            )
        if not receipt.dry_run and receipt.path_shadows:
            sys.stderr.write(
                "[WARN] CLI_PATH_SHADOWED: another `mindie`/`mindie-agent` precedes the managed CLI in PATH:\n"
            )
            for entry in receipt.path_shadows:
                sys.stderr.write(
                    f"  - {entry['command']} ({entry['source']}): {entry['shadow_path']} -> {entry['resolved_path']} [{entry['kind']}]\n"
                    f"    fix: {entry['remediation']}\n"
                )
        if not receipt.dry_run and not on_path and not receipt.shell_rc_updated:
            if receipt.plan.platform.value == "win32":
                sys.stdout.write(f'  PATH: $env:PATH = "{bin_dir};$env:PATH"\n')
            else:
                sys.stdout.write(f'  PATH: export PATH="{bin_dir}:$PATH"\n')
        if not receipt.dry_run:
            next_cmd = "mindie doctor" if on_path else f"{cli_alias} doctor"
            sys.stdout.write(f"  next: {next_cmd}\n")
        for hr in receipt.host_receipts:
            status = "skipped" if hr.skipped else hr.outcome.value
            sys.stdout.write(f"  host[{hr.host_id}]: {status} - {hr.message}\n")
        if receipt.receipt_unconfirmed and receipt.receipt_warning:
            sys.stderr.write(f"warning (receipt_unconfirmed): {receipt.receipt_warning}\n")
    return int(receipt.exit_code)


# ---------------------------------------------------------------------------
# 2. `mindie-agent update`
# ---------------------------------------------------------------------------


def _build_update_parser() -> argparse.ArgumentParser:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        prog="mindie-agent update",
        description="Check, apply, rollback, or inspect atomic MindIE-Agent runtime generations.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--data-home", type=Path, default=None, help="Override MINDIE_DATA_HOME.")
    parser.add_argument("--cache-home", type=Path, default=None, help="Override MINDIE_CACHE_HOME.")
    sub = parser.add_subparsers(dest="action")

    p_status = sub.add_parser("status", help="Read-only runtime slot and update cache status.")
    p_status.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    p_status.add_argument("--data-home", type=Path, default=argparse.SUPPRESS)
    p_status.add_argument("--cache-home", type=Path, default=argparse.SUPPRESS)

    p_check = sub.add_parser("check", help="Check release channel for monotonic upgrades.")
    p_check.add_argument("--channel-url", default=None, help="Release channel JSON URL.")
    p_check.add_argument("--ca-bundle", type=Path, default=None, help="Corporate PEM CA bundle path.")
    p_check.add_argument("--airgap", action="store_true", help="Refuse outbound network check.")
    p_check.add_argument("--allow-file-url", action="store_true", help="Allow file:// channel URL.")
    p_check.add_argument("--insecure", action="store_true", help="Skip TLS verify (opt-in).")
    p_check.add_argument("--force", action="store_true", help="Ignore 24h interval and 6h cache.")
    p_check.add_argument("--quiet", action="store_true", help="Suppress non-JSON stdout output.")
    p_check.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    p_check.add_argument("--data-home", type=Path, default=argparse.SUPPRESS)
    p_check.add_argument("--cache-home", type=Path, default=argparse.SUPPRESS)

    p_apply = sub.add_parser("apply", help="Build, probe (<1s), CAS-switch, and GC <=2 runtime slots.")
    p_apply.add_argument(
        "--wheelhouse-dir",
        "--wheelhouse",
        dest="wheelhouse_dir",
        type=Path,
        default=None,
        help="Offline wheelhouse dir or archive.",
    )
    p_apply.add_argument("--bundle-dir", type=Path, default=None, help="Offline air-gap bundle directory.")
    p_apply.add_argument("--corpora", type=Path, default=None, help="Offline corpora tarball path.")
    p_apply.add_argument("--ca-bundle", type=Path, default=None, help="Corporate PEM CA bundle path.")
    p_apply.add_argument("--index-url", default=None, help="Internal PyPI mirror URL.")
    p_apply.add_argument("--airgap", action="store_true", help="Strict zero-network air-gap update mode.")
    p_apply.add_argument("--no-uv", action="store_true", help="Bypass uv and use stdlib venv + pip.")
    p_apply.add_argument("--skip-corpora", action="store_true", help="Skip corpora bundle ingestion.")
    p_apply.add_argument("--channel-url", default=None, help="Release channel JSON URL.")
    p_apply.add_argument("--allow-file-url", action="store_true", help="Allow file:// channel URL.")
    p_apply.add_argument("--insecure", action="store_true", help="Skip TLS verify (opt-in).")
    p_apply.add_argument("--allow-same-version", action="store_true", help="Permit rebuilding current version.")
    p_apply.add_argument("--repair", action="store_true", help="Repair shims and host integrations even on same version.")
    p_apply.add_argument("--force", action="store_true", help="Force rebuild/repair on current version.")
    p_apply.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    p_apply.add_argument("--data-home", type=Path, default=argparse.SUPPRESS)
    p_apply.add_argument("--cache-home", type=Path, default=argparse.SUPPRESS)

    p_rb = sub.add_parser("rollback", help="Explicitly roll active runtime pointer back to previous slot.")
    p_rb.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    p_rb.add_argument("--data-home", type=Path, default=argparse.SUPPRESS)
    return parser


def _handle_update_status(data_home: Path | None, cache_home: Path | None, *, as_json: bool) -> int:
    import dataclasses

    from mindie_agent.core.observability import get_active_trace, register_trace_sink
    from mindie_agent.core.outcome import ExitCode
    from mindie_agent.core.platform import resolve_data_home, resolve_effective_cache_home
    from mindie_agent.core.runtime import runtime_version_info
    from mindie_agent.install.channel import normalize_channel_url
    from mindie_agent.install.updater import (
        read_pending_host_refresh,
        read_pointers,
        read_update_state,
    )

    trace = get_active_trace()
    if trace is not None and trace.surface == "cli" and trace.command_or_tool == "update":
        register_trace_sink(None)
    base_data = resolve_data_home() if data_home is None else data_home
    base_cache = resolve_effective_cache_home(data_home, cache_home=cache_home, prefer_explicit_data_home=True)
    ptrs = read_pointers(base_data)
    info = runtime_version_info(data_home=base_data)
    state = read_update_state(cache_home=base_cache)
    status = state.status if state is not None else "unchecked"
    last_success = state.last_successful_check if state is not None else None
    pending = read_pending_host_refresh(base_data, ptrs)
    payload: dict[str, Any] = {
        "schema": "mindie-update-status/1",
        "status": status,
        "last_successful_check_epoch": last_success,
        "loaded_version": info.loaded_version,
        "active_disk_version": info.active_disk_version,
        "active_slot_id": info.active_slot_id,
        "previous_slot_id": info.previous_slot_id,
        "restart_required": info.restart_required,
        "platform_abi_key": info.platform_abi_key,
        "channel_revision": ptrs.channel_revision if ptrs is not None else None,
        "pending_host_refresh": dataclasses.asdict(pending) if pending is not None else None,
        "update_state": (
            {
                **dataclasses.asdict(state),
                **(
                    {"channel_url": normalize_channel_url(state.channel_url)}
                    if state.channel_url is not None
                    else {}
                ),
            }
            if state is not None
            else None
        ),
    }
    if as_json:
        emit_raw_json(payload)
    else:
        revision = ptrs.channel_revision if ptrs is not None else "unavailable"
        available = f", available={state.available_version}" if status == "update_available" and state else ""
        checked = last_success if last_success is not None else "unavailable"
        sys.stdout.write(
            f"mindie-agent update status: loaded={info.loaded_version}, "
            f"active_slot={info.active_slot_id or 'none'}, "
            f"previous_slot={info.previous_slot_id or 'none'}, revision={revision}, "
            f"status={status}, last_successful_check_epoch={checked}{available}\n"
        )
        if pending is not None:
            sys.stdout.write("Pending host refresh: " + ", ".join(t.host_id for t in pending.targets) + "\n")
    return int(ExitCode.OK)


def run_update(argv: Sequence[str] | None = None) -> int:
    """CLI handler for `mindie-agent update [status|check|apply|rollback]`."""
    from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState
    parser = _build_update_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    _apply_insecure_tls_opt_in(bool(getattr(args, "insecure", False)))
    from mindie_agent.install.updater import (
        UpdateLockDeferred,
        apply_update,
        check_for_update,
        rollback_pointers,
    )

    action = args.action or "status"
    as_json = scan_cli_modes(raw_argv)[0]
    data_home: Path | None = getattr(args, "data_home", None)
    cache_home: Path | None = getattr(args, "cache_home", None)

    try:
        if action == "status":
            return _handle_update_status(data_home, cache_home, as_json=as_json)

        if action == "check":
            res = check_for_update(
                channel_url=args.channel_url,
                data_home=data_home,
                cache_home=cache_home,
                allow_file_url=bool(args.allow_file_url),
                force=bool(args.force),
                ca_bundle=getattr(args, "ca_bundle", None),
                airgap=bool(getattr(args, "airgap", False)),
            )
            payload = {
                "schema": "mindie-update-check/1",
                "ok": res.ok,
                "update_available": res.update_available,
                "current_version": res.current_version,
                "current_revision": res.current_revision,
                "available_version": res.available_version,
                "available_revision": res.available_revision,
                "from_cache": res.from_cache,
                "error": res.error,
                "reportable": res.reportable,
            }
            if as_json:
                emit_raw_json(payload)
            elif not getattr(args, "quiet", False):
                if not res.ok:
                    sys.stderr.write(f"update check failed: {res.error}\n")
                elif res.update_available:
                    sys.stdout.write(
                        f"Update available: {res.current_version} -> {res.available_version} "
                        f"(rev {res.available_revision})\n"
                    )
                else:
                    sys.stdout.write(f"Up to date: {res.current_version} (rev {res.current_revision})\n")
            return int(ExitCode.OK if res.ok else ExitCode.RUNTIME_ERROR)

        if action == "apply":
            res = apply_update(
                data_home=data_home,
                cache_home=cache_home,
                wheelhouse_dir=args.wheelhouse_dir,
                channel_url=args.channel_url,
                allow_file_url=bool(args.allow_file_url),
                allow_same_version=bool(args.allow_same_version),
                repair=bool(getattr(args, "repair", False)),
                force=bool(getattr(args, "force", False)),
                bundle_dir=getattr(args, "bundle_dir", None),
                corpora_source=getattr(args, "corpora", None),
                ca_bundle=getattr(args, "ca_bundle", None),
                index_url=getattr(args, "index_url", None),
                airgap=bool(getattr(args, "airgap", False)),
                no_uv=bool(getattr(args, "no_uv", False)),
                skip_corpora=bool(getattr(args, "skip_corpora", False)),
            )
            host_refresh = res.host_refresh
            payload = {
                "schema": "mindie-update-apply/1",
                "outcome": res.outcome.value,
                "runtime_switch": res.runtime_switch.value,
                "host_refresh": {
                    "ok": host_refresh.ok,
                    "registry_error": host_refresh.registry_error,
                    "receipts": [
                        {
                            "host_id": receipt.host_id,
                            "outcome": receipt.outcome.value,
                            "verified": receipt.verified,
                            "native_discovery": receipt.native_discovery,
                            "message": receipt.message,
                            "receipt_unconfirmed": receipt.receipt_unconfirmed,
                            "receipt_warning": receipt.receipt_warning,
                        }
                        for receipt in host_refresh.receipts
                    ],
                } if host_refresh is not None else None,
                "slot_id": res.slot_id,
                "previous_slot_id": res.previous_slot_id,
                "version": res.version,
                "channel_revision": res.channel_revision,
                "exit_code": int(res.exit_code),
                "error_code": res.error_code,
                "message": res.message,
                "reportable": res.reportable,
            }
            if as_json:
                emit_raw_json(payload)
            else:
                stream = sys.stdout if res.outcome is OutcomeState.SUCCEEDED else sys.stderr
                stream.write(f"mindie-agent update apply [{res.outcome.value}]: {res.message}\n")
            return int(res.exit_code)

        if action == "rollback":
            res = rollback_pointers(data_home=data_home)
            payload = {
                "schema": "mindie-update-rollback/1",
                "outcome": res.outcome.value,
                "current_slot_id": res.current_slot_id,
                "previous_slot_id": res.previous_slot_id,
                "exit_code": int(res.exit_code),
                "error_code": res.error_code,
                "message": res.message,
            }
            if as_json:
                emit_raw_json(payload)
            else:
                stream = sys.stdout if res.outcome is OutcomeState.SUCCEEDED else sys.stderr
                stream.write(f"mindie-agent update rollback [{res.outcome.value}]: {res.message}\n")
            return int(res.exit_code)
    except UpdateLockDeferred as exc:
        if not as_json:
            return emit_error_result(exc, as_json=False)
        from mindie_agent.core.cli_kit import _serialize_tool_result
        from mindie_agent.core.observability import generate_op_id
        from mindie_agent.core.result import build_error_result

        payload = _serialize_tool_result(build_error_result(exc, op_id=generate_op_id()))
        payload["outcome"] = exc.outcome
        emit_raw_json(payload)
        return int(exc.exit_code)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json)

    return int(ExitCode.USAGE_ERROR)


# ---------------------------------------------------------------------------
# 3. `mindie-agent sharing`
# ---------------------------------------------------------------------------


def _build_sharing_parser() -> argparse.ArgumentParser:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        prog="mindie-agent sharing",
        description="Inspect and update `$MINDIE_CONFIG_HOME/privacy.json` (`mindie-consent/1`) sharing consent.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--config-home", type=Path, default=None, help="Override MINDIE_CONFIG_HOME.")
    sub = parser.add_subparsers(dest="action")

    p_status = sub.add_parser("status", help="Read-only inspection of current privacy consent.")
    p_status.add_argument("--project", type=Path, default=None, help="Optional project path to evaluate.")
    p_status.add_argument("--config-home", type=Path, default=argparse.SUPPRESS)
    p_status.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)

    p_set = sub.add_parser("set", help="Set sharing consent tier and optional authorized project roots.")
    p_set.add_argument("tier", choices=_CONSENT_TIERS, help="Target consent tier.")
    p_set.add_argument(
        "--project-root",
        "--allow-root",
        dest="project_root",
        action="append",
        default=None,
        help="Authorized project root path(s) for outbound publishing (repeatable).",
    )
    p_set.add_argument("--clear-roots", action="store_true", help="Clear project roots and explicitly select global scope.")
    p_set.add_argument("--updated-by", default="cli", help="Audit actor recorded in privacy.json.")
    p_set.add_argument("--config-home", type=Path, default=argparse.SUPPRESS)
    p_set.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)

    p_allow = sub.add_parser("allow-root", help="Authorize an additional project root path.")
    p_allow.add_argument("root_path", type=str, help="Project directory path to authorize.")
    p_allow.add_argument("--config-home", type=Path, default=argparse.SUPPRESS)
    p_allow.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)

    p_revoke_root = sub.add_parser("revoke-root", help="Remove a project root from authorized list.")
    p_revoke_root.add_argument("root_path", type=str, help="Project directory path to remove.")
    p_revoke_root.add_argument("--config-home", type=Path, default=argparse.SUPPRESS)
    p_revoke_root.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)

    p_revoke = sub.add_parser("revoke", help="Immediately downgrade sharing consent to local-only.")
    p_revoke.add_argument("--config-home", type=Path, default=argparse.SUPPRESS)
    p_revoke.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    return parser


def _consent_record_dict(record: ConsentRecord | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return {
        "schema": record.schema,
        "tier": record.tier.value,
        "choice_revision": record.choice_revision,
        "scope_key": record.scope_key,
        "project_roots": list(record.project_roots),
        "updated_at": record.updated_at,
        "updated_by": record.updated_by,
    }


def _sharing_status_payload(config_home: Path, project_path: Path | None) -> tuple[dict[str, Any], ExitCode]:
    from mindie_agent.core.consent import ConsentState, ConsentTier, evaluate_consent, read_consent
    from mindie_agent.core.outcome import ExitCode

    decision = read_consent(config_home=config_home)
    actions = {
        act: evaluate_consent(act, project_path=project_path, config_home=config_home).state.value
        for act in ("kb_distill_local", "diag_report_public", "kb_publish_public")
    }
    payload: dict[str, Any] = {
        "schema": "mindie-sharing-status/1",
        "privacy_path": str(config_home / "privacy.json"),
        "state": decision.state.value,
        "reason": decision.reason,
        "tier": decision.record.tier.value if decision.record is not None else ConsentTier.LOCAL_ONLY.value,
        "record": _consent_record_dict(decision.record),
        "actions": actions,
    }
    exit_code = ExitCode.RUNTIME_ERROR if decision.state is ConsentState.UNAVAILABLE else ExitCode.OK
    return payload, exit_code


def run_sharing(argv: Sequence[str] | None = None) -> int:
    """CLI handler for `mindie-agent sharing [status|set|allow-root|revoke-root|revoke]`."""
    from pathlib import Path

    from mindie_agent.core.consent import ConsentState, ConsentTier, read_consent, write_consent
    from mindie_agent.core.outcome import ExitCode, MindieCoreError, PreconditionError
    from mindie_agent.core.platform import path_identity, resolve_config_home

    parser = _build_sharing_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    action = args.action or "status"
    as_json = scan_cli_modes(raw_argv)[0]
    raw_cfg_home = getattr(args, "config_home", None)
    cfg_home = resolve_config_home() if raw_cfg_home is None else Path(raw_cfg_home)

    try:
        if action == "status":
            payload, exit_code = _sharing_status_payload(cfg_home, getattr(args, "project", None))
            if as_json:
                emit_raw_json(payload)
            else:
                sys.stdout.write(
                    f"mindie-agent sharing [{payload['state']}]: tier={payload['tier']} "
                    f"({payload['reason']})\n"
                )
                for act, state in payload["actions"].items():
                    sys.stdout.write(f"  {act}: {state}\n")
            return int(exit_code)

        if action == "set":
            if args.clear_roots and args.project_root is not None:
                raise PreconditionError(
                    "CONFLICTING_FLAGS",
                    "--clear-roots cannot be combined with --project-root.",
                    "Pass either --project-root <path> or --clear-roots, not both.",
                )
            roots = None
            if args.project_root is not None:
                if any(not str(p).strip() for p in args.project_root):
                    raise PreconditionError(
                        "INVALID_PROJECT_ROOT",
                        "Project root path must not be empty.",
                        "Provide a non-empty directory path for --project-root.",
                    )
                roots = [str(Path(p).expanduser()) for p in args.project_root]
            rec = write_consent(
                tier=ConsentTier(args.tier),
                project_roots=roots,
                clear_project_roots=args.clear_roots,
                require_explicit_scope=True,
                updated_by=args.updated_by,
                config_home=cfg_home,
            )
            payload = {
                "schema": "mindie-sharing-update/1",
                "outcome": "succeeded",
                "privacy_path": str(cfg_home / "privacy.json"),
                "record": _consent_record_dict(rec),
            }
            if as_json:
                emit_raw_json(payload)
            else:
                sys.stdout.write(
                    f"Updated sharing consent to {rec.tier.value} (rev={rec.choice_revision}, "
                    f"roots={len(rec.project_roots)}).\n"
                )
            return int(ExitCode.OK)

        if action in ("allow-root", "revoke-root"):
            current = read_consent(config_home=cfg_home)
            if current.state is ConsentState.UNAVAILABLE:
                raise PreconditionError(
                    "CONSENT_UNAVAILABLE",
                    f"Cannot update roots while privacy.json is corrupt ({current.reason}).",
                    "Reset explicitly via `mindie-agent sharing set local-only`.",
                )
            cur_tier = current.record.tier if current.record is not None else ConsentTier.LOCAL_ONLY
            prior_roots = current.record.project_roots if current.record is not None else ()
            if not str(args.root_path).strip():
                raise PreconditionError(
                    "INVALID_PROJECT_ROOT",
                    "Project root path must not be empty.",
                    "Provide a non-empty directory path.",
                )
            target_root = str(Path(args.root_path).expanduser())
            revision = current.record.choice_revision if current.record is not None else 0
            last_root_revoked = False
            if action == "allow-root":
                rec = write_consent(
                    tier=cur_tier,
                    grant_project_roots=[target_root],
                    require_explicit_scope=True,
                    expected_revision=revision,
                    updated_by="cli",
                    config_home=cfg_home,
                )
            else:
                target_id = path_identity(target_root)
                remaining = [r for r in prior_roots if path_identity(r) != target_id]
                last_root_revoked = bool(prior_roots) and not remaining
                rec = write_consent(
                    tier=ConsentTier.LOCAL_ONLY if last_root_revoked else cur_tier,
                    project_roots=remaining if remaining or last_root_revoked or current.record is None else None,
                    expected_revision=revision,
                    updated_by="cli",
                    config_home=cfg_home,
                )
            payload = {
                "schema": "mindie-sharing-update/1",
                "outcome": "succeeded",
                "privacy_path": str(cfg_home / "privacy.json"),
                "record": _consent_record_dict(rec),
            }
            if last_root_revoked:
                payload["reason"] = "last_project_root_revoked"
            if as_json:
                emit_raw_json(payload)
            elif last_root_revoked:
                sys.stdout.write(
                    "Revoked outbound sharing consent because no authorized project roots remain "
                    f"(tier=local-only, rev={rec.choice_revision}).\n"
                )
            else:
                sys.stdout.write(
                    f"Updated authorized project_roots (count={len(rec.project_roots)}, "
                    f"rev={rec.choice_revision}).\n"
                )
            return int(ExitCode.OK)

        if action == "revoke":
            rec = write_consent(
                tier=ConsentTier.LOCAL_ONLY,
                project_roots=[],
                updated_by="cli",
                config_home=cfg_home,
            )
            payload = {
                "schema": "mindie-sharing-update/1",
                "outcome": "succeeded",
                "privacy_path": str(cfg_home / "privacy.json"),
                "record": _consent_record_dict(rec),
            }
            if as_json:
                emit_raw_json(payload)
            else:
                sys.stdout.write(
                    f"Revoked outbound sharing consent (tier=local-only, rev={rec.choice_revision}).\n"
                )
            return int(ExitCode.OK)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json)

    return int(ExitCode.USAGE_ERROR)


# ---------------------------------------------------------------------------
# 4. `mindie-agent uninstall`
# ---------------------------------------------------------------------------


def _build_uninstall_parser() -> argparse.ArgumentParser:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        prog="mindie-agent uninstall",
        description="Cleanly unregister MindIE-Agent from hosts and remove shims/inactive slots.",
    )
    parser.add_argument("--host", action="append", default=[], help="auto|all|CSV host IDs (default: all).")
    parser.add_argument(
        "--purge-data",
        action="store_true",
        help="Also remove ~/.mindie config_home and user data/corpora under data_home.",
    )
    parser.add_argument("--dry-run", "--dry", action="store_true", dest="dry_run", help="Preview uninstall without writes.")
    parser.add_argument("--data-home", type=Path, default=None, help="Override MINDIE_DATA_HOME.")
    parser.add_argument("--config-home", type=Path, default=None, help="Override MINDIE_CONFIG_HOME.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    return parser


def run_uninstall_cli(argv: Sequence[str] | None = None) -> int:
    """CLI handler for `mindie-agent uninstall`."""
    reconfigure_stdio_utf8()
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.install.installer import UninstallOptions, uninstall_mindie_agent

    parser = _build_uninstall_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    as_json = scan_cli_modes(raw_argv)[0]
    hosts_sel = tuple(args.host) if args.host else ("all",)
    options = UninstallOptions(
        hosts=hosts_sel,
        purge_data=bool(args.purge_data),
        dry_run=bool(args.dry_run),
        data_home=args.data_home,
        config_home=args.config_home,
    )
    try:
        receipt = uninstall_mindie_agent(options)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json)

    if as_json:
        emit_raw_json(receipt.to_dict())
    else:
        mode = "uninstall dry-run" if receipt.dry_run else "uninstall"
        sys.stdout.write(f"mindie-agent {mode} [{receipt.outcome.value}]: {receipt.message}\n")
        for hr in receipt.host_receipts:
            sys.stdout.write(f"  host[{hr.host_id}]: {hr.outcome.value} - {hr.message}\n")
        if receipt.skipped_in_use:
            sys.stdout.write(f"  skipped_in_use: {', '.join(receipt.skipped_in_use)}\n")
        if receipt.deferred_cleanup_command:
            sys.stdout.write(
                "  Wait for all processes using the deferred slots to exit, then run this command before reinstalling.\n"
                f"  {receipt.deferred_cleanup_command}\n"
            )
    return int(receipt.exit_code)
