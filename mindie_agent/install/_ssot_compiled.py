# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Auto-generated from plugins/ssot.yaml (UG-02: plain MappingProxyType/tuple, ZERO dataclasses)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType

SSOT_SCHEMA: str = 'mindie-plugins-ssot/2'
PACKAGE_VERSION: str = '0.2.0'
TOOL_TIMEOUT_MS: int = 660000
TOOL_TIMEOUT_S: int = 660
PASSTHROUGH_ENV_VARS: tuple[str, ...] = ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'no_proxy', 'ALL_PROXY', 'all_proxy', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'SSL_CLIENT_CERT', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'NODE_EXTRA_CA_CERTS', 'PIP_CERT', 'UV_SYSTEM_CERTS', 'UV_NATIVE_TLS', 'UV_CACHE_DIR', 'UV_INDEX_URL', 'UV_EXTRA_INDEX_URL', 'UV_PYTHON_DOWNLOADS', 'UV_OFFLINE', 'UV_PYTHON_INSTALL_MIRROR', 'PIP_INDEX_URL', 'PIP_TRUSTED_HOST', 'MINDIE_CONFIG_HOME', 'MINDIE_DATA_HOME', 'MINDIE_TASK_TARGET', 'MINDIE_DIAGNOSTICS_ROOT', 'MINDIE_CA_BUNDLE', 'MINDIE_OFFLINE', 'MINDIE_CHANNEL_URL', 'MINDIE_DISABLE_UPDATE_CHECK', 'REMOTE_DEV_AUTH_DIR', 'REMOTE_DEV_STATE_DIR', 'GIT_SSL_CAINFO', 'GIT_SSL_CAPATH', 'GIT_SSH_COMMAND', 'SSH_AUTH_SOCK')
CODEX_ENV_VARS: tuple[str, ...] = ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'no_proxy', 'ALL_PROXY', 'all_proxy', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'SSL_CLIENT_CERT', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'NODE_EXTRA_CA_CERTS', 'PIP_CERT', 'UV_SYSTEM_CERTS', 'UV_NATIVE_TLS', 'UV_CACHE_DIR', 'UV_INDEX_URL', 'UV_EXTRA_INDEX_URL', 'UV_PYTHON_DOWNLOADS', 'UV_OFFLINE', 'UV_PYTHON_INSTALL_MIRROR', 'PIP_INDEX_URL', 'PIP_TRUSTED_HOST', 'MINDIE_CONFIG_HOME', 'MINDIE_DATA_HOME', 'MINDIE_TASK_TARGET', 'MINDIE_DIAGNOSTICS_ROOT', 'MINDIE_CA_BUNDLE', 'MINDIE_OFFLINE', 'MINDIE_CHANNEL_URL', 'MINDIE_DISABLE_UPDATE_CHECK', 'REMOTE_DEV_AUTH_DIR', 'REMOTE_DEV_STATE_DIR', 'GIT_SSL_CAINFO', 'GIT_SSL_CAPATH', 'GIT_SSH_COMMAND', 'SSH_AUTH_SOCK', 'MINDIE_CACHE_HOME', 'MINDIE_PLUGINS_ROOT', 'MINDIE_HOST', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_CACHE_HOME', 'HOME', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'TMPDIR', 'LANG', 'SSH_CONFIG_FILE', 'WSL_DISTRO_NAME')
HOST_PROFILES: MappingProxyType[str, MappingProxyType[str, object]] = MappingProxyType(
    {
        'codex': MappingProxyType(
            {
                'host_id': 'codex',
                'family': 'codex',
                'tier': 1,
                'semver_range': '>=0.100.0,<2.0.0',
                'mcp_transport': 'static_json',
                'hooks_count': 1,
                'binary_names': ('codex',),
                'config_env_vars': ('CODEX_HOME',),
                'default_config_rel_posix': ('.codex',),
                'default_config_rel_win': ('.codex',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'cc': MappingProxyType(
            {
                'host_id': 'cc',
                'family': 'claude_wb',
                'tier': 1,
                'semver_range': '>=1.0.0,<4.0.0',
                'mcp_transport': 'static_json',
                'hooks_count': 0,
                'binary_names': ('claude',),
                'config_env_vars': ('CLAUDE_CONFIG_DIR',),
                'default_config_rel_posix': ('.claude',),
                'default_config_rel_win': ('.claude',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'agy': MappingProxyType(
            {
                'host_id': 'agy',
                'family': 'agy',
                'tier': 1,
                'semver_range': '>=0.5.0,<5.0.0',
                'mcp_transport': 'static_json_abs_path',
                'hooks_count': 0,
                'binary_names': ('antigravity', 'agy'),
                'config_env_vars': ('AGY_CONFIG_DIR', 'AGY_HOME'),
                'default_config_rel_posix': ('.gemini', 'config'),
                'default_config_rel_win': ('.gemini', 'config'),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'dsh': MappingProxyType(
            {
                'host_id': 'dsh',
                'family': 'canonical',
                'tier': 1,
                'semver_range': '>=0.2.0-rc.1,<5.0.0',
                'mcp_transport': 'cordis_dynamic_js',
                'hooks_count': 0,
                'binary_names': ('dsh',),
                'config_env_vars': ('DSH_HOME', 'DSH_CONFIG_DIR'),
                'default_config_rel_posix': ('.dsh',),
                'default_config_rel_win': ('.dsh',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'kimi': MappingProxyType(
            {
                'host_id': 'kimi',
                'family': 'kimi',
                'tier': 2,
                'semver_range': '>=0.5.0,<5.0.0',
                'mcp_transport': 'static_json_abs_path',
                'hooks_count': 0,
                'binary_names': ('kimi',),
                'config_env_vars': ('KIMI_CODE_HOME', 'KIMI_HOME', 'KIMI_SHARE_DIR'),
                'default_config_rel_posix': ('.kimi-code',),
                'default_config_rel_win': ('.kimi-code',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'wb': MappingProxyType(
            {
                'host_id': 'wb',
                'family': 'claude_wb',
                'tier': 2,
                'semver_range': '>=5.0.0,<9.0.0',
                'mcp_transport': 'static_multi_manifest',
                'hooks_count': 0,
                'binary_names': ('workbuddy', 'codebuddy', 'wb'),
                'config_env_vars': ('WORKBUDDY_HOME',),
                'default_config_rel_posix': ('.workbuddy',),
                'default_config_rel_win': ('.workbuddy',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'oc': MappingProxyType(
            {
                'host_id': 'oc',
                'family': 'canonical',
                'tier': 2,
                'semver_range': '>=2.0.0,<5.0.0',
                'mcp_transport': 'programmatic_esm',
                'hooks_count': 0,
                'binary_names': ('opencode', 'oc'),
                'config_env_vars': ('OPENCODE_CONFIG_DIR',),
                'default_config_rel_posix': ('.config', 'opencode'),
                'default_config_rel_win': ('.config', 'opencode'),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': True,
            }
        ),
        'omp': MappingProxyType(
            {
                'host_id': 'omp',
                'family': 'canonical',
                'tier': 2,
                'semver_range': '>=0.1.0,<30.0.0',
                'mcp_transport': 'static_json_abs_path',
                'hooks_count': 0,
                'binary_names': ('omp',),
                'config_env_vars': ('OMP_HOME',),
                'default_config_rel_posix': ('.omp',),
                'default_config_rel_win': ('.omp',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
        'zcode': MappingProxyType(
            {
                'host_id': 'zcode',
                'family': 'claude_wb',
                'tier': 2,
                'semver_range': '>=0.1.0,<10.0.0',
                'mcp_transport': 'static_json_abs_path',
                'hooks_count': 0,
                'binary_names': ('zcode',),
                'config_env_vars': ('ZCODE_HOME',),
                'default_config_rel_posix': ('.zcode',),
                'default_config_rel_win': ('.zcode',),
                'win_uses_appdata': False,
                'posix_uses_xdg_config': False,
            }
        ),
    }
)


def host_binary_names(host_id: str) -> tuple[str, ...]:
    """Return canonical executable names for a host from SSOT."""
    prof = HOST_PROFILES[host_id]
    raw = prof['binary_names']
    return tuple(str(x) for x in raw) if isinstance(raw, tuple) else (host_id,)


def resolve_host_config_dir(
    host_id: str,
    *,
    home: str | None = None,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Single SSOT host config-directory resolver shared by detect, dry-run, apply, and doctor."""
    prof = HOST_PROFILES[host_id]
    env_map = os.environ if env is None else env
    env_vars = prof['config_env_vars']
    if isinstance(env_vars, tuple):
        for var in env_vars:
            val = env_map.get(str(var), '').strip()
            if val:
                return os.path.expanduser(val)
    base_home = os.path.expanduser('~') if home is None else home
    is_win = (platform_name == 'win32') if platform_name is not None else (os.name == 'nt')
    if is_win:
        rel_win = prof['default_config_rel_win']
        parts = tuple(str(x) for x in rel_win) if isinstance(rel_win, tuple) else (f'.{host_id}',)
        if host_id == 'oc':
            xdg = env_map.get('XDG_CONFIG_HOME', '').strip()
            if xdg:
                return os.path.join(os.path.expanduser(xdg), parts[-1])
        if bool(prof['win_uses_appdata']):
            appdata = env_map.get('APPDATA', '').strip() or os.path.join(base_home, 'AppData', 'Roaming')
            return os.path.join(appdata, *parts)
        return os.path.join(base_home, *parts)
    rel_posix = prof['default_config_rel_posix']
    parts = tuple(str(x) for x in rel_posix) if isinstance(rel_posix, tuple) else (f'.{host_id}',)
    if bool(prof['posix_uses_xdg_config']):
        xdg = env_map.get('XDG_CONFIG_HOME', '').strip()
        if xdg:
            return os.path.join(os.path.expanduser(xdg), parts[-1])
        return os.path.join(base_home, *parts)
    return os.path.join(base_home, *parts)
