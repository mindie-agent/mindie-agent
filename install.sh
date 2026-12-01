#!/usr/bin/env sh
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# MindIE-Agent enterprise bootstrap wrapper (POSIX sh / bash compatible, LF-only).
# - HTTPS-only downloads (`curl --proto '=https' --tlsv1.2`); rejects `http://` before curl.
# - Propagates CA bundles (`--ca-bundle`, `MINDIE_CA_BUNDLE`, `SSL_CERT_FILE`,
#   `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `PIP_CERT`) and proxy env vars (`HTTP_PROXY`,
#   `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`) to both curl and `install.py`.
# - Supports zero-network `--airgap` / `MINDIE_OFFLINE=1` / `--bundle-dir` mode.
# - Verifies filename-bound `SHA256SUMS` for `install.py` before execution.
set -eu

DEFAULT_RELEASE_BASE_URL="https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download"
TMP_DIR=""

cleanup() {
    if [ -n "${TMP_DIR:-}" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}
trap cleanup EXIT INT TERM

die() {
    code="$1"
    shift
    printf 'mindie-agent install.sh ERROR: %s\n' "$*" >&2
    exit "$code"
}

print_help() {
    cat <<'EOF'
usage: install.sh [--host auto|codex|cc|agy|dsh|kimi|wb|oc|omp] [--dry-run|--dry]
                  [--check-env] [--airgap] [--bundle-dir DIR] [--wheelhouse DIR]
                  [--corpora FILE] [--ca-bundle PEM] [--index-url URL]
                  [--channel-url URL] [--insecure] [--no-uv] [--skip-corpora]
                  [--privacy TIER] [--surface all|remote|kb|workflow] [--json]
                  [--non-interactive] [-h|--help]

Enterprise bootstrap options:
  --airgap / MINDIE_OFFLINE=1      Offline install using local bundle (no network).
  --bundle-dir DIR                 Directory with install.py, SHA256SUMS, wheelhouse, corpora.
  --ca-bundle PEM                  Corporate PEM root CA bundle (or MINDIE_CA_BUNDLE/SSL_CERT_FILE).
  --insecure / MINDIE_INSECURE_TLS=1
                                   Explicit opt-in TLS verification skip for cert-less intranets.
  -h, --help                       Show this help message offline without network access.
EOF
}

validate_https_url() {
    url="$1"
    label="$2"
    case "$url" in
        http://*|HTTP://*)
            die 2 "Refusing insecure http:// URL for ${label}; HTTPS is strictly required: ${url}"
            ;;
        https://*)
            return 0
            ;;
        *)
            die 2 "Invalid URL scheme for ${label}; expected https:// URL, got: ${url}"
            ;;
    esac
}

resolve_python() {
    if [ -n "${MINDIE_PYTHON:-}" ]; then
        if [ -x "$MINDIE_PYTHON" ] && "$MINDIE_PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
            printf '%s\n' "$MINDIE_PYTHON"
            return 0
        fi
        die 10 "MINDIE_PYTHON=${MINDIE_PYTHON} is not a runnable Python 3.11+ interpreter"
    fi
    for cand in python3 python3.13 python3.12 python3.11 python; do
        if command -v "$cand" >/dev/null 2>&1; then
            resolved="$(command -v "$cand")"
            if "$resolved" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
                printf '%s\n' "$resolved"
                return 0
            fi
        fi
    done
    die 10 "PYTHON_UNAVAILABLE: Python 3.11+ is required to run MindIE-Agent install.py"
}

compute_sha256() {
    target_file="$1"
    py_bin="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$target_file" | awk '{print tolower($1)}'
        return 0
    fi
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$target_file" | awk '{print tolower($1)}'
        return 0
    fi
    if command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$target_file" | awk '{print tolower($NF)}'
        return 0
    fi
    "$py_bin" -B -c '
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fh:
    while True:
        chunk = fh.read(65536)
        if not chunk:
            break
        h.update(chunk)
print(h.hexdigest().lower())
' "$target_file"
}

lookup_install_py_sha256() {
    sums_file="$1"
    found=""
    while IFS= read -r raw_line || [ -n "$raw_line" ]; do
        line="$(printf '%s' "$raw_line" | tr -d '\r')"
        case "$line" in
            ""|\#*)
                continue
                ;;
        esac
        digest="$(printf '%s\n' "$line" | awk '{print tolower($1)}')"
        fname="$(printf '%s\n' "$line" | sed -E 's/^[0-9a-fA-F]{64}[[:space:]]+\*?//')"
        fname="${fname#./}"
        if [ "$fname" = "install.py" ]; then
            case "$digest" in
                [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*)
                    if [ "${#digest}" -ne 64 ]; then
                        die 1 "CHECKSUM_MISMATCH: invalid SHA-256 digest length in SHA256SUMS for install.py"
                    fi
                    if [ -n "$found" ] && [ "$found" != "$digest" ]; then
                        die 1 "CHECKSUM_MISMATCH: conflicting duplicate SHA256SUMS entries for install.py"
                    fi
                    found="$digest"
                    ;;
                *)
                    die 1 "CHECKSUM_MISMATCH: malformed SHA256SUMS digest for install.py"
                    ;;
            esac
        fi
    done < "$sums_file"
    if [ -z "$found" ]; then
        die 1 "CHECKSUM_MISMATCH: missing install.py entry in ${sums_file}"
    fi
    printf '%s\n' "$found"
}

check_not_html() {
    target_file="$1"
    label="$2"
    head_lc="$(dd if="$target_file" bs=256 count=1 2>/dev/null | tr '[:upper:]' '[:lower:]' | tr -d '\r\n\t ')"
    case "$head_lc" in
        "<html"*|"<!doctypehtml"*)
            die 1 "GITCODE_RELEASE_BLOCKED: received HTML interstitial instead of ${label} (corporate SSO/captive portal?)"
            ;;
    esac
}

has_sibling_corpora() {
    wh="$1"
    if [ -d "$wh" ]; then
        for cand in "${wh}"/mindie-corpora-*.tar.gz; do
            if [ -f "$cand" ]; then
                return 0
            fi
        done
    fi
    wh_parent="$(dirname -- "$wh")"
    if [ -d "$wh_parent" ]; then
        for cand in "${wh_parent}"/mindie-corpora-*.tar.gz; do
            if [ -f "$cand" ]; then
                return 0
            fi
        done
    fi
    return 1
}

# Non-destructive CLI inspection (original "$@" is forwarded untouched to install.py).
SHOW_HELP=0
AIRGAP=0
if [ "${MINDIE_OFFLINE:-0}" = "1" ]; then
    AIRGAP=1
fi
INSECURE_TLS=0
case "$(printf '%s' "${MINDIE_INSECURE_TLS:-}" | tr '[:upper:]' '[:lower:]')" in
    1|true|yes|on)
        INSECURE_TLS=1
        ;;
esac
BUNDLE_DIR="${MINDIE_BUNDLE_DIR:-}"
HAS_CLI_BUNDLE_DIR=0
WHEELHOUSE_DIR=""
CORPORA_ARG=""
SKIP_CORPORA=0
DRY_RUN=0
CHECK_ENV=0
CLI_CA_BUNDLE=""
CLI_CHANNEL_URL=""
EXPECT_NEXT=""

for arg in "$@"; do
    if [ -n "$EXPECT_NEXT" ]; then
        case "$EXPECT_NEXT" in
            bundle_dir) BUNDLE_DIR="$arg" ;;
            wheelhouse_dir) WHEELHOUSE_DIR="$arg" ;;
            corpora) CORPORA_ARG="$arg" ;;
            ca_bundle) CLI_CA_BUNDLE="$arg" ;;
            channel_url) CLI_CHANNEL_URL="$arg" ;;
        esac
        EXPECT_NEXT=""
        continue
    fi
    case "$arg" in
        -h|--help)
            SHOW_HELP=1
            ;;
        --airgap)
            AIRGAP=1
            ;;
        --dry-run|--dry)
            DRY_RUN=1
            ;;
        --check-env)
            CHECK_ENV=1
            ;;
        --insecure)
            INSECURE_TLS=1
            ;;
        --skip-corpora)
            SKIP_CORPORA=1
            ;;
        --bundle-dir)
            EXPECT_NEXT="bundle_dir"
            HAS_CLI_BUNDLE_DIR=1
            ;;
        --bundle-dir=*)
            BUNDLE_DIR="${arg#--bundle-dir=}"
            HAS_CLI_BUNDLE_DIR=1
            ;;
        --wheelhouse-dir|--wheelhouse)
            EXPECT_NEXT="wheelhouse_dir"
            ;;
        --wheelhouse-dir=*)
            WHEELHOUSE_DIR="${arg#--wheelhouse-dir=}"
            ;;
        --wheelhouse=*)
            WHEELHOUSE_DIR="${arg#--wheelhouse=}"
            ;;
        --corpora)
            EXPECT_NEXT="corpora"
            ;;
        --corpora=*)
            CORPORA_ARG="${arg#--corpora=}"
            ;;
        --ca-bundle)
            EXPECT_NEXT="ca_bundle"
            ;;
        --ca-bundle=*)
            CLI_CA_BUNDLE="${arg#--ca-bundle=}"
            ;;
        --channel-url)
            EXPECT_NEXT="channel_url"
            ;;
        --channel-url=*)
            CLI_CHANNEL_URL="${arg#--channel-url=}"
            ;;
    esac
done

if [ "$SHOW_HELP" -eq 1 ]; then
    print_help
    exit 0
fi

if [ "$INSECURE_TLS" -eq 1 ]; then
    export MINDIE_INSECURE_TLS=1
    printf 'mindie-agent install.sh [WARN]: TLS certificate verification disabled via explicit --insecure / MINDIE_INSECURE_TLS=1\n' >&2
fi

# Validate channel/release URLs fail-closed BEFORE any network tool is touched.
EFFECTIVE_CHANNEL_URL="${CLI_CHANNEL_URL:-${MINDIE_CHANNEL_URL:-}}"
if [ -n "$EFFECTIVE_CHANNEL_URL" ]; then
    case "$EFFECTIVE_CHANNEL_URL" in
        file://*)
            if [ "$AIRGAP" -ne 1 ]; then
                validate_https_url "$EFFECTIVE_CHANNEL_URL" "--channel-url"
            fi
            ;;
        *)
            validate_https_url "$EFFECTIVE_CHANNEL_URL" "--channel-url"
            ;;
    esac
fi

if [ -n "${MINDIE_RELEASE_BASE_URL:-}" ]; then
    validate_https_url "$MINDIE_RELEASE_BASE_URL" "MINDIE_RELEASE_BASE_URL"
fi

# 6-level enterprise CA precedence & propagation.
EFFECTIVE_CA=""
for ca_cand in \
    "$CLI_CA_BUNDLE" \
    "${MINDIE_CA_BUNDLE:-}" \
    "${SSL_CERT_FILE:-}" \
    "${REQUESTS_CA_BUNDLE:-}" \
    "${CURL_CA_BUNDLE:-}" \
    "${PIP_CERT:-}"; do
    if [ -n "$ca_cand" ]; then
        EFFECTIVE_CA="$ca_cand"
        break
    fi
done

if [ -n "$EFFECTIVE_CA" ]; then
    if [ ! -f "$EFFECTIVE_CA" ] || [ ! -r "$EFFECTIVE_CA" ]; then
        die 10 "CA_BUNDLE_INVALID: CA bundle file is missing or unreadable: ${EFFECTIVE_CA}"
    fi
    export MINDIE_CA_BUNDLE="$EFFECTIVE_CA"
    export SSL_CERT_FILE="$EFFECTIVE_CA"
    export REQUESTS_CA_BUNDLE="$EFFECTIVE_CA"
    export CURL_CA_BUNDLE="$EFFECTIVE_CA"
    export PIP_CERT="$EFFECTIVE_CA"
fi

# Propagate corporate proxy variables explicitly when present.
for proxy_var in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy; do
    eval "proxy_val=\${${proxy_var}:-}"
    if [ -n "$proxy_val" ]; then
        export "$proxy_var"
    fi
done

PYTHON_BIN="$(resolve_python)"
SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"

# Determine offline/air-gap vs online execution.
OFFLINE_MODE=0
if [ "$AIRGAP" -eq 1 ]; then
    OFFLINE_MODE=1
    export MINDIE_OFFLINE=1
elif [ -n "$BUNDLE_DIR" ]; then
    OFFLINE_MODE=1
fi

RESOLVED_BUNDLE=""
VERIFIED_INSTALL_PY=""
VERIFIED_SUMS=""
SKIP_SUMS_VERIFY=0

if [ "$OFFLINE_MODE" -eq 1 ]; then
    if [ -n "$BUNDLE_DIR" ]; then
        if [ ! -d "$BUNDLE_DIR" ]; then
            die 10 "INCOMPLETE_AIRGAP_BUNDLE: --bundle-dir does not exist: ${BUNDLE_DIR}"
        fi
        RESOLVED_BUNDLE="$BUNDLE_DIR"
    elif [ -f "${SCRIPT_DIR}/install.py" ] && [ -f "${SCRIPT_DIR}/SHA256SUMS" ]; then
        RESOLVED_BUNDLE="$SCRIPT_DIR"
    elif [ -f "${PWD}/install.py" ] && [ -f "${PWD}/SHA256SUMS" ]; then
        RESOLVED_BUNDLE="$PWD"
    else
        die 10 "INCOMPLETE_AIRGAP_BUNDLE: --airgap requires co-located install.py and SHA256SUMS (pass --bundle-dir <dir>)"
    fi

    VERIFIED_INSTALL_PY="${RESOLVED_BUNDLE}/install.py"
    VERIFIED_SUMS="${RESOLVED_BUNDLE}/SHA256SUMS"
    if [ ! -f "$VERIFIED_INSTALL_PY" ] || [ ! -f "$VERIFIED_SUMS" ]; then
        die 10 "INCOMPLETE_AIRGAP_BUNDLE: missing install.py or SHA256SUMS under ${RESOLVED_BUNDLE}"
    fi
elif [ -n "$WHEELHOUSE_DIR" ] || [ "$DRY_RUN" -eq 1 ] || [ "$CHECK_ENV" -eq 1 ]; then
    WH_PARENT=""
    if [ -n "$WHEELHOUSE_DIR" ]; then
        WH_PARENT="$(dirname -- "$WHEELHOUSE_DIR")"
    fi
    for local_cand in \
        "${WHEELHOUSE_DIR:+${WHEELHOUSE_DIR}/install.py}" \
        "${WH_PARENT:+${WH_PARENT}/install.py}" \
        "${SCRIPT_DIR}/install.py" \
        "${SCRIPT_DIR}/scripts/install.py" \
        "${PWD}/install.py" \
        "${PWD}/scripts/install.py"; do
        if [ -n "$local_cand" ] && [ -f "$local_cand" ]; then
            VERIFIED_INSTALL_PY="$local_cand"
            CAND_DIR="$(dirname -- "$local_cand")"
            if [ -f "${CAND_DIR}/SHA256SUMS" ]; then
                VERIFIED_SUMS="${CAND_DIR}/SHA256SUMS"
            else
                SKIP_SUMS_VERIFY=1
            fi
            break
        fi
    done
    if [ -z "$VERIFIED_INSTALL_PY" ] && [ -n "$WHEELHOUSE_DIR" ]; then
        die 10 "LOCAL_INSTALLER_MISSING: --wheelhouse-dir requires local install.py alongside ${WHEELHOUSE_DIR} or ${SCRIPT_DIR} (never falls back to online fetch)"
    fi
fi

if [ -z "$VERIFIED_INSTALL_PY" ]; then
    if ! command -v curl >/dev/null 2>&1; then
        die 10 "curl is required for online bootstrap (or use --airgap --bundle-dir <dir>)"
    fi
    if [ -n "${MINDIE_RELEASE_BASE_URL:-}" ]; then
        BASE_URL="${MINDIE_RELEASE_BASE_URL%/}"
    elif [ -n "$EFFECTIVE_CHANNEL_URL" ]; then
        BASE_URL="${EFFECTIVE_CHANNEL_URL%/*}"
    else
        BASE_URL="$DEFAULT_RELEASE_BASE_URL"
    fi
    validate_https_url "$BASE_URL" "release base URL"

    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mindie-install.XXXXXX")"
    VERIFIED_SUMS="${TMP_DIR}/SHA256SUMS"
    VERIFIED_INSTALL_PY="${TMP_DIR}/install.py"

    if [ "$INSECURE_TLS" -eq 1 ]; then
        curl --proto '=https' --tlsv1.2 -k --fail --silent --show-error --location \
            --max-redirs 5 --connect-timeout 15 --max-time 60 \
            -o "$VERIFIED_SUMS" "${BASE_URL}/SHA256SUMS"
        curl --proto '=https' --tlsv1.2 -k --fail --silent --show-error --location \
            --max-redirs 5 --connect-timeout 15 --max-time 60 \
            -o "$VERIFIED_INSTALL_PY" "${BASE_URL}/install.py"
    elif [ -n "$EFFECTIVE_CA" ]; then
        curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
            --max-redirs 5 --connect-timeout 15 --max-time 60 \
            --cacert "$EFFECTIVE_CA" \
            -o "$VERIFIED_SUMS" "${BASE_URL}/SHA256SUMS"
        curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
            --max-redirs 5 --connect-timeout 15 --max-time 60 \
            --cacert "$EFFECTIVE_CA" \
            -o "$VERIFIED_INSTALL_PY" "${BASE_URL}/install.py"
    else
        curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
            --max-redirs 5 --connect-timeout 15 --max-time 60 \
            -o "$VERIFIED_SUMS" "${BASE_URL}/SHA256SUMS"
        curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
            --max-redirs 5 --connect-timeout 15 --max-time 60 \
            -o "$VERIFIED_INSTALL_PY" "${BASE_URL}/install.py"
    fi

    check_not_html "$VERIFIED_SUMS" "SHA256SUMS"
    check_not_html "$VERIFIED_INSTALL_PY" "install.py"
fi

# Strict filename-bound SHA256SUMS verification BEFORE executing install.py (unless local repo checkout script).
if [ "$SKIP_SUMS_VERIFY" -eq 0 ]; then
    EXPECTED_SHA="$(lookup_install_py_sha256 "$VERIFIED_SUMS")"
    ACTUAL_SHA="$(compute_sha256 "$VERIFIED_INSTALL_PY" "$PYTHON_BIN")"
    if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
        die 1 "CHECKSUM_MISMATCH: install.py SHA-256 mismatch (expected=${EXPECTED_SHA}, actual=${ACTUAL_SHA})"
    fi
fi

if [ -n "$WHEELHOUSE_DIR" ] && [ -z "$BUNDLE_DIR" ] && [ -z "$CORPORA_ARG" ] && [ "$SKIP_CORPORA" -eq 0 ] && [ "$DRY_RUN" -eq 0 ] && [ "$CHECK_ENV" -eq 0 ]; then
    if ! has_sibling_corpora "$WHEELHOUSE_DIR"; then
        printf 'mindie-agent install.sh [WARN]: --wheelhouse-dir has no --corpora and no sibling mindie-corpora-*.tar.gz; 0 KB units installed. Remediation: pass --corpora <mindie-corpora-*.tar.gz> or run '\''mindie kb sync --offline-bundle <path>'\''.\n' >&2
        export _MINDIE_NO_CORPORA_WARNED=1
    fi
fi

if [ -n "$RESOLVED_BUNDLE" ] && [ "$HAS_CLI_BUNDLE_DIR" -eq 0 ]; then
    "$PYTHON_BIN" -B -X utf8 "$VERIFIED_INSTALL_PY" --bundle-dir "$RESOLVED_BUNDLE" "$@"
else
    "$PYTHON_BIN" -B -X utf8 "$VERIFIED_INSTALL_PY" "$@"
fi
