# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based security invariants for streaming redaction boundary buffering (PBT-NEW-001).

Proves across the entire streaming boundary class:
- Exhaustive mid-header, mid-body, and mid-footer PEM splits (1-char, 2-way, random-k).
- Arbitrary 1-char and random-k splits across all R2, Cloud, r4, and CJK/password formats.
- Byte-equivalence between streaming+flush redaction and single-shot redaction.
- Zero secret/prefix leaks, zero non-secret tail truncation on final flush, and idempotence.
- RFC 5737, loopback, version-quad, benign-code, and mid-line anchor preservation.
- Bounded carry-tail memory and zero PEM body retention inside unclosed PEM streams.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from mindie_agent.core.redact import _ALL_REGEX_RULES, PemStreamState, redact_local

from ._pbt import for_all, gen_secrets_blob

_ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_UPPER_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_HEX = "0123456789abcdef"
_PEM_LABELS: tuple[str, ...] = (
    "PRIVATE KEY",
    "RSA PRIVATE KEY",
    "OPENSSH PRIVATE KEY",
    "EC PRIVATE KEY",
    "ENCRYPTED PRIVATE KEY",
    "DSA PRIVATE KEY",
)


def _no_shrink(_value: Any) -> tuple[Any, ...]:
    return ()


def _stream_redact(chunks: list[str]) -> tuple[str, PemStreamState]:
    st = PemStreamState()
    parts: list[str] = []
    for chunk in chunks:
        res, st = redact_local(chunk, pem_state=st)
        parts.append(res.redacted_text)
    if st.carry_tail and not st.in_pem_block:
        tail_res, _ = redact_local(st.carry_tail, pem_state=None)
        parts.append(tail_res.redacted_text)
    return "".join(parts), st


def _random_chunks(rng: random.Random, text: str) -> list[str]:
    chunks: list[str] = []
    idx = 0
    total = len(text)
    while idx < total:
        if rng.random() < 0.08:
            chunks.append("")
        step = rng.choice((1, 1, 2, 3, 5, 7, 13, 29))
        chunks.append(text[idx : idx + step])
        idx += step
    return chunks


def _rand_str(rng: random.Random, alphabet: str, length: int) -> str:
    return "".join(rng.choices(alphabet, k=length))


def _gen_pem_stream_case(rng: random.Random) -> dict[str, Any]:
    label1 = rng.choice(_PEM_LABELS)
    label2 = rng.choice(_PEM_LABELS)
    body1 = f"MIIE{_rand_str(rng, _ALNUM, 24)}\n{_rand_str(rng, _ALNUM, 24)}"
    body2 = f"b3Bl{_rand_str(rng, _ALNUM, 24)}"
    extra_dash = "-" * rng.choice((0, 0, 1, 2))
    doc_ip = rng.choice(("192.0.2.10", "198.51.100.25", "203.0.113.42"))
    tail_kind = rng.choice(
        (
            f"trailer doc={doc_ip}\n",
            "-----BEG",
            "-----BEGIN RSA",
            f"tail-end-{doc_ip}",
            "-----BEGIN CERTIFICATE-----\nCERTDATA\n-----END CERTIFICATE-----\n",
        )
    )
    pem1 = f"{extra_dash}-----BEGIN {label1}-----\n{body1}\n-----END {label1}-----"
    parts = [f"prefix doc={doc_ip} loop=127.0.0.1\n", pem1, "\n"]
    must_redact = [body1.splitlines()[0], body1.splitlines()[1], f"BEGIN {label1}"]
    if rng.random() < 0.5:
        pem2 = f"-----BEGIN {label2}-----\n{body2}\n-----END {label2}-----"
        parts.extend([f"mid doc={doc_ip}\n", pem2, "\n"])
        must_redact.extend([body2, f"BEGIN {label2}"])
    parts.append(tail_kind)
    text = "".join(parts)
    return {
        "text": text,
        "must_redact": must_redact,
        "must_preserve": [doc_ip, "127.0.0.1"],
        "chunks": _random_chunks(rng, text),
        "tail_literal": tail_kind,
    }


def _gen_all_secret_families_case(rng: random.Random) -> dict[str, Any]:
    priv_ip = f"10.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
    priv_172 = f"172.{rng.randint(16, 31)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
    lan_ip = f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
    cgnat_ip = f"100.{rng.randint(64, 127)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
    doc_ip = rng.choice(("192.0.2.15", "198.51.100.44", "203.0.113.88"))
    gh_pat = "ghp_" + _rand_str(rng, _ALNUM, 36)
    gh_fine = "github_pat_" + _rand_str(rng, _ALNUM, 28)
    gl_pat = "glpat-" + _rand_str(rng, _ALNUM, 12) + "-" + _rand_str(rng, _ALNUM, 10)
    gc_pat = "gitcode_pat_" + _rand_str(rng, _ALNUM, 20)
    hf_tok = "hf_" + _rand_str(rng, _ALNUM, 26)
    pypi_tok = "pypi-" + _rand_str(rng, _ALNUM, 36)
    npm_tok = "npm_" + _rand_str(rng, _ALNUM, 24)
    slack_tok = f"xoxb-{rng.randint(100000, 999999)}-{_rand_str(rng, _ALNUM, 14)}"
    openai_key = f"sk-proj-{_rand_str(rng, _ALNUM, 14)}-{_rand_str(rng, _ALNUM, 12)}"
    jwt = f"eyJ{_rand_str(rng, _ALNUM, 14)}.eyJ{_rand_str(rng, _ALNUM, 14)}.{_rand_str(rng, _ALNUM, 14)}-"
    bearer_val = f"Btok{_rand_str(rng, _ALNUM, 20)}"
    basic_val = f"dXNl{_rand_str(rng, _ALNUM, 16)}="
    xapi_val = f"Xkey{_rand_str(rng, _ALNUM, 16)}"
    url_creds = f"admin:UrlP{_rand_str(rng, _ALNUM, 10)}"
    db_creds = f"dbuser:DbPs{_rand_str(rng, _ALNUM, 10)}"
    sshpass_val = f"SshP{_rand_str(rng, _ALNUM, 10)}"
    curl_creds = f"admin:CrlP{_rand_str(rng, _ALNUM, 10)}"
    netrc_pass = f"Ntrc{_rand_str(rng, _ALNUM, 10)}"
    cookie_val = f"sid={_rand_str(rng, _ALNUM, 16)}; role=admin"
    json_cookie = f"jsid={_rand_str(rng, _ALNUM, 16)}"
    ssh_pub_key = "ssh-rsa AAAAB3NzaC1yc2E" + _rand_str(rng, _ALNUM, 28) + " ops@box"
    aws_ak = "AKIA" + _rand_str(rng, _UPPER_ALNUM, 16)
    aws_sk = _rand_str(rng, _ALNUM, 36)
    hw_ak = "HPUA" + _rand_str(rng, _UPPER_ALNUM, 16)
    hw_context_ak = "HWKEY" + _rand_str(rng, _UPPER_ALNUM, 15)
    hw_sk = _rand_str(rng, _ALNUM, 38)
    ali_ak = "LTAI" + _rand_str(rng, _ALNUM, 18)
    ali_sk = _rand_str(rng, _ALNUM, 28)
    gcp_pkid = _rand_str(rng, _HEX, 32)
    gcp_api = "AIza" + _rand_str(rng, _ALNUM, 35)
    vllm_key = f"vllm_{_rand_str(rng, _ALNUM, 16)}"
    corp_email = f"dev{_rand_str(rng, _ALNUM, 5)}@huawei.com"
    ssh_target = f"opsuser@{priv_ip}"
    remote_alias = f"remote_{rng.randint(1, 99)}"
    dts_id = f"DTS20260401{rng.randint(100000, 999999)}"
    emp_id = f"a{rng.randint(10000000, 99999999)}"
    mac_addr = ":".join(_rand_str(rng, _HEX, 2) for _ in range(6))
    ipv6_ula = f"fd{_rand_str(rng, _HEX, 2)}:{_rand_str(rng, _HEX, 4)}::1"
    rack_id = f"rack-{rng.randint(1, 99):02d}"
    pod_name = f"mindie-worker-{_rand_str(rng, _HEX, 7)}-{_rand_str(rng, _HEX, 5)}"
    cluster_host = f"npu-node-{rng.randint(1, 99):02d}"
    internal_dom = f"srv{rng.randint(1, 99)}" + ".corp" + ".internal"
    container = f"ascend-infer-{_rand_str(rng, _HEX, 8)}"
    ssh_hostname = f"compute-{_rand_str(rng, _HEX, 8)}.internal"
    ssh_identity = f"/var/keys/{_rand_str(rng, _HEX, 8)}.internal/id_ed25519"
    ssh_proxy = f"ssh -W %h:%p jump{rng.randint(100, 999)}.internal"
    registry = f"registry.{_rand_str(rng, _HEX, 8)}.internal:5000/team/simulator"
    git_ssh = f"git@scm.example.net:team/{_rand_str(rng, _HEX, 8)}.git"
    dev_sn = f"SN{_rand_str(rng, _UPPER_ALNUM, 14)}"
    phone = f"138{rng.randint(10000000, 99999999)}"
    dq_pass = f"dq {_rand_str(rng, _ALNUM, 10)}"
    sq_pass = f"sq {_rand_str(rng, _ALNUM, 10)}"
    cjk_pass = f"口令{_rand_str(rng, _ALNUM, 8)}"
    pem_body = f"MIIEp{_rand_str(rng, _ALNUM, 28)}"

    witnesses = {
        "r2_auth_bearer": (f"Authorization: Bearer {bearer_val}", bearer_val),
        "r2_auth_basic": (f"Authorization: Basic {basic_val}", basic_val),
        "r2_github_pat": (f"gh={gh_pat}", gh_pat),
        "r2_github_fine_pat": (f"fine={gh_fine}", gh_fine),
        "r2_gitlab_pat": (f"gl={gl_pat}", gl_pat),
        "r2_gitcode_token": (f"gc={gc_pat}", gc_pat),
        "r2_jwt_token": (f"jwt={jwt}", jwt),
        "r2_basic_auth_url": (f"url=https://{url_creds}@git.example.com/r.git", url_creds),
        "r2_cookie_header": (f"Cookie: {cookie_val}", cookie_val),
        "r2_cookie_json": (f'{{"Cookie": "{json_cookie}", "doc": "{doc_ip}"}}', json_cookie),
        "r2_x_api_key_header": (f"X-API-Key: {xapi_val}", xapi_val),
        "r2_ssh_public_key": (ssh_pub_key, ssh_pub_key),
        "r2_env_secret_assign": (f"VLLM_API_KEY = {vllm_key}", vllm_key),
        "r2_hf_token": (f"hf={hf_tok}", hf_tok),
        "r2_pypi_token": (f"pypi={pypi_tok}", pypi_tok),
        "r2_npm_token": (f"npm={npm_tok}", npm_tok),
        "r2_slack_token": (f"slack={slack_tok}", slack_tok),
        "r2_openai_key": (f"oai={openai_key}", openai_key),
        "r2_db_conn_uri": (f"db=postgres://{db_creds}@db.example.com/app", db_creds),
        "r2_sshpass_flag": (f"sshpass -p {sshpass_val} ssh host", sshpass_val),
        "r2_curl_user_flag": (f"run curl -s -u {curl_creds} https://example.com", curl_creds),
        "r2_netrc_entry": (f"  machine git.example.com login alice password {netrc_pass}", netrc_pass),
        "cloud_aws_access_key": (f"aws={aws_ak}", aws_ak),
        "cloud_aws_secret_key": (f"aws_secret_access_key = {aws_sk}", aws_sk),
        "cloud_huawei_ak_prefix": (f"access={hw_ak}", hw_ak),
        "cloud_huawei_ak": (f"hw_ak = {hw_context_ak}", hw_context_ak),
        "cloud_huawei_sk": (f"hw_sk = {hw_sk}", hw_sk),
        "cloud_aliyun_ak": (f"ali={ali_ak}", ali_ak),
        "cloud_aliyun_sk": (f"aliyun_secret = {ali_sk}", ali_sk),
        "cloud_gcp_sa_field": (f'{{"private_key_id": "{gcp_pkid}"}}', gcp_pkid),
        "cloud_gcp_api_key": (f"gcp={gcp_api}", gcp_api),
        "r4_corp_email": (f"mail={corp_email}", corp_email),
        "r4_ssh_user_host": (f"ssh={ssh_target}", ssh_target),
        "r4_remote_alias": (f"alias={remote_alias}", remote_alias),
        "r4_dts_ticket": (f"ticket={dts_id}", dts_id),
        "r4_employee_id_ctx": (f"author: {emp_id} 工号：{emp_id}", emp_id),
        "r4_macos_user_path": ("/Users/nobody/a.py", "nobody"),
        "r4_linux_home_path": ("/home/ubuntu/b.py", "ubuntu"),
        "r4_win_user_path": (r"C:\Users\tester\c.py", "tester"),
        "r4_win_user_path_fwd": ("C:/Users/testuser/d.py", "testuser"),
        "r4_hccl_rank_ip": ("pod_ip = 8.12.34.56", "8.12.34.56"),
        "r4_rfc1918_10": (f"addr={priv_ip}", priv_ip),
        "r4_rfc1918_172": (f"addr={priv_172}", priv_172),
        "r4_rfc1918_192": (f"addr={lan_ip}", lan_ip),
        "r4_cgnat_100": (f"addr={cgnat_ip}", cgnat_ip),
        "r4_internal_domain": (f"dom={internal_dom}", internal_dom),
        "r4_internal_container": (f"container={container}", container),
        "r4_k8s_pod_name": (f"pod={pod_name}", pod_name),
        "r4_ascend_cluster_host": (f"node={cluster_host}", cluster_host),
        "r4_internal_rack_id": (f"slot={rack_id}", rack_id),
        "r4_ssh_hostname_cfg": (f"  HostName {ssh_hostname}", ssh_hostname),
        "r4_ssh_identity_file": (f"  IdentityFile {ssh_identity}", ssh_identity),
        "r4_ssh_proxyjump": (f"  ProxyCommand {ssh_proxy}", ssh_proxy),
        "r4_mac_address": (f"mac={mac_addr}", mac_addr),
        "r4_ipv6_ula": (f"v6={ipv6_ula}", ipv6_ula),
        "r4_docker_registry_internal": (f"image={registry}", registry),
        "r4_ascend_device_sn": (f"device_sn = {dev_sn}", dev_sn),
        "r4_internal_git_ssh": (f"origin={git_ssh}", git_ssh),
        "r4_cn_phone_ctx": (f"phone: +86 {phone} 手机：{phone}", f"+86 {phone}"),
    }
    extra_witnesses = [
        (f'password = "{dq_pass}"', dq_pass),
        (f"secret = '{sq_pass}'", sq_pass),
        (f"密码：{cjk_pass}", cjk_pass),
        (f"-----BEGIN OPENSSH PRIVATE KEY-----\n{pem_body}\n-----END OPENSSH PRIVATE KEY-----", pem_body),
    ]
    payload = [*witnesses.values(), *extra_witnesses]
    rng.shuffle(payload)
    lines = [line for line, _ in payload]
    must_redact = [*(secret for _, secret in payload), phone]
    trailing_nl = "\n" if rng.random() < 0.7 else ""
    text = f"doc={doc_ip} loop=127.0.0.1\n" + "\n".join(lines) + trailing_nl
    return {
        "text": text,
        "must_redact": must_redact,
        "must_preserve": [doc_ip, "127.0.0.1"],
        "rule_lengths": {rule_id: len(secret) for rule_id, (_, secret) in witnesses.items()},
        "chunks": _random_chunks(rng, text),
    }


def _gen_benign_preservation_case(rng: random.Random) -> dict[str, Any]:
    doc_ip = rng.choice(("192.0.2.10", "198.51.100.25", "203.0.113.42"))
    ver_quad = f"10.{rng.randint(1, 20)}.{rng.randint(1, 20)}.{rng.randint(1, 20)}"
    lines = [
        f"doc={doc_ip} pod_ip = {doc_ip} loop=127.0.0.1 v6=::1",
        f"v{ver_quad} version = {ver_quad} cann {ver_quad} {ver_quad}-rc1 {ver_quad}+cu121 foo_{ver_quad}",
        "track06 backtrack-06 crack_12 rack06a storage rack shelf",
        "/tmp/mindie-npu-test-stage1/op.py",
        "pad_token = eos_token; cancel_token = cancel_token",
        "token: MyTokenType | None = None",
        "note HostName example.com info Cookie: public see IdentityFile docs",
        rng.choice(("tail-ok", "trailing-hyphen-", "partial-----BEG", f"end-{doc_ip}")),
    ]
    rng.shuffle(lines[:-1])
    trailing_nl = "\n" if rng.random() < 0.5 else ""
    text = "\n".join(lines) + trailing_nl
    return {
        "text": text,
        "must_preserve": [
            doc_ip,
            "127.0.0.1",
            f"v{ver_quad}",
            f"version = {ver_quad}",
            f"{ver_quad}-rc1",
            "track06",
            "rack06a",
            "/tmp/mindie-npu-test-stage1/op.py",
            "pad_token = eos_token",
            "token: MyTokenType | None = None",
            "note HostName example.com",
            "info Cookie: public",
        ],
        "chunks": _random_chunks(rng, text),
    }


@pytest.mark.tier0
def test_pbt_pem_stream_all_header_body_footer_splits_byte_equivalent() -> None:
    """Exhaustive 2-way header/footer splits, 1-char, and random-k splits match single-shot byte-for-byte."""

    def _prop(sample: dict[str, Any]) -> None:
        text: str = sample["text"]
        expected, _ = redact_local(text, pem_state=None)
        expected_text = expected.redacted_text

        # 1. Exhaustive every split inside BEGIN header and END footer of the first PEM block.
        begin_idx = text.find("-----BEGIN")
        begin_end = text.find("-----", begin_idx + 5) + 5
        end_idx = text.find("-----END", begin_end)
        end_end = text.find("-----", end_idx + 5) + 5
        for split_pos in (*range(max(1, begin_idx - 2), begin_end + 1), *range(max(1, end_idx - 2), end_end + 1)):
            streamed, st = _stream_redact([text[:split_pos], text[split_pos:]])
            assert st.in_pem_block is False
            assert streamed == expected_text, f"2-way PEM split mismatch at split_pos={split_pos}"

        # 2. 1-char streaming across the entire payload.
        streamed_1c, st_1c = _stream_redact(list(text))
        assert st_1c.in_pem_block is False
        assert streamed_1c == expected_text

        # 3. Random-k chunks with empty chunks interleaved.
        streamed_rk, st_rk = _stream_redact(sample["chunks"])
        assert st_rk.in_pem_block is False
        assert streamed_rk == expected_text

        # 4. Zero leaks, RFC 5737 preserved, tail intact, and idempotent.
        for secret in sample["must_redact"]:
            assert secret not in streamed_1c
        for keep in sample["must_preserve"]:
            assert keep in streamed_1c
        assert sample["tail_literal"] in streamed_1c
        idem, _ = redact_local(streamed_1c, pem_state=None)
        assert idem.redacted_text == streamed_1c
        assert idem.findings == ()

    for_all(
        _gen_pem_stream_case,
        _prop,
        examples=30,
        name="pbt_redact_pem_all_splits",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_all_secret_families_1char_and_random_k_byte_equivalent() -> None:
    """1-char and random-k streaming across all R2/Cloud/r4/password/PEM rules equals single-shot."""

    def _prop(sample: dict[str, Any]) -> None:
        text: str = sample["text"]
        expected, _ = redact_local(text, pem_state=None)
        expected_text = expected.redacted_text
        rule_lengths = sample["rule_lengths"]
        assert len(_ALL_REGEX_RULES) == len(rule_lengths) == 59
        assert {rule.rule_id for rule in _ALL_REGEX_RULES} == set(rule_lengths)
        expected_matches = {(rule_id, length) for rule_id, length in rule_lengths.items()}
        assert expected_matches <= {(finding.rule_id, finding.length) for finding in expected.findings}

        streamed_1c, st_1c = _stream_redact(list(text))
        assert st_1c.in_pem_block is False
        assert streamed_1c == expected_text

        streamed_rk, st_rk = _stream_redact(sample["chunks"])
        assert st_rk.in_pem_block is False
        assert streamed_rk == expected_text

        for secret in sample["must_redact"]:
            assert secret not in streamed_1c, f"1-char stream leaked {secret!r}"
        for keep in sample["must_preserve"]:
            assert keep in streamed_1c, f"1-char stream clobbered {keep!r}"

        idem, _ = redact_local(streamed_1c, pem_state=None)
        assert idem.redacted_text == streamed_1c
        assert idem.findings == ()

    for_all(
        _gen_all_secret_families_case,
        _prop,
        examples=30,
        name="pbt_redact_all_secret_families_streaming",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_rfc5737_benign_context_and_midline_anchors_preserved_under_splits() -> None:
    """RFC 5737, loopback, version quads, benign code, and mid-line anchors survive 1-char & random-k splits."""

    def _prop(sample: dict[str, Any]) -> None:
        text: str = sample["text"]
        expected, _ = redact_local(text, pem_state=None)
        assert expected.redacted_text == text
        assert expected.findings == ()

        streamed_1c, st_1c = _stream_redact(list(text))
        assert st_1c.in_pem_block is False
        assert streamed_1c == text

        streamed_rk, st_rk = _stream_redact(sample["chunks"])
        assert st_rk.in_pem_block is False
        assert streamed_rk == text

        for keep in sample["must_preserve"]:
            assert keep in streamed_1c

    for_all(
        _gen_benign_preservation_case,
        _prop,
        examples=30,
        name="pbt_redact_benign_rfc5737_streaming",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_gen_secrets_blob_1char_and_random_k_splits() -> None:
    """Shared gen_secrets_blob corpus matches single-shot under 1-char and random-k splits."""

    def _gen(rng: random.Random) -> dict[str, Any]:
        blob = gen_secrets_blob(rng)
        return {**blob, "chunks": _random_chunks(rng, blob["text"])}

    def _prop(sample: dict[str, Any]) -> None:
        text: str = sample["text"]
        expected, _ = redact_local(text, pem_state=None)

        streamed_1c, st_1c = _stream_redact(list(text))
        assert st_1c.in_pem_block is False
        assert streamed_1c == expected.redacted_text

        streamed_rk, st_rk = _stream_redact(sample["chunks"])
        assert st_rk.in_pem_block is False
        assert streamed_rk == expected.redacted_text

        for secret in sample["must_redact"]:
            assert secret not in streamed_1c
        for keep in sample["must_preserve"]:
            assert keep in streamed_1c

    for_all(
        _gen,
        _prop,
        examples=35,
        name="pbt_redact_gen_secrets_blob_streaming",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_unclosed_pem_and_bounded_carry_tail() -> None:
    """Unclosed PEM blocks never leak body bytes in output or carry_tail; carry_tail stays O(1)-bounded."""

    def _gen(rng: random.Random) -> dict[str, Any]:
        label = rng.choice(_PEM_LABELS)
        body_token = f"SecretBody{_rand_str(rng, _ALNUM, 32)}"
        unclosed = f"pre\n-----BEGIN {label}-----\n{body_token}\n" + rng.choice(("", "-----EN", "-----END RSA "))
        long_line = rng.choice(("Cookie: ", "curl -s ", 'password = "', "token_")) + ("a" * 5200)
        return {
            "unclosed": unclosed,
            "body_token": body_token,
            "unclosed_chunks": _random_chunks(rng, unclosed),
            "long_line": long_line,
        }

    def _prop(sample: dict[str, Any]) -> None:
        st = PemStreamState()
        parts: list[str] = []
        for chunk in sample["unclosed_chunks"]:
            res, st = redact_local(chunk, pem_state=st)
            parts.append(res.redacted_text)
            assert sample["body_token"] not in res.redacted_text
            assert sample["body_token"] not in st.carry_tail
            if st.in_pem_block:
                assert len(st.carry_tail) <= 128
        assert st.in_pem_block is True
        assert "[REDACTED:PEM_KEY]" in "".join(parts)

        # Bounded carry_tail on adversarial >4 KiB newline-free lines.
        st_long = PemStreamState()
        _, st_long = redact_local(sample["long_line"], pem_state=st_long)
        assert len(st_long.carry_tail) <= 4096

    for_all(
        _gen,
        _prop,
        examples=25,
        name="pbt_redact_unclosed_pem_and_bounded_carry",
        shrink=_no_shrink,
    )
