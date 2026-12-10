# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Programs executed by the placed calibration interpreter."""

_REMOTE_STAGE1_SCRIPT = """
import base64, json, os
# The shared collector resolves inventory from mindie_agent.profiler.bench.
from mindie_agent.integrations.profiler_adapter import collect_stack_fingerprint_and_abi

payload = json.loads(base64.b64decode(os.environ['MINDIE_CAL_PAYLOAD_B64']))
print(json.dumps(collect_stack_fingerprint_and_abi(payload), separators=(',', ':')))
"""

_REMOTE_STAGE2_SCRIPT = """
import base64, importlib.util, json, os, shutil, tempfile
from pathlib import Path
p = json.loads(base64.b64decode(os.environ['MINDIE_CAL_PAYLOAD_B64']).decode('utf-8'))
if importlib.util.find_spec('torch_npu') is None:
    print(json.dumps({'status': 'torch_npu_unavailable', 'reason': 'torch_npu is not installed on remote host'}))
else:
    from mindie_agent.profiler.bench import campaign_runner
    tmp = Path(tempfile.mkdtemp(prefix='mindie-cal-l0-'))
    try:
        plan_p = tmp / 'plan.json'
        out_p = tmp / 'out.json'
        store_d = tmp / 'store'
        plan_p.write_text(json.dumps(p['plan']), encoding='utf-8')
        if 'LOCAL_RANK' not in os.environ:
            os.environ['LOCAL_RANK'] = '0'
        rc = campaign_runner.main(['--plan', str(plan_p), '--campaign-dir', str(store_d), '--out', str(out_p)])
        manifest = json.loads(out_p.read_text(encoding='utf-8')) if out_p.is_file() else {}
        obs = []
        env_id = str(manifest.get('env_fingerprint_id') or '').strip()
        bdir = store_d / 'buckets' / env_id if env_id else None
        if bdir and bdir.is_dir():
            for sh in manifest.get('run_shards') or ():
                rel = str(sh.get('path') or '').strip() if isinstance(sh, dict) else ''
                cand = bdir / rel if rel else None
                if cand and cand.is_file():
                    for ln in cand.read_text(encoding='utf-8').splitlines():
                        if ln.strip():
                            obs.append(json.loads(ln))
        print(json.dumps({'rc': int(rc), 'manifest': manifest, 'observations': obs}, separators=(',', ':')))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
"""

_REMOTE_STAGE3_SCRIPT = """
import base64, ctypes, importlib, importlib.util, json, os, shutil, signal, socket, subprocess, sys, tempfile
def _run_isolated_pgroup(cmd, timeout_s):
    preexec = None
    new_session = True
    if sys.platform.startswith('linux'):
        parent_pid = os.getpid()
        libc = ctypes.CDLL(None, use_errno=True)
        prctl_fn = getattr(libc, 'prctl', None)
        if prctl_fn is not None:
            def _linux_preexec():
                os.setsid()
                prctl_fn(1, int(signal.SIGKILL), 0, 0, 0)
                if os.getppid() != parent_pid:
                    os._exit(137)
            preexec = _linux_preexec
            new_session = False
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=new_session,
        preexec_fn=preexec,
        close_fds=True,
    )
    def _kill_group():
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except TimeoutError:
                raise
            except OSError:
                return
            try:
                proc.wait(timeout=2.0 if sig == signal.SIGTERM else 1.0)
                return
            except subprocess.TimeoutExpired:
                continue
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except BaseException:
        _kill_group()
        try:
            proc.communicate(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
from pathlib import Path
p = json.loads(base64.b64decode(os.environ['MINDIE_CAL_PAYLOAD_B64']).decode('utf-8'))
hostname = socket.gethostname()
nnodes = int(p.get('nodes') or 1)
node_rank = int(p.get('node_rank') or 0)
is_inter_node = str(p.get('tier') or '').startswith('inter_node')
if is_inter_node and nnodes < 2:
    print(json.dumps({
        'status': 'inter_node_unverified',
        'reason': 'inter_node_requires_multinode_launcher',
        'hostname': hostname,
        'node_rank': node_rank,
        'nnodes': nnodes,
        'physical_verification': False,
    }, separators=(',', ':')))
elif importlib.util.find_spec('torch_npu') is None:
    print(json.dumps({'status': 'torch_npu_unavailable', 'reason': 'torch_npu is not installed on remote host', 'hostname': hostname, 'node_rank': node_rank}))
else:
    env_vis = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '').strip()
    if env_vis:
        visible = len([t for t in env_vis.split(',') if t.strip()])
    else:
        torch_mod = importlib.import_module('torch')
        importlib.import_module('torch_npu')
        visible = int(torch_mod.npu.device_count())
    fp_mod = importlib.import_module('mindie_agent.profiler.bench.fabric_probe')
    if nnodes >= 2:
        rpn = max(1, int(p.get('ranks_per_node') or 1))
        ws = int(p.get('world_size') or (nnodes * rpn))
        rdzv_endpoint = str(p.get('rdzv_endpoint') or '').strip()
        rdzv_id = str(p.get('rdzv_id') or 'mindie-cal-hccl').strip()
        tier_ranks = [int(r) for r in (p.get('tier_ranks') or [i * rpn for i in range(nnodes)])]
        if visible < rpn:
            print(json.dumps({'status': 'insufficient_devices', 'visible_npus': visible, 'required_npus': rpn, 'hostname': hostname, 'node_rank': node_rank}))
        elif not rdzv_endpoint or rdzv_endpoint.lower().startswith(('127.', 'localhost:', '[::1]:', '0.0.0.0:')):
            print(json.dumps({'status': 'inter_node_unverified', 'reason': 'inter_node_requires_non_loopback_rdzv_endpoint', 'hostname': hostname, 'node_rank': node_rank, 'nnodes': nnodes, 'physical_verification': False}))
        else:
            plan = fp_mod.build_fabric_probe_plan(
                world_size=ws, ranks_per_node=rpn, nodes=nnodes,
                sizes=[int(s) for s in p['sizes_bytes']], ops=[p['collective']],
                topology={'tiers': [{'tier': p['tier'], 'ranks': tier_ranks}]},
                duration_s=float(p['budget_s']),
                run_id=rdzv_id,
            )
            tmp = Path(tempfile.mkdtemp(prefix='mindie-cal-hccl-'))
            try:
                sp = tmp / 'probe.py'
                prefix = tmp / 'samples'
                abort_f = tmp / 'abort'
                fp_mod.emit_fabric_probe_script(plan, output_path=sp, sku=p['sku'])
                launch_cmd = [
                    sys.executable, '-m', 'torch.distributed.run',
                    f'--nnodes={nnodes}',
                    f'--node_rank={node_rank}',
                    f'--nproc_per_node={rpn}',
                    '--rdzv_backend=c10d',
                    f'--rdzv_endpoint={rdzv_endpoint}',
                    f'--rdzv_id={rdzv_id}',
                    str(sp), '--output', str(prefix), '--abort-file', str(abort_f),
                    '--nnodes', str(nnodes), '--node-rank', str(node_rank),
                ]
                proc = _run_isolated_pgroup(
                    launch_cmd,
                    timeout_s=max(30.0, float(p['budget_s']) + 15.0),
                )
                local_ranks = list(range(node_rank * rpn, (node_rank + 1) * rpn))
                rows = []
                for jf in sorted(tmp.glob('samples*.jsonl')):
                    for ln in jf.read_text(encoding='utf-8').splitlines():
                        if ln.strip():
                            obj = json.loads(ln)
                            if isinstance(obj, dict):
                                obj.setdefault('hostname', hostname)
                                obj.setdefault('node_rank', node_rank)
                                obj.setdefault('nnodes', nnodes)
                                obj.setdefault('ranks_per_node', rpn)
                                rows.append(obj)
                print(json.dumps({
                    'status': 'ok' if proc.returncode == 0 else 'failed',
                    'rc': int(proc.returncode),
                    'stderr_tail': (proc.stderr or '')[-512:],
                    'samples': rows,
                    'rank_groups': [len(tier_ranks)],
                    'nnodes': nnodes,
                    'node_rank': node_rank,
                    'world_size': ws,
                    'ranks_per_node': rpn,
                    'rdzv_endpoint': rdzv_endpoint,
                    'hostname': hostname,
                    'rank_hosts': {str(r): hostname for r in local_ranks},
                }, separators=(',', ':')))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    elif visible < 2:
        print(json.dumps({'status': 'insufficient_devices', 'visible_npus': visible, 'hostname': hostname, 'node_rank': 0}))
    else:
        rgs = [int(r) for r in (p.get('rank_groups') or [2]) if 2 <= int(r) <= visible]
        ws = max(rgs) if rgs else min(visible, 2)
        plan = fp_mod.build_fabric_probe_plan(
            world_size=ws, ranks_per_node=ws, nodes=1,
            sizes=[int(s) for s in p['sizes_bytes']], ops=[p['collective']],
            topology={'tiers': [{'tier': p['tier'], 'ranks': list(range(ws))}]},
            duration_s=float(p['budget_s']),
        )
        tmp = Path(tempfile.mkdtemp(prefix='mindie-cal-hccl-'))
        try:
            sp = tmp / 'probe.py'
            prefix = tmp / 'samples'
            abort_f = tmp / 'abort'
            fp_mod.emit_fabric_probe_script(plan, output_path=sp, sku=p['sku'])
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', 0))
                port = int(s.getsockname()[1])
            proc = _run_isolated_pgroup(
                [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                 f'--nproc_per_node={ws}', '--master_addr=127.0.0.1', f'--master_port={port}',
                 str(sp), '--output', str(prefix), '--abort-file', str(abort_f)],
                timeout_s=max(30.0, float(p['budget_s']) + 15.0),
            )
            rows = []
            for jf in sorted(tmp.glob('samples*.jsonl')):
                for ln in jf.read_text(encoding='utf-8').splitlines():
                    if ln.strip():
                        obj = json.loads(ln)
                        if isinstance(obj, dict):
                            obj.setdefault('hostname', hostname)
                            obj.setdefault('node_rank', 0)
                            rows.append(obj)
            print(json.dumps({
                'status': 'ok' if proc.returncode == 0 else 'failed',
                'rc': int(proc.returncode),
                'stderr_tail': (proc.stderr or '')[-512:],
                'samples': rows,
                'rank_groups': [ws],
                'nnodes': 1,
                'node_rank': 0,
                'world_size': ws,
                'ranks_per_node': ws,
                'hostname': hostname,
                'rank_hosts': {str(r): hostname for r in range(ws)},
            }, separators=(',', ':')))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
"""


def stage_script(stage: int) -> str:
    return {1: _REMOTE_STAGE1_SCRIPT, 2: _REMOTE_STAGE2_SCRIPT, 3: _REMOTE_STAGE3_SCRIPT}[stage]
