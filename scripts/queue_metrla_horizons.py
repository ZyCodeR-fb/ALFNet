"""Dispatch METR-LA horizon probes and training on GPU 0, with four shared slots."""
import fcntl
import math
import os
import subprocess
import sys
import time

from run_metrla_horizons import OUT, ROOT, checked_plan, read, run, write


def gpu_state():
    def query(*args):
        return subprocess.check_output(['nvidia-smi', '-i', '0', *args,
                '--format=csv,noheader,nounits'], text=True).splitlines()
    free = int(query('--query-gpu=memory.free')[0])
    users = {}
    for line in query('--query-compute-apps=pid,used_memory'):
        pid, mib = line.split(',')
        users[int(pid)] = int(mib)
    return free, users


def main():
    os.chdir(ROOT)
    p = checked_plan()
    root = OUT / p['plan_sha256']
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    script = str(ROOT / 'scripts/run_metrla_horizons.py')
    if not (root / 'windows.json').is_file():
        subprocess.run([sys.executable, script, 'audit'], env=env, check=True)
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    keys = sorted(p['configs'], key=lambda k: (p['configs'][k]['horizon'],
                  list(p['configs']).index(k)))
    for stage, marker in [('probe', 'preflight'), ('train', 'completed')]:
        pending = [k for k in keys if not (root / marker / (k + '.json')).is_file()]
        active, failed, retries = {}, {}, {}
        while active or pending:
            for key, (proc, budget) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[key]
                success = rc == 0 and (root / marker / (key + '.json')).is_file()
                print(stage, key, 'finished' if success else f'exit {rc}', flush=True)
                if not success:
                    tail = (logs / f'{stage}_{key}.log').read_bytes()[-5000:].lower()
                    if b'out of memory' in tail and retries.get(key, 0) < 2:
                        retries[key] = retries.get(key, 0) + 1
                        pending.append(key)
                    else:
                        failed[key] = rc
            free, used = gpu_state()
            available = free - 6144 - sum(max(0, b - used.get(proc.pid, 0))
                                         for proc, b in active.values())
            for key in pending.copy():
                if len(active) >= p['max_concurrent']:
                    break
                cfg = p['configs'][key]
                if stage == 'probe':
                    # Prior H12 peaks were 10.1 GiB (ALFNet), 3.2 GiB (MoGERNN)
                    # and < 1 GiB (the others). Reserve for the longer unroll.
                    h48 = cfg['horizon'] == 48
                    mib = {'ALFNet': 36864 if h48 else 22528,
                           'MoGERNN': 17408 if h48 else 10240}.get(cfg['model'], 3072)
                else:
                    observed = read(root / 'preflight' / (key + '.json'))['peak_mib']
                    mib = math.ceil(observed * 1.25) + 2048
                mib += retries.get(key, 0) * 4096
                if mib > available:
                    continue
                command = [sys.executable, '-u', script, stage, key]
                worker_env = env
                if stage == 'probe' and cfg['model'] == 'STGCN':
                    command = [sys.executable, '-u', __file__, 'probe-stgcn', key]
                    worker_env = dict(env, CUBLAS_WORKSPACE_CONFIG=':4096:8')
                with (logs / f'{stage}_{key}.log').open('a') as stream:
                    proc = subprocess.Popen(command, env=worker_env, stdout=stream,
                        stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                active[key] = (proc, mib)
                available -= mib
                pending.remove(key)
                print(stage, key, 'pid', proc.pid, 'reserved budget MiB', mib, flush=True)
            status = dict(stage=stage, updated=time.strftime('%Y-%m-%d %H:%M:%S'),
                active={k: proc.pid for k, (proc, _) in active.items()}, pending=pending, failed=failed,
                finished=[k for k in keys if (root / marker / (k + '.json')).is_file()])
            write(root / 'queue_status.json', status)
            if active or pending:
                time.sleep(15)
        if failed:
            raise RuntimeError(f'{stage} failed: {failed}; see per-run logs')
    print('Training complete', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 3 and sys.argv[1] == 'probe-stgcn':
        import torch
        p = checked_plan()
        key = sys.argv[2]
        assert p['configs'][key]['model'] == 'STGCN'
        # Sparse graph reductions can differ between identical GPU forwards.
        # Keep the original counterfactual tolerance and make this probe repeatable.
        torch.use_deterministic_algorithms(True)
        print('STGCN probe using deterministic CUDA kernels', flush=True)
        run(p, OUT / p['plan_sha256'], key, smoke=True)
    else:
        raise SystemExit('use no arguments to launch the queue')
