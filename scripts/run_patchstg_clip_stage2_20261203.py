"""Stage 2 of the PatchSTG clip-5 retrain (plan 67b3e9d8): the 13 runs held by the gate.

Train/validation only. The stage-1 driver (scripts/run_patchstg_clip_20261202.py) and its
frozen plan stay unchanged: this file only adds the user's release decision and a queue.

Why a second driver. The stage-1 gate (training loss <= 0.85 x epoch 0 within five epochs)
failed at 0.885 on 2026-12-02 10:33, so stage 1 held the other 13 runs, as fixed in the
plan ("no stage-2 run; new user decision required"). The gate run itself kept training:
best epoch 24 of 35, validation 33-cell LifeAvg MAE 5.207 (failed old run 6.055, unclipped
seeds 42/52 4.972/5.100). The stage-1 file is hashed into the frozen plan, so it is not
edited and GATE.json is not rewritten.

User decision 2026-12-03 (verbatim in AUTHORITY): compare ALFNet with the new run first; if
ALFNet loses most cells, the rest is not needed; if ALFNet is still best, release the 13
runs with the original settings. `release` recomputes that comparison on the validation
split only (ALFNet seed 32 from the frozen three-seed overview, PatchSTG seed 32 from the
new run's development table; no test split is read), asserts the stated condition and
writes RELEASE_STAGE2.json. Workers refuse to start without it.

Recipe: identical to stage 1. Same plan, configs, preflight, `train_key` (clip 5 before each
step, constant lr .002, non-finite guard), output layout and completion files, so the
stage-1 `collect` gathers all 14 runs. At most four concurrent workers on cuda:0; a launch
needs the same free-memory margin as stage 1. Processes of other users are never touched.

Modes: release | dryrun | queue | worker --key K.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_patchstg_clip_20261202 as s1  # noqa: E402
from scripts.run_metrla_hparams import read, sha, write  # noqa: E402

AUTHORITY = ('2026-12-03 user: "我需要先确定一下我们的模型是否优于刚才跑的结果，胜多少格子，要是大部分都输了，'
             '剩余的也不需要跑了。若是还是最优，则按原设置放开13次"')
OVERVIEW = ROOT / 'paper/latex_neurips_20261020/results_seeds2_20261110/seeds_overview_20261110b.json'
EXCLUDED_FROM_RANK = ('GinAR (lr .006, paper, reference)',)
RELEASE = 'RELEASE_STAGE2.json'
STATUS = 'stage2_queue_status.json'


def flat(table):
    return {f'{g}/{k}': m[k] for part in ('main', 'phase') for g, m in table[part].items()
            for k in ('MAE', 'RMSE', 'MAPE') if k in m}


def comparison(root):
    """Validation-only, seed 32: ALFNet against the new clip-5 PatchSTG run, cell by cell."""
    gate_done = read(root / f'{s1.GATE_KEY}_complete.json')
    report = read((ROOT / gate_done['report_path']).resolve())
    p = s1.check()
    assert report['plan_sha256'] == p['plan_sha256'] and report['seed'] == 32
    new = flat(report['development_validation_table'])
    assert report['development_validation_table']['split'] == 'validation'
    overview = read(OVERVIEW)
    val = overview['summary']['validation']['METRLA']
    cells = list(val['ALFNet'])
    assert len(cells) == 33 and set(cells) == set(new)
    rows = {}
    for c in cells:
        a = val['ALFNet'][c]['values']['32']
        rows[c] = dict(alfnet=a, patchstg_clip5=new[c], patchstg_old=val['PatchSTG'][c]['values']['32'],
                       gap_pct=(new[c] - a) / a * 100)
    wins = sum(r['alfnet'] < r['patchstg_clip5'] for r in rows.values())
    models = [m for m in val if m not in EXCLUDED_FROM_RANK]
    first = 0
    for c in cells:
        scores = {m: (new[c] if m == 'PatchSTG' else val[m][c]['values'].get('32')) for m in models}
        scores = {m: v for m, v in scores.items() if v is not None}
        first += min(scores, key=scores.get) == 'ALFNet'
    return dict(split='validation', seed=32, dataset='METRLA', cells=len(cells), alfnet_wins=wins,
                alfnet_lifeavg_mae=rows['LifeAvg/MAE']['alfnet'],
                patchstg_clip5_lifeavg_mae=rows['LifeAvg/MAE']['patchstg_clip5'],
                min_gap=min((r['gap_pct'], c) for c, r in rows.items()),
                alfnet_first_among_methods=dict(first=first, methods=len(models), note='PatchSTG seed 32 replaced '
                                                'by the clip-5 run; other methods from the overview'),
                overview=str(OVERVIEW.relative_to(ROOT)), overview_sha256=sha(OVERVIEW),
                gate_run_report=str((ROOT / gate_done['report_path']).resolve().relative_to(ROOT)),
                rows=rows, test_accessed=False)


def stage2_keys(p):
    keys = [k for k in p['configs'] if k != s1.GATE_KEY]
    return sorted(keys, key=lambda k: (s1.ORDER.index(p['configs'][k]['dataset']),
                                       -p['configs'][k]['pred_len'], p['configs'][k]['seed']))


def release():
    p = s1.check()
    root = s1.output(p)
    assert not (root / RELEASE).exists(), 'already released'
    gate = read(root / 'GATE.json')
    assert gate['passed'] is False and read(root / 'PREFLIGHT_COMPLETE.json')['passed']
    status = read(root / 'queue_status.json')
    held = sorted(j['key'] for j in status['jobs'] if j['status'] == 'held_gate_failed')
    assert held == sorted(stage2_keys(p)) and len(held) == 13, held
    assert not any((root / f'{k}_complete.json').exists() or (root / 'runs' / k).exists() for k in held)
    cmp_ = comparison(root)
    # the user's condition: ALFNet still best against the new run (majority of the 33 cells and LifeAvg MAE)
    condition = cmp_['alfnet_wins'] > cmp_['cells'] // 2 and cmp_['alfnet_lifeavg_mae'] < cmp_['patchstg_clip5_lifeavg_mae']
    assert condition, 'ALFNet is not better on validation; no release (see the user decision)'
    write(root / RELEASE, dict(plan_sha256=p['plan_sha256'], authority=AUTHORITY, released=held,
                               decided=time.strftime('%Y-%m-%d %H:%M:%S'), stage1_gate=gate,
                               condition='ALFNet better than PatchSTG clip-5 seed 32 in > 16 of 33 validation cells '
                                         'and in validation LifeAvg MAE',
                               condition_met=condition, comparison=cmp_,
                               recipe='unchanged: stage-1 plan, configs and train_key',
                               stage1_driver_sha256=sha(Path(s1.__file__)), stage2_driver_sha256=sha(Path(__file__)),
                               test_accessed=False))
    print('released', len(held), 'ALFNet wins', cmp_['alfnet_wins'], '/', cmp_['cells'])


def released(p, root):
    r = read(root / RELEASE)
    assert r['plan_sha256'] == p['plan_sha256'] and r['condition_met'] is True
    return r


def worker(key):
    import torch
    torch.set_num_threads(4)
    p = s1.check()
    root = s1.output(p)
    assert read(root / 'PREFLIGHT_COMPLETE.json')['passed']
    assert key in released(p, root)['released']
    assert not (root / f'{key}_complete.json').exists()
    report, _ = s1.train_key(p, key, root)
    write(root / f'{key}_complete.json', dict(passed=True, plan_sha256=p['plan_sha256'], pid=os.getpid(),
                                              stage=2, report_path=str(Path(report['run_directory']) / 'run_report.json'),
                                              best_epoch=report['best_epoch'], epochs_run=report['epochs_run']))


def dryrun():
    p = s1.check()
    root = s1.output(p)
    r = released(p, root)
    pre = read(root / 'PREFLIGHT_COMPLETE.json')
    keys = stage2_keys(p)
    assert keys == sorted(r['released'], key=keys.index) and len(keys) == 13
    for k in keys:
        peak = pre['reports'][p['configs'][k]['path']]['peak_reserved_gib']
        print(k, p['configs'][k]['path'], 'need', max(8., peak * 1.5 + 4.), 'GiB')
    print('free GiB', s1.extension.gpu_free_gib(), 'max concurrent', s1.MAX_CONCURRENT)


def queue():
    p = s1.check()
    root = s1.output(p)
    r = released(p, root)
    locks = [(root / name).open('a') for name in ('queue.lock', 'stage2_queue.lock')]
    for lock in locks:  # the stage-1 queue must not be running at the same time
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    script = str(Path(__file__).resolve())
    pre = read(root / 'PREFLIGHT_COMPLETE.json')
    assert pre['passed']
    peaks = {k: pre['reports'][row['path']]['peak_reserved_gib'] for k, row in p['configs'].items()}
    status_path = root / STATUS
    jobs = read(status_path)['jobs'] if status_path.exists() else \
        [dict(key=k, status='queued') for k in stage2_keys(p) if k in r['released']]
    for j in jobs:  # a restarted queue re-queues jobs that never produced a result (the run resumes from last.pt)
        if j['status'] in ('running', 'interrupted') and not (root / f"{j['key']}_complete.json").exists():
            j['status'] = 'queued'
    active, last = {}, 0.
    while any(j['status'] in ('queued', 'running') for j in jobs):
        for key, (proc, log) in list(active.items()):
            code = proc.poll()
            if code is not None:
                j = next(j for j in jobs if j['key'] == key)
                j.update(status='complete' if code == 0 and (root / f'{key}_complete.json').exists() else 'failed',
                         exit_code=code, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
                log.close()
                del active[key]
        pending = next((j for j in jobs if j['status'] == 'queued'), None)
        if pending and len(active) < s1.MAX_CONCURRENT and time.monotonic() - last > 60:
            need = max(8., peaks[pending['key']] * 1.5 + 4.)
            free = s1.extension.gpu_free_gib()
            if free > need:
                key = pending['key']
                path = root / 'logs' / f'{key}.log'
                path.parent.mkdir(exist_ok=True)
                log = path.open('a')
                proc = subprocess.Popen([sys.executable, '-u', script, 'worker', '--key', key],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                pending.update(status='running', pid=proc.pid, started=time.strftime('%Y-%m-%d %H:%M:%S'),
                               gpu='cuda:0', free_gib_at_launch=free, required_gib=need,
                               resumed=(root / 'runs' / key).exists(), log=str(path.relative_to(ROOT)),
                               command=f'{sys.executable} -u scripts/run_patchstg_clip_stage2_20261203.py '
                                       f'worker --key {key}')
                active[key] = proc, log
                last = time.monotonic()
        write(status_path, dict(plan_sha256=p['plan_sha256'], queue_pid=os.getpid(), jobs=jobs,
                                updated=time.strftime('%Y-%m-%d %H:%M:%S'), max_concurrent=s1.MAX_CONCURRENT,
                                test_accessed=False))
        time.sleep(20)
    if not all(j['status'] == 'complete' for j in jobs):
        write(root / 'ATTENTION_REQUIRED_STAGE2.json', dict(jobs=[j for j in jobs if j['status'] != 'complete'],
                                                            test_accessed=False))
    s1.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['release', 'dryrun', 'queue', 'worker'])
    parser.add_argument('--key')
    a = parser.parse_args()
    os.chdir(ROOT)
    if a.mode == 'worker':
        worker(a.key)
    else:
        globals()[a.mode]()
