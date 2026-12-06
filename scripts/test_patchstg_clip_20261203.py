"""Authorized test of the 14 PatchSTG clip-5 checkpoints (training plan 67b3e9d8), 2026-12-03.

Authority: user, 2026-12-03, "授权测试" (answer to: test the 14 new checkpoints?).

Two procedures, both reused unchanged by calling the original worker functions with this
plan, so the protocol is byte-identical to the results the new runs replace:

* main (12 entries: four datasets x seeds 32/42/52): scripts/test_seeds_20261106.py
  `worker`. The worker replays validation from best.pt and must reproduce the training-time
  33-cell table. It then builds the test context once, with the same run seed and so the
  same node split, and evaluates all test origins.
* horizons (3 entries: PatchSTG_H12/H24/H48, seed 32): scripts/eval_metrla_horizons.py
  `worker`. It uses the same validation replay gate and the paired-origin METR-LA test of
  plan cf13502e (paired_horizons 12/24/48), with lead curves for H48. As in cf13502e, H12 is
  the 12-step main checkpoint (METRLA_PatchSTG_seed32).
  That checkpoint is therefore evaluated under both protocols, like the old anchors.

Each (key, procedure) is opened once. Test numbers are never used to select checkpoints, tune,
change the recipe or rerun; they replace the old PatchSTG numbers whatever they show
(D-20261202-PATCHSTG-CLIP5). At most four concurrent workers; other users' processes untouched.

Modes: freeze | check | queue | worker --key K.
"""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'scripts'))  # eval_metrla_horizons imports its siblings by bare name
from scripts.run_metrla_hparams import digest, read, sha, write  # noqa: E402
from scripts import run_patchstg_clip_20261202 as clip  # noqa: E402
from scripts import test_seeds_20261106 as main_test  # noqa: E402
import eval_metrla_horizons as horizon_test  # noqa: E402

NAME = 'patchstg_clip5_test_20261203'
PLAN = ROOT / 'configs/paper' / NAME / 'plan.json'
OUT = Path('artifacts/evaluation') / NAME
MAX_CONCURRENT = 4
AUTHORITY = ('2026-12-03 user: "授权测试" (test each of the 14 PatchSTG clip-5 checkpoints once; results replace '
             'the old PatchSTG numbers; never used for selection, tuning or reruns).')
OLD_HORIZON_TEST = ROOT / 'configs/paper/metrla_horizons_test_20261128/plan.json'


def output(p):
    return ROOT / OUT / p['plan_sha256']


def checkpoint_state(cp, row, tp):
    import torch
    assert sha(cp) == row['checkpoint_sha256']
    state = torch.load(cp, map_location='cpu', weights_only=False)
    assert state['plan_sha256'] == tp['plan_sha256'] and state['epoch'] == row['best_epoch']
    assert state['seed'] == row['seed'] and state['config_sha256'] == row['sha256']
    assert all(torch.isfinite(v).all() for v in state['model_state'].values() if v.is_floating_point())
    return int(state['epoch'])


def freeze():
    assert not PLAN.exists(), 'plan already frozen'
    tp = clip.check()
    troot = clip.output(tp)
    complete, collected = read(troot / 'COMPLETE.json'), read(troot / 'validation_results.json')
    assert complete['passed'] and complete['runs'] == 14
    assert collected['plan_sha256'] == tp['plan_sha256'] and not collected['missing'] and not collected['flags']
    rows = collected['rows']
    assert sorted(rows) == sorted(tp['configs'])
    files = [clip.PLAN, troot / 'validation_results.json', troot / 'COMPLETE.json', troot / 'RELEASE_STAGE2.json',
             troot / 'GATE.json', Path(__file__).resolve(), Path(main_test.__file__), Path(horizon_test.__file__),
             ROOT / 'scripts/eval_release.py', ROOT / 'scripts/run_seeds_20261106.py',
             ROOT / 'scripts/run_metrla_horizons.py', OLD_HORIZON_TEST]
    entries = {}
    for key, row in rows.items():
        cp = ROOT / row['checkpoint']
        epoch = checkpoint_state(cp, row, tp)
        files += [cp, ROOT / row['report'], ROOT / row['path']]
        if row['pred_len'] == 12:  # main protocol, the same fields as test_seeds_20261106.freeze
            entries[key] = dict(row, epoch=epoch, procedure='main')
    for h in (12, 24, 48):  # paired-horizon protocol, the same fields as eval_metrla_horizons.freeze
        row = rows['METRLA_PatchSTG_seed32' if h == 12 else f'METRLA_PatchSTG_H{h}_seed32']
        cp = Path(row['checkpoint'])
        report_path, table_path = cp.with_name('run_report.json'), cp.with_name('development_validation_table.json')
        assert (ROOT / cp).with_name('COMPLETE').is_file() and str(report_path) == row['report']
        report, table = read(ROOT / report_path), read(ROOT / table_path)
        assert report['model'] == 'PatchSTG' and report['dataset'] == 'METRLA' and report['seed'] == 32
        assert report['config_sha256'] == row['sha256'] == sha(ROOT / row['path'])
        assert report['early_stopping_metric'] == 'validation 33-cell main/LifeAvg/MAE'
        selected = min(report['history'], key=lambda e: e['validation']['checkpoint_life_avg_mae'])
        assert selected['epoch'] == report['best_epoch'] == row['best_epoch']
        assert selected['validation']['checkpoint_life_avg_mae'] == table['main']['LifeAvg']['MAE']
        assert yaml_pred_len(ROOT / row['path']) == h
        files.append(ROOT / table_path)
        entries[f'PatchSTG_H{h}'] = dict(model='PatchSTG', horizon=h, config=row['path'], checkpoint=str(cp),
                                         epoch=checkpoint_state(ROOT / cp, row, tp), table=str(table_path),
                                         report=str(report_path), epochs_run=report['epochs_run'],
                                         training_skips=sum(e['train']['skipped'] for e in report['history']),
                                         guarded_steps=sum(len(e['train'].get('nonfinite_gradient_steps', []))
                                                           for e in report['history']),
                                         training_key=('METRLA_PatchSTG_seed32' if h == 12 else
                                                       f'METRLA_PatchSTG_H{h}_seed32'), procedure='horizons')
    assert len(entries) == 15
    old = read(OLD_HORIZON_TEST)
    p = dict(kind=NAME, test_authorized=True, authority=AUTHORITY, training_plan=str(clip.PLAN.relative_to(ROOT)),
             training_plan_sha256=tp['plan_sha256'], entries=entries, max_concurrent=MAX_CONCURRENT,
             procedures=dict(main='scripts/test_seeds_20261106.py worker (all test origins, 33 cells)',
                             horizons='scripts/eval_metrla_horizons.py worker (paired origins of plan '
                                      f"{old['plan_sha256'][:8]}, paired_horizons 12/24/48)"),
             replaces=dict(main='PatchSTG rows of seeds_overview_20261110b (study1/study2 + reused seed-32 tables)',
                           horizons=f"PatchSTG_H12/H24/H48 of metrla_horizons_test_20261128 {old['plan_sha256'][:8]}"),
             paired_origin_check='horizons results must reproduce origins_sha256, schedule_sha256 and input/target '
                                 'hashes of the old cf13502e PatchSTG result of the same horizon',
             gate='validation replay from best.pt must agree with the training-time table before test',
             files={str(f.resolve().relative_to(ROOT)) if f.is_absolute() else str(f): sha(ROOT / f)
                    for f in sorted(set(files))})
    p['plan_sha256'] = digest(p)
    write(PLAN, p)
    print(p['plan_sha256'], len(entries), 'evaluations')


def yaml_pred_len(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())['dataset']['pred_len']


def check():
    p = read(PLAN)
    assert digest(p) == p['plan_sha256'] and p['test_authorized']
    for f, h in p['files'].items():
        assert sha(ROOT / f) == h, f
    clip.check()
    return p


def worker(key):
    import torch
    torch.set_num_threads(4)
    os.chdir(ROOT)
    p = check()
    row = p['entries'][key]
    if row['procedure'] == 'main':
        with patch.object(main_test, 'check', lambda: p), patch.object(main_test, 'output', output):
            main_test.worker(key)
    else:
        files = {k: v for k, v in p['files'].items()}  # eval_metrla_horizons reads the checkpoint hash from here
        assert files[row['checkpoint']] == sha(row['checkpoint'])
        with patch.object(horizon_test, 'OUT', OUT):
            horizon_test.worker(dict(p, files=files), key)
        result = read(output(p) / 'results' / f'{key}.json')
        old_plan = read(OLD_HORIZON_TEST)
        old = read(ROOT / 'artifacts/evaluation/metrla_horizons_test_20261128' / old_plan['plan_sha256']
                   / 'results' / f'{key}.json')  # the replaced old PatchSTG result of the same horizon
        same = dict(origins=result['origins_sha256'] == old['origins_sha256'],
                    schedule=result['schedule_sha256'] == old['schedule_sha256'],
                    samples=result['samples'] == old['samples'],
                    inputs_targets=result['input_target_hashes'] == old['input_target_hashes'])
        write(output(p) / 'paired_check' / f'{key}.json', dict(reference=f'cf13502e {key}', **same))
        assert all(same.values()), same


def queue():
    p = check()
    root = output(p)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (root / 'queue_status.json').exists()
    order = sorted(p['entries'], key=lambda k: (p['entries'][k]['procedure'] != 'horizons', k))
    jobs = [dict(key=k, status='queued') for k in order]
    active, last = {}, 0.
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    while any(j['status'] in ('queued', 'running') for j in jobs):
        for k, (proc, log) in list(active.items()):
            code = proc.poll()
            if code is not None:
                done = root / (f'results/{k}.json' if p['entries'][k]['procedure'] == 'horizons' else f'{k}.json')
                j = next(j for j in jobs if j['key'] == k)
                j.update(status='complete' if code == 0 and done.exists() else 'failed', exit_code=code,
                         finished=time.strftime('%Y-%m-%d %H:%M:%S'))
                log.close()
                del active[k]
        pending = next((j for j in jobs if j['status'] == 'queued'), None)
        if pending and len(active) < MAX_CONCURRENT and time.monotonic() - last > 30 \
                and clip.extension.gpu_free_gib() > 12:
            k = pending['key']
            path = root / 'logs' / f'{k}.log'
            path.parent.mkdir(exist_ok=True)
            log = path.open('x')
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--key', k],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            pending.update(status='running', pid=proc.pid, started=time.strftime('%Y-%m-%d %H:%M:%S'), gpu='cuda:0',
                           log=str(path.relative_to(ROOT)))
            active[k] = proc, log
            last = time.monotonic()
        write(root / 'queue_status.json', dict(plan_sha256=p['plan_sha256'], queue_pid=os.getpid(), jobs=jobs,
                                               updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        time.sleep(15)
    failed = [j for j in jobs if j['status'] != 'complete']
    write(root / ('ATTENTION_REQUIRED.json' if failed else 'COMPLETE.json'),
          dict(passed=not failed, evaluations=len(jobs), failed=failed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'check', 'queue', 'worker'])
    parser.add_argument('--key')
    a = parser.parse_args()
    os.chdir(ROOT)
    if a.mode == 'worker':
        worker(a.key)
    elif a.mode == 'check':
        print(check()['plan_sha256'])
    else:
        globals()[a.mode]()
