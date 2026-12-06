"""2026-12-03: PatchSTG (clip-5 recipe) in the METR-LA unseen-node ratio scan (Section 4.7, Figure 8, Table A8).

Why. The ratio scan compares ALFNet with the representative of each comparison group. Under the
one-per-group rule of scripts/paired_interventions_20261203.py, the representative of the
spatio-temporal backbone group is now PatchSTG instead of STGCN. STGCN had been picked by validation
LifeAvg MAE on METR-LA. This script adds PatchSTG to the scan. The other four methods are unchanged.

Design. It is the design of scripts/run_ratio_20261112.py with one change: PatchSTG is trained with the
clip-5 recipe of scripts/run_patchstg_clip_20261202.py. That recipe is the config of the final METR-LA
seed-32 clip run and `train_key`, i.e. clip_grad_norm_ 5 before every step and the non-finite guard.
  * Pools 30, 70 and 90 are trained inside the pool's manifest context (run_ratio_20261112.manifest_context).
    The pools and manifests come from the frozen ratio plan, with seed 32.
  * Pool 50 is not retrained. It reuses the clip-5 seed-32 main run: its validation table, and its test
    table from test plan 52414cb9.
  * Selection is by validation 33-cell main/LifeAvg/MAE, strict, earlier epoch on ties.
Test. After every run is collected, a separate test plan is frozen (`test-freeze`). Each checkpoint is then
tested once by test_ratio_20261113.worker, run unchanged with this plan. That worker first replays
validation, then builds the T half of the pool. `test-collect` merges these tables with the frozen ratio
test tables of ALFNet, MoGERNN, Merlin and STBP. The STGCN tables stay in their own plan and are not shown.
Every model of a pool must be scored on identical cells.
Old plans. ratio_20261112 and ratio_test_20261113 are read through `frozen`: plan digest, pool manifests and
unseen pools, not their code hashes. Commit 06b3b51 (2026-12-01) changed seven of the files they hashed (for
example the pred_len argument of PatchSTG), so their own check() no longer passes. The code run here is the
one frozen by clip plan 67b3e9d8 (clip.check()); from the old plans only pools, manifests and stored tables
are taken.
Authority: user, 2026-12-03 ("其余涉及到的实验也需要修改数值和绘制的图 ... 每类里面根据模型的总体表现只选一个即可").
Modes: freeze | check | queue | worker --key K | collect | test-freeze | test-queue | test-worker --key K | test-collect.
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
from scripts.run_metrla_hparams import digest, read, sha, write  # noqa: E402
from scripts import run_ratio_20261112 as ratio  # noqa: E402
from scripts import test_ratio_20261113 as ratio_test  # noqa: E402
from scripts import run_patchstg_clip_20261202 as clip  # noqa: E402
from scripts import test_patchstg_clip_20261203 as clip_test  # noqa: E402

NAME = 'ratio_patchstg_clip5_20261203'
TEST_NAME = 'ratio_patchstg_clip5_test_20261203'
PLAN = ROOT / 'configs/paper' / NAME / 'plan.json'
TEST_PLAN = ROOT / 'configs/paper' / TEST_NAME / 'plan.json'
MODEL, DATASET, SEED = 'PatchSTG', ratio.DATASET, ratio.SEED
KEEP = ('ALFNet', 'MoGERNN', 'Merlin', 'STBP')  # unchanged representatives, tables taken from ratio_test_20261113
MAX_CONCURRENT = 3
AUTHORITY = ('2026-12-03 user: replace the representative of the backbone group by one method chosen on overall '
             'validation performance (PatchSTG) and update every affected experiment and figure; train the three '
             'ratio pools and test each checkpoint once; test numbers are never used for selection or reruns.')


def frozen(module):
    """An earlier plan, by digest; its pool manifests and unseen pools must still be the frozen bytes."""
    p = read(module.PLAN)
    assert digest(p) == p['plan_sha256']
    if module is ratio_test:  # its pools are the ratio plan's; the manifests are checked against that plan
        assert p['training_plan_sha256'] == frozen(ratio)['plan_sha256'] and p['pools'] == read(ratio.PLAN)['pools']
        return p
    for info in p['pools'].values():
        manifest = info['manifest']
        for f in (manifest, read(ROOT / manifest)['unseen']['path']):
            assert sha(ROOT / f) == p['files'][f], f
    return p


def output(p):
    return ROOT / 'artifacts/experiments' / NAME / p['plan_sha256']


def test_output(p):
    return ROOT / 'artifacts/evaluation' / TEST_NAME / p['plan_sha256']


def freeze():
    assert not PLAN.exists(), 'plan already frozen'
    rp, cp, ct = frozen(ratio), clip.check(), clip_test.check()
    main = cp['configs'][f'{DATASET}_PatchSTG_seed32']
    row = read(clip.output(cp) / 'validation_results.json')['rows'][f'{DATASET}_PatchSTG_seed32']
    test = read(clip_test.output(ct) / f'{DATASET}_PatchSTG_seed32.json')
    assert test['passed'] and test['checkpoint_sha256'] == row['checkpoint_sha256'] == ct['entries'][
        f'{DATASET}_PatchSTG_seed32']['checkpoint_sha256']
    configs = {f'{DATASET}_{MODEL}_u{n}': dict(path=main['path'], sha256=main['sha256'], dataset=DATASET, model=MODEL,
                                                 seed=SEED, unseen_count=n, kind='baseline', label=MODEL,
                                                 study_context=None, pred_len=12) for n in ratio.POOLS}
    reuse = {f'{DATASET}_{MODEL}_u{ratio.BASE}': dict(
        dataset=DATASET, model=MODEL, seed=SEED, unseen_count=ratio.BASE, config=row['path'],
        config_sha256=row['sha256'], checkpoint=row['checkpoint'], checkpoint_sha256=row['checkpoint_sha256'],
        epoch=row['best_epoch'], validation_table=row['table'], test_table=test['table'],
        source_plans=dict(training=cp['plan_sha256'], test=ct['plan_sha256']))}
    files = [Path(__file__).resolve(), ratio.PLAN, clip.PLAN, clip_test.PLAN, Path(ratio.__file__),
             Path(ratio_test.__file__), ROOT / 'configs/paper/ratio_test_20261113/plan.json', ROOT / main['path']]
    for n in ratio.POOLS:
        info = rp['pools'][str(n)]
        files += [ROOT / info['manifest'], ROOT / read(ROOT / info['manifest'])['unseen']['path']]
    p = dict(kind=NAME, status='authorized_training_validation_only', test_authorized=False, authority=AUTHORITY,
             dataset=DATASET, seed=SEED, models=[MODEL], pools=rp['pools'], ratio_plan=rp['plan_sha256'],
             training_recipe=f"clip-5 plan {cp['plan_sha256'][:8]}: clip_grad_norm_ 5, constant lr .002, guard",
             configs=configs, reuse=reuse, max_concurrent=MAX_CONCURRENT,
             selection='validation 33-cell main/LifeAvg/MAE, strict, earlier epoch on ties',
             files={str(f.resolve().relative_to(ROOT)): sha(f) for f in sorted(set(files))})
    p['plan_sha256'] = digest(p)
    write(PLAN, p)
    print(p['plan_sha256'], len(configs), 'runs')


def check():
    p = read(PLAN)
    assert digest(p) == p['plan_sha256'] and not p['test_authorized']
    for f, h in p['files'].items():
        assert sha(ROOT / f) == h, f
    assert frozen(ratio)['plan_sha256'] == p['ratio_plan']
    clip.check()
    return p


def train(p, key, root, smoke=False):
    n = p['configs'][key]['unseen_count']
    with ratio.manifest_context(n):
        return clip.train_key(p, key, root, smoke=smoke)


def preflight(p, root):
    import torch
    reports = {}
    for key, row in p['configs'].items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        context = ratio.verify_context(p, row['unseen_count'])
        report, stats = train(p, key, root, smoke=True)
        reports[key] = dict(context=context, steps=stats['steps'], clipped_steps=stats['clipped'],
                            passed=stats['steps'] > 0 and stats['steps'] == report['history'][0]['train']['batches'],
                            peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3)
        print('PREFLIGHT', key, reports[key], flush=True)
    write(root / 'PREFLIGHT_COMPLETE.json', dict(plan_sha256=p['plan_sha256'], test_accessed=False,
                                                passed=all(r['passed'] for r in reports.values()), reports=reports))


def worker(key):
    import torch
    torch.set_num_threads(4)
    p = check()
    root = output(p)
    assert read(root / 'PREFLIGHT_COMPLETE.json')['passed'] and not (root / f'{key}_complete.json').exists()
    context = ratio.verify_context(p, p['configs'][key]['unseen_count'])
    report, _ = train(p, key, root)
    write(root / f'{key}_complete.json', dict(passed=True, plan_sha256=p['plan_sha256'], pid=os.getpid(),
                                              context=context,
                                              report_path=str(Path(report['run_directory']) / 'run_report.json')))


def run_queue(keys, launch_args, done, root, status_name, gib):
    lock = (root / f'{status_name}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    jobs = [dict(key=k, status='queued') for k in keys]
    active, last = {}, 0.
    while any(j['status'] in ('queued', 'running') for j in jobs):
        for k, (proc, log) in list(active.items()):
            code = proc.poll()
            if code is not None:
                j = next(j for j in jobs if j['key'] == k)
                j.update(status='complete' if code == 0 and done(k).exists() else 'failed', exit_code=code,
                         finished=time.strftime('%Y-%m-%d %H:%M:%S'))
                log.close()
                del active[k]
        pending = next((j for j in jobs if j['status'] == 'queued'), None)
        if pending and len(active) < MAX_CONCURRENT and time.monotonic() - last > 30 \
                and clip.extension.gpu_free_gib() > gib:
            k = pending['key']
            path = root / 'logs' / f'{k}.log'
            path.parent.mkdir(parents=True, exist_ok=True)
            log = path.open('a')
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), *launch_args, '--key', k],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            pending.update(status='running', pid=proc.pid, started=time.strftime('%Y-%m-%d %H:%M:%S'),
                           log=str(path.relative_to(ROOT)))
            active[k] = proc, log
            last = time.monotonic()
        write(root / f'{status_name}.json', dict(queue_pid=os.getpid(), jobs=jobs,
                                                 updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        time.sleep(15)
    return all(j['status'] == 'complete' for j in jobs)


def queue():
    import torch
    torch.set_num_threads(4)
    p = check()
    root = output(p)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / 'PREFLIGHT_COMPLETE.json').exists():
        preflight(p, root)
    if not read(root / 'PREFLIGHT_COMPLETE.json')['passed']:
        raise SystemExit('preflight failed; nothing trained')
    ok = run_queue(list(p['configs']), ['worker'], lambda k: root / f'{k}_complete.json', root, 'queue_status', 8.)
    collect()
    if not ok:
        write(root / 'ATTENTION_REQUIRED.json', dict(test_accessed=False))


def collect():
    p = check()
    root = output(p)
    rows, missing, flags = {}, [], []
    for key, e in p['configs'].items():
        done = root / f'{key}_complete.json'
        if not done.exists():
            missing.append(key)
            continue
        report_path = Path(read(done)['report_path'])
        r = read(report_path)
        assert r['plan_sha256'] == p['plan_sha256'] and r['config_sha256'] == e['sha256'] and r['seed'] == e['seed']
        assert min((h['validation']['checkpoint_life_avg_mae'], h['epoch']) for h in r['history'])[1] == r['best_epoch']
        train_rows = [h['train'] for h in r['history']]
        skipped = sum(t['skipped'] for t in train_rows)
        guard = [g for t in train_rows for g in t.get('nonfinite_gradient_steps', [])]
        if skipped > 0.01 * sum(t['batches'] + t['skipped'] for t in train_rows):
            flags.append(dict(key=key, train_skipped=skipped))
        best = report_path.with_name('best.pt')
        rows[key] = dict(e, report=str(report_path.relative_to(ROOT)), checkpoint=str(best.relative_to(ROOT)),
                         checkpoint_sha256=sha(best), best_epoch=r['best_epoch'], epochs_run=r['epochs_run'],
                         table=r['development_validation_table'], train_skipped=skipped,
                         nonfinite_gradient_steps=guard, context=read(done)['context'],
                         train_loss_first=train_rows[0]['optimize'], train_loss_min=min(t['optimize'] for t in train_rows),
                         clipped_step_fraction=sum(t['grad_clip']['clipped_steps'] for t in train_rows)
                         / max(sum(t['grad_clip']['steps'] for t in train_rows), 1))
    write(root / 'validation_results.json', dict(plan_sha256=p['plan_sha256'], split='validation', rows=rows,
                                                 reuse=p['reuse'], missing=missing, flags=flags, test_accessed=False))
    write(root / 'COMPLETE.json', dict(passed=not missing and not flags, runs=len(rows), missing=missing,
                                       flags=flags, test_accessed=False))
    print('collected', {k: (r['best_epoch'], round(r['table']['main']['LifeAvg']['MAE'], 4)) for k, r in rows.items()},
          'missing', missing, 'flags', flags)


def test_freeze():
    import torch
    assert not TEST_PLAN.exists()
    tp = check()
    root = output(tp)
    complete, collected = read(root / 'COMPLETE.json'), read(root / 'validation_results.json')
    assert complete['passed'] and not collected['missing'] and not collected['flags']
    entries, files = {}, [PLAN, root / 'validation_results.json', root / 'COMPLETE.json', Path(__file__).resolve()]
    for key, row in collected['rows'].items():
        cp = ROOT / row['checkpoint']
        assert sha(cp) == row['checkpoint_sha256']
        state = torch.load(cp, map_location='cpu', weights_only=False)
        assert state['plan_sha256'] == tp['plan_sha256'] and state['epoch'] == row['best_epoch'] and state['seed'] == SEED
        assert all(torch.isfinite(v).all() for v in state['model_state'].values() if v.is_floating_point())
        entries[key] = dict(row, epoch=int(state['epoch']))
        files += [cp, ROOT / row['report']]
    old = frozen(ratio_test)
    kept = ratio_test.output(old) / 'test_results.json'
    assert read(kept)['plan_sha256'] == old['plan_sha256']
    files.append(kept)
    p = dict(kind=TEST_NAME, test_authorized=True, authority=AUTHORITY, training_plan=str(PLAN.relative_to(ROOT)),
             training_plan_sha256=tp['plan_sha256'], entries=entries, reuse=tp['reuse'], pools=tp['pools'],
             old_ratio_test_plan=old['plan_sha256'], kept_models=list(KEEP), max_concurrent=MAX_CONCURRENT,
             procedure='scripts/test_ratio_20261113.py worker, unchanged, with this plan',
             files={str(Path(f).resolve().relative_to(ROOT)): sha(f) for f in sorted(set(files))})
    p['plan_sha256'] = digest(p)
    write(TEST_PLAN, p)
    print(p['plan_sha256'], len(entries), 'tests')


def test_check():
    p = read(TEST_PLAN)
    assert digest(p) == p['plan_sha256'] and p['test_authorized']
    for f, h in p['files'].items():
        assert sha(ROOT / f) == h, f
    assert check()['plan_sha256'] == p['training_plan_sha256'] and frozen(ratio_test)['plan_sha256'] == p['old_ratio_test_plan']
    return p


def test_worker(key):
    p = test_check()
    with patch.object(ratio_test, 'check', lambda: p), patch.object(ratio_test, 'output', test_output):
        ratio_test.worker(key)


def test_queue():
    p = test_check()
    root = test_output(p)
    root.mkdir(parents=True, exist_ok=True)
    ok = run_queue(list(p['entries']), ['test-worker'], lambda k: root / f'{k}.json', root, 'queue_status', 12.)
    if not ok:
        write(root / 'ATTENTION_REQUIRED.json', dict(test_accessed=True))
        raise SystemExit('a test failed')
    write(root / 'COMPLETE.json', dict(passed=True, evaluations=len(p['entries'])))
    test_collect()


def test_collect():
    p = test_check()
    root = test_output(p)
    assert read(root / 'COMPLETE.json')['passed']
    old_p = frozen(ratio_test)
    old = read(ratio_test.output(old_p) / 'test_results.json')
    tables = {n: {m: t for m, t in by.items() if m in KEEP} for n, by in old['tables'].items()}
    for key, e in p['entries'].items():
        r = read(root / f'{key}.json')
        assert r['passed'] and r['plan_sha256'] == p['plan_sha256'] and r['checkpoint_sha256'] == e['checkpoint_sha256']
        assert read(root / 'validation' / f'{key}.json')['passed']
        tables[str(e['unseen_count'])][MODEL] = r['table']
    for e in p['reuse'].values():
        tables[str(e['unseen_count'])][MODEL] = e['test_table']
    for n, by in tables.items():  # every model of one pool must be scored on identical cells
        assert sorted(by) == sorted(KEEP + (MODEL,)), n
        ts = list(by.values())
        for t in ts[1:]:
            assert all(t[g][c][f] == ts[0][g][c][f] for g in ('main', 'phase') for c in t[g]
                       for f in t[g][c] if f.endswith('_count')), n
    write(root / 'test_results.json', dict(plan_sha256=p['plan_sha256'], split='test', seed=SEED, tables=tables,
                                           sources=dict(kept=old_p['plan_sha256'], patchstg=p['plan_sha256'],
                                                        patchstg_u50=p['reuse'])))
    for n in sorted(tables, key=int):
        print(n, {m: round(t['main']['LifeAvg']['MAE'], 3) for m, t in tables[n].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'check', 'queue', 'worker', 'collect', 'test-freeze', 'test-queue',
                                         'test-worker', 'test-collect'])
    parser.add_argument('--key')
    a = parser.parse_args()
    os.chdir(ROOT)
    {'worker': lambda: worker(a.key), 'test-worker': lambda: test_worker(a.key), 'check': lambda: print(check()['plan_sha256']),
     'test-freeze': test_freeze, 'test-queue': test_queue, 'test-collect': test_collect}.get(
        a.mode, lambda: globals()[a.mode]())()
