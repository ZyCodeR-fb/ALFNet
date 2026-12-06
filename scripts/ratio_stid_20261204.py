"""2026-12-04: STID in the METR-LA unseen-node ratio scan (Section 4.7, Figure 7, Table A8).

Why. PatchSTG is removed from the comparison methods (user, 2026-12-04: "导师决定把PatchSTG从论文的对比算法里
删除掉 ... 相关实验图和数据也需要更新"). The one-per-group rule of scripts/paired_interventions_20261203.py,
applied to the remaining backbone methods, picks STID (scripts/paired_interventions_nopatchstg_20261204.py).
The ratio scan compares ALFNet with these representatives, so STID replaces PatchSTG here. The other four
methods are unchanged.

Design. The design of scripts/run_ratio_20261112.py, with STID as the only model:
  * Pools 30, 70 and 90 are trained inside the pool's manifest context (run_ratio_20261112.manifest_context).
    The pools and manifests come from the frozen ratio plan, with seed 32.
  * Config: the config of STID's final METR-LA seed-32 run (same SHA256, no retuning), trained by
    run_seeds_20261106.train_seed, the path of the three-seed study that trained STID seeds 42 and 52
    (non-finite-gradient step guard included).
  * Pool 50 is not retrained. It reuses STID's seed-32 run of the three-seed study: its validation and test
    tables as stored in plan seeds_20261106 (reuse METRLA_STID_seed32), the checkpoint used by Tables 1-2.
  * Selection is by validation 33-cell main/LifeAvg/MAE, strict, earlier epoch on ties.
Code. Commit 06b3b51 (2026-12-01) changed four files of the training path (args.py, v4_lifecycle_loader.py,
v4_runner.py, family_utils.py). For pred_len 12 without paired_horizons the window rule is unchanged, and the
family_utils change touches PatchSTG only, so the STID training path is the one of the three-seed study.
Old plans (ratio_20261112, ratio_test_20261113, seeds_20261106) are read by digest only, as in
scripts/ratio_patchstg_clip_20261203.py, because their own check() hashes code that 06b3b51 changed.
Test. After every run is collected, a separate test plan is frozen (`test-freeze`). Each checkpoint is tested
once by test_ratio_20261113.worker, unchanged, with this plan: validation replay first, then the T half of the
pool. `test-collect` merges these tables with the frozen ratio test tables of ALFNet, MoGERNN, Merlin and STBP.
Every model of a pool must be scored on identical cells. Test numbers are never used for selection or reruns.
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
from scripts import run_seeds_20261106 as seeds1  # noqa: E402
from scripts import run_extension_20261103 as extension  # noqa: E402
from scripts import paired_interventions_20261113 as interventions  # noqa: E402
from scripts.ratio_patchstg_clip_20261203 import frozen  # noqa: E402

NAME = 'ratio_stid_20261204'
TEST_NAME = 'ratio_stid_test_20261204'
PLAN = ROOT / 'configs/paper' / NAME / 'plan.json'
TEST_PLAN = ROOT / 'configs/paper' / TEST_NAME / 'plan.json'
MODEL, DATASET, SEED = 'STID', ratio.DATASET, ratio.SEED
KEEP = ('ALFNet', 'MoGERNN', 'Merlin', 'STBP')  # unchanged representatives, tables taken from ratio_test_20261113
MAX_CONCURRENT = 3
AUTHORITY = ('2026-12-04 user: remove PatchSTG from the comparison methods and update the related experiments and '
             'figures; STID is the backbone representative under the unchanged one-per-group rule; train the three '
             'ratio pools and test each checkpoint once; test numbers are never used for selection or reruns.')


def seeds1_plan():
    p = read(seeds1.PLAN)
    assert digest(p) == p['plan_sha256']
    return p


def output(p):
    return ROOT / 'artifacts/experiments' / NAME / p['plan_sha256']


def test_output(p):
    return ROOT / 'artifacts/evaluation' / TEST_NAME / p['plan_sha256']


def freeze():
    assert not PLAN.exists(), 'plan already frozen'
    rp, sp = frozen(ratio), seeds1_plan()
    main = sp['reuse'][f'{DATASET}_{MODEL}_seed32']
    assert sha(ROOT / main['config']) == main['config_sha256'] and sha(ROOT / main['checkpoint']) == main['checkpoint_sha256']
    final = interventions.final_seed32()[(DATASET, MODEL)]  # the checkpoint of Tables 1-2 and the interventions
    assert final['checkpoint_sha256'] == main['checkpoint_sha256'] and final['config_sha256'] == main['config_sha256']
    configs = {f'{DATASET}_{MODEL}_u{n}': dict(path=main['config'], sha256=main['config_sha256'], dataset=DATASET,
                                                 model=MODEL, seed=SEED, unseen_count=n, kind='baseline', label=MODEL,
                                                 conditional=False, lr_recovery=False, condition=None)
               for n in ratio.POOLS}
    reuse = {f'{DATASET}_{MODEL}_u{ratio.BASE}': dict(
        dataset=DATASET, model=MODEL, seed=SEED, unseen_count=ratio.BASE, config=main['config'],
        config_sha256=main['config_sha256'], checkpoint=main['checkpoint'], checkpoint_sha256=main['checkpoint_sha256'],
        epoch=main['epoch'], validation_table=main['validation_table'], test_table=main['test_table'],
        source_plan=dict(seeds_20261106=sp['plan_sha256']))}
    files = [Path(__file__).resolve(), ratio.PLAN, seeds1.PLAN, Path(ratio.__file__), Path(ratio_test.__file__),
             Path(seeds1.__file__), ROOT / 'configs/paper/ratio_test_20261113/plan.json', ROOT / main['config'],
             ROOT / 'scripts/train_v4.py', ROOT / 'experiments/v4_runner.py', ROOT / 'data_provider/v4_lifecycle_loader.py',
             ROOT / 'args.py', ROOT / 'model/comparison_model/family_utils.py']
    for n in ratio.POOLS:
        info = rp['pools'][str(n)]
        files += [ROOT / info['manifest'], ROOT / read(ROOT / info['manifest'])['unseen']['path']]
    p = dict(kind=NAME, status='authorized_training_validation_only', test_authorized=False, authority=AUTHORITY,
             dataset=DATASET, seed=SEED, models=[MODEL], pools=rp['pools'], ratio_plan=rp['plan_sha256'],
             training_recipe='run_seeds_20261106.train_seed (three-seed study path, non-finite-gradient guard)',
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
    return p


def train(p, key, root, smoke=False):
    with ratio.manifest_context(p['configs'][key]['unseen_count']):
        return seeds1.train_seed(p, key, root, smoke=smoke)


def preflight(p, root):
    import torch
    reports = {}
    for key, row in p['configs'].items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        context = ratio.verify_context(p, row['unseen_count'])
        report = train(p, key, None, smoke=True)
        reports[key] = dict(context=context, passed=bool(report['history']),
                            smoke_validation_mae=report['history'][0]['validation']['mae'],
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
    report = train(p, key, root / 'runs' / key)  # one directory per pool: same dataset, model, config and seed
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
                and extension.gpu_free_gib() > gib:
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
    torch.cuda.empty_cache()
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
                         nonfinite_gradient_steps=guard, context=read(done)['context'])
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
                                           sources=dict(kept=old_p['plan_sha256'], stid=p['plan_sha256'],
                                                        stid_u50=p['reuse'])))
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
