"""PatchSTG retrain with the released gradient clipping (2026-12-02). Train/validation only.

Why. The METR-LA PatchSTG seed-32 run (artifacts/models/main/METRLA/PatchSTG/seed32) did
not train: training loss 5.83, 5.44, then about 5.9 from epoch 2 on; best epoch 0; early
stop at epoch 10; validation 33-cell LifeAvg MAE 6.055 against 4.972/5.100 for seeds
42/52 under the byte-identical config. The released PatchSTG code clips the gradient
norm at 5 before every optimiser step (references/PatchSTG/main.py:125). The project
kept the released clipping for GinAR, STID, Merlin, STONE, MCPST and MetaDG, but not
for PatchSTG. User decision 2026-12-02: add the released clipping to every PatchSTG run
(four datasets x seeds 32/42/52, plus the METR-LA 24- and 48-step horizon runs), at most
four concurrent trainings, never touch other users' GPU jobs.

Recipe change, and the only one: torch.nn.utils.clip_grad_norm_(all parameters, 5.0)
before each optimiser step. Everything else is the source config: constant lr .002 (the
declared common constant LR; the released MultiStepLR schedule is not added), AdamW, raw
MAE, at most 100 epochs, patience 10 from epoch 0, checkpoint by validation 33-cell
main/LifeAvg/MAE. The configs carry `training.grad_clip_norm: 5.0`; args.py ignores the
key, this script reads and enforces it, so the config bytes name the recipe. The
non-finite-gradient guard of the 2026-11-06 study is kept and checks before clipping.

Staging, fixed before any run. Stage 1 trains METRLA_PatchSTG_seed32 alone. Gate after
five epochs (0-4): min training loss <= 0.85 x the epoch-0 training loss (every earlier
normal PatchSTG run was <= 0.79 by epoch 4, the failed run 1.02). Pass: stage 2 queues
the other 13 runs while the stage-1 run continues to its normal end. Fail: no stage-2
run starts and ATTENTION_REQUIRED.json is written; adding the released LR schedule then
needs a new user decision.

No test split is built here. Modes: freeze | check | preflight | queue | worker --key K | collect.
"""
import argparse
import copy
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_metrla_hparams import digest, read, sha, write  # noqa: E402
from scripts import run_extension_20261103 as extension  # noqa: E402

NAME = 'patchstg_clip5_20261202'
DIR = ROOT / 'configs/paper' / NAME
PLAN = DIR / 'plan.json'
DATASETS = ('METRLA', 'PEMSBAY', 'PEMS04', 'PEMS08')
SEEDS = (32, 42, 52)
HORIZONS = (24, 48)
CLIP = 5.0
MAX_CONCURRENT = 4
MAX_EVENT_FRACTION = 0.01
GATE_KEY = 'METRLA_PatchSTG_seed32'
GATE_EPOCHS = 5
GATE_RATIO = 0.85
SEEDS_PLAN = ROOT / 'configs/paper/seeds_20261106/plan.json'
HORIZON_PLAN = ROOT / 'configs/paper/metrla_horizons_seed32_20261126/plan.json'
AUTHORITY = ('2026-12-02 user: "全部加梯度裁剪，可以同时训练4个，不要删除显卡上其他同门运行的任务" '
             '(answer to the proposal: add the released gradient clipping, norm 5, to every PatchSTG run; '
             'first METR-LA seed 32 alone, the other 13 runs once its training loss falls normally).')
# Longest first, so the PEMS-BAY runs (about 17 h each before) start as soon as the gate passes.
ORDER = ('PEMSBAY', 'METRLA', 'PEMS04', 'PEMS08')


def output(p):
    return ROOT / 'artifacts/experiments' / NAME / p['plan_sha256']


def clipped_config(base, label):
    cfg = yaml.safe_load(Path(base).read_text())
    assert 'grad_clip_norm' not in cfg['training'] and cfg['runtime']['model'] == 'PatchSTG'
    assert str(cfg['training'].get('scheduler')) == 'None' and float(cfg['training']['lr']) == 0.002
    new = copy.deepcopy(cfg)
    new['training']['grad_clip_norm'] = CLIP
    new['runtime']['model_variant'] = f"{cfg['runtime']['model_variant']}_clip5_{label}"
    return cfg, new


def freeze():
    import importlib
    import torch
    assert not PLAN.exists(), 'plan already frozen'
    seeds, horizon = read(SEEDS_PLAN), read(HORIZON_PLAN)
    assert digest(seeds) == seeds['plan_sha256'] and digest(horizon) == horizon['plan_sha256']
    DIR.mkdir(parents=True, exist_ok=True)
    configs, replaced, files = {}, {}, [SEEDS_PLAN, HORIZON_PLAN, Path(__file__).resolve()]
    sources = []
    for ds in DATASETS:
        entries = [seeds['configs'][f'{ds}_PatchSTG_seed{s}'] for s in SEEDS]
        assert len({e['path'] for e in entries}) == 1 and all(sha(ROOT / e['path']) == e['sha256'] for e in entries)
        sources.append((ds, entries[0]['path'], f'{ds}_PatchSTG.yaml', None))
    for h in HORIZONS:
        e = horizon['configs'][f'PatchSTG_H{h}']
        assert sha(ROOT / e['path']) == e['sha256'] and e['seed'] == 32
        sources.append(('METRLA', e['path'], f'METRLA_PatchSTG_H{h}.yaml', h))
    for ds, base, name, h in sources:
        old, new = clipped_config(ROOT / base, 'h' + str(h) if h else ds.lower())
        if h:
            assert old['dataset']['pred_len'] == h and old['dataset']['paired_horizons'] == [12, 24, 48]
        dest = DIR / name
        dest.write_text(yaml.safe_dump(new, sort_keys=False))
        back = yaml.safe_load(dest.read_text())
        back['training'].pop('grad_clip_norm')
        back['runtime']['model_variant'] = old['runtime']['model_variant']
        assert back == old, (name, 'only grad_clip_norm and the variant label may differ')
        files += [ROOT / base, dest]
        for seed in ((32,) if h else SEEDS):
            key = f'METRLA_PatchSTG_H{h}_seed32' if h else f'{ds}_PatchSTG_seed{seed}'
            configs[key] = dict(path=str(dest.relative_to(ROOT)), sha256=sha(dest), dataset=ds, model='PatchSTG',
                                seed=seed, pred_len=h or 12, base_config=base, base_config_sha256=sha(ROOT / base))
            replaced[key] = (dict(plan=str(HORIZON_PLAN.relative_to(ROOT)), plan_sha256=horizon['plan_sha256'],
                                  key=f'PatchSTG_H{h}') if h else
                             dict(plan=str(SEEDS_PLAN.relative_to(ROOT)), plan_sha256=seeds['plan_sha256'],
                                  key=f'{ds}_PatchSTG_seed{seed}',
                                  checkpoint=seeds['reuse'][f'{ds}_PatchSTG_seed32']['checkpoint'] if seed == 32 else None))
    for folder in ('model', 'layers', 'lib', 'experiments', 'utils', 'data_provider'):
        files.extend(q for q in (ROOT / folder).rglob('*.py') if '__pycache__' not in q.parts)
    for name in ('scripts.train_v4', 'experiments.v4_runner', 'experiments.v4_validation_collector',
                 'scripts.run_seeds_20261106'):
        importlib.import_module(name)
    files.extend(Path(m.__file__) for m in list(sys.modules.values())
                 if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == ROOT / 'scripts')
    files.append(ROOT / 'args.py')
    for ds in DATASETS:
        folder, _ = extension.DATA[ds]
        files += [ROOT / f'data_v4/{folder}/raw_data.pkl', ROOT / f'data_v4/{folder}/unknown_nodes.npy',
                  ROOT / f'configs/paper/v4_data_manifests/{ds}_run_manifest.json']
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout
    p = dict(kind=NAME, status='authorized_train_validation_only', authority=AUTHORITY, test_accessed=False,
             recipe=dict(change='clip_grad_norm_(all parameters, 5.0) before each optimiser step',
                         source='references/PatchSTG/main.py:125',
                         unchanged='constant lr .002 (released MultiStepLR not added), AdamW, raw MAE, '
                                   'max 100 epochs, patience 10 from epoch 0, validation 33-cell LifeAvg MAE',
                         guard='2026-11-06 non-finite-gradient guard, checked before clipping'),
             gate=dict(key=GATE_KEY, epochs=GATE_EPOCHS, max_ratio=GATE_RATIO,
                       rule='min training loss over epochs 0..4 <= 0.85 x epoch-0 training loss',
                       on_fail='no stage-2 run; new user decision required'),
             max_concurrent=MAX_CONCURRENT, order=list(ORDER),
             selection='validation 33-cell main/LifeAvg/MAE, strict, earlier epoch on ties',
             configs=configs, replaced=replaced, git_head=git, worktree_dirty_at_freeze=bool(dirty.strip()),
             torch=torch.__version__, files={str(f.relative_to(ROOT)): sha(f) for f in sorted(set(files))})
    p['plan_sha256'] = digest(p)
    write(PLAN, p)
    print(p['plan_sha256'], len(configs), 'runs')


def check():
    p = read(PLAN)
    assert digest(p) == p['plan_sha256'], 'plan hash mismatch'
    for f, h in p['files'].items():
        assert sha(ROOT / f) == h, f'frozen file changed: {f}'
    return p


def clip_patches(training, stats, epochs_file=None):
    """Clip before each optimiser step and record per-epoch norms; see the module docstring."""
    import torch
    from contextlib import ExitStack
    from types import MethodType
    from unittest.mock import patch
    original_optimizer, original_epoch = training.build_optimizer, training.train_one_epoch

    def build_optimizer(session, *args, **kwargs):
        assert float(session.args.grad_clip_norm_from_config) == CLIP
        opt = original_optimizer(session, *args, **kwargs)
        params = [q for g in opt.param_groups for q in g['params']]
        assert {id(q) for q in params} == {id(q) for q in session.model.parameters()}
        step = opt.step

        def clipped_step(self_opt, closure=None):
            norm = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
            stats['steps'] += 1
            stats['norm_sum'] += norm
            stats['norm_max'] = max(stats['norm_max'], norm)
            if norm > CLIP:
                stats['clipped'] += 1
                if stats['checked'] < 3:  # the clipped norm really is the cap
                    after = float(torch.linalg.vector_norm(torch.stack(
                        [torch.linalg.vector_norm(q.grad) for q in params if q.grad is not None])))
                    assert after <= CLIP * (1 + 1e-4), after
                    stats['checked'] += 1
            return step(closure)
        opt.step = MethodType(clipped_step, opt)
        return opt

    def train_one_epoch(session, optimizer, epoch, *args, **kwargs):
        stats.update(steps=0, clipped=0, norm_sum=0., norm_max=0.)
        r = original_epoch(session, optimizer, epoch, *args, **kwargs)
        r['grad_clip'] = dict(max_norm=CLIP, steps=stats['steps'], clipped_steps=stats['clipped'],
                              mean_preclip_norm=stats['norm_sum'] / max(stats['steps'], 1),
                              max_preclip_norm=stats['norm_max'])
        if epochs_file is not None:
            rows = read(epochs_file) if epochs_file.exists() else {}
            rows[str(epoch)] = dict(epoch=epoch, train_optimize=r['optimize'], grad_clip=r['grad_clip'],
                                    time=time.strftime('%Y-%m-%d %H:%M:%S'))
            write(epochs_file, rows)
        return r
    stack = ExitStack()
    stack.enter_context(patch.object(training, 'build_optimizer', build_optimizer))
    stack.enter_context(patch.object(training, 'train_one_epoch', train_one_epoch))
    return stack


def train_key(p, key, root, smoke=False):
    from scripts import train_v4 as training
    from scripts.run_seeds_20261106 import nonfinite_gradient_guard
    row = p['configs'][key]
    cfg = yaml.safe_load((ROOT / row['path']).read_text())
    stats = dict(steps=0, clipped=0, norm_sum=0., norm_max=0., checked=0)
    epochs_file = None if smoke else root / 'epochs' / f'{key}.json'
    original_build = training.build_v4_session

    def build_v4_session(*args, **kwargs):  # carries the config value to the clip patch
        s = original_build(*args, **kwargs)
        s.args.grad_clip_norm_from_config = cfg['training']['grad_clip_norm']
        return s
    from unittest.mock import patch
    # clip patch first, guard second: the guard checks finiteness, then the clipped step runs
    with patch.object(training, 'build_v4_session', build_v4_session), \
            clip_patches(training, stats, epochs_file), nonfinite_gradient_guard(training):
        report = training.train(ROOT / row['path'], None if smoke else root / 'runs' / key, device='cuda:0',
                                seed=row['seed'], num_workers=0, plan=p, save=not smoke, resume=not smoke,
                                collect_development_table=not smoke, max_epochs=1 if smoke else None,
                                max_train_batches=20 if smoke else None,
                                max_validation_batches=4 if smoke else None)
    return report, stats


def preflight():
    """Every distinct config: a 20-batch smoke with the clip patch, before any run."""
    import traceback
    import torch
    torch.set_num_threads(4)
    p = check()
    root = output(p)
    done = {}
    for key, row in p['configs'].items():
        if row['path'] in done:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start, info = time.time(), dict(key=key, config=row['path'])
        try:
            report, stats = train_key(p, key, root, smoke=True)
            info.update(passed=stats['steps'] > 0 and stats['steps'] == report['history'][0]['train']['batches'],
                        seconds=time.time() - start, steps=stats['steps'], clipped_steps=stats['clipped'],
                        verified_clipped_norms=stats['checked'],
                        mean_preclip_norm=stats['norm_sum'] / max(stats['steps'], 1),
                        max_preclip_norm=stats['norm_max'],
                        guard_events=len(report['history'][0]['train'].get('nonfinite_gradient_steps', [])),
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3)
        except Exception:
            info.update(passed=False, error=traceback.format_exc()[-6000:])
        done[row['path']] = info
        print('PREFLIGHT', key, info.get('passed'), {k: info.get(k) for k in ('steps', 'clipped_steps',
              'mean_preclip_norm', 'peak_reserved_gib', 'seconds')}, flush=True)
    write(root / 'PREFLIGHT_COMPLETE.json', dict(plan_sha256=p['plan_sha256'], test_accessed=False,
                                                passed=all(i['passed'] for i in done.values()), reports=done))


def worker(key):
    import torch
    torch.set_num_threads(4)
    p = check()
    root = output(p)
    assert read(root / 'PREFLIGHT_COMPLETE.json')['passed']
    if key != GATE_KEY:
        assert read(root / 'GATE.json')['passed'], 'stage 2 starts only after the gate passed'
    assert not (root / f'{key}_complete.json').exists()
    report, _ = train_key(p, key, root)
    write(root / f'{key}_complete.json', dict(passed=True, plan_sha256=p['plan_sha256'], pid=os.getpid(),
                                              report_path=str(Path(report['run_directory']) / 'run_report.json'),
                                              best_epoch=report['best_epoch'], epochs_run=report['epochs_run']))


def gate(root):
    f = root / 'epochs' / f'{GATE_KEY}.json'
    rows = read(f) if f.exists() else {}
    losses = [rows[str(e)]['train_optimize'] for e in range(GATE_EPOCHS) if str(e) in rows]
    if len(losses) < GATE_EPOCHS:
        return None
    ratio = min(losses) / losses[0]
    return dict(passed=ratio <= GATE_RATIO, ratio=ratio, losses=losses, rule=f'min/epoch0 <= {GATE_RATIO}',
                decided=time.strftime('%Y-%m-%d %H:%M:%S'), test_accessed=False)


def queue():
    p = check()
    root = output(p)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    script = str(Path(__file__).resolve())
    if not (root / 'PREFLIGHT_COMPLETE.json').exists():
        with (root / 'preflight.log').open('a') as log:
            subprocess.run([sys.executable, '-u', script, 'preflight'], cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=False)
    pre = read(root / 'PREFLIGHT_COMPLETE.json')
    if not pre['passed']:
        write(root / 'ATTENTION_REQUIRED.json', dict(reason='preflight failed', test_accessed=False))
        return
    peaks = {k: pre['reports'][r['path']]['peak_reserved_gib'] for k, r in p['configs'].items()}
    keys = sorted(p['configs'], key=lambda k: (k != GATE_KEY, ORDER.index(p['configs'][k]['dataset']),
                                               -p['configs'][k]['pred_len'], p['configs'][k]['seed']))
    status_path = root / 'queue_status.json'
    jobs = read(status_path)['jobs'] if status_path.exists() else [dict(key=k, status='queued') for k in keys]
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
        decision = read(root / 'GATE.json') if (root / 'GATE.json').exists() else gate(root)
        if decision is not None and not (root / 'GATE.json').exists():
            write(root / 'GATE.json', decision)
        gate_job = next(j for j in jobs if j['key'] == GATE_KEY)
        if decision is None and gate_job['status'] in ('complete', 'failed'):
            decision = dict(passed=False, reason='gate run ended before five epochs', test_accessed=False)
            write(root / 'GATE.json', decision)
        if decision is not None and not decision['passed']:
            for j in jobs:
                if j['status'] == 'queued':
                    j['status'] = 'held_gate_failed'
        allowed = gate_job['status'] == 'queued' or (decision is not None and decision['passed'])
        pending = next((j for j in jobs if j['status'] == 'queued'
                        and (j['key'] == GATE_KEY or (decision or {}).get('passed'))), None)
        if allowed and pending and len(active) < MAX_CONCURRENT and time.monotonic() - last > 60:
            need = max(8., peaks[pending['key']] * 1.5 + 4.)
            free = extension.gpu_free_gib()
            if free > need:
                key = pending['key']
                log = (root / 'logs' / f'{key}.log')
                log.parent.mkdir(exist_ok=True)
                log = log.open('a')
                proc = subprocess.Popen([sys.executable, '-u', script, 'worker', '--key', key],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                pending.update(status='running', pid=proc.pid, started=time.strftime('%Y-%m-%d %H:%M:%S'),
                               gpu='cuda:0', free_gib_at_launch=free, required_gib=need,
                               log=str((root / 'logs' / f'{key}.log').relative_to(ROOT)),
                               command=f'{sys.executable} -u scripts/run_patchstg_clip_20261202.py worker --key {key}')
                active[key] = proc, log
                last = time.monotonic()
        write(status_path, dict(plan_sha256=p['plan_sha256'], queue_pid=os.getpid(), jobs=jobs,
                                updated=time.strftime('%Y-%m-%d %H:%M:%S'), max_concurrent=MAX_CONCURRENT,
                                gate=decision, test_accessed=False))
        time.sleep(20)
    if not all(j['status'] == 'complete' for j in jobs):
        write(root / 'ATTENTION_REQUIRED.json', dict(jobs=[j for j in jobs if j['status'] != 'complete'],
                                                     gate=read(root / 'GATE.json') if (root / 'GATE.json').exists()
                                                     else None, test_accessed=False))
    collect()


def collect():
    p = check()
    root = output(p)
    rows, missing, flags = {}, [], []
    for key, e in p['configs'].items():
        done = root / f'{key}_complete.json'
        if not done.exists():
            missing.append(key)
            continue
        report_path = (ROOT / read(done)['report_path']).resolve()
        r = read(report_path)
        assert r['plan_sha256'] == p['plan_sha256'] and r['config_sha256'] == e['sha256'] and r['seed'] == e['seed']
        assert min((h['validation']['checkpoint_life_avg_mae'], h['epoch']) for h in r['history'])[1] == r['best_epoch']
        train = [h['train'] for h in r['history']]
        skipped = sum(t['skipped'] for t in train)
        batches = sum(t['batches'] + t['skipped'] for t in train)
        guard = [g for t in train for g in t.get('nonfinite_gradient_steps', [])]
        if skipped > 0.01 * batches or guard:
            flags.append(dict(key=key, train_skipped=skipped, train_batches=batches, guard_events=len(guard)))
        losses = [t['optimize'] for t in train]
        best = report_path.with_name('best.pt')
        rows[key] = dict(e, report=str(report_path.relative_to(ROOT)), checkpoint=str(best.relative_to(ROOT)),
                         checkpoint_sha256=sha(best), best_epoch=r['best_epoch'], epochs_run=r['epochs_run'],
                         best_validation_life_avg_mae=r['best_validation_life_avg_mae'],
                         train_loss_first=losses[0], train_loss_min=min(losses),
                         clipped_step_fraction=sum(t['grad_clip']['clipped_steps'] for t in train)
                         / max(sum(t['grad_clip']['steps'] for t in train), 1),
                         table=r['development_validation_table'], train_skipped=skipped, guard_events=len(guard))
    write(root / 'validation_results.json', dict(plan_sha256=p['plan_sha256'], split='validation', rows=rows,
                                                 missing=missing, flags=flags, test_accessed=False))
    write(root / 'COMPLETE.json', dict(passed=not missing and not flags, runs=len(rows), missing=missing,
                                       flags=flags, test_accessed=False))
    print('collected', len(rows), 'missing', missing, 'flags', flags)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'check', 'preflight', 'queue', 'worker', 'collect'])
    parser.add_argument('--key')
    a = parser.parse_args()
    os.chdir(ROOT)
    if a.mode == 'worker':
        worker(a.key)
    elif a.mode == 'check':
        print(check()['plan_sha256'])
    else:
        globals()[a.mode]()
