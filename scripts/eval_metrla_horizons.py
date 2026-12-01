"""Paired METR-LA test, 2026-11-28. Replay the selected checkpoint before each test."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_metrla_horizons import ROOT, HORIZONS, MODELS, PLAN as TRAIN_PLAN, OUT as TRAIN_OUT
from run_metrla_horizons import checked_plan, digest, read, sha, write

NAME = 'metrla_horizons_test_20261128'
PLAN = Path('configs/paper') / NAME / 'plan.json'
OUT = Path('artifacts/evaluation') / NAME


def freeze():
    import torch
    if PLAN.exists():
        return verify()
    tp = checked_plan()
    training = TRAIN_OUT / tp['plan_sha256']
    status = read(training / 'queue_status.json')
    assert set(status['finished']) == set(tp['configs']) and not status['failed']
    files = {str(f): sha(f) for f in (TRAIN_PLAN, Path(__file__).relative_to(ROOT),
                    Path('scripts/eval_release.py'), Path('scripts/run_seeds_20261106.py'))}
    rows = {}
    for h in HORIZONS:
        for model in MODELS:
            key = f'{model}_H{h}'
            if h == 12:
                a = tp['anchors'][model]
                cfg, ckpt = Path(a['config']), Path(a['checkpoint'])
                assert sha(ckpt) == a['checkpoint_sha256']
            else:
                done = read(training / 'completed' / (key + '.json'))
                assert done['plan_sha256'] == tp['plan_sha256']
                ckpt = Path(done['run_directory']) / 'best.pt'
                cfg = Path(tp['configs'][key]['path'])
            report_path = ckpt.with_name('run_report.json')
            table_path = ckpt.with_name('development_validation_table.json')
            assert ckpt.with_name('COMPLETE').is_file()
            state = torch.load(ckpt, map_location='cpu', weights_only=False)
            report, table = read(report_path), read(table_path)
            assert report['model'] == model and report['dataset'] == 'METRLA'
            assert report['seed'] == state['seed'] == 32
            assert state['config_sha256'] == report['config_sha256'] == sha(cfg)
            assert state['plan_sha256'] == report['plan_sha256']
            assert report['early_stopping_metric'] == 'validation 33-cell main/LifeAvg/MAE'
            selected = min(report['history'], key=lambda e: e['validation']['checkpoint_life_avg_mae'])
            assert selected['epoch'] == state['epoch'] == report['best_epoch']
            assert selected['validation']['checkpoint_life_avg_mae'] == table['main']['LifeAvg']['MAE']
            if h != 12:
                assert state['plan_sha256'] == tp['plan_sha256'] and done['best_epoch'] == state['epoch']
            assert all(torch.isfinite(t).all() for t in state['model_state'].values() if t.is_floating_point())
            if model == 'Merlin':
                assert state['model_method_contract']['merlin_stage'] == 'student'
            for path in (cfg, ckpt, report_path, table_path):
                files[str(path)] = sha(path)
            rows[key] = dict(model=model, horizon=h, config=str(cfg), checkpoint=str(ckpt),
                epoch=state['epoch'], table=str(table_path), report=str(report_path),
                epochs_run=report['epochs_run'], training_skips=sum(e['train']['skipped'] for e in report['history']),
                guarded_steps=sum(len(e['train'].get('nonfinite_gradient_steps', [])) for e in report['history']))
    p = dict(kind=NAME, seed=32, authority='2026-11-28 user approved test and analysis, up to 5 workers',
             training_plan=tp['plan_sha256'], max_workers=5, paired_horizons=list(HORIZONS), entries=rows,
             primary='full-window LifeAvg MAE; positive % improvement vs lowest baseline at that horizon',
             first_cells='strict minimum across six unrounded values; report ties separately; '
                         '33 cells per horizon; primary count H24+48 out of 66; H12 reference separate',
             diagnostic='H48 model by lead; single-step LifeAvg and four scenario MAEs at steps 12/24/48',
             files=files)
    p['plan_sha256'] = digest(p)
    write(PLAN, p)
    return p


def verify():
    p = read(PLAN)
    assert p['plan_sha256'] == digest(p) and checked_plan()['plan_sha256'] == p['training_plan']
    for path, expected in p['files'].items():
        assert sha(path) == expected, path
    return p


def lead_table(blocks, labels):
    import numpy as np
    from data_provider.calendar_strata import weighted_stratum_mean
    from data_provider.v4_metrics import BASE_GROUPS
    count = np.concatenate([block[0] for block in blocks])
    ae = np.concatenate([block[1] for block in blocks])
    groups, evidence, regimes = [np.asarray(col) for col in zip(*labels)]
    averages = np.divide(ae, count, out=np.zeros_like(ae), where=count > 0)
    out = {str(step+1): {} for step in range(count.shape[1])}
    for group in BASE_GROUPS:
        group_mask = groups == group
        for step in range(count.shape[1]):
            eligible = group_mask & (count[:, step] > 0)
            balanced = []
            for tau in np.unique(evidence[eligible]):
                bucket = eligible & (evidence == tau)
                strata = {r: averages[bucket & (regimes == r), step].mean() for r in np.unique(regimes[bucket])}
                balanced.append(weighted_stratum_mean(strata))
            assert balanced
            out[str(step+1)][group] = dict(MAE=float(np.mean(balanced)),
                valid_target_count=int(count[eligible, step].sum()), origin_count=int(eligible.sum()))
    for cells in out.values():
        cells['LifeAvg'] = dict(MAE=float(np.mean([c['MAE'] for c in cells.values()])),
            valid_target_count=sum(c['valid_target_count'] for c in cells.values()),
            origin_count=sum(c['origin_count'] for c in cells.values()))
    return out


def worker(p, key):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from data_provider.v4_lifecycle_loader import V4LifecycleDataset
    from experiments import v4_runner as runner
    from experiments.v4_validation_collector import (ValidationCellCollector, SCENARIO_TO_GROUP,
                                                     collect_validation_table, cell_count)
    from lib.runtime_context import build_runtime_context
    from lib.v4_seeds import seed_process
    from scripts.eval_release import validation_agrees
    from scripts.run_seeds_20261106 import context
    from utils.model_output import unpack_model_output

    row = p['entries'][key]
    root = OUT / p['plan_sha256']
    dest = root / 'results' / (key + '.json')
    opened = root / 'opened' / (key + '.json')
    assert not dest.exists() and not opened.exists()
    cp = torch.load(row['checkpoint'], map_location='cpu', weights_only=False)
    h = row['horizon']
    with context(row['model']):
        s = runner.build_v4_session(ROOT / row['config'], device='cuda:0', run_seed=32, num_workers=0)
        assert (s.args.input_len, s.args.pred_len) == (12, h)
        assert cp['scaler'] == s.scaler and cp['seed_contract'] == s.seed_contract
        assert cp['static_asset_hash'] == s.train_context.static_asset_hash()
        assert cp['train_exposure_hash'] == s.train_context.exposure_hash()
        assert cp['validation_exposure_hash'] == s.validation_context.exposure_hash()
        s.model.load_state_dict(cp['model_state'], strict=True)
        s.model.eval()
        if row['model'] == 'Merlin':
            assert bool(s.model.teacher_ready)
        seed = s.seed_contract['derived']['training_runtime']
        seed_process(seed)
        replay = collect_validation_table(s, epoch=row['epoch'])
        ok, delta = validation_agrees(replay, read(row['table']))
        write(root / 'validation' / (key + '.json'), dict(passed=ok, max_abs_difference=delta, table=replay))
        assert ok, (key, delta)
        print('Validation reproduced', key, delta, flush=True)
        opened.parent.mkdir(exist_ok=True)
        with opened.open('x') as marker:
            json.dump(dict(plan=p['plan_sha256'], time=time.time(), pid=os.getpid()), marker)
        seed_process(seed)
        ctx = build_runtime_context('METRLA', 'test', seed=32)
        assert ctx.static_asset_hash() == cp['static_asset_hash']
        ds = V4LifecycleDataset(ctx, ROOT / s.args.data_path, input_len=12, pred_len=h,
             paired_horizons=HORIZONS, slide_step=s.args.slide_step, freq=s.args.freq, scaler=s.scaler,
             seed=s.seed_contract['derived']['train_schedule'], validation_seed=s.args.lcbt_validation_seed)
        loader = DataLoader(ds, batch_size=s.train_loader.batch_size, shuffle=False, num_workers=0)
        full = ValidationCellCollector(ctx, s.scaler, allow_phase='test')
        probes = {l: ValidationCellCollector(ctx, s.scaler, allow_phase='test') for l in HORIZONS if h == 48}
        pairs, labels, blocks = {}, [], []
        with torch.inference_mode():
            for i, raw in enumerate(loader):
                b = runner.to_device(raw, s.device)
                pred, _ = unpack_model_output(s.model.forward_v4(b, ctx, epoch=row['epoch'], teacher_forcing_mask=None))
                assert pred.shape == b['target'].shape and torch.isfinite(pred).all()
                pred = pred.cpu()
                full.update(raw, pred)
                for field in ('base_visible_input', 'input_available_mask', 'lifecycle_context'):
                    pairs.setdefault(field, hashlib.sha256()).update(raw[field].numpy().tobytes())
                for prefix in HORIZONS:
                    if prefix <= h:
                        for field in ('target', 'loss_mask'):
                            pairs.setdefault(f'{field}_{prefix}', hashlib.sha256()).update(
                                raw[field][:, :prefix].numpy().tobytes())
                if h == 48:
                    mask = raw['loss_mask'].numpy()
                    std, mean = s.scaler['std'], s.scaler['mean']
                    diff = ((pred[..., 0] * std + mean) - (raw['target'][..., 0] * std + mean)).abs().numpy()
                    blocks.append((mask.sum(axis=2), np.where(mask, diff, 0).sum(axis=2, dtype=np.float64)))
                    labels.extend(zip([SCENARIO_TO_GROUP[x] for x in raw['scenario']],
                        raw['evidence_steps'].tolist(), raw['calendar_regime']))
                    for l, probe in probes.items():
                        segment = slice(l-1, l)
                        probe.update(dict(raw, target=raw['target'][:, segment], loss_mask=raw['loss_mask'][:, segment]),
                                     pred[:, segment])
                if i % 100 == 0:
                    print('Test batches', i, '/', len(loader), flush=True)
        table = full.table()
        assert cell_count(table) == 33
        table.pop('development_validation_only')
        table.update(split='test', note='Paired-origin METR-LA seed 32 test.')
        leads = lead_table(blocks, labels) if h == 48 else {}
        for l, probe in probes.items():
            for group, c in probe.table()['main'].items():
                actual = leads[str(l)][group]
                assert c['valid_target_count'] == actual['valid_target_count']
                assert np.isclose(c['MAE'], actual['MAE'], rtol=1e-6, atol=1e-6)
        write(dest, dict(key=key, horizon=h, epoch=row['epoch'], table=table, leads=leads, samples=len(ds),
              model=row['model'], seed=32, validation_replay_delta=delta, plan_sha256=p['plan_sha256'],
              checkpoint_sha256=p['files'][row['checkpoint']], test_exposure_hash=ctx.exposure_hash(),
              origins_sha256=hashlib.sha256(ds.origins.tobytes()).hexdigest(),
              schedule_sha256=hashlib.sha256(json.dumps(ds.schedule, sort_keys=True).encode()).hexdigest(),
              input_target_hashes={k: v.hexdigest() for k,v in pairs.items()}))


def queue(p):
    from queue_metrla_horizons import gpu_state
    root = OUT / p['plan_sha256']
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = sorted((k for k in p['entries'] if not (root / 'results' / (k + '.json')).exists()),
                     key=lambda k: (p['entries'][k]['model'] not in ('MoGERNN','ALFNet'), -p['entries'][k]['horizon']))
    active, failed = {}, {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    while active or pending:
        for k, proc in list(active.items()):
            if proc.poll() is not None:
                if proc.returncode or not (root / 'results' / (k + '.json')).exists():
                    failed[k] = proc.returncode
                del active[k]
        free, used = gpu_state()
        # Reserve launch headroom even before a process creates its CUDA context.
        budget = 4096
        free -= 6144 + sum(max(0, budget-used.get(proc.pid, 0)) for proc in active.values())
        while pending and len(active) < p['max_workers'] and free >= budget:
            k = pending.pop(0)
            with (logs / (k + '.log')).open('a') as log:
                active[k] = subprocess.Popen([sys.executable, '-u', __file__, 'worker', k], env=env,
                     stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            free -= budget
        write(root / 'queue_status.json', dict(active={k:v.pid for k,v in active.items()}, pending=pending,
              failed=failed, complete=len(list((root / 'results').glob('*.json'))), updated=time.time()))
        if active or pending:
            time.sleep(5)
    assert not failed, failed


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze','worker','queue'])
    parser.add_argument('key', nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        print(freeze()['plan_sha256'])
    elif args.mode == 'queue':
        queue(verify())
    else:
        worker(verify(), args.key)
