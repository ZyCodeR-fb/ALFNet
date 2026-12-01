"""METR-LA horizon study. Train/validation only; the training seed is 32."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_metrla_hparams import digest, read, sha, write

NAME = 'metrla_horizons_seed32_20261126'
CONFIG = Path('configs/paper') / NAME
PLAN = CONFIG / 'plan.json'
OUT = Path('artifacts/experiments') / NAME
HORIZONS = (12, 24, 48)
MODELS = ('ALFNet', 'MoGERNN', 'Merlin', 'PatchSTG', 'STBP', 'STGCN')


def freeze():
    if PLAN.exists():
        return checked_plan()
    CONFIG.mkdir(parents=True, exist_ok=True)
    plans = [read(Path('configs/paper') / p / 'plan.json') for p in
             ('seeds_20261106', 'seeds2_20261110')]
    configs, anchors, files = {}, {}, set()
    for model in MODELS:
        source = plans[int(model == 'ALFNet')]
        key = f'METRLA_{model}_seed32'
        entry = source['configs'][key]
        base = Path(entry['path'])
        assert sha(base) == entry['sha256']
        assert entry.get('study_context', 'bare') == 'bare'
        checkpoint = Path(source['reuse'][key]['checkpoint'])
        assert checkpoint.is_file()
        anchors[model] = dict(config=str(base), checkpoint=str(checkpoint),
                              checkpoint_sha256=sha(checkpoint), source_plan=source['plan_sha256'])
        files.add(base)
        for h in HORIZONS[1:]:
            name = f'{model}_H{h}'
            cfg = yaml.safe_load(base.read_text())
            assert cfg['dataset']['input_len'] == cfg['dataset']['pred_len'] == 12
            cfg['dataset'].update(pred_len=h, paired_horizons=list(HORIZONS))
            for branch, expert in cfg.get('family', {}).get('experts', {}).items():
                prior = Path(expert['config_path'])
                assert sha(prior) == source['files'][str(prior)]
                nested = yaml.safe_load(prior.read_text())
                nested['dataset']['pred_len'] = h
                dest = CONFIG / f'{name}_{branch}.yaml'
                dest.write_text(yaml.safe_dump(nested, sort_keys=False))
                expert['config_path'] = str(dest)
                files.update([prior, dest])
            dest = CONFIG / f'{name}.yaml'
            dest.write_text(yaml.safe_dump(cfg, sort_keys=False))
            files.add(dest)
            configs[name] = dict(model=model, horizon=h, seed=32, path=str(dest), sha256=sha(dest))
    for folder in ('experiments', 'data_provider', 'lib', 'layers', 'utils', 'model'):
        files.update(Path(folder).rglob('*.py'))
    files.update(Path(f) for f in ('args.py', 'scripts/train_v4.py', 'scripts/run_metrla_horizons.py',
                 'scripts/run_seeds_20261106.py', 'scripts/run_extension_20261103.py',
                 'scripts/run_metrla_hparams.py', 'configs/paper/v4_data_manifests/METRLA_run_manifest.json',
                 'data_v4/METR-LA/unknown_nodes.npy', 'data_v4/METR-LA/raw_data.pkl'))
    p = dict(kind=NAME, status='authorized_train_validation_only', seed=32, max_concurrent=4,
             paired_horizons=list(HORIZONS), selection='full-window validation 33-cell main/LifeAvg/MAE',
             git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
             configs=configs, anchors=anchors, files={str(f): sha(f) for f in sorted(files)})
    p['plan_sha256'] = digest(p)
    write(PLAN, p)
    return p


def checked_plan():
    p = read(PLAN)
    if digest(p) != p['plan_sha256']:
        raise ValueError('plan hash mismatch')
    for f, expected in p['files'].items():
        if sha(f) != expected:
            raise ValueError(f'frozen file changed: {f}')
    return p


def audit_windows(p, root):
    import numpy as np
    import torch
    from data_provider.v4_lifecycle_loader import V4LifecycleDataset
    from experiments.v4_runner import resolve_context
    from lib.v4_seeds import seed_bundle
    seeds = seed_bundle(p['seed'])
    results = {}
    scaler = None
    for phase in ('train', 'validation'):
        context = resolve_context('METRLA', phase, p['seed'])
        sets = [V4LifecycleDataset(context, 'data_v4/METR-LA/raw_data.pkl', input_len=12, pred_len=h,
                paired_horizons=HORIZONS, seed=seeds['derived']['train_schedule'], scaler=scaler,
                validation_seed=seeds['evaluation_design_seed']) for h in HORIZONS]
        ref = sets[-1]
        scaler = ref.scaler
        for ds in sets:
            np.testing.assert_array_equal(ds.origins, ref.origins)
            assert ds.scaler == scaler and ds.schedule == ref.schedule
            assert ds.origins[-1] + 12 + 48 <= ds.boundaries[phase][1]
        # Include each lifecycle scenario as well as both ends of the split.
        indices = {0, len(ref)-1}
        indices.update(next(i for i, e in enumerate(ref.schedule) if e['scenario'] == scenario)
                       for scenario in ('steady', 'fault', 'join', 'zero_history'))
        for i in indices:
            longest = ref[i]
            for ds in sets[:-1]:
                sample = ds[i]
                for key, tensor in sample.items():
                    if torch.is_tensor(tensor):
                        other = longest[key]
                        if key in ('decoder_time_marks', 'decoder_available_mask', 'target_available_mask',
                                   'target', 'loss_mask'):
                            other = other[:ds.pred_len]
                        assert torch.equal(tensor, other), (phase, i, key)
        results[phase] = dict(count=len(ref), origins_sha256=hashlib.sha256(ref.origins.tobytes()).hexdigest(),
            schedule_sha256=hashlib.sha256(json.dumps(ref.schedule, sort_keys=True).encode()).hexdigest(),
            sample_indices=sorted(indices))
        if phase == 'train':
            for ds in sets:
                ds.set_epoch(1)
            assert all(ds.schedule == ref.schedule for ds in sets)
        del sets, ref, ds
    write(root / 'windows.json', results)
    print(results, flush=True)


def check_prediction(session):
    import torch
    from experiments.v4_runner import to_device, unpack_model_output
    session.model.eval()
    batch = to_device(next(iter(session.validation_loader)), session.device)
    with torch.no_grad():
        def predict(b):
            return unpack_model_output(session.model.forward_v4(b, session.validation_context))[0]
        pred = predict(batch)
        assert pred.shape == batch['target'].shape and torch.isfinite(pred).all()
        altered = dict(batch, target=batch['target'] + 101, decoder_available_mask=~batch['decoder_available_mask'])
        torch.testing.assert_close(predict(altered), pred, rtol=1e-6, atol=1e-6)
    return list(pred.shape)


def run(p, root, key, smoke):
    import torch
    from scripts import train_v4 as training
    from scripts.run_seeds_20261106 import context, nonfinite_gradient_guard
    from experiments.extension_baselines_20261103 import train_merlin, merlin_student_smoke
    cfg = p['configs'][key]
    assert (root / 'windows.json').is_file()
    probe_path = root / 'preflight' / (key + '.json')
    if not smoke:
        assert read(probe_path)['plan_sha256'] == p['plan_sha256']
    out = root / ('preflight_temp' if smoke else 'runs') / key
    evidence = {}
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    def train_fn(config, output_root, device, plan, resume, smoke, max_train_batches, max_validation_batches):
        with nonfinite_gradient_guard(training):
            original = training.train_one_epoch

            def epoch(session, optimizer, epoch, **kwargs):
                if epoch == 0:
                    print('Starting training batches', session.model_name, session.args.pred_len,
                          'batch', session.args.batch_size, flush=True)
                result = original(session, optimizer, epoch, **kwargs)
                if smoke:
                    assert result['batches'] and not result['skipped'] and not result['nonfinite_gradient_steps']
                    evidence['output_shape'] = check_prediction(session)
                    evidence['parameters'] = sum(v.numel() for v in session.model.parameters())
                    if session.model_name == 'Merlin':
                        import copy
                        from dataclasses import replace
                        student_session = replace(session, model=copy.deepcopy(session.model))
                        evidence['student'] = merlin_student_smoke(student_session, batches=2)
                return result

            with patch.object(training, 'train_one_epoch', epoch):
                return training.train(config, output_root, device=device, seed=32, num_workers=0, plan=plan,
                      save=not smoke, resume=resume, collect_development_table=not smoke,
                      max_epochs=1 if smoke else None, max_train_batches=max_train_batches,
                      max_validation_batches=max_validation_batches)

    kwargs = dict(device='cuda:0', smoke=smoke, resume=not smoke,
                  max_train_batches=2 if smoke else None, max_validation_batches=2 if smoke else None)
    with context(cfg['model']):
        if cfg['model'] == 'Merlin':
            report = train_merlin(train_fn, ROOT / cfg['path'], out, p, **kwargs)
        else:
            report = train_fn(ROOT / cfg['path'], out, plan=p, **kwargs)
    if smoke:
        evidence.update(peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                        seconds=time.monotonic()-started, plan_sha256=p['plan_sha256'])
        write(probe_path, evidence)
        print('Probe passed', key, evidence['output_shape'], evidence['peak_mib'], 'MiB', flush=True)
    else:
        write(root / 'completed' / (key + '.json'), dict(run_directory=report['run_directory'],
              best_epoch=report['best_epoch'], plan_sha256=p['plan_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'audit', 'probe', 'train'))
    parser.add_argument('key', nargs='?')
    args = parser.parse_args()
    os.chdir(ROOT)
    plan = freeze() if args.action == 'freeze' else checked_plan()
    output = OUT / plan['plan_sha256']
    if args.action == 'freeze':
        print(output)
    elif args.action == 'audit':
        audit_windows(plan, output)
    else:
        run(plan, output, args.key, args.action == 'probe')
