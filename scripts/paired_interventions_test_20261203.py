"""2026-12-03: the paired interventions of Sections 4.5, 4.6 and 4.8 on the TEST split (exploratory).

Authority: user, 2026-12-03 ("4.5/4.6/4.8用测试集跑一下看看结果怎么样"), given after the validation results with
the one-per-group representatives were known. Whether the paper reports this split is the author's decision; the
validation results stay as they are.

Only the split changes. Fixed before this run, and identical to the validation run:
  * models and seed-32 checkpoints: paper/experiments_20261203/interventions/validation/<DS>/selection.json
    (ALFNet, MoGERNN, Merlin, STBP, PatchSTG); nothing is reselected;
  * window rule, focal-node draw (seed 20261113), the 20 arms and the batch size:
    scripts/paired_interventions_20261113.py (windows, run);
  * the state-consistent layout arms of ALFNet: scripts/layout_state_consistent_20261113.py (state, intervene).
Per checkpoint: replay the stored validation table (must match), then build the test context once as
scripts/test_seeds_20261106.py does (seed 32, i.e. the T half of the protocol pool) and run the arms on the
fault-track test windows. Test numbers are not used to select models, checkpoints, windows or arms.
Outputs: paper/experiments_20261203/interventions/test/<DS>/ (windows.json, <model>.npz, <model>_audit.json,
COMPLETE.json) and paper/experiments_20261203/interventions_state/test/<DS>/ALFNet.npz (+ audit).
Mode: run [--dataset D]; several workers may share the datasets (one lock per dataset and model).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_release import read, sha, write  # noqa: E402
from scripts import paired_interventions_20261113 as base  # noqa: E402
from scripts import layout_state_consistent_20261113 as layout  # noqa: E402

VAL = ROOT / 'paper/experiments_20261203/interventions/validation'
OUT = ROOT / 'paper/experiments_20261203/interventions/test'
STATE = ROOT / 'paper/experiments_20261203/interventions_state/test'
DATASETS = base.DATASETS
AUTHORITY = '2026-12-03 user: "4.5/4.6/4.8用测试集跑一下看看结果怎么样"'


def open_test(ds, s, cp, r):
    """Validation replay first; then the test context and dataset of seed 32 (as test_seeds_20261106.worker)."""
    from data_provider.v4_lifecycle_loader import V4LifecycleDataset
    from experiments.v4_validation_collector import collect_validation_table
    from lib.runtime_context import build_runtime_context
    from lib.v4_seeds import seed_process
    from scripts.eval_release import validation_agrees
    seed = s.seed_contract['derived']['training_runtime']
    seed_process(seed)
    ok, delta = validation_agrees(collect_validation_table(s, epoch=cp['epoch']), r['table'])
    assert ok, (ds, r['checkpoint'], delta)
    seed_process(seed)
    ctx = build_runtime_context(ds, 'test', seed=32)
    assert ctx.static_asset_hash() == cp['static_asset_hash']
    assert np.array_equal(ctx.known_nodes, s.train_context.known_nodes)
    data = V4LifecycleDataset(ctx, ROOT / s.args.data_path, input_len=s.args.input_len, pred_len=s.args.pred_len,
                              slide_step=s.args.slide_step, freq=s.args.freq,
                              seed=s.seed_contract['derived']['train_schedule'], epoch=0, scaler=dict(cp['scaler']),
                              validation_seed=s.args.lcbt_validation_seed)
    assert data.context.phase == 'test'
    return ctx, data, delta


def predict(s, cp, ctx, items, device):
    import torch
    from torch.utils.data import default_collate
    from experiments import v4_runner as vr
    batch = vr.to_device(default_collate(items), device)
    teacher = vr.build_model_teacher_mask(s, batch, cp['epoch'], False)
    assert not teacher.any()
    with torch.inference_mode():
        out = vr._forward(s, batch, ctx, cp['epoch'], teacher)['pred'].cpu().numpy()
    assert np.isfinite(out).all()
    return out


def run_model(ds, model, r, device='cuda:0'):
    import torch
    from experiments import v4_runner as vr
    from scripts.analyze_observation_support import INPUT_FIELDS, LAYOUTS, arms, intervene, layout_mask
    dest = OUT / ds
    arm_list = list(arms())
    cp = torch.load(ROOT / r['checkpoint'], map_location='cpu', weights_only=False)
    assert sha(ROOT / r['checkpoint']) == r['checkpoint_sha256'] and cp['seed'] == 32 and cp['epoch'] == r['epoch']
    with base.context(model, r):
        s = vr.build_v4_session(ROOT / r['config'], device=device, run_seed=32, num_workers=0)
        assert cp['scaler'] == s.scaler and cp['static_asset_hash'] == s.train_context.static_asset_hash()
        assert cp['validation_exposure_hash'] == s.validation_context.exposure_hash()
        s.model.load_state_dict(cp['model_state'], strict=True)
        if model == 'Merlin':
            assert bool(s.model.teacher_ready)
        s.model.eval()
        ctx, data, delta = open_test(ds, s, cp, r)
        write(dest / 'opened' / f'{model}.json', dict(authority=AUTHORITY, checkpoint_sha256=r['checkpoint_sha256'],
                                                      test_exposure_hash=ctx.exposure_hash(), time=time.time()))
        wins = base.windows(data)
        try:  # every model must see the same windows
            with (dest / 'windows.json').open('x') as handle:
                json.dump(wins, handle)
        except FileExistsError:
            pass
        assert read(dest / 'windows.json') == wins
        std, mean = float(data.scaler['std']), float(data.scaler['mean'])
        pred = np.zeros((len(arm_list), len(wins), 12), dtype=np.float32)
        target = np.zeros((len(wins), 12), dtype=np.float32)
        history = np.zeros((len(wins), 12), dtype=np.float32)
        q = np.zeros((len(arm_list), len(wins)), dtype=np.int16)
        for a, arm in enumerate(arm_list):
            for start in range(0, len(wins), base.BATCH):
                part = wins[start:start + base.BATCH]
                items = [intervene(data, x['index'], x['node'], arm['scenario'], arm['evidence'], arm['keep'])
                         for x in part]
                out = predict(s, cp, ctx, items, device)
                for j, (x, item) in enumerate(zip(part, items)):
                    n, w = x['node'], start + j
                    pred[a, w] = out[j, :, n, 0] * std + mean
                    q[a, w] = int(item['input_available_mask'][:, n].sum())
                    if arm['q'] >= 0:
                        assert q[a, w] == arm['q']
                    truth = item['target'][:, n, 0].numpy() * std + mean
                    if a == 0:
                        assert arm['condition'] == 'full' and q[a, w] == 12
                        target[w] = truth
                        history[w] = item['base_visible_input'][:, n, 0].numpy() * std + mean
                    else:
                        assert np.allclose(truth, target[w], atol=1e-4)
            print(ds, model, arm['condition'], flush=True)
        conditions = [x['condition'] for x in arm_list]
        if model == 'ALFNet':  # layout arms with a state that follows the visible readings (Section 4.6)
            state_arms = [(f'q{k}_{lay}', layout_mask(k, lay)) for k in (3, 6, 9) for lay in LAYOUTS]
            spred = np.zeros((len(state_arms), len(wins), 12), dtype=np.float32)
            roles = np.zeros((len(state_arms), 12), dtype=np.int64)
            ages = np.zeros((len(state_arms), 12), dtype=np.float32)
            for a, (name, keep) in enumerate(state_arms):
                roles[a], ages[a] = layout.state(keep)
                for start in range(0, len(wins), base.BATCH):
                    part = wins[start:start + base.BATCH]
                    items = [layout.intervene(data, x['index'], x['node'], keep) for x in part]
                    out = predict(s, cp, ctx, items, device)
                    for j, (x, item) in enumerate(zip(part, items)):
                        spred[a, start + j] = out[j, :, x['node'], 0] * std + mean
                        assert np.allclose(item['target'][:, x['node'], 0].numpy() * std + mean, target[start + j],
                                           atol=1e-4)
                print(ds, 'ALFNet state', name, flush=True)
            replay = {}
            for new, stored in (('q3_recent', 'join_3'), ('q6_recent', 'join_6'), ('q9_early', 'fault_3'),
                                ('q6_early', 'fault_6')):
                a = [n for n, _ in state_arms].index(new)
                replay[f'{new}~{stored}'] = float(np.abs(spred[a] - pred[conditions.index(stored)]).max())
            assert max(replay.values()) < 0.05, replay
            sdest = STATE / ds
            sdest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sdest / 'ALFNet.tmp.npz', pred=spred, target=target, roles=roles, ages=ages,
                                conditions=np.array([n for n, _ in state_arms]),
                                index=np.array([x['index'] for x in wins]), node=np.array([x['node'] for x in wins]))
            (sdest / 'ALFNet.tmp.npz').replace(sdest / 'ALFNet.npz')
            write(sdest / 'ALFNet_audit.json', dict(
                dataset=ds, model='ALFNet', checkpoint=r['checkpoint'], checkpoint_sha256=r['checkpoint_sha256'],
                epoch=int(cp['epoch']), windows=len(wins), arms=[n for n, _ in state_arms], split='test',
                test_accessed=True, authority=AUTHORITY, validation_replay_max_abs_difference=delta,
                replay_of_join_fault_arms_max_abs_difference=replay, state_rule=layout.__doc__.split('\n')[8:12]))
    path = dest / f'{model}.npz'
    np.savez_compressed(path.with_suffix('.tmp.npz'), pred=pred, target=target, history=history, q=q,
                        conditions=np.array(conditions), index=np.array([x['index'] for x in wins]),
                        node=np.array([x['node'] for x in wins]))
    path.with_suffix('.tmp.npz').replace(path)
    write(dest / f'{model}_audit.json', dict(
        dataset=ds, model=model, group=r['group'], checkpoint=r['checkpoint'], checkpoint_sha256=r['checkpoint_sha256'],
        config=r['config'], config_sha256=r['config_sha256'], epoch=int(cp['epoch']), windows=len(wins),
        arms=len(arm_list), teacher_forcing=0, split='test', window_seed=base.WINDOW_SEED, authority=AUTHORITY,
        validation_replay_max_abs_difference=delta, test_exposure_hash=ctx.exposure_hash(),
        input_fields=list(INPUT_FIELDS), test_accessed=True))
    del s, cp
    torch.cuda.empty_cache()


def run(datasets):
    import torch
    torch.set_num_threads(4)
    for ds in datasets:
        dest = OUT / ds
        dest.mkdir(parents=True, exist_ok=True)
        sel = read(VAL / ds / 'selection.json')
        assert sel['split'] == 'validation' and list(sel['models']) == ['ALFNet', 'MoGERNN', 'Merlin', 'STBP', 'PatchSTG']
        if not (dest / 'selection.json').exists():
            write(dest / 'selection.json', dict(sel, split='test', test_accessed=True, authority=AUTHORITY,
                                                selected_on='validation (copied unchanged)'))
        for model, r in sel['models'].items():
            if (dest / f'{model}.npz').exists():
                continue
            try:
                (dest / f'{model}.lock').open('x').close()
            except FileExistsError:
                continue
            run_model(ds, model, r)
        if all((dest / f'{m}.npz').exists() for m in sel['models']) and (STATE / ds / 'ALFNet.npz').exists():
            write(dest / 'COMPLETE.json', dict(models=list(sel['models']), windows=len(read(dest / 'windows.json')),
                                               split='test', test_accessed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run'])
    parser.add_argument('--dataset', choices=DATASETS)
    a = parser.parse_args()
    run([a.dataset] if a.dataset else list(DATASETS))
