"""2026-12-05: E1 (Unseen targets whose neighbours join or fail) and E2 (four states in one window), TEST split.

Authority: user, 2026-12-05 ("执行 E1 和 E2"), approving the plan in
paper/latex_neurips_20261020/notes/INTRO_THREE_CHALLENGES_PLAN_20261205_CN.md section 4.
Inference only: frozen seed-32 checkpoints of ALFNet and the four representatives (MoGERNN, Merlin, STBP, STID),
exactly those of paper/experiments_20261204/interventions/test/<DS>/selection.json (Sections 4.5-4.8). No training.
Every checkpoint first replays its stored validation table (must match), as in Sections 4.5-4.8.

Fixed before any model is run (`register` writes design.json; `run` refuses a schedule that differs):
  E1  windows: every Unseen (zero_history) entry of the seed-32 test schedule; targets: its Unseen cohort.
      neighbours: one-hop neighbours (either direction) of the cohort that the test phase may read, minus the cohort.
      arms: N0 (protocol), J3, J6 (neighbours join, last 3/6 steps readable), F3, F6, F12 (neighbours fail, last
      3/6/12 steps dark), Mix6 (half of the neighbours J6, half F6, fixed permutation per window).
  E2  windows: every window of the seed-32 test schedule. Per window, cohorts of round(5% N) nodes each:
      Unseen and Join from the test held-out nodes, Fault and Steady from the known nodes; clustered on even
      windows, scattered on odd ones (protocol selectors, exposure-balanced); Join and Fault m from a balanced
      1..12 quota. Every other node keeps its protocol state.
  Join/Fault follow Section 3.2: roles and state progress move with the readings (rule R21).
Metrics: pooled over target elements whose target is naturally available: MAE, RMSE, MAPE (denominator
max(|y|, 1e-6), as the paper). Windows are the bootstrap unit (2,000 resamples, seed 20261113).
Outputs: paper/experiments_20261205/neighbor_mixed/test/<DS>/.
Modes: register | run --dataset D [--models a,b] | summarize.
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

OUT = ROOT / 'paper/experiments_20261205/neighbor_mixed/test'
SEL = ROOT / 'paper/experiments_20261204/interventions/test'
DATASETS = ('METRLA', 'PEMSBAY', 'PEMS04', 'PEMS08')
FOLDERS = {'METRLA': 'METR-LA', 'PEMSBAY': 'PEMS-BAY', 'PEMS04': 'PEMS04', 'PEMS08': 'PEMS08'}
MODELS = ('ALFNet', 'MoGERNN', 'Merlin', 'STBP', 'STID')
E1_ARMS = ('N0', 'J3', 'J6', 'F3', 'F6', 'F12', 'Mix6')
E2_GROUPS = ('Unseen', 'Steady', 'Join', 'Fault')
SEED = 20261205
BOOT_SEED, BOOT = 20261113, 2000
BATCH = 32
L = 12
AUTHORITY = '2026-12-05 user: "执行 E1 和 E2"'


# ---------------------------------------------------------------- design (no model)
def test_dataset(ds):
    from data_provider.v4_lifecycle_loader import V4LifecycleDataset
    from lib.runtime_context import build_runtime_context
    ctx = build_runtime_context(ds, 'test', seed=32)
    data = V4LifecycleDataset(ctx, ROOT / f'data_v4/{FOLDERS[ds]}/raw_data.pkl', input_len=L, pred_len=12,
                              slide_step=1, freq='min', seed=0, epoch=0, validation_seed=12026)
    return ctx, data


def neighbours(adjacency):
    a = np.nan_to_num(np.abs(np.asarray(adjacency, dtype=np.float64)))
    np.fill_diagonal(a, 0)
    und = (a > 0) | (a.T > 0)
    return [np.flatnonzero(und[i]) for i in range(len(a))]


def schedule_digest(data):
    keys = ('scenario', 'evidence_steps', 'changed_nodes')
    return sha_text(json.dumps([[e[k] for k in keys] for e in data.schedule]) + json.dumps(data.origins.tolist()))


def sha_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def pick(pool, size, mode, exposure, rng, degree, hops, seed_stratum):
    from data_provider.v4_schedule import _degree_strata_for, _select_clustered_nodes, _select_scattered_nodes
    pool = np.asarray(sorted(pool), dtype=np.int64)
    strata = _degree_strata_for(degree, pool)
    local_exposure = exposure[pool].copy()
    if mode == 'clustered':
        local = _select_clustered_nodes(hops[np.ix_(pool, pool)], strata, local_exposure, rng, size, seed_stratum)
    else:
        local = _select_scattered_nodes(strata, local_exposure, rng, size)
    chosen = sorted(int(pool[i]) for i in local)
    exposure[np.asarray(chosen, dtype=np.int64)] += 1
    return chosen


def design(ds):
    from data_provider.v4_schedule import global_evidence_quota, topology_statistics
    ctx, data = test_dataset(ds)
    nb = neighbours(ctx.adjacency.numpy())
    scope = set(ctx.signal_scope.tolist())
    # E1
    e1 = []
    for i, e in enumerate(data.schedule):
        if e['scenario'] != 'zero_history':
            continue
        cohort = set(e['changed_nodes'])
        near = sorted({int(j) for c in cohort for j in nb[c]} - cohort & scope)
        perm = np.random.default_rng(SEED + i).permutation(len(near))
        half = len(near) // 2
        e1.append(dict(index=i, cohort=sorted(cohort), neighbours=near,
                       mix_join=sorted(near[k] for k in perm[:half]), mix_fault=sorted(near[k] for k in perm[half:])))
    # E2
    degree, hops = topology_statistics(ctx.adjacency.numpy())
    n = ctx.num_nodes
    size = max(1, int(round(0.05 * n)))
    held, known = set(ctx.test_unseen.tolist()), set(ctx.known_nodes.tolist())
    assert 2 * size <= len(held) and 2 * size <= len(known), (ds, size, len(held))
    rng = np.random.default_rng(SEED)
    exposure = np.zeros(n, dtype=np.int64)
    windows = len(data.schedule)
    m_join = global_evidence_quota(windows, L, rotation=0)[rng.permutation(windows)]
    m_fault = global_evidence_quota(windows, L, rotation=1)[rng.permutation(windows)]
    e2 = []
    for i in range(windows):
        mode = 'clustered' if i % 2 == 0 else 'scattered'
        u = pick(held, size, mode, exposure, rng, degree, hops, i)
        j = pick(held - set(u), size, mode, exposure, rng, degree, hops, i + 1)
        f = pick(known, size, mode, exposure, rng, degree, hops, i + 2)
        s = pick(known - set(f), size, mode, exposure, rng, degree, hops, i + 3)
        e2.append(dict(index=i, mode=mode, Unseen=u, Join=j, Fault=f, Steady=s,
                       m_join=int(m_join[i]), m_fault=int(m_fault[i])))
    return dict(dataset=ds, schedule_sha256=schedule_digest(data), nodes=n, cohort_size=size,
                test_heldout=len(held), known=len(known), e1=e1, e2=e2)


def register():
    for ds in DATASETS:
        dest = OUT / ds
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / 'design.json'
        assert not path.exists(), path
        d = design(ds)
        d.update(authority=AUTHORITY, e1_arms=E1_ARMS, e2_groups=E2_GROUPS, seed=SEED, registered=time.time(),
                 script_sha256=sha(Path(__file__)))
        write(path, d)
        print(ds, 'E1 windows', len(d['e1']), 'mean neighbours %.1f' % np.mean([len(x['neighbours']) for x in d['e1']]),
              'E2 windows', len(d['e2']), 'cohort', d['cohort_size'], flush=True)


# ---------------------------------------------------------------- samples
def apply_events(roles, lifecycle, age, events):
    from data_provider.lifecycle_roles import ROLE_AAS, ROLE_FS, ROLE_NAS, ROLE_VS
    for kind, nodes, m in events:
        nodes = np.asarray(nodes, dtype=np.int64)
        if not len(nodes):
            continue
        cut = L - m
        ramp = np.arange(1, m + 1, dtype=np.float32)[:, None] / float(L) if m else None
        if kind == 'unseen':
            roles[:, nodes], lifecycle[:, nodes], age[:, nodes] = ROLE_VS, False, 0.0
        elif kind == 'join':
            roles[:, nodes], lifecycle[:, nodes], age[:, nodes] = ROLE_VS, False, 0.0
            roles[cut:, nodes], lifecycle[cut:, nodes], age[cut:, nodes] = ROLE_NAS, True, ramp
        elif kind == 'fault':
            roles[:, nodes], lifecycle[:, nodes], age[:, nodes] = ROLE_AAS, True, 1.0
            roles[cut:, nodes], lifecycle[cut:, nodes], age[cut:, nodes] = ROLE_FS, False, ramp
        else:
            raise ValueError(kind)


def sample(data, index, entry, events):
    original = type(data)._lifecycle_state

    def patched(entry_, scope):
        roles, lifecycle, age = original(data, entry_, scope)
        apply_events(roles, lifecycle, age, events)
        return roles, lifecycle, age

    data._lifecycle_state = patched
    try:
        return data._sample_from_entry(index, entry)
    finally:
        del data._lifecycle_state


def e1_events(w, arm):
    near = w['neighbours']
    if arm == 'N0':
        return []
    if arm == 'Mix6':
        return [('join', w['mix_join'], 6), ('fault', w['mix_fault'], 6)]
    return [('join' if arm[0] == 'J' else 'fault', near, int(arm[1:]))]


def e2_entry(data, w):
    e = data.schedule[w['index']]
    entry = dict(e, scenario='steady', changed_nodes=w['Steady'], evidence_steps=0, phase_id=-1)
    events = [('unseen', w['Unseen'], 0), ('join', w['Join'], w['m_join']), ('fault', w['Fault'], w['m_fault'])]
    return entry, events


def check_e1(data, w, arm, item, ref):
    import torch
    from data_provider.lifecycle_roles import ROLE_FS, ROLE_NAS, ROLE_VS
    from scripts.analyze_observation_support import INPUT_FIELDS
    c = torch.as_tensor(w['cohort'])
    for key in INPUT_FIELDS:
        if arm == 'N0':
            assert torch.equal(item[key], ref[key]), key
        assert torch.equal(item[key][:, c], ref[key][:, c]), key
    for key in ('target', 'target_available_mask', 'target_cohort_mask', 'loss_mask'):
        assert torch.equal(item[key], ref[key]), key
    assert not item['input_available_mask'][:, c].any()
    assert (item['lifecycle_role_ids'][:, c] == ROLE_VS).all()
    changed = set(w['neighbours'])
    others = torch.as_tensor([k for k in range(data.num_nodes) if k not in changed])
    for key in INPUT_FIELDS:
        assert torch.equal(item[key][:, others], ref[key][:, others]), key
    for kind, nodes, m in e1_events(w, arm):
        nodes = torch.as_tensor(nodes, dtype=torch.long)
        if not len(nodes):
            continue
        avail, roles = item['input_available_mask'][:, nodes], item['lifecycle_role_ids'][:, nodes]
        if kind == 'join':
            assert not avail[:L - m].any() and (roles[L - m:] == ROLE_NAS).all() and (roles[:L - m] == ROLE_VS).all()
        else:
            assert not avail[L - m:].any() and (roles[L - m:] == ROLE_FS).all()
        assert torch.equal(avail, avail & ref['input_available_mask'][:, nodes])


def check_e2(data, w, item):
    from data_provider.lifecycle_roles import ROLE_AAS, ROLE_FS, ROLE_NAS, ROLE_VS
    av, ro = item['input_available_mask'], item['lifecycle_role_ids']
    u, j, f, s = (np.asarray(w[g]) for g in ('Unseen', 'Join', 'Fault', 'Steady'))
    mj, mf = w['m_join'], w['m_fault']
    assert not av[:, u].any() and (ro[:, u] == ROLE_VS).all()
    assert not av[:L - mj, j].any() and (ro[L - mj:, j] == ROLE_NAS).all()
    assert not av[L - mf:, f].any() and (ro[L - mf:, f] == ROLE_FS).all() and (ro[:L - mf, f] == ROLE_AAS).all()
    assert (ro[:, s] == ROLE_AAS).all()
    start = int(item['origin'])
    assert not (av.numpy() & ~data.natural[start:start + L]).any()


# ---------------------------------------------------------------- run
def sums(pred, item, nodes, std, mean):
    """[sum |e|, sum e^2, sum ape, count] over the naturally available target elements of `nodes`."""
    nodes = np.asarray(nodes, dtype=np.int64)
    ok = item['target_available_mask'][:, nodes].numpy().astype(bool)
    truth = item['target'][:, nodes, 0].numpy() * std + mean
    fc = pred[:, nodes] * std + mean
    e = (fc - truth)[ok]
    t = truth[ok]
    return [float(np.abs(e).sum()), float((e ** 2).sum()),
            float((np.abs(e) / np.maximum(np.abs(t), 1e-6)).sum() * 100), float(ok.sum())]


def run_model(ds, model, r, d, device='cuda:0'):
    import torch
    from experiments import v4_runner as vr
    from scripts import paired_interventions_20261113 as base
    from scripts import paired_interventions_test_20261203 as t3
    dest = OUT / ds
    torch.set_num_threads(4)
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
        ctx, data, delta = t3.open_test(ds, s, cp, r)
        assert schedule_digest(data) == d['schedule_sha256'], 'test schedule differs from the registered design'
        write(dest / 'opened' / f'{model}.json', dict(authority=AUTHORITY, checkpoint_sha256=r['checkpoint_sha256'],
                                                      test_exposure_hash=ctx.exposure_hash(), time=time.time()))
        std, mean = float(data.scaler['std']), float(data.scaler['mean'])
        e1 = np.zeros((len(E1_ARMS), len(d['e1']), 4))
        for start in range(0, len(d['e1']), BATCH):
            part = d['e1'][start:start + BATCH]
            refs = [data[w['index']] for w in part]
            for a, arm in enumerate(E1_ARMS):
                items = [sample(data, w['index'], data.schedule[w['index']], e1_events(w, arm)) for w in part]
                if start == 0 or start % (BATCH * 20) == 0:
                    for w, item, ref in zip(part, items, refs):
                        check_e1(data, w, arm, item, ref)
                out = t3.predict(s, cp, ctx, items, device)
                for k, (w, item) in enumerate(zip(part, items)):
                    e1[a, start + k] = sums(out[k, :, :, 0], item, w['cohort'], std, mean)
            if start % (BATCH * 10) == 0:
                print(ds, model, 'E1', start, len(d['e1']), flush=True)
        e2 = np.zeros((len(d['e2']), len(E2_GROUPS), 4))
        for start in range(0, len(d['e2']), BATCH):
            part = d['e2'][start:start + BATCH]
            items = []
            for w in part:
                entry, events = e2_entry(data, w)
                items.append(sample(data, w['index'], entry, events))
                if start % (BATCH * 20) == 0:
                    check_e2(data, w, items[-1])
            out = t3.predict(s, cp, ctx, items, device)
            for k, (w, item) in enumerate(zip(part, items)):
                for g, group in enumerate(E2_GROUPS):
                    e2[start + k, g] = sums(out[k, :, :, 0], item, w[group], std, mean)
            if start % (BATCH * 20) == 0:
                print(ds, model, 'E2', start, len(d['e2']), flush=True)
        np.savez_compressed(dest / f'{model}.npz', e1=e1, e2=e2)
        write(dest / f'{model}_audit.json', dict(
            dataset=ds, model=model, checkpoint=r['checkpoint'], checkpoint_sha256=r['checkpoint_sha256'],
            config=r['config'], config_sha256=sha(ROOT / r['config']), epoch=int(cp['epoch']), seed=32,
            validation_replay_max_abs_difference=delta, test_exposure_hash=ctx.exposure_hash(),
            schedule_sha256=d['schedule_sha256'], design_sha256=sha(dest / 'design.json'),
            e1_windows=len(d['e1']), e2_windows=len(d['e2']), teacher_forcing=0, split='test',
            authority=AUTHORITY, script_sha256=sha(Path(__file__)), test_accessed=True))


def run(ds, models):
    dest = OUT / ds
    d = read(dest / 'design.json')
    sel = read(SEL / ds / 'selection.json')['models']
    assert tuple(sorted(sel)) == tuple(sorted(MODELS)), sel.keys()
    for m in models or MODELS:
        if (dest / f'{m}.npz').exists():
            print('skip', ds, m, flush=True)
            continue
        run_model(ds, m, sel[m], d)
        print('DONE', ds, m, flush=True)


# ---------------------------------------------------------------- summary
def metrics(x):
    """x[..., 4] summed over the leading window axis -> MAE, RMSE, MAPE."""
    t = x.sum(axis=0)
    return t[..., 0] / t[..., 3], np.sqrt(t[..., 1] / t[..., 3]), t[..., 2] / t[..., 3]


def summarize():
    rng = np.random.default_rng(BOOT_SEED)
    out = {}
    for ds in DATASETS:
        dest = OUT / ds
        res = {m: np.load(dest / f'{m}.npz') for m in MODELS}
        n1, n2 = res['ALFNet']['e1'].shape[1], res['ALFNet']['e2'].shape[0]
        b1, b2 = rng.integers(0, n1, (BOOT, n1)), rng.integers(0, n2, (BOOT, n2))
        e1 = {m: {arm: dict(zip(('MAE', 'RMSE', 'MAPE'), map(float, metrics(res[m]['e1'][a]))))
                  for a, arm in enumerate(E1_ARMS)} for m in MODELS}
        e2 = {m: {g: dict(zip(('MAE', 'RMSE', 'MAPE'), map(float, metrics(res[m]['e2'][:, k]))))
                  for k, g in enumerate(E2_GROUPS)} for m in MODELS}
        for m in MODELS:
            e2[m]['Mixed LifeAvg'] = {k: float(np.mean([e2[m][g][k] for g in E2_GROUPS])) for k in ('MAE', 'RMSE', 'MAPE')}
        diff1, diff2 = {}, {}
        for m in MODELS[1:]:
            diff1[m] = {}
            for a, arm in enumerate(E1_ARMS):
                x, y = res[m]['e1'][a], res['ALFNet']['e1'][a]
                boot = [(x[i].sum(0)[0] / x[i].sum(0)[3]) - (y[i].sum(0)[0] / y[i].sum(0)[3]) for i in b1]
                diff1[m][arm] = [float(e1[m][arm]['MAE'] - e1['ALFNet'][arm]['MAE']),
                                 float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
            diff2[m] = {}
            for k, g in enumerate(E2_GROUPS):
                x, y = res[m]['e2'][:, k], res['ALFNet']['e2'][:, k]
                boot = [(x[i].sum(0)[0] / x[i].sum(0)[3]) - (y[i].sum(0)[0] / y[i].sum(0)[3]) for i in b2]
                diff2[m][g] = [float(e2[m][g]['MAE'] - e2['ALFNet'][g]['MAE']),
                               float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        out[ds] = dict(e1_windows=n1, e2_windows=n2, e1=e1, e2=e2, e1_diff_vs_alfnet=diff1, e2_diff_vs_alfnet=diff2)
    # R20 counts (MAE): E1 event arms x datasets; E2 groups + Mixed LifeAvg x datasets x three metrics
    lowest1 = sum(min(MODELS, key=lambda m: out[ds]['e1'][m][arm]['MAE']) == 'ALFNet'
                  for ds in DATASETS for arm in E1_ARMS[1:])
    cells2 = [(ds, g, k) for ds in DATASETS for g in E2_GROUPS + ('Mixed LifeAvg',) for k in ('MAE', 'RMSE', 'MAPE')]
    lowest2 = sum(min(MODELS, key=lambda m: out[ds]['e2'][m][g][k]) == 'ALFNet' for ds, g, k in cells2)
    out['counts'] = dict(e1_event_arms_alfnet_lowest_mae=[int(lowest1), 4 * (len(E1_ARMS) - 1)],
                         e2_cells_alfnet_lowest=[int(lowest2), len(cells2)])
    write(OUT / 'summary.json', out)
    print(json.dumps(out['counts']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('register', 'run', 'summarize'))
    p.add_argument('--dataset', choices=DATASETS)
    p.add_argument('--models')
    a = p.parse_args()
    if a.mode == 'register':
        register()
    elif a.mode == 'run':
        run(a.dataset, a.models.split(',') if a.models else None)
    else:
        summarize()
