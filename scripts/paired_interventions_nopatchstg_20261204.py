"""2026-12-04: paired interventions of Sections 4.5, 4.6 and 4.8 without PatchSTG.

Authority: user, 2026-12-04 ("导师决定把PatchSTG从论文的对比算法里删除掉 ... 相关实验图和数据也需要更新").
PatchSTG is no longer a comparison method of the paper. The representative rule of
scripts/paired_interventions_20261203.py is applied unchanged to the remaining members of each group:
three-seed validation LifeAvg MAE divided by the group's best, averaged over the four datasets, lowest wins.
Only the backbone group changes. Without PatchSTG its ratios are STID 1.0175, MetaDG 1.0244, STGCN 1.0310,
so STID replaces PatchSTG. The other three representatives (MoGERNN, Merlin, STBP) are unchanged.

Reuse. ALFNet, MoGERNN, Merlin and STBP keep their seed-32 checkpoints. Their npz, audit and windows files
are copied from paper/experiments_20261203/interventions/{validation,test}/ after the checkpoint SHA256 of
each copied file is checked against the selection. Only STID runs:
  * validation: paired_interventions_20261113.run with OUT redirected (validation replay first);
  * test: paired_interventions_test_20261203.run_model with OUT redirected (validation replay first, then
    the seed-32 test context). The test split stays exploratory, as on 2026-12-03 ("4.5/4.6/4.8用测试集跑一下
    看看结果怎么样"); test numbers are not used to select models, checkpoints, windows or arms.
Outputs: paper/experiments_20261204/interventions/{validation,test}/<DATASET>/.
Modes: select | run [--dataset D] | test [--dataset D].
"""
import argparse
import shutil
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_release import read, sha, write  # noqa: E402
from scripts import paired_interventions_20261113 as old  # noqa: E402
from scripts import paired_interventions_20261203 as v3  # noqa: E402
from scripts import paired_interventions_test_20261203 as t3  # noqa: E402

OUT = ROOT / 'paper/experiments_20261204/interventions'
VAL, TEST = OUT / 'validation', OUT / 'test'
V3_VAL, V3_TEST = v3.OUT, t3.OUT
DATASETS = old.DATASETS
REMOVED = 'PatchSTG'
GROUPS = {g: tuple(m for m in members if m != REMOVED) for g, members in old.GROUPS.items()}
AUTHORITY = '2026-12-04 user: remove PatchSTG from the comparison methods and update the related experiments'


def representatives():
    scores = v3.validation_lifeavg()
    picks, detail = {}, {}
    for g, members in GROUPS.items():
        best = {ds: min(scores[m][ds] for m in members) for ds in DATASETS}
        ratio = {m: statistics.fmean(scores[m][ds] / best[ds] for ds in DATASETS) for m in members}
        picks[g] = min(ratio, key=ratio.get)
        detail[g] = dict(three_seed_validation_lifeavg_mae={m: scores[m] for m in members},
                         mean_ratio_to_group_best=ratio)
    return picks, detail


def copy_reused(src, dest, models, extra=()):
    """Copy the files of every model whose checkpoint is the one in `models`; return the reused names."""
    reused = []
    for m, r in models.items():
        audit = src / f'{m}_audit.json'
        if not audit.exists() or read(audit)['checkpoint_sha256'] != r['checkpoint_sha256']:
            continue
        for name in (f'{m}.npz', f'{m}_audit.json') + tuple(x.format(m=m) for x in extra):
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / name, dest / name)
        reused.append(m)
    shutil.copy2(src / 'windows.json', dest / 'windows.json')
    return reused


def select():
    picks, detail = representatives()
    assert picks == dict(unseen='MoGERNN', incomplete='Merlin', shift='STBP', backbone='STID'), picks
    rows = old.final_seed32()
    for ds in DATASETS:
        dest = VAL / ds
        dest.mkdir(parents=True, exist_ok=True)
        assert not (dest / 'selection.json').exists()
        models = {'ALFNet': dict(rows[(ds, 'ALFNet')], group='ours')}
        for g, m in picks.items():
            models[m] = dict(rows[(ds, m)], group=g)
        previous = read(V3_VAL / ds / 'selection.json')['models']
        for m, r in models.items():
            assert sha(ROOT / r['checkpoint']) == r['checkpoint_sha256'] and sha(ROOT / r['config']) == r['config_sha256']
            if m in previous:  # the four kept representatives use the very checkpoints of 2026-12-03
                assert previous[m]['checkpoint_sha256'] == r['checkpoint_sha256'], (ds, m)
        reused = copy_reused(V3_VAL / ds, dest, models)
        assert sorted(reused) == sorted(m for m in models if m != 'STID'), (ds, reused)
        write(dest / 'selection.json', dict(
            dataset=ds, rule='one method per comparison group for all datasets: lowest mean over the four datasets of '
                             'three-seed validation LifeAvg MAE / group best (user 2026-12-03); PatchSTG removed from '
                             'the comparison methods (user 2026-12-04)',
            removed=[REMOVED], group_scores=detail, models=models, reused_from=str(V3_VAL.relative_to(ROOT)),
            reused=reused, split='validation', test_accessed=False, authority=AUTHORITY))
        print(ds, {m: r['group'] for m, r in models.items()}, 'reused', reused)


def run(datasets):
    for ds in datasets:
        with patch.object(old, 'OUT', VAL):
            old.run(ds)
        assert (VAL / ds / 'COMPLETE.json').exists(), ds


def test(datasets):
    import torch
    torch.set_num_threads(4)
    for ds in datasets:
        dest = TEST / ds
        dest.mkdir(parents=True, exist_ok=True)
        sel = read(VAL / ds / 'selection.json')
        assert sel['split'] == 'validation' and list(sel['models']) == ['ALFNet', 'MoGERNN', 'Merlin', 'STBP', 'STID']
        if not (dest / 'selection.json').exists():
            write(dest / 'selection.json', dict(sel, split='test', test_accessed=True, authority=AUTHORITY,
                                                selected_on='validation (copied unchanged)'))
            reused = copy_reused(V3_TEST / ds, dest, sel['models'], extra=('opened/{m}.json',))
            assert sorted(reused) == sorted(m for m in sel['models'] if m != 'STID'), (ds, reused)
        if not (dest / 'STID.npz').exists():
            with patch.object(t3, 'OUT', TEST), patch.object(t3, 'AUTHORITY', AUTHORITY):
                t3.run_model(ds, 'STID', sel['models']['STID'])
        assert all((dest / f'{m}.npz').exists() for m in sel['models'])
        write(dest / 'COMPLETE.json', dict(models=list(sel['models']), windows=len(read(dest / 'windows.json')),
                                           split='test', test_accessed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['select', 'run', 'test'])
    parser.add_argument('--dataset', choices=DATASETS)
    a = parser.parse_args()
    chosen = [a.dataset] if a.dataset else list(DATASETS)
    {'select': select, 'run': lambda: run(chosen), 'test': lambda: test(chosen)}[a.mode]()
