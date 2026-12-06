"""2026-12-03: paired observation interventions (Sections 4.5, 4.6, 4.8) with one representative per group.

Validation only, seed-32 final weights, no training, no test access.

Changes from scripts/paired_interventions_20261113.py (the run procedure is reused unchanged):
  * representatives: one method per comparison group for all four datasets. Before this script, each
    dataset had its own pick. User decision 2026-12-03: "每类里面根据模型的总体表现只选一个即可".
    Rule, fixed before any intervention is run: within each group, the method whose validation
    LifeAvg MAE is lowest relative to the group's best, averaged over the four datasets, using the
    three-seed means. Validation only, so the rule is free of dataset scale and of test numbers.
    PatchSTG enters with the clip-5 runs (plan 67b3e9d8), which replace the old PatchSTG runs
    (D-20261202-PATCHSTG-CLIP5).
  * reuse: models whose seed-32 checkpoint is byte-identical to the one used on 2026-11-13 (same SHA256)
    are not re-run. Their npz, audit and the dataset's windows.json are copied from
    paper/experiments_20261113/interventions/validation/. Only the others run, through
    paired_interventions_20261113.run with OUT redirected here; the windows are rebuilt and must match
    the copied windows.json.
Outputs: paper/experiments_20261203/interventions/validation/<DATASET>/. Modes: select | run [--dataset D].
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
from scripts import run_patchstg_clip_20261202 as clip  # noqa: E402

OUT = ROOT / 'paper/experiments_20261203/interventions/validation'
OLD = old.OUT
DATASETS = old.DATASETS
GROUPS = old.GROUPS
OVERVIEW = ROOT / 'paper/latex_neurips_20261020/results_seeds2_20261110/seeds_overview_20261110b.json'
SEEDS = ('32', '42', '52')


def validation_lifeavg():
    """{model: {dataset: three-seed mean validation LifeAvg MAE}}, PatchSTG from the clip-5 runs."""
    summary = read(OVERVIEW)['summary']['validation']
    rows = read(clip.output(clip.check()) / 'validation_results.json')['rows']
    out = {}
    for members in GROUPS.values():
        for m in members:
            out[m] = {ds: statistics.fmean(
                rows[f'{ds}_PatchSTG_seed{s}']['best_validation_life_avg_mae'] if m == 'PatchSTG'
                else summary[ds][m]['LifeAvg/MAE']['values'][s] for s in SEEDS) for ds in DATASETS}
    return out


def representatives():
    scores = validation_lifeavg()
    picks, detail = {}, {}
    for g, members in GROUPS.items():
        best = {ds: min(scores[m][ds] for m in members) for ds in DATASETS}
        ratio = {m: statistics.fmean(scores[m][ds] / best[ds] for ds in DATASETS) for m in members}
        picks[g] = min(ratio, key=ratio.get)
        detail[g] = dict(three_seed_validation_lifeavg_mae={m: scores[m] for m in members},
                         mean_ratio_to_group_best=ratio)
    return picks, detail


def clip_seed32(ds):
    p = clip.check()
    row = read(clip.output(p) / 'validation_results.json')['rows'][f'{ds}_PatchSTG_seed32']
    return dict(config=row['path'], config_sha256=row['sha256'], checkpoint=row['checkpoint'],
                checkpoint_sha256=row['checkpoint_sha256'], epoch=row['best_epoch'], table=row['table'],
                study_context=None, plan=str(clip.PLAN.relative_to(ROOT)), second=False)


def select():
    picks, detail = representatives()
    rows = old.final_seed32()
    for ds in DATASETS:
        dest = OUT / ds
        dest.mkdir(parents=True, exist_ok=True)
        assert not (dest / 'selection.json').exists()
        models = {'ALFNet': dict(rows[(ds, 'ALFNet')], group='ours')}
        for g, m in picks.items():
            models[m] = dict(clip_seed32(ds) if m == 'PatchSTG' else rows[(ds, m)], group=g)
        previous = read(OLD / ds / 'selection.json')['models']
        reused = []
        for m, r in models.items():
            assert sha(ROOT / r['checkpoint']) == r['checkpoint_sha256'] and sha(ROOT / r['config']) == r['config_sha256']
            if m in previous and previous[m]['checkpoint_sha256'] == r['checkpoint_sha256']:
                audit = read(OLD / ds / f'{m}_audit.json')
                assert audit['checkpoint_sha256'] == r['checkpoint_sha256'] and not audit['test_accessed']
                for name in (f'{m}.npz', f'{m}_audit.json'):
                    shutil.copy2(OLD / ds / name, dest / name)
                reused.append(m)
        shutil.copy2(OLD / ds / 'windows.json', dest / 'windows.json')
        write(dest / 'selection.json', dict(
            dataset=ds, rule='one method per comparison group for all datasets: lowest mean over the four datasets of '
                             'three-seed validation LifeAvg MAE / group best (user 2026-12-03)',
            group_scores=detail, models=models, reused_from=str(OLD.relative_to(ROOT)), reused=reused,
            split='validation', test_accessed=False))
        print(ds, {m: r['group'] for m, r in models.items()}, 'reused', reused)


def run(datasets):
    for ds in datasets:
        with patch.object(old, 'OUT', OUT):
            old.run(ds)
        assert (OUT / ds / 'COMPLETE.json').exists(), ds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['select', 'run'])
    parser.add_argument('--dataset', choices=DATASETS)
    a = parser.parse_args()
    select() if a.mode == 'select' else run([a.dataset] if a.dataset else list(DATASETS))
