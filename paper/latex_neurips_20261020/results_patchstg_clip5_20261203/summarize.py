"""Old vs clip-5 PatchSTG, test and validation, without invoking a model or opening a dataset.

Inputs (all frozen):
* seeds_overview_20261110b.json: per-seed 33-cell values of all 13 methods (test, validation).
* test plan 52414cb9 (scripts/test_patchstg_clip_20261203.py): the 12 new main test tables,
  and the new paired-horizon results PatchSTG_H12/H24/H48.
* training plan 67b3e9d8 validation_results.json: the new validation tables.
* test plan cf13502e (metrla_horizons_test_20261128): the other five methods at H12/24/48.

Outputs here: overview_patchstg_clip5.json (first-place counts by the rules of
scripts/report_seeds_overview2_20261110.py, old vs new, and ALFNet-vs-PatchSTG gaps),
cells_patchstg_clip5.csv, full_window.csv and lead_mae.csv (same rows as
results_horizons_20261128, with the new PatchSTG). No figure is drawn here.
"""
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'scripts'))
from scripts.run_metrla_hparams import read, write  # noqa: E402
from scripts import test_patchstg_clip_20261203 as testing  # noqa: E402
from scripts import run_patchstg_clip_20261202 as clip  # noqa: E402

OVERVIEW = ROOT / 'paper/latex_neurips_20261020/results_seeds2_20261110/seeds_overview_20261110b.json'
OLD_HORIZONS = ROOT / 'paper/latex_neurips_20261020/results_horizons_20261128'
DATASETS = ('METRLA', 'PEMSBAY', 'PEMS04', 'PEMS08')
SEEDS = ('32', '42', '52')
COMPARISON = ('UIGNN', 'GinAR', 'MoGERNN', 'SLPF', 'STGCN', 'STID', 'PatchSTG', 'STBP', 'Merlin', 'STONE',
              'MCPST', 'MetaDG')
RULES = {'mean_vs_mean': None, 'matched_seed32': '32', 'matched_seed42': '42', 'matched_seed52': '52'}
HORIZON_MODELS = ('ALFNet', 'MoGERNN', 'Merlin', 'PatchSTG', 'STBP', 'STGCN')
METRICS = ('MAE', 'RMSE', 'MAPE')


def flat(table):
    return {f'{g}/{k}': m[k] for part in ('main', 'phase') for g, m in table[part].items() for k in METRICS}


def new_patchstg():
    """{split: {dataset: {seed: {cell: value}}}} of the clip-5 runs."""
    p = testing.check()
    root = testing.output(p)
    assert read(root / 'COMPLETE.json')['passed']
    tp = clip.check()
    val = read(clip.output(tp) / 'validation_results.json')
    out = {'test': {}, 'validation': {}}
    for key, e in p['entries'].items():
        if e['procedure'] != 'main':
            continue
        t = read(root / f'{key}.json')
        assert t['passed'] and t['checkpoint_sha256'] == e['checkpoint_sha256'] and t['split'] == 'test'
        assert read(root / 'validation' / f'{key}.json')['passed']
        out['test'].setdefault(e['dataset'], {})[str(e['seed'])] = flat(t['table'])
        out['validation'].setdefault(e['dataset'], {})[str(e['seed'])] = flat(val['rows'][key]['table'])
    return p, out


def first_counts(summary, split, patch=None):
    """report_seeds_overview2_20261110.first_counts: ALFNet strictly below every comparison method."""
    def value(d, m, cell, seed):
        if m == 'PatchSTG' and patch is not None:
            return patch[split][d][seed][cell]
        return summary[split][d][m][cell]['values'][seed]

    def mean(d, m, cell):
        return statistics.fmean(value(d, m, cell, s) for s in SEEDS)
    out = {}
    for rule, seed in RULES.items():
        per = {}
        for d in DATASETS:
            won, lost = 0, {}
            for cell in summary[split][d]['ALFNet']:
                a = mean(d, 'ALFNet', cell) if seed is None else value(d, 'ALFNet', cell, seed)
                ref = {m: (mean(d, m, cell) if seed is None else value(d, m, cell, seed)) for m in COMPARISON}
                best = min(ref, key=ref.get)
                if a < ref[best]:
                    won += 1
                else:
                    lost.setdefault(best, []).append(cell)
            per[d] = dict(first=won, of=33, cells_won_by_others=lost)
        out[rule] = dict(per_dataset=per, total=sum(v['first'] for v in per.values()), of=132,
                         every_dataset_ge_27=all(v['first'] >= 27 for v in per.values()))
    return out


def main_tables():
    overview = read(OVERVIEW)
    summary = overview['summary']
    p, patch = new_patchstg()
    counts = {split: dict(old=first_counts(summary, split), new=first_counts(summary, split, patch))
              for split in ('test', 'validation')}
    old_test = overview['first_place']['test']['mean_vs_mean']['per_dataset']
    assert {d: v['first'] for d, v in counts['test']['old']['mean_vs_mean']['per_dataset'].items()} == \
        {d: v['first'] for d, v in old_test.items()}, 'old counts must reproduce the frozen overview'
    rows = []
    for split in ('test', 'validation'):
        for d in DATASETS:
            for cell in summary[split][d]['ALFNet']:
                a = summary[split][d]['ALFNet'][cell]['mean']
                old = summary[split][d]['PatchSTG'][cell]['mean']
                vals = [patch[split][d][s][cell] for s in SEEDS]
                new = statistics.fmean(vals)
                others = {m: summary[split][d][m][cell]['mean'] for m in COMPARISON if m != 'PatchSTG'}
                best_other = min(others, key=others.get)
                rows.append(dict(split=split, dataset=d, cell=cell, ALFNet=a, PatchSTG_old=old, PatchSTG_new=new,
                                 PatchSTG_new_std=statistics.stdev(vals),
                                 PatchSTG_new_32=vals[0], PatchSTG_new_42=vals[1], PatchSTG_new_52=vals[2],
                                 best_other_baseline=best_other, best_other_value=others[best_other],
                                 alf_vs_new_pct=100 * (new - a) / a, alf_beats_new=a < new,
                                 alf_vs_old_pct=100 * (old - a) / a))
    with (HERE / 'cells_patchstg_clip5.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return p, counts, rows


def horizons(p):
    import importlib.util  # results_horizons_20261128/summarize.py: comparison() and the frozen old plan
    spec = importlib.util.spec_from_file_location('old_horizon_summary', OLD_HORIZONS / 'summarize.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_plan = read(ROOT / old.PLAN)
    old_root = ROOT / old.OUT / old_plan['plan_sha256']
    new_root = testing.output(p)
    data = {}
    for h in (12, 24, 48):
        for m in HORIZON_MODELS:
            key = f'{m}_H{h}'
            src = new_root if m == 'PatchSTG' else old_root
            r = read(src / 'results' / f'{key}.json')
            assert r['key'] == key and r['seed'] == 32 and read(src / 'validation' / f'{key}.json')['passed']
            if m == 'PatchSTG':
                assert r['plan_sha256'] == p['plan_sha256']
                assert all(v for k, v in read(new_root / 'paired_check' / f'{key}.json').items() if k != 'reference')
            data[key] = r
    for name in ('samples', 'test_exposure_hash', 'origins_sha256', 'schedule_sha256'):
        assert len({r[name] for r in data.values()}) == 1, name
    rows, leads = [], []
    for h in (12, 24, 48):
        tables = {m: data[f'{m}_H{h}']['table'] for m in HORIZON_MODELS}
        for section, names in [('main', ('LifeAvg', 'Steady', 'Join', 'Fault', 'Unseen')),
                               ('phase', ('Cold', 'Warm', 'Ready', 'Onset', 'Decay', 'Outage'))]:
            for name in names:
                counts = [tables[m][section][name] for m in HORIZON_MODELS]
                assert all(c[k] == counts[0][k] for c in counts for k in ('valid_target_count', 'origin_count'))
                for metric in METRICS:
                    rows.append(dict(horizon=h, section=section, row=name, metric=metric,
                                     **old.comparison({m: tables[m][section][name][metric] for m in HORIZON_MODELS}),
                                     valid_targets=counts[0]['valid_target_count'], origins=counts[0]['origin_count']))
    for step in range(1, 49):
        for name in ('LifeAvg', 'Steady', 'Join', 'Fault', 'Unseen'):
            cells = {m: data[f'{m}_H48']['leads'][str(step)][name] for m in HORIZON_MODELS}
            assert len({(c['valid_target_count'], c['origin_count']) for c in cells.values()}) == 1
            leads.append(dict(step=step, minutes=step * 5, row=name, metric='MAE',
                              **old.comparison({m: c['MAE'] for m, c in cells.items()}),
                              valid_targets=cells['ALFNet']['valid_target_count'],
                              origins=cells['ALFNet']['origin_count']))
    assert len(rows) == 99 and len(leads) == 240
    for filename, table in (('full_window.csv', rows), ('lead_mae.csv', leads)):
        with (HERE / filename).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    summary = {}
    for hs in ((12,), (24,), (48,), (24, 48)):
        subset = [r for r in rows if r['horizon'] in hs]
        summary[str(hs)] = dict(first=sum(r['alf_strict_first'] for r in subset), of=len(subset))
    lifeavg = {r['horizon']: dict(ALFNet=r['ALFNet'], PatchSTG=r['PatchSTG'], best_baseline=r['best_baseline'],
                                  improvement_pct=r['improvement_pct'])
               for r in rows if r['row'] == 'LifeAvg' and r['metric'] == 'MAE'}
    return dict(first=summary, lifeavg_mae=lifeavg)


def main():
    p, counts, rows = main_tables()
    hz = horizons(p)
    out = dict(test_plan_sha256=p['plan_sha256'], training_plan_sha256=p['training_plan_sha256'],
               first_place=counts, horizons=hz,
               alfnet_beats_patchstg={split: {d: dict(
                   old=sum(r['alf_vs_old_pct'] > 0 for r in rows if r['split'] == split and r['dataset'] == d),
                   new=sum(r['alf_beats_new'] for r in rows if r['split'] == split and r['dataset'] == d))
                   for d in DATASETS} for split in ('test', 'validation')},
               note='first_place rules as scripts/report_seeds_overview2_20261110.py; old = frozen overview')
    write(HERE / 'overview_patchstg_clip5.json', out)
    for split in ('test', 'validation'):
        for era in ('old', 'new'):
            c = counts[split][era]['mean_vs_mean']
            print(split, era, {d: v['first'] for d, v in c['per_dataset'].items()}, c['total'], c['every_dataset_ge_27'])
    print('ALFNet beats PatchSTG', out['alfnet_beats_patchstg'])
    print('horizons', hz)


if __name__ == '__main__':
    main()
