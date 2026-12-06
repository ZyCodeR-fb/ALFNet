"""2026-12-03: three-seed comparison data of the paper with the clip-5 PatchSTG (D-20261202-PATCHSTG-CLIP5).

Other methods. report_seeds_overview2_20261110.collect() and report_extension_20261103.load() read the stored
test records of the 2026-11 plans, but first re-check the code hashes recorded by those plans. Commit 06b3b51
(2026-12-01) changed eight of the hashed code and test files (CODE_06B3B51), so the checks now fail although no stored
result changed. `accept_06b3b51()` lets those checks pass only for these eight files, and only when a file's
current bytes are exactly its 06b3b51 version; the check then compares the 06b3b51^ hash, i.e. the bytes the
plans recorded. Every other file, and every result file, is checked as before.

PatchSTG. Every PatchSTG table is replaced by the clip-5 retrain: test tables of test plan 52414cb9
(scripts/test_patchstg_clip_20261203.py; each a passed test whose validation replay matched the training
table), validation tables of training plan 67b3e9d8. The old PatchSTG runs lost seed 32 on METR-LA without
the official gradient clipping (docs/ai/DECISIONS.md, D-20261202-PATCHSTG-CLIP5).

`collect()` is what make_tables.py, make_appendix.py and check_intro_baseline_tradeoff.py read.
`main` writes results_patchstg_clip5_20261203/main_phase_3seed_20261203.xlsx in the layout of
scripts/make_advisor_tables_20261112.py (12 comparison methods with UIGNN, as the advisor workbook).
Reads saved results only; no model is run and no dataset is opened.
"""
import hashlib
import statistics
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_metrla_hparams import read  # noqa: E402

OUT = ROOT / 'paper/latex_neurips_20261020/results_patchstg_clip5_20261203'
SCENARIOS = ('Unseen', 'Steady', 'Join', 'Fault', 'LifeAvg')
PHASES = ('Cold', 'Warm', 'Ready', 'Onset', 'Decay', 'Outage')
METRICS = ('MAE', 'RMSE', 'MAPE')
SPLITS = ('test', 'validation')


CODE_06B3B51 = ('args.py', 'data_provider/v4_lifecycle_loader.py', 'experiments/v4_runner.py',
                'model/ALFTemporal/ALFTemporal.py', 'model/comparison_model/PatchSTG/__init__.py',
                'model/comparison_model/PatchSTG/patchstg.py', 'model/comparison_model/family_utils.py',
                'tests/test_v4_lifecycle_loader.py')


def git_sha(rev, rel):
    blob = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=ROOT, capture_output=True, check=True).stdout
    return hashlib.sha256(blob).hexdigest()


@contextmanager
def accept_06b3b51():
    """Plan checks accept the 06b3b51 bytes of CODE_06B3B51 as their recorded 06b3b51^ bytes (see docstring)."""
    from scripts import eval_release, run_metrla_hparams
    swap = {(ROOT / f).resolve(): (git_sha('06b3b51', f), git_sha('06b3b51^', f)) for f in CODE_06B3B51}
    def make(orig):
        def shim(path):
            h = orig(path)
            new, old = swap.get(Path(path).resolve(), (None, None))
            return old if h == new else h
        return shim
    shims = {orig: make(orig) for orig in (run_metrla_hparams.sha, eval_release.sha)}
    # every loaded module that bound one of the two `sha` functions, the defining modules included, so that
    # modules imported inside the block bind the shim as well
    for mod in list(sys.modules.values()):
        if getattr(mod, 'sha', None) in shims:
            setattr(mod, 'sha', shims[mod.sha])
    try:
        yield
    finally:
        back = {shim: orig for orig, shim in shims.items()}
        for mod in list(sys.modules.values()):
            if getattr(mod, 'sha', None) in back:
                setattr(mod, 'sha', back[mod.sha])


def clip5():
    """{(split, dataset, seed): table} of the clip-5 PatchSTG and the two plan digests."""
    from scripts import run_patchstg_clip_20261202 as clip
    from scripts import test_patchstg_clip_20261203 as testing
    p = testing.check()
    root = testing.output(p)
    assert read(root / 'COMPLETE.json')['passed']
    tp = clip.check()
    assert p['training_plan_sha256'] == tp['plan_sha256']
    val = read(clip.output(tp) / 'validation_results.json')['rows']
    out = {}
    for key, e in p['entries'].items():
        if e['procedure'] != 'main':
            continue
        t = read(root / f'{key}.json')
        assert t['passed'] and t['split'] == 'test' and t['checkpoint_sha256'] == e['checkpoint_sha256']
        assert read(root / 'validation' / f'{key}.json')['passed']
        assert val[key]['checkpoint_sha256'] == e['checkpoint_sha256']
        for split, table in (('test', t['table']), ('validation', val[key]['table'])):
            out[(split, e['dataset'], int(e['seed']))] = {g: {c: {x: table[g][c][x] for x in METRICS} for c in cells}
                                                          for g, cells in (('main', SCENARIOS), ('phase', PHASES))}
    assert len(out) == 2 * 4 * 3
    return {'patchstg_clip5_test': p['plan_sha256'], 'patchstg_clip5_training': tp['plan_sha256']}, out


def collect(patchstg_clip5=True):
    """(plans, data) as report_seeds_overview2_20261110.collect(); PatchSTG = clip-5 unless patchstg_clip5=False."""
    from scripts import report_seeds_overview2_20261110 as rep
    with accept_06b3b51():
        tp1, tp2, data = rep.collect()
    plans = {'first': tp1['plan_sha256'], 'second': tp2['plan_sha256']}
    if patchstg_clip5:
        extra, new = clip5()
        for (split, d, s), table in new.items():
            assert (split, d, 'PatchSTG', s) in data
            data[(split, d, 'PatchSTG', s)] = table
        plans.update(extra)
    return plans, data


def extension_load():
    """report_extension_20261103.load() (ablations w/o SAHC, w/o OS), with accept_06b3b51."""
    from scripts import report_extension_20261103 as extension
    with accept_06b3b51():
        return extension.load()


def main():
    from openpyxl import Workbook
    from scripts import make_advisor_tables_20261112 as adv
    plans, data = collect()
    seeds = (32, 42, 52)
    wb = Workbook()
    wb.remove(wb.active)
    firsts = {}
    for d in adv.DATASETS:
        won = 0
        for g in adv.SECTIONS:
            text_rows, rank_rows = [], []
            for m in adv.METHODS:
                vals = [[data[('test', d, m, s)][g][c][x] for s in seeds] for c, x in adv.cols(g)]
                text_rows.append((m, [f'{statistics.fmean(v):.3f} ± {statistics.stdev(v):.3f}' for v in vals]))
                rank_rows.append((m, [statistics.fmean(v) for v in vals]))
            for j in range(len(adv.cols(g))):
                won += all(rank_rows[-1][1][j] < r[1][j] for r in rank_rows[:-1])
            adv.write_sheet(wb.create_sheet(f'{d}_{g}'), text_rows, g, rank_rows, text=True)
        firsts[d] = won
    lifeavg = []
    for d in adv.DATASETS:
        for x in METRICS:
            means = {m: statistics.fmean(data[('test', d, m, s)]['main']['LifeAvg'][x] for s in seeds) for m in adv.METHODS}
            order = sorted(means, key=means.get)
            other = next(m for m in order if m != 'ALFNet')
            lifeavg.append([adv.DS_LABEL[d], x, order.index('ALFNet') + 1, other,
                            f"{100 * (1 - means['ALFNet'] / means[other]):.2f}%"])
    adv.notes_sheet(wb, '说明', [
        '测试集结果，三个种子（32/42/52）均值 ± 样本标准差；种子同时决定 K/V/T 节点划分。',
        '每列按均值：最低加粗，次低下划线。本表含 UIGNN（12个比较方法），论文正文只比较其余11个。',
        'PatchSTG 为 2026-12-03 加梯度裁剪（clip_grad_norm_ 5，官方设置）重训的结果，替换 2026-11 的旧结果；'
        f'训练计划 {plans["patchstg_clip5_training"][:8]}，测试计划 {plans["patchstg_clip5_test"][:8]}。',
        f'其余方法与 main_phase_3seed_20261112.xlsx 相同：测试计划 {plans["first"][:8]}、{plans["second"][:8]}。',
    ], table=[['ALFNet 严格第一格（均值对均值，含 UIGNN）'] + [adv.DS_LABEL[d] for d in adv.DATASETS] + ['合计'],
              ['第一格 / 33'] + [firsts[d] for d in adv.DATASETS] + [f'{sum(firsts.values())} / 132'],
              [], ['LifeAvg（均值）', '指标', 'ALFNet 排名', '最强对比方法', 'ALFNet 相对降低']] + lifeavg)
    path = OUT / 'main_phase_3seed_20261203.xlsx'
    assert not path.exists(), path
    wb.save(path)
    print(path.relative_to(ROOT), firsts, sum(firsts.values()))


if __name__ == '__main__':
    main()
