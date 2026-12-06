"""2026-12-04: three-seed comparison workbook without PatchSTG (user: "导师决定把PatchSTG从论文的对比算法里删除掉").

Same data and layout as scripts/patchstg_clip5_tables_20261203.main (the frozen 2026-11 three-seed test records,
read through patchstg_clip5_tables_20261203.collect), with PatchSTG left out of the methods. Ranking marks
(bold = lowest, underline = second) and the first-place counts are therefore computed without PatchSTG.
As the advisor workbooks, it lists UIGNN as well (11 comparison methods); the paper compares the other 10.
Writes paper/latex_neurips_20261020/results_nopatchstg_20261204/main_phase_3seed_20261204.xlsx.
Reads saved results only; no model is run and no dataset is opened.
"""
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import make_advisor_tables_20261112 as adv  # noqa: E402
from scripts import patchstg_clip5_tables_20261203 as clip5  # noqa: E402

OUT = ROOT / 'paper/latex_neurips_20261020/results_nopatchstg_20261204'
METRICS = clip5.METRICS
METHODS = tuple(m for m in adv.METHODS if m != 'PatchSTG')
SEEDS = (32, 42, 52)


def main():
    from openpyxl import Workbook
    assert len(METHODS) == len(adv.METHODS) - 1 and METHODS[-1] == 'ALFNet'
    plans, data = clip5.collect()
    wb = Workbook()
    wb.remove(wb.active)
    firsts = {}
    for d in adv.DATASETS:
        won = 0
        for g in adv.SECTIONS:
            text_rows, rank_rows = [], []
            for m in METHODS:
                vals = [[data[('test', d, m, s)][g][c][x] for s in SEEDS] for c, x in adv.cols(g)]
                text_rows.append((m, [f'{statistics.fmean(v):.3f} ± {statistics.stdev(v):.3f}' for v in vals]))
                rank_rows.append((m, [statistics.fmean(v) for v in vals]))
            for j in range(len(adv.cols(g))):
                won += all(rank_rows[-1][1][j] < r[1][j] for r in rank_rows[:-1])
            adv.write_sheet(wb.create_sheet(f'{d}_{g}'), text_rows, g, rank_rows, text=True)
        firsts[d] = won
    lifeavg = []
    for d in adv.DATASETS:
        for x in METRICS:
            means = {m: statistics.fmean(data[('test', d, m, s)]['main']['LifeAvg'][x] for s in SEEDS) for m in METHODS}
            order = sorted(means, key=means.get)
            other = next(m for m in order if m != 'ALFNet')
            lifeavg.append([adv.DS_LABEL[d], x, order.index('ALFNet') + 1, other,
                            f"{100 * (1 - means['ALFNet'] / means[other]):.2f}%"])
    adv.notes_sheet(wb, '说明', [
        '测试集结果，三个种子（32/42/52）均值 ± 样本标准差；种子同时决定 K/V/T 节点划分。',
        '每列按均值：最低加粗，次低下划线。本表含 UIGNN（11个比较方法），论文正文只比较其余10个。',
        '2026-12-04：PatchSTG 已从论文的比较方法中删除，本表不再列出，排名与第一格计数均不含 PatchSTG。',
        f'数据与 main_phase_3seed_20261203.xlsx 相同：测试计划 {plans["first"][:8]}、{plans["second"][:8]}。',
    ], table=[['ALFNet 严格第一格（均值对均值，含 UIGNN）'] + [adv.DS_LABEL[d] for d in adv.DATASETS] + ['合计'],
              ['第一格 / 33'] + [firsts[d] for d in adv.DATASETS] + [f'{sum(firsts.values())} / 132'],
              [], ['LifeAvg（均值）', '指标', 'ALFNet 排名', '最强对比方法', 'ALFNet 相对降低']] + lifeavg)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'main_phase_3seed_20261204.xlsx'
    assert not path.exists(), path
    wb.save(path)
    print(path.relative_to(ROOT), firsts, sum(firsts.values()))


if __name__ == '__main__':
    main()
