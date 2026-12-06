"""2026-12-05: figures of the redesigned Section 4 (notes/EXPERIMENT_LAYOUT_REDESIGN_20261205_CN.md).

Author, 2026-12-05: the appendix had too many tables; decide what goes to the main text and which results are
tables, figures (paper/deep_learning_visualization_atlas/, without repeating a chart type) or left out. No training
and no inference: every figure reads saved results only, with the statistics of scripts/plot_paper_figures_20261204.py.

  fig3  phase gain   the heatmap of plot_paper_figures_20261112.fig2 (ALFNet vs the best of the ten comparison
                     methods per phase cell, test, three-seed means) with the name of that best method in every
                     cell; it replaces appendix Tables A2-A5 as the evidence that the best comparison method
                     changes with the phase (introduction, challenge one).
  fig4  response     (a) the focal-node arms of the former Figure 4 (test, seed 32, Fault windows with complete
                     natural readings; paper/experiments_20261204/interventions/test) and (b) the neighbour arms of
                     scripts/neighbor_mixed_states_20261205.py (Unseen targets, one-hop neighbours join or fail;
                     paper/experiments_20261205/neighbor_mixed/test/summary.json), both as the mean MAE of the five
                     models on the same six settings J3, J6, Full, F3, F6, F12; (b) replaces appendix Table A10.
                     "Mix6" of the neighbour study is not drawn (kept in summary.json and tables/app_neighbor.tex).
  fig5  layout      the full 4 x 4 grouped bars of the former layout figure (since 2026-12-06; author: "restore the
                     full Figure 5"): four layouts x q = 3, 6, 9, five models, four datasets, the high-variance half
                     of the paired windows, 95% bootstrap intervals; the values are the plotted values of that
                     figure (paper/experiments_20261204/figures_test/fig4_layout_values.csv, read, not recomputed).
                     On 2026-12-05 only q = 6 Recent vs Early had been drawn (dumbbell, then bars).
  figA1 forest       paired MAE differences (method - ALFNet) with 95% intervals for both rows of fig4: (a) the
                     paired bootstrap of plot_paper_figures_20261204.stats (2,000 resamples, seed 20261113), (b) the
                     intervals stored by neighbor_mixed_states_20261205.py.

Run from the repository root:  python scripts/plot_paper_figures_20261205.py
Outputs: paper/experiments_20261205/figures_test/ (pdf/svg/png + plotted values as csv + summary.json); the pdf and
png of every figure listed in md_to_tex.FIG are copied to the LaTeX folders.
"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import plot_paper_figures_20261204 as base  # noqa: E402  (style, colours, load/stats)
from scripts import plot_paper_figures_20261112 as figures_20261112  # noqa: E402

# the 2026-12-04 module chooses its split from sys.argv at import; this script always uses the test split
base.SPLIT, base.TAG = 'test', 'test'
base.SRC = ROOT / 'paper/experiments_20261204/interventions/test'
base.STATE = ROOT / 'paper/experiments_20261203/interventions_state/test'

OUT = ROOT / 'paper/experiments_20261205/figures_test'
PHASE_CSV = ROOT / 'paper/latex_neurips_20261020/tables/phase_gain_3seed.csv'
NEIGHBOUR = ROOT / 'paper/experiments_20261205/neighbor_mixed/test/summary.json'
LAYOUT_CSV = ROOT / 'paper/experiments_20261204/figures_test/fig4_layout_values.csv'
DATASETS, DISPLAY, UNIT = base.DATASETS, base.DISPLAY, base.UNIT
COL, MARK, NAMES, WIDTH = base.COL, base.MARK, base.NAMES, base.WIDTH
FOCAL = ['join_3', 'join_6', 'full', 'fault_3', 'fault_6', 'outage']
NEIGH = ['J3', 'J6', 'N0', 'F3', 'F6', 'F12']
TICKS = ['J3', 'J6', 'Full', 'F3', 'F6', 'F12']
SUMMARY = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(fig, name, tex_name, data):
    figures_20261112.save(fig, name, tex_name, data, out_dir=OUT)


def fig3():
    d = pd.read_csv(PHASE_CSV)
    phases = ['Cold', 'Warm', 'Ready', 'Onset', 'Decay', 'Outage']
    metrics = ['MAE', 'RMSE', 'MAPE']
    ypos = [0, 1, 2, 3.35, 4.35, 5.35]
    lim = float(np.ceil(d.gain_percent.abs().max() / 5) * 5)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.75), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.9, wspace=0.08, top=0.91, bottom=0.08)
    for ax, ds in zip(axes, DATASETS):
        g = d[d.dataset == ds]
        gain = g.pivot(index='phase', columns='metric', values='gain_percent').loc[phases, metrics]
        best = g.pivot(index='phase', columns='metric', values='best_baseline').loc[phases, metrics]
        for i, p in enumerate(phases):
            for j, x in enumerate(metrics):
                v = gain.loc[p, x]
                colour = 'white' if abs(v) > 0.6 * lim else '#222222'
                ax.add_patch(plt.Rectangle((j - 0.5, ypos[i] - 0.5), 1, 1, fc=plt.cm.RdBu(norm(v)), ec='white', lw=0.8))
                ax.text(j, ypos[i] - 0.14, f'{v:.1f}', ha='center', va='center', fontsize=6.3, color=colour)
                ax.text(j, ypos[i] + 0.24, best.loc[p, x], ha='center', va='center', fontsize=4.3, color=colour)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(5.9, -0.55)
        ax.set_xticks(range(3), metrics)
        ax.set_yticks(ypos, phases)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(DISPLAY[ds], pad=4)
    for label, lo, hi in (('Join', -0.4, 2.4), ('Fault', 2.95, 5.75)):
        axes[0].annotate('', xy=(-0.62, lo), xytext=(-0.62, hi), xycoords=('axes fraction', 'data'),
                         textcoords=('axes fraction', 'data'), arrowprops=dict(arrowstyle='-', lw=0.8, color='#444444'),
                         annotation_clip=False)
        axes[0].text(-0.7, (lo + hi) / 2, label, transform=axes[0].get_yaxis_transform(), rotation=90, ha='right',
                     va='center', fontsize=7.5, fontweight='bold')
    cax = fig.add_axes([0.915, 0.12, 0.012, 0.76])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu'), cax=cax)
    cb.set_label('Error reduction vs. best baseline (%)', fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2)
    mae = d[d.metric == 'MAE']
    SUMMARY['phase'] = dict(
        source=str(PHASE_CSV.relative_to(ROOT)), sha256=sha(PHASE_CSV),
        alfnet_first_cells=int((d.gain_percent > 0).sum()), cells=int(len(d)),
        best_baseline_mae={ds: dict(zip(g.phase, g.best_baseline)) for ds, g in mae.groupby('dataset')},
        distinct_best_baselines_mae={ds: sorted(set(g.best_baseline)) for ds, g in mae.groupby('dataset')})
    save(fig, 'fig3_phase_gain', 'fig3_phase_gain_20261205.pdf', d)


def neighbour_frames():
    data = json.loads(NEIGHBOUR.read_text())
    mae, diff = [], []
    for ds in DATASETS:
        for m in NAMES:
            for a, t in zip(NEIGH, TICKS):
                mae.append(dict(dataset=ds, setting=t, model=m, MAE=data[ds]['e1'][m][a]['MAE'],
                                windows=data[ds]['e1_windows']))
        for m in NAMES[1:]:
            for a, t in zip(NEIGH, TICKS):
                mean, lo, hi = data[ds]['e1_diff_vs_alfnet'][m][a]
                diff.append(dict(dataset=ds, setting=t, model=m, mean=mean, lo=lo, hi=hi))
    return pd.DataFrame(mae), pd.DataFrame(diff)


def fig4_and_forest(data):
    focal = []
    for ds in DATASETS:
        order, mae, _, _ = data[ds]
        s = base.stats(ds, order, mae, FOCAL)
        s['setting'] = s.condition.map(dict(zip(FOCAL, TICKS)))
        focal.append(s)
    focal = pd.concat(focal, ignore_index=True)
    neigh_mae, neigh_diff = neighbour_frames()

    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.0), gridspec_kw=dict(
        wspace=0.36, hspace=0.42, left=0.085, right=0.995, bottom=0.08, top=0.87))
    rows = []
    for j, ds in enumerate(DATASETS):
        f = focal[(focal.dataset == ds) & (focal.quantity == 'MAE')]
        n = neigh_mae[neigh_mae.dataset == ds]
        for i, (frame, value) in enumerate(((f, 'mean'), (n, 'MAE'))):
            ax = axes[i, j]
            for m in NAMES[::-1]:
                v = frame[frame.model == m].set_index('setting').loc[TICKS, value]
                ax.plot(range(len(TICKS)), v, color=COL[m], marker=MARK[m], mec='white', mew=0.4,
                        lw=1.5 if m == 'ALFNet' else 1.0, ms=4.0 if m == 'ALFNet' else 3.2,
                        zorder=4 if m == 'ALFNet' else 3)
                rows += [dict(row='focal' if i == 0 else 'neighbour', dataset=ds, model=m, setting=t, MAE=float(x))
                         for t, x in v.items()]
            ax.axvline(2, color='#bbbbbb', lw=0.5, ls=':', zorder=1)
            ax.set_xticks(range(len(TICKS)), TICKS)
            ax.tick_params(axis='x', labelsize=6)
            ax.set_xlim(-0.3, len(TICKS) - 0.7)
            ax.grid(axis='y')
            if i == 0:
                ax.set_title(f'{DISPLAY[ds]} ({UNIT[ds]})')
    axes[0, 0].set_ylabel('(a) Focal node\nMAE')
    axes[1, 0].set_ylabel('(b) Neighbours of\nUnseen node, MAE')
    base.model_legend(fig, 1.0)
    rows = pd.DataFrame(rows)
    count = {}
    for (r, ds), g in rows.groupby(['row', 'dataset'], sort=False):
        best = g.loc[g.groupby('setting').MAE.idxmin()].set_index('setting').model
        count.setdefault(r, {})[ds] = dict(alfnet_lowest=int((best == 'ALFNet').sum()), settings=len(TICKS),
                                           not_lowest={t: m for t, m in best.items() if m != 'ALFNet'})
    SUMMARY['response'] = dict(lowest=count, neighbour_source=str(NEIGHBOUR.relative_to(ROOT)),
                               neighbour_sha256=sha(NEIGHBOUR), focal_windows={ds: int(focal[focal.dataset == ds]
                                                                                       .windows.iloc[0]) for ds in DATASETS})
    save(fig, 'fig4_response', 'fig4_response_20261205.pdf', rows)

    # forest plot of the paired differences, rows (a) focal and (b) neighbour
    fd = focal[focal.quantity == 'difference'][['dataset', 'setting', 'model', 'mean', 'lo', 'hi']].assign(row='focal')
    nd = neigh_diff.assign(row='neighbour')
    both = pd.concat([fd, nd], ignore_index=True)
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.6), sharey=True, gridspec_kw=dict(
        wspace=0.1, hspace=0.5, left=0.1, right=0.995, bottom=0.08, top=0.9))
    for i, r in enumerate(('focal', 'neighbour')):
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            g = both[(both.row == r) & (both.dataset == ds)]
            for off, m in zip(np.linspace(-0.27, 0.27, 4), NAMES[1:]):
                v = g[g.model == m].set_index('setting').loc[TICKS]
                ax.errorbar(v['mean'], np.arange(len(TICKS)) + off, xerr=[v['mean'] - v.lo, v.hi - v['mean']],
                            fmt=MARK[m], color=COL[m], ms=2.6, elinewidth=0.8, mec='white', mew=0.3)
            ax.axvline(0, color='#333333', lw=0.6, ls='--')
            for k in range(len(TICKS)):
                if k % 2:
                    ax.axhspan(k - 0.5, k + 0.5, color='#f5f5f5', zorder=0, lw=0)
            ax.set_yticks(range(len(TICKS)), TICKS)
            ax.set_ylim(len(TICKS) - 0.5, -0.5)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x')
            if i == 0:
                ax.set_title(f'{DISPLAY[ds]} ({UNIT[ds]})')
            ax.set_xlabel('MAE diff. to ALFNet', labelpad=1.5)
    axes[0, 0].set_ylabel('(a) Focal node')
    axes[1, 0].set_ylabel('(b) Neighbours of Unseen node')
    handles = [plt.Line2D([], [], color=COL[m], marker=MARK[m], mec='white', mew=0.3, lw=0.8, ms=3.4)
               for m in NAMES[1:]]
    fig.legend(handles, NAMES[1:], loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4,
               handletextpad=0.4)
    above = {r: {ds: {m: int((g[(g.dataset == ds) & (g.model == m)].lo > 0).sum()) for m in NAMES[1:]}
                 for ds in DATASETS} for r, g in both.groupby('row')}
    SUMMARY['paired_differences'] = dict(intervals_above_zero_of_6=above)
    save(fig, 'figA1_paired_diff', 'figA1_paired_diff_20261205.pdf', both)


LAYOUTS = [('recent', 'Recent'), ('early', 'Early'), ('middle_gap', 'Middle gap'), ('dispersed', 'Dispersed')]


def fig5():
    """2026-12-06 (author: "restore the full Figure 5"): the 4 x 4 grouped bars of the former layout figure
    (plot_paper_figures_20261204.fig4_layout; rows datasets, columns layouts, three numbers q of visible readings,
    five models, 95% bootstrap intervals), redrawn from its plotted values (LAYOUT_CSV, read, not recomputed).
    The q = 6 Recent/Early-only versions drawn on 2026-12-05 (dumbbell, then bars) are superseded."""
    d = pd.read_csv(LAYOUT_CSV)
    d = d[d.quantity == 'MAE']
    fig, axes = plt.subplots(4, 4, figsize=(WIDTH, 5.4), sharey='row', gridspec_kw=dict(
        wspace=0.08, hspace=0.32, left=0.075, right=0.995, bottom=0.06, top=0.925))
    w = 0.8 / len(NAMES)
    info = {}
    for i, ds in enumerate(DATASETS):
        g = d[d.dataset == ds]
        for j, (k, title) in enumerate(LAYOUTS):
            ax = axes[i, j]
            for b, m in enumerate(NAMES):
                v = g[g.model == m].set_index('condition').loc[[f'q{q}_{k}' for q in (3, 6, 9)]]
                ax.bar(np.arange(3) + (b - (len(NAMES) - 1) / 2) * w, v['mean'], w * 0.9, color=COL[m], lw=0,
                       zorder=2, yerr=[v['mean'] - v.lo, v.hi - v['mean']], error_kw=dict(lw=0.5, ecolor='#333333'))
            ax.set_xticks(range(3), ['3', '6', '9'])
            ax.grid(axis='y')
            if i == 0:
                ax.set_title(title)
            if i == 3:
                ax.set_xlabel('Visible readings $q$', labelpad=1.5)
        axes[i, 0].set_ylabel(f'{DISPLAY[ds]}\nMAE ({UNIT[ds]})')
        mean = g.pivot_table(index='condition', columns='model', values='mean')
        reps = [m for m in NAMES if m != 'ALFNet']
        best = mean[reps].min(axis=1)
        info[ds] = dict(windows=int(g.windows.iloc[0]),
                        alfnet_lowest={c: bool(mean.loc[c, 'ALFNet'] < best[c]) for c in mean.index},
                        reduction_vs_best_representative_percent={c: float((1 - mean.loc[c, 'ALFNet'] / best[c]) * 100)
                                                                  for c in mean.index},
                        best_representative={c: mean.loc[c, reps].idxmin() for c in mean.index},
                        early_above_recent={f'q{q}': {m: bool(mean.loc[f'q{q}_early', m] > mean.loc[f'q{q}_recent', m])
                                                      for m in NAMES} for q in (3, 6, 9)},
                        alfnet_early_vs_recent_percent={f'q{q}': float((mean.loc[f'q{q}_early', 'ALFNet'] /
                                                                        mean.loc[f'q{q}_recent', 'ALFNet'] - 1) * 100)
                                                        for q in (3, 6, 9)},
                        mae=mean.to_dict())
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[m], lw=0) for m in NAMES], NAMES, loc='upper center',
               ncol=5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4, handletextpad=0.4)
    SUMMARY['layout_full'] = dict(source=str(LAYOUT_CSV.relative_to(ROOT)), sha256=sha(LAYOUT_CSV), per_dataset=info,
                                  alfnet_lowest=int(sum(sum(v['alfnet_lowest'].values()) for v in info.values())),
                                  settings=48)
    save(fig, 'fig5_layout', 'fig5_layout_20261206.pdf', d)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig3()
    fig5()
    data = {ds: base.load(ds) for ds in DATASETS}
    fig4_and_forest(data)
    (OUT / 'summary.json').write_text(json.dumps(SUMMARY, indent=1))
    print(json.dumps({k: v for k, v in SUMMARY.items() if k != 'phase'}, indent=1)[:3000])


if __name__ == '__main__':
    main()
