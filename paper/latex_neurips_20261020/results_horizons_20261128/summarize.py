"""Export the paired test results without invoking a model or opening a dataset."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_metrla_horizons import OUT, PLAN
from run_metrla_horizons import HORIZONS, MODELS, digest, read

METRICS = ('MAE', 'RMSE', 'MAPE')


def write_csv(filename, rows):
    with (HERE / filename).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(values):
    baseline = min(MODELS[1:], key=values.get)
    best = values[baseline]
    winners = [m for m, value in values.items() if value == min(values.values())]
    return dict(values, best_baseline=baseline, winner='|'.join(winners),
                alf_rank=1+sum(value < values['ALFNet'] for value in values.values()),
                alf_strict_first=values['ALFNet'] < best, gap=best-values['ALFNet'],
                improvement_pct=100*(best-values['ALFNet'])/best)


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    palette = {'ALFNet':'#003E68','MoGERNN':'#D55E00','Merlin':'#813F78',
               'PatchSTG':'#008169','STBP':'#C08B19','STGCN':'#707980'}
    styles = {'ALFNet':'-','MoGERNN':'--','Merlin':':','PatchSTG':'-.','STBP':'--','STGCN':':'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(6.8,3.55))
    fig.subplots_adjust(left=.105, right=.965, bottom=.17, top=.78)
    selections = [r for r in rows if r['row']=='LifeAvg']
    for model in MODELS:
        ax.plot([r['minutes'] for r in selections], [r[model] for r in selections],
                color=palette[model], ls=styles[model], lw=2.35 if model=='ALFNet' else 1.55,
                zorder=5 if model=='ALFNet' else 2, label=model)
    ax.set(xlabel='Forecast lead (minutes)', ylabel='LifeAvg MAE (mph)', xlim=(5,240),
           xticks=[5,30,60,90,120,150,180,210,240])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis='y', color='#DFE3E5', linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.025), ncol=3, frameon=False,
              handlelength=2.9, columnspacing=2.3)
    for ext in ('pdf','png'):
        fig.savefig(HERE / f'lead_mae.{ext}', dpi=260)
    plt.close(fig)


def main():
    p = read(ROOT / PLAN)
    assert p['plan_sha256'] == digest(p)
    source = ROOT / OUT / p['plan_sha256']
    data = {key:read(source/'results'/(key+'.json')) for key in p['entries']}
    assert len(data)==18
    for key, r in data.items():
        assert r['key']==key and r['plan_sha256']==p['plan_sha256'] and r['seed']==32
        assert r['checkpoint_sha256']==p['files'][p['entries'][key]['checkpoint']]
        assert read(source/'validation'/(key+'.json'))['passed']
        assert (source/'opened'/(key+'.json')).is_file()
    for name in ('samples','test_exposure_hash','origins_sha256','schedule_sha256'):
        assert len({r[name] for r in data.values()})==1, name
    for field in set().union(*(r['input_target_hashes'] for r in data.values())):
        assert len({r['input_target_hashes'][field] for r in data.values() if field in r['input_target_hashes']})==1
    rows, leads = [], []
    for h in HORIZONS:
        tables = {m:data[f'{m}_H{h}']['table'] for m in MODELS}
        for section, names in [('main',('LifeAvg','Steady','Join','Fault','Unseen')),
                               ('phase',('Cold','Warm','Ready','Onset','Decay','Outage'))]:
            for name in names:
                counts = [tables[m][section][name] for m in MODELS]
                assert all(c[k]==counts[0][k] for c in counts for k in ('valid_target_count','origin_count','sample_count'))
                for metric in METRICS:
                    rows.append(dict(horizon=h,section=section,row=name,metric=metric,
                          **comparison({m:tables[m][section][name][metric] for m in MODELS}),
                          valid_targets=counts[0]['valid_target_count'],origins=counts[0]['origin_count']))
    for step in range(1,49):
        for name in ('LifeAvg','Steady','Join','Fault','Unseen'):
            cells = {m:data[f'{m}_H48']['leads'][str(step)][name] for m in MODELS}
            assert len({(c['valid_target_count'],c['origin_count']) for c in cells.values()})==1
            leads.append(dict(step=step,minutes=step*5,row=name,metric='MAE',
                  **comparison({m:c['MAE'] for m,c in cells.items()}),
                  valid_targets=cells['ALFNet']['valid_target_count'],origins=cells['ALFNet']['origin_count']))
    assert len(rows)==99 and len(leads)==240
    # For every full-window scenario, its valid targets must equal the sum
    # across the corresponding prefix of the shared single-lead windows.
    for r in rows:
        if r['section']=='main' and r['metric']=='MAE':
            total = sum(l['valid_targets'] for l in leads if l['step']<=r['horizon'] and l['row']==r['row'])
            assert total==r['valid_targets'], (r['horizon'], r['row'], total)
    write_csv('full_window.csv', rows)
    write_csv('lead_mae.csv', leads)
    plot(leads)
    for horizons in ((12,), (24,), (48,), (24,48), HORIZONS):
        subset=[r for r in rows if r['horizon'] in horizons]
        print(horizons, {name:(sum(r['alf_strict_first'] for r in group),len(group)) for name, group in [
             ('all',subset),('main',[r for r in subset if r['section']=='main']),
             ('phase',[r for r in subset if r['section']=='phase']),
             ('scenarios',[r for r in subset if r['section']=='main' and r['row']!='LifeAvg'])]})
    for r in rows+leads:
        if r['row']=='LifeAvg' and r['metric']=='MAE' and r.get('step',12) in HORIZONS:
            print(r.get('horizon','lead'),r.get('step',''),r['ALFNet'],r['best_baseline'],r[r['best_baseline']],r['improvement_pct'])


if __name__=='__main__':
    main()
