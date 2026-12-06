import json,glob,statistics as st
R=glob.glob('artifacts/experiments/patchstg_clip5_20261202/67b3e9d8*')[0]
vr=json.load(open(R+'/validation_results.json'))
ov=json.load(open('paper/latex_neurips_20261020/results_seeds2_20261110/seeds_overview_20261110b.json'))
EXCL=('GinAR (lr .006, paper, reference)',)
def flat(t): return {f'{g}/{k}':m[k] for part in ('main','phase') for g,m in t[part].items() for k in ('MAE','RMSE','MAPE')}
out={}
for ds in ('METRLA','PEMSBAY','PEMS04','PEMS08'):
    V=ov['summary']['validation'][ds]; cells=list(V['ALFNet'])
    new={s:flat(vr['rows'][f'{ds}_PatchSTG_seed{s}']['table']) for s in ('32','42','52')}
    nm={c:st.mean(new[s][c] for s in new) for c in cells}
    am={c:V['ALFNet'][c]['mean'] for c in cells}; om={c:V['PatchSTG'][c]['mean'] for c in cells}
    win_new=[c for c in cells if am[c]<nm[c]]; win_old=[c for c in cells if am[c]<om[c]]
    paired={s:sum(V['ALFNet'][c]['values'][s]<new[s][c] for c in cells) for s in new}
    models=[m for m in V if m not in EXCL]
    def firsts(pmean):
        f=0; lost={}
        for c in cells:
            sc={m:(pmean[c] if m=='PatchSTG' else V[m][c]['mean']) for m in models if (m=='PatchSTG' or V[m][c].get('mean') is not None)}
            b=min(sc,key=sc.get); f+= b=='ALFNet'
            if b!='ALFNet': lost[c]=(b, round((sc['ALFNet']-sc[b])/sc[b]*100,2))
        return f,lost
    fo,lo=firsts(om); fn,ln=firsts(nm)
    print(f"== {ds}: ALFNet<PatchSTG mean cells: old {len(win_old)}/33 new {len(win_new)}/33; paired new {paired}")
    print(f"   LifeAvg MAE ALFNet {am['LifeAvg/MAE']:.4f} PatchSTG old {om['LifeAvg/MAE']:.4f} new {nm['LifeAvg/MAE']:.4f} (gap new {(nm['LifeAvg/MAE']-am['LifeAvg/MAE'])/am['LifeAvg/MAE']*100:.1f}%)")
    print(f"   PatchSTG beats ALFNet (new mean): " + ", ".join(f"{c} {(nm[c]-am[c])/am[c]*100:+.1f}%" for c in cells if c not in win_new))
    close=[f"{c} {(nm[c]-am[c])/am[c]*100:+.1f}%" for c in win_new if (nm[c]-am[c])/am[c]*100<3]
    print(f"   ALFNet ahead by <3%: " + ", ".join(close))
    print(f"   ALFNet first among {len(models)} methods (val 3-seed mean): old {fo}/33 new {fn}/33")
    print(f"   lost (new): {ln}")
    out[ds]=dict(win_old=len(win_old),win_new=len(win_new),paired=paired,first_old=fo,first_new=fn,lost_new=ln)
json.dump(out,open('/tmp/claude-1000/-media-xd-38162e9d-06bd-4953-8790-0bc340486a80-ZMY-ALFNet/9b5f5158-1fee-43f8-ab46-91a340ccee4c/scratchpad/val_compare.json','w'),indent=1)
