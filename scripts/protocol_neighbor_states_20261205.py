"""2026-12-05 (introduction, challenge 2). Protocol statistics only: one-hop neighbour states of each scenario's target nodes in the test schedule (seed 32).
Reads the schedule, node split and adjacency; no model, no prediction, no target value is used."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path('/media/xd/38162e9d-06bd-4953-8790-0bc340486a80/ZMY/ALFNet'); sys.path.insert(0, str(ROOT))
from lib.runtime_context import build_runtime_context
from data_provider.v4_lifecycle_loader import V4LifecycleDataset
PATHS = {'METRLA': 'METR-LA', 'PEMSBAY': 'PEMS-BAY', 'PEMS04': 'PEMS04', 'PEMS08': 'PEMS08'}
out = {}
for ds, folder in PATHS.items():
    ctx = build_runtime_context(ds, 'test', seed=32)
    data = V4LifecycleDataset(ctx, ROOT / f'data_v4/{folder}/raw_data.pkl', input_len=12, pred_len=12, slide_step=1,
                              freq='min', seed=0, epoch=0, validation_seed=12026)
    A = ctx.adjacency.numpy(); A = np.nan_to_num(np.abs(A)); np.fill_diagonal(A, 0)
    nb = [np.flatnonzero((A[i] > 0) | (A[:, i] > 0)) for i in range(A.shape[0])]
    val_hidden = set(ctx.validation_unseen.tolist())
    res = {}
    for sc in ('zero_history', 'join', 'fault', 'steady'):
        tot = dict(targets=0, nb=0, nb_readable_full=0, nb_cohort=0, nb_valheld=0, any_unreadable=0, all_unreadable=0, no_nb=0)
        for e in data.schedule:
            if e['scenario'] != sc: continue
            coh = set(e['changed_nodes'])
            for n in coh:
                tot['targets'] += 1
                ns = nb[n]
                if len(ns) == 0: tot['no_nb'] += 1; continue
                c = sum(1 for j in ns if j in coh); v = sum(1 for j in ns if j in val_hidden and j not in coh)
                tot['nb'] += len(ns); tot['nb_cohort'] += c; tot['nb_valheld'] += v; tot['nb_readable_full'] += len(ns) - c - v
                unread = sum(1 for j in ns if (j in val_hidden) or (j in coh and sc in ('zero_history',)))
                tot['any_unreadable'] += int(unread > 0); tot['all_unreadable'] += int(unread == len(ns))
        res[sc] = tot
    out[ds] = dict(windows=len(data.schedule), nodes=int(A.shape[0]), test_heldout=int(len(ctx.test_unseen)),
                   val_heldout=int(len(ctx.validation_unseen)), scenarios=res)
    print(ds, json.dumps(out[ds]), flush=True)
OUT = ROOT / 'paper/experiments_20261205/protocol_neighbor_states_test_seed32.json'; OUT.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(OUT, 'w'), indent=1)
