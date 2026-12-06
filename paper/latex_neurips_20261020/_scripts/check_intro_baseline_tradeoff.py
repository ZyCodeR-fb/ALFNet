"""Recompute the comparison-method trade-off quoted in Section 1 (third paragraph).

Run from the repository root:

    python paper/latex_neurips_20261020/_scripts/check_intro_baseline_tradeoff.py

Source: the three-seed test means (seeds 32/42/52) behind Tables 1-2 and Appendix
Tables A2-A5, stored as "mean ± std" strings with three decimals in
results_nopatchstg_20261204/main_phase_3seed_20261204.xlsx
(scripts/nopatchstg_tables_20261204.py; PatchSTG removed from the comparison methods on
2026-12-04). Only the ten comparison methods of the paper are used (UIGNN is in the
workbook but not in the paper).
The script reads saved results only; it does not run any model or open the test set.
"""
import os
import sys

import pandas as pd

ROOT = os.getcwd()
XLSX = os.path.join(ROOT, "paper", "latex_neurips_20261020", "results_nopatchstg_20261204",
                    "main_phase_3seed_20261204.xlsx")
DATASETS = ["METRLA", "PEMSBAY", "PEMS04", "PEMS08"]
BASELINES = ["MoGERNN", "SLPF", "GinAR", "Merlin", "STONE", "MCPST", "STBP",
             "STGCN", "STID", "MetaDG"]
PHASES = ["Cold", "Warm", "Ready", "Onset", "Decay", "Outage"]
# Ranges written in the introduction (percent, one decimal).
CLAIM_UNSEEN_BEST_ON_STEADY = (11.1, 32.9)
CLAIM_STEADY_BEST_ON_UNSEEN = (15.2, 33.2)
# Challenge 2 (2026-12-05): Unseen-best MAE / Steady-best MAE, and the share of Unseen targets with
# at least one one-hop neighbour without readings (protocol statistics, scripts/protocol_neighbor_states_20261205.py).
CLAIM_UNSEEN_OVER_STEADY = (1.7, 4.2)
CLAIM_UNREADABLE_NEIGHBOUR = (37.6, 94.4)
PROTOCOL = os.path.join(ROOT, "paper", "experiments_20261205", "protocol_neighbor_states_test_seed32.json")
# E1/E2 (2026-12-05, test, seed 32, ALFNet + four representatives; scripts/neighbor_mixed_states_20261205.py),
# quoted in Section 1 (challenge 2 evidence, validation paragraph), Sections 4.2 and 4.5 and the conclusion.
NEIGHBOR_MIXED = os.path.join(ROOT, "paper", "experiments_20261205", "neighbor_mixed", "test", "summary.json")
REPRESENTATIVES = ["MoGERNN", "Merlin", "STBP", "STID"]
CLAIM_MOGERNN_RISE_NEIGHBOUR_FAILURE = (6.0, 47.2)   # Unseen MAE, F3/F6/F12 vs N0, percent
CLAIM_ALFNET_RISE_NEIGHBOUR_FAILURE = (0.9, 22.5)    # and smaller than MoGERNN in all 12 cells
CLAIM_E1_ARMS_LOWEST_ALL_DATASETS = ("J3", "F3", "F6")
CLAIM_E1_REDUCTION_LOWEST_ARMS = (0.14, 23.72)       # vs the strongest representative, percent
CLAIM_E2_MIXED_LIFEAVG_REDUCTION = {"MAE": (11.09, 15.73), "RMSE": (7.83, 12.94), "MAPE": (15.26, 32.99)}


def mae(frame, model, cell):
    return float(str(frame.loc[model, f"{cell}/MAE"]).split("±")[0])


def main():
    book = pd.ExcelFile(XLSX)
    gap_a, gap_b, ratio, ok = [], [], [], True
    for ds in DATASETS:
        frame = pd.concat([book.parse(f"{ds}_main").set_index("Model"),
                           book.parse(f"{ds}_phase").set_index("Model")], axis=1)
        unseen = {b: mae(frame, b, "Unseen") for b in BASELINES}
        steady = {b: mae(frame, b, "Steady") for b in BASELINES}
        best_u, best_s = min(unseen, key=unseen.get), min(steady, key=steady.get)
        a = 100 * (steady[best_u] / steady[best_s] - 1)
        b = 100 * (unseen[best_s] / unseen[best_u] - 1)
        phase_best = [min(BASELINES, key=lambda m: mae(frame, m, p)) for p in PHASES]
        ratio.append(unseen[best_u] / steady[best_s])
        gap_a.append(a)
        gap_b.append(b)
        constant = len(set(phase_best)) == 1
        ok &= not constant
        print(f"{ds}: Unseen best {best_u} -> Steady +{a:.1f}% vs {best_s}; "
              f"Steady best {best_s} -> Unseen +{b:.1f}% vs {best_u}; "
              f"phase best {phase_best}")
    span_a = (round(min(gap_a), 1), round(max(gap_a), 1))
    span_b = (round(min(gap_b), 1), round(max(gap_b), 1))
    print(f"range A {span_a}, range B {span_b}, no single phase-best method: {ok}")
    ok &= span_a == CLAIM_UNSEEN_BEST_ON_STEADY and span_b == CLAIM_STEADY_BEST_ON_UNSEEN
    import json
    span_r = (round(min(ratio), 1), round(max(ratio), 1))
    stats = json.load(open(PROTOCOL))
    share = [100 * v["scenarios"]["zero_history"]["any_unreadable"] / v["scenarios"]["zero_history"]["targets"]
             for v in stats.values()]
    span_n = (round(min(share), 1), round(max(share), 1))
    print(f"Unseen-best / Steady-best MAE {span_r}; Unseen targets with an unreadable neighbour {span_n}%")
    ok &= span_r == CLAIM_UNSEEN_OVER_STEADY and span_n == CLAIM_UNREADABLE_NEIGHBOUR
    ok &= check_neighbor_mixed(json.load(open(NEIGHBOR_MIXED)))
    if not ok:
        sys.exit("introduction numbers do not match the saved results")
    print("introduction numbers match")


def check_neighbor_mixed(s):
    ok = True
    rise = {m: [100 * (s[ds]["e1"][m][arm]["MAE"] / s[ds]["e1"][m]["N0"]["MAE"] - 1)
                for ds in DATASETS for arm in ("F3", "F6", "F12")] for m in ("ALFNet", "MoGERNN")}
    span_m = (round(min(rise["MoGERNN"]), 1), round(max(rise["MoGERNN"]), 1))
    span_a = (round(min(rise["ALFNet"]), 1), round(max(rise["ALFNet"]), 1))
    smaller = sum(a < m for a, m in zip(rise["ALFNet"], rise["MoGERNN"]))
    print(f"E1 neighbour failure: MoGERNN rise {span_m}%, ALFNet rise {span_a}%, ALFNet smaller {smaller}/12")
    ok &= span_m == CLAIM_MOGERNN_RISE_NEIGHBOUR_FAILURE and span_a == CLAIM_ALFNET_RISE_NEIGHBOUR_FAILURE
    ok &= smaller == 12
    reductions = []
    for arm in CLAIM_E1_ARMS_LOWEST_ALL_DATASETS:
        for ds in DATASETS:
            best = min(s[ds]["e1"][m][arm]["MAE"] for m in REPRESENTATIVES)
            reductions.append(100 * (1 - s[ds]["e1"]["ALFNet"][arm]["MAE"] / best))
    span_e1 = (round(min(reductions), 2), round(max(reductions), 2))
    print(f"E1 arms {CLAIM_E1_ARMS_LOWEST_ALL_DATASETS}: ALFNet MAE lowest in all {len(reductions)} cells: "
          f"{min(reductions) > 0}; reduction {span_e1}%")
    ok &= min(reductions) > 0 and span_e1 == CLAIM_E1_REDUCTION_LOWEST_ARMS
    for metric, claim in CLAIM_E2_MIXED_LIFEAVG_REDUCTION.items():
        red = [100 * (1 - s[ds]["e2"]["ALFNet"]["Mixed LifeAvg"][metric]
                      / min(s[ds]["e2"][m]["Mixed LifeAvg"][metric] for m in REPRESENTATIVES)) for ds in DATASETS]
        span = (round(min(red), 2), round(max(red), 2))
        print(f"E2 mixed-window LifeAvg {metric} reduction {span}%")
        ok &= span == claim
    return ok


if __name__ == "__main__":
    main()
