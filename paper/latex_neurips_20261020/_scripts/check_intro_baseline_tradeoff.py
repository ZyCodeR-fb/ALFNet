"""Recompute the comparison-method trade-off quoted in Section 1 (third paragraph).

Run from the repository root:

    python paper/latex_neurips_20261020/_scripts/check_intro_baseline_tradeoff.py

Source: the frozen three-seed test means (seeds 32/42/52) behind Tables 1-2 and
Appendix Tables A2-A5, stored as "mean ± std" strings with three decimals in
results_seeds2_20261110/main_phase_3seed_20261112.xlsx. Only the eleven comparison
methods of the paper are used (UIGNN is in the workbook but not in the paper).
The script reads saved results only; it does not run any model or open the test set.
"""
import os
import sys

import pandas as pd

ROOT = os.getcwd()
XLSX = os.path.join(ROOT, "paper", "latex_neurips_20261020", "results_seeds2_20261110",
                    "main_phase_3seed_20261112.xlsx")
DATASETS = ["METRLA", "PEMSBAY", "PEMS04", "PEMS08"]
BASELINES = ["MoGERNN", "SLPF", "GinAR", "Merlin", "STONE", "MCPST", "STBP",
             "STGCN", "STID", "PatchSTG", "MetaDG"]
PHASES = ["Cold", "Warm", "Ready", "Onset", "Decay", "Outage"]
# Ranges written in the introduction (percent, one decimal).
CLAIM_UNSEEN_BEST_ON_STEADY = (11.1, 32.9)
CLAIM_STEADY_BEST_ON_UNSEEN = (15.2, 33.2)


def mae(frame, model, cell):
    return float(str(frame.loc[model, f"{cell}/MAE"]).split("±")[0])


def main():
    book = pd.ExcelFile(XLSX)
    gap_a, gap_b, ok = [], [], True
    for ds in DATASETS:
        frame = pd.concat([book.parse(f"{ds}_main").set_index("Model"),
                           book.parse(f"{ds}_phase").set_index("Model")], axis=1)
        unseen = {b: mae(frame, b, "Unseen") for b in BASELINES}
        steady = {b: mae(frame, b, "Steady") for b in BASELINES}
        best_u, best_s = min(unseen, key=unseen.get), min(steady, key=steady.get)
        a = 100 * (steady[best_u] / steady[best_s] - 1)
        b = 100 * (unseen[best_s] / unseen[best_u] - 1)
        phase_best = [min(BASELINES, key=lambda m: mae(frame, m, p)) for p in PHASES]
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
    if not ok:
        sys.exit("introduction numbers do not match the saved results")
    print("introduction numbers match")


if __name__ == "__main__":
    main()
