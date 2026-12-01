"""Paper Figure 3 from the frozen METR-LA seed-32 summary CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
INK = "#18364A"
ALF = "#003E68"
GAIN = "#278178"
LOSS = "#B46740"
GRID = "#DCE2E4"
STYLES = {
    "MoGERNN": ("#985835", (0, (4.5, 1.5))),
    "Merlin": ("#815B7A", (0, (1, 1.35))),
    "STBP": ("#987522", (0, (4, 1.4, 1, 1.4))),
    "STGCN": ("#5A6879", (0, (2.4, 1.4))),
    "PatchSTG": ("#168173", "-"),
    "ALFNet": (ALF, "-"),
}
SCENES = ("Steady", "Join", "Fault", "Unseen")


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_leads(ax):
    rows = sorted((r for r in read_csv("lead_mae.csv") if r["row"] == "LifeAvg" and r["metric"] == "MAE"),
                  key=lambda r: int(r["minutes"]))
    minutes = [int(r["minutes"]) for r in rows]
    assert minutes == list(range(5, 241, 5))
    endpoints = {}
    for model, (color, style) in STYLES.items():
        values = [float(r[model]) for r in rows]
        endpoints[model] = values[-1]
        ax.plot(minutes, values, color=color, ls=style, lw=1.75 if model == "ALFNet" else 1.0,
                zorder=4 if model == "ALFNet" else 2, solid_capstyle="round")

    # Reserve a label column beyond the 240 min tick. Short leaders identify close curves.
    previous_y = -np.inf
    for model in sorted(endpoints, key=endpoints.get):
        end_y = endpoints[model]
        text_y = max(end_y, previous_y + 0.235)
        color = STYLES[model][0]
        ax.plot([240, 250], [end_y, text_y], color=color, lw=.55)
        ax.text(254, text_y, model, color=color, va="center", fontsize=6.5,
                fontweight="bold" if model == "ALFNet" else "normal")
        previous_y = text_y
    ticks = [3.5, 4, 4.5, 5, 5.5, 6, 6.5]
    ax.hlines(ticks, 5, 240, colors=GRID, linewidth=.44, zorder=0)
    ax.set(xlim=(5, 337), ylim=(3.35, 6.60), xticks=[5, 60, 120, 180, 240], yticks=ticks,
           xlabel="Forecast lead (min)", ylabel="LifeAvg MAE (mph)")
    ax.spines["bottom"].set_bounds(5, 240)
    ax.xaxis.set_label_coords(.36, -.17)


def plot_contributions(ax):
    rows = {r["row"]: r for r in read_csv("full_window.csv")
            if r["horizon"] == "48" and r["section"] == "main" and r["metric"] == "MAE"}
    ref = rows["LifeAvg"]["best_baseline"]
    assert ref == "PatchSTG"
    gains = [(float(rows[s][ref]) - float(rows[s]["ALFNet"])) / len(SCENES) for s in SCENES]
    total = float(rows["LifeAvg"][ref]) - float(rows["LifeAvg"]["ALFNet"])
    assert np.isclose(sum(gains), total, atol=1e-10, rtol=0)
    end = 0
    width = .64
    for i, gain in enumerate(gains):
        start, end = end, end + gain
        low, high = sorted([start, end])
        color = GAIN if gain > 0 else LOSS
        ax.bar(i, high - low, bottom=low, width=width, color=color, zorder=2)
        y, align = (high + .022, "bottom") if gain > 0 else (low - .020, "top")
        ax.text(i, y, f"{gain:+.2f}".replace("-", "−"), color=color, va=align, ha="center")
        ax.plot([i + width / 2, i + 1 - width / 2], [end, end], color="#71828B",
                lw=.65, linestyle=(0, (2, 1.5)), zorder=1)
    ax.bar(len(gains), total, width=width, color=ALF, zorder=2)
    ax.text(len(gains), total + .022, f"{total:+.2f}", color=ALF, va="bottom", ha="center", weight="bold")
    ax.axhline(0, color="#647882", lw=.8, zorder=1)
    ax.grid(axis="y", color=GRID, lw=.44)
    ax.set_axisbelow(True)
    ax.set(xlim=(-.55, 4.55), ylim=(-.16, .60), xticks=range(5), xticklabels=[*SCENES, "LifeAvg"],
           yticks=[0, .2, .4, .6], xlabel="Scenario contributions and total", ylabel="MAE gain over PatchSTG (mph)")
    ax.get_xticklabels()[-1].set_weight("bold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, help="Write render-time QA using nature-figure on PYTHONPATH.")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
                         "font.size": 7.0, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#7E8E95", "axes.linewidth": .55,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.28))
    fig.subplots_adjust(left=.089, right=.989, top=.812, bottom=.245, wspace=.33)
    plot_leads(left)
    plot_contributions(right)
    for ax, label, title in [(left, "a", "Error by forecast lead"), (right, "b", "Contributions to the 4 h gain")]:
        ax.text(-.10, 1.12, label, transform=ax.transAxes, fontsize=10, weight="bold", va="baseline")
        ax.text(.01, 1.12, title, transform=ax.transAxes, fontsize=8, weight="bold", va="baseline")
        ax.tick_params(length=2.4, width=.55, pad=2.0)
    fig.canvas.draw()
    if args.audit_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        require_matplotlib_panel_alignment(fig, panel_ids=["a", "b"], require_panel_labels=True,
                                           json_out=args.audit_dir / "alignment.json")
        fig.savefig(args.audit_dir / "horizon_forecast.svg")
    fig.savefig(PAPER / "figures" / "horizon_forecast.pdf")
    fig.savefig(PAPER / "imgs" / "horizon_forecast.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
