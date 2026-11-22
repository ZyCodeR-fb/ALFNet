"""Rebuild the historical v4 design proof from two supplied draft images."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

from intro_support_tracks import ROLE_COLOR, draw_tracks


DRAFTS = Path(__file__).resolve().parents[1] / "imgs/figure_design/intro_v4"
WIDTH, HEIGHT = 7.55, 4.54  # inches


def axes_at(fig, left, top, width, height):
    return fig.add_axes([left / WIDTH, 1 - (top + height) / HEIGHT,
                         width / WIDTH, height / HEIGHT])


def place_crop(fig, source, box, left, top, width):
    """Place the selected image region at its native aspect ratio."""
    with Image.open(source) as original:
        image = original.crop(box).convert("RGB")
    height = width * image.height / image.width
    ax = axes_at(fig, left, top, width, height)
    ax.imshow(image, interpolation="none")
    ax.set_axis_off()


def support_key(fig):
    """Use the same visual encodings for the model input as in the histories."""
    ax = axes_at(fig, .093, 4.093, 2.34, .39)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="none"))
    ax.add_patch(FancyBboxPatch((.01, .16), .976, .74,
                                boxstyle="round,pad=0.006,rounding_size=0.035",
                                facecolor="#F3F6F8", edgecolor="#D7E0E5", lw=.5))
    ink = "#192C34"
    ax.text(.037, .53, "Observation\nsupport", va="center", color=ink,
            fontsize=7.2, weight="bold", linespacing=.98)
    ax.plot([.342, .342], [.26, .8], lw=.6, color="#C3CED4")
    for center, label in ((.452, "Role"), (.651, "Mask"), (.853, "State age")):
        ax.text(center, .67, label, ha="center", va="center", fontsize=6.5, color=ink)
    for j, color in enumerate(ROLE_COLOR.values()):
        ax.add_patch(Rectangle((.38 + j * .037, .32), .034, .17, color=color, lw=0))
    for j, visible in enumerate((True, True, False, False)):
        ax.add_patch(Rectangle((.579 + j * .037, .32), .031, .17,
                               facecolor=ink if visible else "white",
                               edgecolor=ink if visible else "#91A1AD", lw=.43))
    for j in range(4):
        ax.add_patch(Rectangle((.785 + j * .036, .32), .029, .055 * (j + 1),
                               color="#526673", lw=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v3_image", type=Path)
    parser.add_argument("panel_c", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    place_crop(fig, args.v3_image, (12, 0, 886, 511),
               left=.03, top=.02, width=3.53)
    draw_tracks(axes_at(fig, 3.64, .052, 3.87, 2.08))

    fig.add_artist(Line2D([.009, .991], [1 - 2.15 / HEIGHT] * 2,
                          transform=fig.transFigure, color="#B0B9BF", linewidth=.55))
    title_y = 1 - 2.31 / HEIGHT
    fig.text(.017, title_y, "c", fontsize=13, weight="bold", color="#BD581F", va="center")
    fig.text(.049, title_y, "Forecasting with dynamic observation support",
             fontsize=11.2, weight="bold", color="#192C34", va="center")
    # The strip already includes its English labels and the four lettered curves.
    place_crop(fig, args.panel_c, (24, 48, 2160, 658),
               left=.04, top=2.40, width=7.47)
    support_key(fig)
    DRAFTS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(DRAFTS / f"intro_observation_support_v4.{ext}", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
