"""Draw the observation-support panel of the paper's introductory figure."""

from matplotlib.patches import Rectangle


ROLE_COLOR = {"ON": "#347DB7", "NEW": "#15968A", "OFF": "#E16B22", "UNO": "#8999A2"}


def draw_tracks(ax):
    """Draw four schematic 12-step histories in the unit square of `ax`."""
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ink = "#192C34"
    muted = "#526673"
    rule = "#ABB8BC"

    def text(x, y, label, size=7.0, color=ink, **kwargs):
        ax.text(x, y, label, ha=kwargs.pop("ha", "left"), va="center",
                fontfamily="DejaVu Sans", fontsize=size, color=color, **kwargs)

    def rect(x, y, width, height, fill, edge="none", lw=0):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=fill,
                               edgecolor=edge, linewidth=lw))

    text(.012, .947, "b", 13, "#BD581F", fontweight="bold")
    text(.070, .947, "Four observation histories", 11.2, fontweight="bold")

    # V4LifecycleDataset._lifecycle_state: six steps before and after an
    # example event. The example assumes no additional naturally missing values.
    half = 6
    length = 2 * half
    ramp = [(i + 1) / length for i in range(half)]
    rows = [
        ("A", "Steady", [("ON", length)], [1] * length, [1] * length),
        ("B", "Join", [("UNO", half), ("NEW", half)], [0] * half + [1] * half, [0] * half + ramp),
        ("C", "Fault", [("ON", half), ("OFF", half)], [1] * half + [0] * half, [1] * half + ramp),
        ("D", "Unseen", [("UNO", length)], [0] * length, [0] * length),
    ]
    left, right = .215, .811
    cell = (right - left) / length
    for i, (site, scenario, role_runs, mask, age) in enumerate(rows):
        top = .833 - .184 * i
        text(.012, top - .064, site, 8.3, ROLE_COLOR[role_runs[-1][0]], fontweight="bold")
        text(.061, top - .064, scenario, 8.1, fontweight="medium")
        start = 0
        for role, duration in role_runs:
            x, w = left + start * cell, duration * cell
            rect(x + .001, top - .047, w - .002, .047, ROLE_COLOR[role])
            text(x + w / 2, top - .0235, role, 6.25, "white", ha="center", fontweight="bold")
            start += duration
        for step, (observed, progress) in enumerate(zip(mask, age)):
            x = left + step * cell
            rect(x + .004, top - .093, cell - .008, .03,
                 ink if observed else "white", ink if observed else rule, .55)
            if progress:
                rect(x + .004, top - .148, cell - .008, .043 * progress, muted)
        ax.plot([left, right], [top - .148] * 2, color=rule, lw=.45)

    # A small reading key gives the three repeated tracks names without
    # placing three extra labels next to each site.
    key = .846
    ax.plot([.831] * 2, [.198, .842], color="#CBD4D9", lw=.5)
    text(key, .812, "Role", 7.2, fontweight="bold")
    text(key, .749, "ON / NEW", 6.15, muted)
    text(key, .702, "OFF / UNO", 6.15, muted)
    text(key, .593, "Mask", 7.2, fontweight="bold")
    for y, fill, edge, label in [(.527, ink, ink, "Visible"), (.472, "white", rule, "Missing")]:
        rect(key, y - .012, .021, .024, fill, edge, .55)
        text(key + .031, y, label, 6.15, muted)
    text(key, .362, "State age", 7.2, fontweight="bold")
    text(key, .305, "0 to 1", 6.25, muted)
    for j, h in enumerate((.008, .018, .028, .038, .048)):
        rect(key + .018 * j, .236, .012, h, muted)

    time_y = .066
    text(left, time_y, "Earlier", 6.8, muted)
    text(right, time_y, "Recent", 6.8, muted, ha="right")
    ax.annotate("", xy=(right - .092, time_y), xytext=(left + .088, time_y),
                arrowprops={"arrowstyle": "-|>", "color": muted, "lw": .65,
                            "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})
