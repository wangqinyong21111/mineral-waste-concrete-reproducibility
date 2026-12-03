"""Export the six independent stress and mesh panels from the existing Fig. 08 field."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib as mpl
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Patch
from PIL import Image
import numpy as np

FIGURES = Path(__file__).resolve().parents[1]
OUT = FIGURES.parent / "独立子图_PNG"
spec = spec_from_file_location("fem08_source", FIGURES / "Fig08_fem_mesh_details" / "plot.py")
source = module_from_spec(spec)
spec.loader.exec_module(source)
plt = source.plt
FONT = "Times New Roman"
mpl.rcParams.update({
    "font.family": FONT, "font.weight": "bold", "axes.labelweight": "bold",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.8,
    "mathtext.fontset": "custom", "mathtext.rm": FONT + ":weight=bold",
    "mathtext.it": FONT + ":weight=bold:slant=italic",
    "mathtext.bf": FONT + ":weight=bold", "mathtext.default": "bf",
})
font_path = findfont(FontProperties(family=FONT, weight="bold"), fallback_to_default=False)
if Path(font_path).name.lower() != "timesbd.ttf":
    raise RuntimeError(f"Unexpected bold font: {font_path}")


def field_axes(rect):
    fig = plt.figure(figsize=(2.30, 2.62), facecolor="white")
    return fig, fig.add_axes(rect)


def phase_legend(fig):
    handles = [Patch(facecolor=color, edgecolor="#ACB7BD", linewidth=.35, label=phase)
               for phase, color in zip(source.PHASES, source.COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=3, columnspacing=.65,
               handletextpad=.30, handlelength=.95, bbox_to_anchor=(.50, .015), frameon=False)


def stress_scale(fig, field):
    color_ax = fig.add_axes([.205, .125, .61, .027])
    color = fig.colorbar(field, cax=color_ax, orientation="horizontal", extend="max",
                         ticks=[0, 6, 12, 18])
    color.set_label("Axial compression, −S22 (MPa)", fontsize=7.3, labelpad=2)
    color.ax.tick_params(labelsize=7.1, length=2.0, pad=2.0)
    color.outline.set_linewidth(.45)


def save(fig, letter):
    path = OUT / f"Fig08_{letter}.png"
    fig.savefig(path, dpi=600, facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(path) as im:
        if im.size != (1380, 1572) or abs(im.info["dpi"][0] - 600) > .1:
            raise RuntimeError(f"Unexpected export size or DPI: {path}")
    print(path.name, flush=True)


def render():
    OUT.mkdir(exist_ok=True)
    xy, triangles, phases, compression, metadata = source.read_field()
    fig, ax = field_axes([.04, .055, .92, .89])
    source.boundary_diagram(ax, xy, triangles, phases, metadata["top_u2_mm"])
    save(fig, "a")

    fig, ax = field_axes([.21, .245, .58, .70])
    source.phase_map(ax, xy, triangles, phases)
    source.mesh_lines(ax, xy, triangles, .12, "#777C80B8", rasterized=True)
    source.mark_zoom(ax)
    source.full_coordinates(ax)
    phase_legend(fig)
    save(fig, "b")

    fig, ax = field_axes([.25, .255, .67, .66])
    source.phase_map(ax, xy, triangles, phases)
    source.mesh_lines(ax, xy, triangles, .25, "#40464B8F", rasterized=False)
    source.zoom_coordinates(ax)
    phase_legend(fig)
    save(fig, "c")

    norm = mpl.colors.Normalize(0, source.STRESS_LIMIT, clip=False)
    for letter, zoom in (("d", False), ("e", True)):
        fig, ax = field_axes([.25, .355, .67, .60] if zoom else [.21, .34, .58, .62])
        field = ax.tripcolor(*xy.T, triangles, facecolors=compression, cmap=source.STRESS_COLORS,
                             norm=norm, shading="flat", rasterized=True)
        if zoom:
            source.zoom_coordinates(ax)
            for spine in ax.spines.values():
                spine.set_color(source.CROP_COLOR)
        else:
            source.mark_zoom(ax, stress=True)
            source.full_coordinates(ax)
        stress_scale(fig, field)
        save(fig, letter)

    fig, ax = field_axes([.26, .255, .69, .65])
    for idx, name in enumerate(source.PHASES):
        q05, q25, q50, q75, q95 = np.quantile(compression[phases == idx], [.05, .25, .50, .75, .95])
        ax.plot([q05, q95], [idx, idx], color=source.GRAY, linewidth=.9)
        ax.plot([q25, q75], [idx, idx], color=source.COLORS[idx], linewidth=5,
                solid_capstyle="butt")
        ax.scatter([q50], [idx], color="#252F37", s=12, zorder=3, edgecolors="white", linewidths=.25)
        ax.text(q95 + .40, idx, f"{q50:.1f}", va="center", color=source.GRAY, fontsize=7.6)
    ax.set(yticks=range(3), yticklabels=source.PHASES, xlim=(0, 19), ylim=(2.65, -.65),
           xticks=[0, 6, 12, 18], xlabel="Axial compression (MPa)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E6E9EA", linewidth=.65)
    ax.set_axisbelow(True)
    save(fig, "f")


if __name__ == "__main__":
    render()
