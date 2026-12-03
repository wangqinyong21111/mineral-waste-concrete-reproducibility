from pathlib import Path
import shutil

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
MODEL = ROOT / "analysis" / "results"
DARK = "#1558D6"
TEAL = "#008773"
GOLD = "#DD7500"
RED = "#D82B4F"
GRAY = "#414D68"
LIGHT = "#E0E9FA"
REGIMES = ["Portland cement", "Fly ash", "GGBFS", "Fly ash + GGBFS"]
COLORS = dict(zip(REGIMES, [GRAY, GOLD, DARK, TEAL]))
font_manager.findfont("Times New Roman", fallback_to_default=False)
mpl.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": .7,
    "xtick.major.width": .6,
    "ytick.major.width": .6,
    "axes.grid": False,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def panel(ax, label, title):
    ax.set_title(f"({label})  {title}", loc="left", fontweight="bold", pad=9)
    ax.set_axisbelow(True)


def export(fig, name, sources, caption):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    data = folder / "source_data"
    data.mkdir(exist_ok=True)
    for source in sources:
        shutil.copy2(source, data / source.name)
    for ext in ["svg", "pdf", "png", "tiff"]:
        kwargs = {}
        fig.savefig(folder / f"figure.{ext}", dpi=600, **kwargs)
    (folder / "caption.md").write_text(caption + "\n", encoding="utf-8")
    plt.close(fig)


def data_figure():
    src = ROOT / "data" / "uci_yeh.csv"
    df = pd.read_csv(src)
    recipe = ["cement", "slag", "fly_ash", "water", "superplasticizer",
              "coarse_aggregate", "fine_aggregate"]
    df["regime"] = np.select(
        [(df.slag > 0) & (df.fly_ash > 0), df.slag > 0, df.fly_ash > 0],
        ["Fly ash + GGBFS", "GGBFS", "Fly ash"], default="Portland cement")
    df["w_b"] = df.water / (df.cement + df.fly_ash + df.slag)
    df["scm"] = 100 * (df.fly_ash + df.slag) / (df.cement + df.fly_ash + df.slag)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), constrained_layout=True)
    a, b, c, d = axes.ravel()
    panel(a, "a", "Strength records by age")
    for label in REGIMES:
        sample = df[df.regime == label]
        a.scatter(sample.age, sample.strength, color=COLORS[label], s=8,
                  alpha=.48, linewidths=0, label=label)
    a.set(xscale="log", xlabel="Curing age (d)", ylabel="Compressive strength (MPa)", ylim=(0, 106))
    a.legend(ncol=2, loc="upper left", markerscale=1.1)
    panel(b, "b", "Observed composition support")
    for label in REGIMES:
        sample = df[df.regime == label]
        b.scatter(sample.w_b, sample.scm, color=COLORS[label], s=8, alpha=.47, linewidths=0)
    b.set(xlabel="Water-to-binder mass ratio", ylabel="SCM share of binder (%)")
    panel(c, "c", "Records and distinct recipes")
    yy = np.arange(len(REGIMES))
    c.barh(yy+.16, df.regime.value_counts().reindex(REGIMES), height=.27, color=DARK,
           label="Strength records")
    c.barh(yy-.16, df.drop_duplicates(recipe).regime.value_counts().reindex(REGIMES),
           height=.27, color=LIGHT, edgecolor=DARK, linewidth=.65, label="Recipes")
    c.set(yticks=yy, yticklabels=REGIMES, xlabel="Count", xlim=(0, 425))
    c.invert_yaxis()
    c.legend(loc="lower right")
    panel(d, "d", "Multiple ages within recipes")
    ages = df.groupby(recipe).age.nunique()
    counts = ages.value_counts().sort_index()
    d.bar(counts.index, counts, color=TEAL, width=.72)
    d.set(xlabel="Distinct ages per recipe", ylabel="Recipes", xticks=counts.index)
    d.grid(axis="y", color=LIGHT, linewidth=.6)
    export(fig, "Fig01_experimental_data", [src],
           "Fig. 1 | Experimental support in the Yeh/UCI data. (a) All 1,030 strength records by curing age and presence of fly ash or ground granulated blast-furnace slag (GGBFS). (b) Water-to-binder ratio and SCM fraction. (c) Raw records and unique seven-component mass recipes by composition regime. (d) Number of distinct curing ages within each recipe. Dots may overlap at matching recipes or ages. Source: Yeh/UCI, doi:10.24432/C5PK67.")


def fem_figure():
    stress_map = LinearSegmentedColormap.from_list("axial compression",
        ["#23216D", "#235BE5", "#00B9DC", "#68DA9D", "#FFED53", "#FF861D"])
    base = ROOT / "fem" / "results"
    paths = [base / name for name in ["reference_field.npz", "elastic_results.csv",
                                      "experimental_moduli.csv"]]
    field = np.load(paths[0])
    df, lab = pd.read_csv(paths[1]), pd.read_csv(paths[2])
    fig = plt.figure(figsize=(7.0, 6.35), constrained_layout=True)
    layout = fig.add_gridspec(2, 4, height_ratios=[1.4, 1.])
    a, b = fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1])
    c = fig.add_subplot(layout[0, 2:])
    d, f = fig.add_subplot(layout[1, :2]), fig.add_subplot(layout[1, 2:])
    for ax in [a, b]:
        ax.set_aspect("equal")
        ax.set(xlabel="Width (mm)", xticks=[0, 50, 100], yticks=[0, 50, 100, 150, 200])
    a.set_ylabel("Height (mm)")
    b.tick_params(labelleft=False)
    for ax, label, title in [(a, "a", "Mesostructure"), (b, "b", "Axial stress")]:
        panel(ax, label, title)
    x, y = field["nodes"].T
    colors = ["#EFF5FF", DARK, GOLD]
    a.tripcolor(x, y, field["tri"], facecolors=field["phase"],
                cmap=ListedColormap(colors), vmin=-.5, vmax=2.5, rasterized=True)
    a.legend(handles=[Patch(facecolor=co, label=la) for co, la in
                      zip(colors, ["Mortar", "Slag", "ITZ"])],
             loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3,
             columnspacing=.45, handlelength=.8, handletextpad=.35)
    fieldplot = b.tripcolor(x, y, field["tri"], facecolors=field["axial_stress_ratio"],
                            cmap=stress_map, vmin=0, vmax=2, rasterized=True)
    cb = fig.colorbar(fieldplot, ax=b, shrink=.73, pad=.04, extend="both",
                      ticks=[0, 1, 2])
    cb.set_label("Local / nominal compression")
    panel(c, "c", "Modulus against published cylinders")
    sim = df[df.series == "holdout_comparison"]
    mixes = ["SSC-0.55", "SSC-0.4", "SSC-0.3"]
    for x0, name in enumerate(mixes):
        obs = lab.loc[lab.mix == name, "E_MPa"].to_numpy()/1000
        pred = sim.loc[sim.mix == name, "E_app_MPa"].to_numpy()/1000
        if x0 == 1:
            c.axvspan(.64, 1.36, color="#EFF3F4", zorder=0)
        for values, loc, col, marker, label in [
            (obs, x0-.12, DARK, "o", "Cylinder tests"),
            (pred, x0+.12, RED, "^", "2D FE")]:
            c.scatter(loc+np.array([-.028, 0., .028]), values, color=col, marker=marker,
                      s=14, alpha=.68, label=label if x0 == 0 else None)
            c.plot([loc-.06, loc+.06], [values.mean()]*2, color=col, lw=1.25)
    c.set(xlim=(-.38, 2.38), ylim=(38, 51), xticks=range(3),
          xticklabels=["0.55", "0.40", "0.30"], xlabel="Water-to-cement mass ratio",
          ylabel="Elastic modulus (GPa)")
    c.text(1, 38.8, "Fit", ha="center", color=GRAY)
    c.legend(loc="upper left")
    c.grid(axis="y", color=LIGHT, linewidth=.6)
    panel(d, "d", "Elastic mesh sensitivity")
    subset = df[df.series == "refinement"].sort_values("mesh_mm")
    d.plot(subset.mesh_mm, subset.E_app_MPa/1000, "-o", color=DARK, lw=1.3, ms=4)
    d.set(xticks=[.5, 1., 2.], xlabel="Element nominal size (mm)",
          ylabel="Apparent modulus (GPa)")
    d.grid(axis="y", color=LIGHT, linewidth=.6)
    panel(f, "e", "Interfacial stiffness sensitivity")
    for _, group in df[df.series == "itz_sensitivity"].groupby("seed"):
        f.plot(group.E_itz_MPa/group.E_mortar_MPa, group.E_app_MPa/1000,
               "-o", color=TEAL, alpha=.63, lw=1.15, ms=3)
    f.set(xticks=[.35, .60, .85], xlabel="ITZ-to-mortar modulus ratio",
          ylabel="Apparent modulus (GPa)")
    f.grid(axis="y", color=LIGHT, linewidth=.6)
    export(fig, "Fig05_mesoscale_elasticity", paths,
           "Fig. 5 | Steel-slag aggregate concrete under small-strain compression. (a) Synthetic two-dimensional microstructure. (b) Python finite-element axial compressive stress field normalized by the nominal reaction stress at 200 microstrain. Colors are capped at a ratio of 2; extreme local values are mesh dependent. (c) Three published 28-day specimens and three random FE realizations per mixture. Horizontal marks are means. The shaded middle group supplied the modulus fit. (d) Three meshes for the same realization and parameters. (e) Three synthetic random inclusions per ITZ stiffness case. Cylinder measurements: Yu (2017), Table 4.4. The simulated slice assumes linear elasticity and does not model peak or post-peak behavior.")


if __name__ == "__main__":
    data_figure()
    fem_figure()
