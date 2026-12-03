from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "新版独立子图_PNG"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0060E8"
ORANGE = "#E55313"
GREEN = "#008C72"
PINK = "#B42783"
GRAY = "#566477"
INK = "#172333"
GRID = "#DBE5F0"

FONT = "Times New Roman"
print(findfont(FontProperties(family=FONT, weight="bold"), fallback_to_default=False))
plt.rcParams.update({
    "font.family": FONT, "font.weight": "bold", "axes.labelweight": "bold",
    "mathtext.fontset": "custom", "mathtext.rm": FONT + ":weight=bold",
    "mathtext.it": FONT + ":italic:weight=bold", "mathtext.bf": FONT + ":weight=bold",
    "font.size": 8.2, "axes.labelsize": 8.8, "legend.fontsize": 7.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
    "axes.linewidth": .65, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.axisbelow": True, "savefig.facecolor": "white",
})


def axis(narrow=False):
    fig, ax = plt.subplots(figsize=(2.32, 2.34) if narrow else (3.10, 2.32))
    fig.subplots_adjust(left=.225 if narrow else .192, right=.955, top=.955,
                        bottom=.193 if narrow else .215)
    ax.grid(axis="y", color=GRID, linewidth=.65)
    return fig, ax


def legend(ax, **kwargs):
    return ax.legend(frameon=False, borderpad=0, borderaxespad=.5, handlelength=1.35,
                     handletextpad=.40, labelspacing=.34, **kwargs)


def save(fig, number, letter):
    p = OUT / f"Fig{number:02d}_{letter}.png"
    fig.savefig(p, dpi=600, facecolor="white", transparent=False)
    plt.close(fig)
    print(p.name, flush=True)


def fem():
    base = ROOT / "fem" / "results"
    result = pd.read_csv(base / "elastic_results.csv")
    observed = pd.read_csv(base / "experimental_moduli.csv")
    simulated = result[result.series == "holdout_comparison"]
    fig, ax = axis()
    ax.axvspan(.54, 1.46, color="#EDF3FF", zorder=0)
    for idx, mix in enumerate(["SSC-0.55", "SSC-0.4", "SSC-0.3"]):
        tests = observed.loc[observed.mix == mix, "E_MPa"].to_numpy() / 1000
        model = simulated.loc[simulated.mix == mix, "E_app_MPa"].to_numpy() / 1000
        assert len(tests) == len(model) == 3
        x_obs, x_fe = idx - .14, idx + .14
        ax.plot([x_obs, x_fe], [tests.mean(), model.mean()], color="#AAB9CF", lw=1.25, zorder=2)
        for x, values, color, marker, name in [
            (x_obs, tests, BLUE, "o", "Cylinder tests"), (x_fe, model, ORANGE, "^", "2D FE")
        ]:
            ax.scatter(x + np.array([-.045, 0, .045]), values, s=17, marker=marker,
                       color=color, alpha=.82, edgecolor="white", linewidth=.35,
                       label=name if idx == 0 else None, zorder=4)
            ax.hlines(values.mean(), x - .096, x + .096, color=color, lw=1.45, zorder=5)
    ax.set(xlim=(-.46, 2.46), ylim=(38, 52), xticks=[0, 1, 2], xticklabels=["0.55", "0.40", "0.30"],
           xlabel="Water-to-cement mass ratio", ylabel="Elastic modulus (GPa)")
    ax.yaxis.set_major_locator(MultipleLocator(2))
    legend(ax, loc="upper left", ncol=2, columnspacing=1.07)
    ax.text(1.0, 38.44, "Calibration", color=GRAY, ha="center", va="bottom", fontsize=7.0)
    save(fig, 10, "c")

    mesh = result[result.series == "refinement"].sort_values("mesh_mm")
    fig, ax = axis()
    yy = mesh.E_app_MPa.to_numpy()/1000
    xx = np.arange(len(yy))
    floor = 43.5
    ax.vlines(xx, floor, yy, colors=[BLUE, ORANGE, GREEN], linewidth=2.0, alpha=.7)
    ax.scatter(xx, yy, c=[BLUE, ORANGE, GREEN], s=39, edgecolors="white", linewidth=.55, zorder=4)
    for x, val, color in zip(xx, yy, [BLUE, ORANGE, GREEN]):
        ax.annotate(f"{val:.2f}", (x, val), xytext=(0, 5), textcoords="offset points",
                    ha="center", color=color, fontsize=7.7)
    ax.set(xlim=(-.47, 2.47), ylim=(floor, 47.25), xticks=xx,
           xticklabels=[f"{v:.1f}" for v in mesh.mesh_mm],
           xlabel="Element nominal size (mm)", ylabel="Apparent modulus (GPa)")
    ax.yaxis.set_major_locator(MultipleLocator(1))
    save(fig, 10, "d")

    fig, ax = axis()
    samples = result[result.series == "itz_sensitivity"]
    for (seed, values), dx, color, marker in zip(samples.groupby("seed", sort=True),
                                               [-.055, 0, .055],
                                               [BLUE, ORANGE, GREEN], ["o", "D", "^"]):
        idx = values.E_itz_MPa.argsort()
        group = values.iloc[idx]
        ratios = group.E_itz_MPa / group.E_mortar_MPa
        assert np.allclose(ratios.to_numpy(), [.35, .60, .85])
        ax.plot(np.arange(3) + dx, group.E_app_MPa/1000, color=color, lw=1.1,
                alpha=.84, marker=marker, ms=4.6, markeredgewidth=.38, markeredgecolor="white",
                label=f"Seed {seed}")
    ax.set(xlim=(-.34, 2.34), ylim=(40.5, 50), xticks=[0,1,2],
           xticklabels=["0.35", "0.60", "0.85"], xlabel="ITZ-to-mortar modulus ratio",
           ylabel="Apparent modulus (GPa)")
    ax.yaxis.set_major_locator(MultipleLocator(2))
    legend(ax, loc="upper left", ncol=3, columnspacing=.68)
    save(fig, 10, "e")


def lab():
    data = pd.read_csv(ROOT / "data" / "aggregate_evidence.csv")
    fig, ax = axis(narrow=True)
    z = data[data.study_id == "Zhang2024"].sort_values("copper_slag_fine_replacement_pct")
    yy = z.strength.to_numpy()
    xx = np.arange(len(yy))
    ax.axhline(yy[0], lw=.8, linestyle=(0, (3.5, 2)), color=GRAY, alpha=.8)
    ax.bar(xx, yy, width=.62, color=[GRAY, BLUE, ORANGE, GREEN], zorder=2)
    for x, y in zip(xx, yy):
        lab = f"{y:.1f}"
        if x:
            lab += f"\n+{(y/yy[0]-1)*100:.1f}%"
        ax.annotate(lab, (x, y), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.1, linespacing=.98)
    ax.set(xlim=(-.55,3.55), ylim=(0,40), xticks=xx,
           xticklabels=[str(int(v)) for v in z.copper_slag_fine_replacement_pct],
           xlabel="Copper slag replacement (vol. %)", ylabel="28-day cube strength (MPa)")
    ax.yaxis.set_major_locator(MultipleLocator(10))
    save(fig, 12, "a")

    fig, ax = axis(narrow=True)
    series = [
        ("Control", "Control", GRAY, "o"), ("C123", "C123", ORANGE, "D"),
        ("FA45", "FA45", BLUE, "^"), ("CA67", "CA67", GREEN, "s"),
        ("CFACA1234567", "Combined", PINK, "P"),
    ]
    for (i, (code, label, col, mk)) in enumerate(series):
        z = data[(data.study_id == "Durai2024") & (data.mix_id == code)].sort_values("age")
        assert len(z) == 3 and np.allclose(z.age, [7,14,28])
        x = np.arange(3) + (i - 2) * .072
        ax.errorbar(x, z.strength.to_numpy(), yerr=z.strength_sd.to_numpy(),
                    color=col, marker=mk, ms=3.25, lw=.95, elinewidth=.86, capsize=1.7,
                    markeredgecolor="white", markeredgewidth=.3, label=label)
    ax.set(xlim=(-.32,2.32), ylim=(12,32.2), xticks=[0,1,2], xticklabels=["7","14","28"],
           xlabel="Curing age (d)", ylabel="Cube strength (MPa)")
    ax.yaxis.set_major_locator(MultipleLocator(4))
    legend(ax, loc="upper left", ncol=2, columnspacing=.62)
    save(fig, 12, "b")

    fig, ax = axis(narrow=True)
    palette = [("Mix1", "Mix 1", GRAY, "o"), ("Mix2", "Mix 2", ORANGE, "D"),
               ("Mix3", "Mix 3", GREEN, "^")]
    for i, (code, label, col, mk) in enumerate(palette):
        z = data[(data.study_id == "Romero2026") & (data.mix_id == code)].sort_values("age")
        assert len(z) == 3 and np.allclose(z.age, [7,28,60])
        x = np.arange(3) + (i - 1) * .19
        ax.bar(x, z.strength.to_numpy(), color=col, alpha=.23, width=.155)
        ax.plot(x, z.strength.to_numpy(), color=col, lw=1.18, marker=mk, ms=4,
                markeredgewidth=.4, markeredgecolor="white", label=label, zorder=4)
    ax.set(xlim=(-.44,2.44), ylim=(0,76), xticks=[0,1,2], xticklabels=["7","28","60"],
           xlabel="Curing age (d)", ylabel="Cylinder strength (MPa)")
    ax.yaxis.set_major_locator(MultipleLocator(15))
    legend(ax, loc="upper left", ncol=3, fontsize=6.65, columnspacing=.6)
    save(fig, 12, "c")


if __name__ == "__main__":
    fem()
    lab()