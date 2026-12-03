from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis" / "results"
OUTPUT = ROOT / "新版独立子图_PNG"

NAVY = "#244E76"
TEAL = "#178681"
CORAL = "#D06D52"
OCHRE = "#BE8C34"
GRAY = "#546378"
INK = "#223953"
GRID = "#E4EBF2"
PALE = "#BED6E8"
POLICIES = ["source_lower", "recipe_recalibration", "publication_recalibration"]
POLICY_LABELS = ["Yeh", "Recipe", "Publication"]
POLICY_COLORS = [GRAY, NAVY, TEAL]
METHODS = [
    ("Direct pooling GBDT", "Pooled GBDT", NAVY, "o"),
    ("Feature-dependent residual correction", "Residual correction", CORAL, "^"),
    ("Target-only Ridge", "Target-only Ridge", TEAL, "s"),
]
SHOT_COUNTS = [5, 10, 20, 40]

def configure():
    findfont(FontProperties(family="Times New Roman", weight="bold"), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Times New Roman", "font.weight": "bold", "font.size": 9.1,
        "axes.labelweight": "bold", "axes.labelsize": 9.8, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
        "axes.linewidth": .68, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": .68, "ytick.major.width": .68, "xtick.major.size": 3.2,
        "ytick.major.size": 3.2, "axes.axisbelow": True, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 8.1, "savefig.facecolor": "white",
    })

def save(fig, name):
    dest = OUTPUT / f"{name}.png"
    fig.savefig(dest, dpi=600, bbox_inches="tight", pad_inches=.075)
    plt.close(fig)
    print(dest.name)

def coverage_panel():
    fig, ax = plt.subplots(figsize=(3.42, 2.43))
    tables = [pd.read_csv(DATA / f) for f in ("intervals.csv", "external_intervals.csv")]
    sets = [table.query("model == 'DynamicContext' and regime == 'All'").sort_values("nominal")
            for table in tables]
    assert all(len(df) == 5 for df in sets)
    ax.fill_between(sets[0].nominal.to_numpy(), sets[0].group_coverage.to_numpy(),
                    sets[1].group_coverage.to_numpy(), color=PALE, alpha=.26, linewidth=0)
    ax.plot([.48, .985], [.48, .985], color=GRAY, lw=1.0, ls=(0, (3, 2)), label="Nominal")
    for data, label, color, marker in zip(sets, ["Yeh recipe holdout", "Liu external data"],
                                           [NAVY, CORAL], ["o", "s"]):
        ax.plot(data.nominal, data.group_coverage, color=color, marker=marker, lw=1.55,
                ms=4.5, mec="white", mew=.45, label=label, zorder=3)
        row = data[np.isclose(data.nominal, .9)].iloc[0]
        ax.annotate(f"{row.group_coverage:.1%}", (.90, row.group_coverage),
                    xytext=(-7, 7), textcoords="offset points", ha="right",
                    color=color, fontsize=8.25)
    ax.set(xlim=(.48, .985), ylim=(.20, 1.03), xticks=[.5, .6, .7, .8, .9, .95],
           yticks=[.2, .4, .6, .8, 1.0], xlabel="Nominal two-sided coverage (%)",
           ylabel="Complete-recipe coverage")
    ax.set_xticklabels(["50", "60", "70", "80", "90", "95"])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.legend(loc="lower right", handlelength=1.5, labelspacing=.28,
              borderaxespad=.55)
    save(fig, "Fig04_a")

def prediction_panel():
    fig, ax = plt.subplots(figsize=(3.42, 2.43))
    frame = pd.read_csv(DATA / "external_predictions.csv")
    assert len(frame) == 631 and frame.in_support.sum() == 263
    ax.plot([0, 110], [0, 110], color=GRAY, lw=1.0, ls=(0, (3, 2)), label="1:1 line", zorder=1)
    for flag, name, color, marker in [(False, "Outside support", CORAL, "s"),
                                       (True, "Inside support", NAVY, "o")]:
        part = frame[frame.in_support == flag]
        ax.scatter(part.strength, part.DynamicContext, s=12, color=color,
                   alpha=.46, marker=marker, linewidths=0,
                   label=f"{name} (n = {len(part)})", zorder=2)
    ax.set(xlim=(0, 110), ylim=(0, 110), xticks=range(0, 111, 20),
           yticks=range(0, 111, 20), xlabel="Published 28-day strength (MPa)",
           ylabel="Dynamic-gate prediction (MPa)")
    ax.grid(color=GRID, lw=.65)
    ax.legend(loc="lower right", handlelength=1.1, labelspacing=.24, borderaxespad=.55)
    save(fig, "Fig04_b")

def transfer_panels():
    data = pd.read_csv(DATA / "transfer.csv")
    domains = [("Fly ash presence withheld", "Fig04_c"),
               ("Slag presence withheld", "Fig04_d")]
    domain_data = data[data.scenario.isin([x for x, _ in domains])]
    included = domain_data[domain_data.method.isin([row[0] for row in METHODS]) &
                           domain_data.shots.isin(SHOT_COUNTS)]
    yrange = [np.floor(included.mae.min() - .20), np.ceil(included.mae.max() + .32)]
    x = np.arange(len(SHOT_COUNTS), dtype=float)
    for domain, name in domains:
        fig, ax = plt.subplots(figsize=(3.42, 2.43))
        part = data[data.scenario == domain]
        base = part.loc[part.method == "Source-only GBDT", "mae"].item()
        ax.axhline(base, color=GRAY, lw=1.05, ls=(0, (3, 2)), zorder=1)
        for offset, (key, label, color, marker) in zip([-.24, 0, .24], METHODS):
            rows = part[part.method == key]
            sample = [rows[rows.shots == shots].sort_values("repeat").mae.to_numpy() for shots in SHOT_COUNTS]
            assert all(len(set_) == 10 for set_ in sample)
            xx = x + offset
            ax.boxplot(sample, positions=xx, widths=.175, manage_ticks=False,
                             patch_artist=True, showfliers=False, whis=(0, 100),
                             boxprops={"edgecolor": color, "facecolor": mpl.colors.to_rgba(color, .16), "linewidth": .85},
                             whiskerprops={"color": color, "linewidth": .75},
                             capprops={"color": color, "linewidth": .75},
                             medianprops={"color": color, "linewidth": 1.1})
            for position, values in zip(xx, sample):
                jitter = np.linspace(-.062, .062, len(values))
                ax.scatter(position + jitter, values, color=color, alpha=.44, s=7,
                           linewidths=0, zorder=3)
            medians = [np.median(values) for values in sample]
            ax.plot(xx, medians, color=color, lw=1.05, alpha=.90, marker=marker, ms=3.7,
                    markeredgecolor="white", markeredgewidth=.40, label=label, zorder=4)
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], color=GRAY, ls=(0, (3,2)), lw=1.0))
        labels.append("Source-only GBDT")
        ax.grid(axis="y", color=GRID, lw=.65)
        ax.set(xlim=(-.52, 3.52), ylim=yrange, xticks=x, xticklabels=SHOT_COUNTS,
               xlabel="Labeled target recipes", ylabel="Target MAE (MPa)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.21),
                  handlelength=1.15, handletextpad=.45, columnspacing=1.1, labelspacing=.26)
        save(fig, name)

def publication_panels():
    df = pd.read_csv(DATA / "external_study_calibration.csv")
    scores = df.query("scope == 'All'").set_index("policy").loc[POLICIES]
    margins = pd.read_csv(DATA / "external_study_margins.csv")
    units = np.arange(3, dtype=float)
    width = .235

    fig, ax = plt.subplots(figsize=(2.61, 2.19))
    for row, (policy, name, color) in enumerate(zip(POLICIES, POLICY_LABELS, POLICY_COLORS)):
        vals = scores.loc[policy, ["row_coverage", "recipe_coverage", "publication_coverage"]].to_numpy(float)
        yy = units + (row - 1) * .25
        ax.barh(yy, vals, height=width, color=mpl.colors.to_rgba(color, .29), linewidth=0)
        ax.scatter(vals, yy, c=color, marker="o", s=12, linewidths=0, zorder=4)
        for value, y in zip(vals, yy):
            ax.text(value + .027, y, f"{value:.1%}", va="center", color=color, fontsize=7.25)
    ax.axvline(.90, color=GRAY, lw=.75, ls=(0,(3,2)), zorder=2)
    ax.set(xlim=(0, 1.18), ylim=(2.43, -.46), xticks=[0, .25, .50, .75, 1.00],
           yticks=units, yticklabels=["Record", "Recipe", "Publication"],
           xlabel="One-sided empirical coverage")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color=GRID, lw=.62)
    ax.legend([Patch(facecolor=co) for co in POLICY_COLORS], POLICY_LABELS,
              loc="upper center", bbox_to_anchor=(.51,-.24), ncol=3, handlelength=.9,
              handletextpad=.35, columnspacing=.70, fontsize=7.75)
    save(fig, "Fig08_a")

    fig, ax = plt.subplots(figsize=(2.61, 2.19))
    for i,(policy,color) in enumerate(zip(POLICIES, POLICY_COLORS)):
        subset = margins.loc[margins.policy == policy].sort_values("fold").margin_mpa.to_numpy()
        center = float(scores.loc[policy, "mean_margin_mpa"])
        if i:
            assert len(subset) == 5
            ax.vlines(i, subset.min(), subset.max(), color=color, linewidth=.85, alpha=.68)
            ax.scatter(i + np.linspace(-.09,.09,len(subset)), subset, c=color, s=19, alpha=.70,
                       linewidths=.3, edgecolors="white", zorder=3)
        ax.plot([i-.17,i+.17], [center,center], color=color, lw=1.7, zorder=4)
        maxval = max([center, *subset])
        ax.text(i, maxval + 1.0, f"{center:.2f}", ha="center", color=color, fontsize=8.0)
    ax.set(xlim=(-.45, 2.48), ylim=(0, 28), xticks=units, xticklabels=POLICY_LABELS,
           xlabel="Calibration unit", ylabel="Strength margin (MPa)")
    ax.grid(axis="y", color=GRID, lw=.65)
    save(fig, "Fig08_b")

    fig, ax = plt.subplots(figsize=(2.61, 2.19))
    total = scores.selected_30_mpa.to_numpy()
    failed = scores.false_acceptance_30_mpa.to_numpy()
    passed = total - failed
    ax.bar(units, passed, color=PALE, width=.57, label="Measured pass")
    ax.bar(units, failed, bottom=passed, color=CORAL, width=.57, label="Below 30 MPa")
    for i, (tot, bad) in enumerate(zip(total, failed)):
        ax.text(i, tot + 14, f"{bad} / {tot}", ha="center", va="bottom", fontsize=8.05)
    ax.set(xlim=(-.49, 2.49), ylim=(0, 555), xticks=units, xticklabels=POLICY_LABELS,
           yticks=[0,100,200,300,400,500], xlabel="Calibration unit", ylabel="Selected external records")
    ax.grid(axis="y", color=GRID, lw=.65)
    ax.legend(loc="upper right", handlelength=.95, handletextpad=.35, fontsize=7.8, labelspacing=.25)
    save(fig, "Fig08_c")

if __name__ == "__main__":
    configure()
    OUTPUT.mkdir(exist_ok=True)
    coverage_panel()
    prediction_panel()
    transfer_panels()
    publication_panels()
