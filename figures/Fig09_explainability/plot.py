"""Reproduce the four-panel ExtraTrees interpretation figure and source tables."""
from pathlib import Path
import json
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
import numpy as np
import pandas as pd
from PIL import Image

from tree_attribution import enumerate_check, exact_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from concrete_model import BASE, DERIVED, MIX, SEED, NeighbourDomain, features, model_set

DARK, TEAL, RED, GRAY = "#1260D3", "#009B80", "#E84B22", "#4A5563"
PALE = "#CDD5DD"
FONT = font_manager.findfont("Times New Roman", fallback_to_default=False)
FONT_OPTIONS = {
    "font.family": "Times New Roman",
    "font.size": 8.2,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}
mpl.rcParams.update(FONT_OPTIONS)
ORDER = BASE + DERIVED
LABELS = {
    "cement": "Cement", "slag": "GGBFS", "fly_ash": "Fly ash", "water": "Water",
    "superplasticizer": "Superplasticizer", "fine_aggregate": "Fine aggregate",
    "coarse_aggregate": "Coarse aggregate", "age": "Age", "water_binder": "Water-to-binder",
    "scm_fraction": "SCM fraction", "slag_fraction": "GGBFS fraction",
    "log_age": "Log-age", "sp_binder": "Admixture-to-binder",
}
RESPONSES = {
    "water_binder": "Water-to-binder",
    "slag": "GGBFS for cement",
    "fly_ash": "Fly ash for cement",
}


def panel(axis, tag, title):
    axis.set_title(f"({tag})  {title}", loc="left", fontweight="bold", pad=9)
    axis.set_axisbelow(True)


def load_model():
    results = ROOT / "analysis" / "results"
    splits = pd.read_csv(results / "splits.csv")
    train = splits[splits["split"] == "train"].copy().reset_index(drop=True)
    test = splits[splits["split"] == "test"].copy().reset_index(drop=True)
    if set(train["mix_group"]) & set(test["mix_group"]):
        raise ValueError("A test recipe is present in training.")
    training_features, testing_features = features(train)[ORDER], features(test)[ORDER]
    fitted = model_set(SEED)["ExtraTrees"].fit(training_features, train["strength"])
    real = fitted.predict(testing_features)
    published = pd.read_csv(results / "predictions.csv").set_index("source_row")["ExtraTrees"]
    error = float(np.max(np.abs(real - test["source_row"].map(published))))
    if error > 1e-10:
        raise ValueError(f"Could not reproduce grouped test predictions. Max deviation {error}.")
    return fitted, train, test, testing_features, error


def local_responses(model, train, test):
    domain = NeighbourDomain().fit(train)
    at28 = train[train["age"] == 28]
    anchors = test[test["age"] == 28].drop_duplicates("mix_group").copy()
    minima, maxima = at28[MIX].min(), at28[MIX].max()
    result = []
    counts = {}
    for variable, label in RESPONSES.items():
        lo, hi = anchors.copy(), anchors.copy()
        shift = 0.02 * lo[["cement", "slag", "fly_ash"]].sum(axis=1)
        if variable == "water_binder":
            lo["water"] -= shift
            hi["water"] += shift
        else:
            present = (lo[variable] > shift) & (lo["cement"] > shift)
            lo, hi, shift = lo[present], hi[present], shift[present]
            lo, hi = lo.copy(), hi.copy()
            lo[variable] -= shift
            hi[variable] += shift
            lo["cement"] += shift
            hi["cement"] -= shift

        def supported(frame):
            in_range = ((frame[MIX] >= minima) & (frame[MIX] <= maxima)).all(axis=1)
            return in_range & (domain.distance(frame) <= domain.support_limit)

        if not lo.empty:
            inside = supported(lo) & supported(hi)
            counts[label] = {"attempted": len(lo), "retained": int(inside.sum())}
            lo, hi = lo[inside], hi[inside]
            baseline = model.predict(features(anchors.loc[lo.index])[ORDER])
            high, low = model.predict(features(hi)[ORDER]), model.predict(features(lo)[ORDER])
            part = anchors.loc[lo.index, ["source_row", "mix_group", "regime", "strength"]].copy()
            part = part.assign(experiment=label, strength_pred_center=baseline,
                               strength_pred_high=high, strength_pred_low=low, change_mpa=high - low,
                               distance_low=domain.distance(lo), distance_high=domain.distance(hi),
                               domain_distance_limit=domain.support_limit, span_ratio=0.04)
            for column in MIX:
                part[f"low_{column}"], part[f"high_{column}"] = lo[column], hi[column]
            result.append(part)
    return pd.concat(result, ignore_index=True), counts


def beeswarm_offsets(values, width=0.35):
    groups = np.floor((values - values.min()) / max(np.ptp(values), 1e-9) * 37).astype(int)
    tops = np.bincount(groups).max()
    result = np.zeros(len(values))
    for k in np.unique(groups):
        rows = np.flatnonzero(groups == k)
        order = np.arange(len(rows))
        steps = ((order + 1) // 2) * np.where(order % 2, 1, -1)
        result[rows] = steps * width / max((tops - 1) / 2, 1)
    return result


def plot_swarm(fig, ax, columns, shap, x):
    cmap = LinearSegmentedColormap.from_list("feature_percentile", [DARK, "#DBE1E6", RED])
    ax.axvline(0, color=GRAY, linewidth=0.75, zorder=0)
    for y, column in enumerate(columns[::-1]):
        values = shap[column].to_numpy()
        percentiles = x[column].rank(pct=True, method="average").to_numpy()
        ax.axhline(y, color="#E3E8EA", linewidth=0.5, zorder=-1)
        ax.scatter(values, y + beeswarm_offsets(values), c=percentiles, cmap=cmap, vmin=0, vmax=1,
                   edgecolors="none", s=9, alpha=0.88)
    ax.set_yticks(range(len(columns)))
    ax.set_yticklabels([LABELS[col] for col in columns[::-1]])
    ax.set_ylim(-0.55, len(columns) - 0.45)
    ax.set_xlabel("SHAP value (MPa)")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=ax, pad=0.022,
                      fraction=0.04, ticks=[0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(length=0, pad=2, labelsize=7)
    cb.outline.set_visible(False)


def plot_dependence(fig, ax, x, shap):
    age_cmap = LinearSegmentedColormap.from_list("curing_age", ["#A8EAFB", "#348EE6", "#1639A6"])
    xx, yy, zz = x["water_binder"], shap["water_binder"], x["age"]
    points = ax.scatter(xx, yy, c=zz, cmap=age_cmap, norm=LogNorm(vmin=zz.min(), vmax=zz.max()),
                        s=13, linewidths=0.18, edgecolors="white", alpha=0.94)
    ax.axhline(0, color=GRAY, linewidth=0.75)
    ax.grid(axis="y", color="#EBEEF0", linewidth=0.55)
    ax.set(xlabel="Water-to-binder mass ratio", ylabel="Water-to-binder SHAP (MPa)")
    color = fig.colorbar(points, ax=ax, pad=0.025, fraction=0.04)
    color.ax.yaxis.set_major_locator(FixedLocator([1, 7, 28, 90, 365]))
    color.ax.yaxis.set_major_formatter(ScalarFormatter())
    color.ax.tick_params(which="minor", length=0)
    color.set_label("Age (d)", labelpad=2)
    color.ax.tick_params(labelsize=7, pad=2)
    color.outline.set_visible(False)


def plot_response(axis, frame):
    levels = list(RESPONSES.values())
    palette = [DARK, TEAL, RED]
    for position, (label, color) in enumerate(zip(levels[::-1], palette[::-1])):
        values = frame.loc[frame["experiment"] == label, "change_mpa"]
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        axis.scatter(values, position + beeswarm_offsets(values.to_numpy(), width=0.15), s=13,
                     color=color, alpha=0.62, linewidths=0)
        axis.hlines(position, q1, q3, color=color, lw=3.4, zorder=3)
        axis.scatter(median, position, s=29, facecolor="white", edgecolor=color, linewidth=1.2, zorder=4)
    axis.axvline(0, color=GRAY, linewidth=0.75, zorder=0)
    axis.set_yticks(range(len(levels)))
    axis.set_yticklabels([f"{name}\n(n = {(frame.experiment == name).sum()})" for name in levels[::-1]])
    axis.set_ylim(-0.44, len(levels) - 0.56)
    axis.set_xlabel("Predicted strength change (MPa)")


def waterfall_table(test, shap, base):
    anchors = test[(test["age"] == 28) & (test["regime"] == "Ternary")]
    if anchors.empty:
        anchors = test[test["age"] == 28]
    row = (anchors["strength"] - anchors["strength"].median()).abs().idxmin()
    effects = shap.loc[row]
    main = effects.abs().nlargest(4).index.tolist()
    contributions = [(LABELS[feature], effects[feature]) for feature in main]
    contributions.append(("Other features", effects.drop(main).sum()))
    table = pd.DataFrame(contributions, columns=["feature", "effect_mpa"])
    table["end_mpa"] = base + table["effect_mpa"].cumsum()
    table["start_mpa"] = table["end_mpa"] - table["effect_mpa"]
    table["source_row"] = test.loc[row, "source_row"]
    table["observed_strength_mpa"] = test.loc[row, "strength"]
    return table


def plot_waterfall(axis, waterfall):
    ranks = np.arange(len(waterfall))[::-1]
    base = waterfall["start_mpa"].iloc[0]
    total = waterfall["end_mpa"].iloc[-1]
    for p, (_, r) in enumerate(waterfall.iterrows()):
        direction = r["effect_mpa"]
        left = min(r["start_mpa"], r["end_mpa"])
        color = TEAL if direction >= 0 else RED
        row = ranks[p]
        axis.barh(row, abs(direction), left=left, color=color, height=0.54, zorder=3)
        if p < len(waterfall) - 1:
            axis.plot([r["end_mpa"]] * 2, [row - 0.27, ranks[p + 1] + 0.27], color=PALE, lw=0.8)
    axis.axvline(base, linestyle="--", color=GRAY, lw=0.8)
    axis.axvline(total, color=DARK, lw=0.8)
    axis.set_yticks(ranks)
    axis.set_yticklabels(waterfall["feature"])
    axis.set_ylim(-0.55, len(waterfall) - 0.1)
    axis.set_xlabel("Cumulative strength prediction (MPa)")
    xmin = min(waterfall["start_mpa"].min(), waterfall["end_mpa"].min())
    xmax = max(waterfall["start_mpa"].max(), waterfall["end_mpa"].max())
    margin = 0.23 * max(xmax - xmin, 3)
    axis.set_xlim(xmin - margin, xmax + margin)
    axis.text(0.0, 1.01, f"Base {base:.1f}   |   Predicted {total:.1f}   |   Observed "
              f"{waterfall.observed_strength_mpa.iloc[0]:.1f} MPa", transform=axis.transAxes, fontsize=7.4)


def save_tables(test, x, shap, response, waterfall, checks):
    info = test[["source_row", "mix_group", "regime", "strength"]]
    joined = pd.concat([info, x, shap.add_prefix("shap_")], axis=1)
    joined.to_csv(HERE / "source_data.csv", index=False)
    response.to_csv(HERE / "local_response_data.csv", index=False)
    waterfall.to_csv(HERE / "waterfall_data.csv", index=False)
    summary = shap.abs().mean().rename("mean_abs_shap_mpa").sort_values(ascending=False)
    summary.to_csv(HERE / "shap_summary.csv", index_label="feature")
    response.groupby("experiment")["change_mpa"].agg(
        n="size", median="median", q1=lambda r: r.quantile(0.25), q3=lambda r: r.quantile(0.75),
        fraction_negative=lambda r: (r < 0).mean()).to_csv(HERE / "response_summary.csv")
    (HERE / "qa.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    model, train, test, x, reproduced = load_model()
    print(f"Reproduced {len(test)} predictions, max difference {reproduced:.3g} MPa.", flush=True)
    values, base = exact_values(model, x)
    shap = pd.DataFrame(values, index=x.index, columns=ORDER)
    predictions = model.predict(x)
    closure = float(np.max(np.abs(base + shap.sum(axis=1) - predictions)))
    brute_force = enumerate_check(model.estimators_[0].tree_, x.iloc[0].to_numpy())
    if max(closure, brute_force) > 1e-9:
        raise AssertionError(f"SHAP verification failed: closure {closure}, enumeration {brute_force}")
    response, counts = local_responses(model, train, test)
    waterfall = waterfall_table(test, shap, base)
    checks = {
        "test_rows": len(test), "test_mix_groups": int(test["mix_group"].nunique()),
        "reproduced_max_abs_mpa": reproduced,
        "shap_additivity_max_abs_mpa": closure,
        "single_tree_8192_coalition_max_abs_mpa": brute_force,
        "expected_mpa": base, "local_response": counts, "font": Path(FONT).stem,
        "width_mm": 180, "height_mm": 145, "raster_dpi": 600,
    }
    summary = save_tables(test, x, shap, response, waterfall, checks)

    # Double-column physical size is 180 mm by 145 mm.
    fig, axes = plt.subplots(2, 2, figsize=(7.08661417, 5.70866142), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.055, h_pad=0.08, wspace=0.055, hspace=0.085)
    a, b, c, d = axes.ravel()
    plot_swarm(fig, a, summary.index[:8].tolist(), shap, x)
    plot_dependence(fig, b, x, shap)
    plot_response(c, response)
    plot_waterfall(d, waterfall)
    panel(a, "a", "Global feature attribution")
    panel(b, "b", "Water-to-binder and curing age")
    panel(c, "c", "Local responses at 28 days")
    panel(d, "d", "Example prediction breakdown")
    print(json.dumps(checks, indent=2), flush=True)
    fig.savefig(HERE / "figure.svg")
    fig.savefig(HERE / "figure.pdf")
    fig.savefig(HERE / "figure.png", dpi=600)
    # TIFF is written from exactly the same rendered pixels as the PNG.
    # Use raw compression to support Pillow builds without libtiff.
    with Image.open(HERE / "figure.png") as raster:
        raster.convert("RGB").save(HERE / "figure.tiff", dpi=(600, 600), compression="raw")
    plt.close(fig)


if __name__ == "__main__":
    main()
