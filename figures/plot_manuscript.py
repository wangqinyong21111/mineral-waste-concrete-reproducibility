from plot_core import (
    ROOT, OUT, MODEL, DARK, TEAL, GOLD, RED, GRAY, LIGHT, panel, export,
    data_figure, fem_figure, plt, np, pd
)

REGIME = {
    "Portland only": ("Portland only", GRAY),
    "Fly ash only": ("Fly ash only", GOLD),
    "Slag only": ("GGBFS only", DARK),
    "Ternary": ("Fly ash + GGBFS", TEAL),
}
MODELS = {"DynamicContext": "Dynamic gate", "FixedWeight": "Fixed weights",
          "EqualWeight": "Equal weights", "ExtraTrees": "ExtraTrees",
          "DynamicComposition": "Composition gate"}


def internal_figure():
    paths = [MODEL/name for name in ("leakage_audit.csv", "point_metrics.csv",
                                    "predictions.csv", "paired_bootstrap.csv")]
    split, scores, pred, boot = [pd.read_csv(path) for path in paths]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8), constrained_layout=True)
    a, b, c, d = axes.ravel()
    panel(a, "a", "Validation split changes the error")
    paired = split.pivot(index="repeat", columns="scheme", values="rmse")
    for values in paired[["by_row", "by_mix"]].to_numpy():
        a.plot([0, 1], values, "-o", color="#B1C4EC", alpha=.85, ms=2.6, lw=.7)
    a.plot([0, 1], paired[["by_row", "by_mix"]].mean().to_numpy(),
           "-o", color=DARK, lw=1.75, ms=5, label="Mean")
    a.set(xticks=[0, 1], xticklabels=["By row", "By recipe"], xlim=(-.25, 1.25),
          ylabel="RF test RMSE (MPa)")
    a.legend(loc="upper left")
    panel(b, "b", "Accuracy on withheld recipes")
    keep = ["ExtraTrees", "GBDT", "GPR", "DynamicContext", "FixedWeight", "RSK", "RF", "KNN"]
    chosen = scores.set_index("model").loc[keep].iloc[::-1]
    pos = np.arange(len(chosen))
    b.hlines(pos, 0, chosen.rmse, color=LIGHT, lw=.9)
    b.scatter(chosen.rmse, pos, s=20,
              color=[RED if m == "DynamicContext" else DARK for m in chosen.index], zorder=3)
    b.set(yticks=pos, yticklabels=[MODELS.get(m,m) for m in chosen.index],
          xlabel="Test RMSE (MPa)", xlim=(0, 8.2))
    panel(c, "c", "Measured and predicted strength")
    c.plot([0, 90], [0, 90], "--", lw=.8, color=GRAY)
    for ux, (label, color) in REGIME.items():
        dfr = pred[pred.regime == ux]
        c.scatter(dfr.strength, dfr.DynamicContext, color=color, label=label,
                  s=10, alpha=.58, linewidths=0)
    c.set(xlim=(0, 90), ylim=(0, 90), xlabel="Measured strength (MPa)",
          ylabel="Dynamic gate prediction (MPa)")
    c.legend(loc="upper left", ncol=2, columnspacing=.9, handletextpad=.35)
    panel(d, "d", "Paired effect of the dynamic gate")
    sel = boot[boot.comparator.isin(["RSK", "FixedWeight", "ExtraTrees"])].reset_index(drop=True)
    ix = np.arange(len(sel))
    d.axvline(0, color=GRAY, linestyle="--", linewidth=.8)
    d.errorbar(sel.delta_mae, ix,
               xerr=[sel.delta_mae-sel.ci95_low, sel.ci95_high-sel.delta_mae],
               fmt="o", color=RED, ms=4, capsize=3, lw=1)
    d.set(yticks=ix, yticklabels=[MODELS.get(m,m) for m in sel.comparator], ylim=(-.55, 2.55),
          xlabel="MAE of dynamic gate minus comparator (MPa)")
    export(fig, "Fig02_prediction_and_leakage", paths,
           "Fig. 2 | Validation split and model performance. (a) Identical RF model under row-wise or recipe-wise splitting, 12 paired seeds. (b) Selected baselines on the same recipe holdout. (c) Dynamic gate predictions for all 223 held-out observations from 86 recipes. (d) 95% percentile intervals from 2,500 paired recipe bootstraps. Negative differences favor the dynamic gate.")


def transfer_figure():
    paths = [MODEL/name for name in ("intervals.csv", "external_intervals.csv",
                "external_predictions.csv", "transfer.csv", "external_metrics.csv")]
    inside, outside, pred, transfer, _ = [pd.read_csv(path) for path in paths]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.65), constrained_layout=True)
    a, b, c, d = axes.ravel()
    panel(a, "a", "Coverage falls on independent data")
    a.plot([.48, .98], [.48, .98], "--", color=GRAY, lw=.85, label="Nominal")
    for frame, label, color, sym in [(inside, "Yeh recipe holdout", DARK, "o"),
                                    (outside, "Liu external compilation", RED, "s")]:
        rows = frame[(frame.regime == "All") & (frame.model == "DynamicContext")].sort_values("nominal")
        a.plot(rows.nominal, rows.group_coverage, marker=sym, ms=3.5, lw=1.35,
               color=color, label=label)
    a.set(xlim=(.48, .98), ylim=(.2, 1.01),
          xticks=[.5, .7, .8, .9, .95], xlabel="Nominal two-sided coverage",
          ylabel="Observed complete-recipe coverage")
    a.legend(loc="lower right")
    panel(b, "b", "Independent 28-day predictions")
    b.plot([0, 110], [0, 110], "--", color=GRAY, lw=.8)
    for flag, lab, col in [(False, "Outside support screen", RED),
                           (True, "Inside support screen", DARK)]:
        z = pred[pred.in_support == flag]
        b.scatter(z.strength, z.DynamicContext, s=9, c=col, label=lab,
                  alpha=.42, linewidth=0)
    b.set(xlim=(0, 110), ylim=(0, 110), xlabel="Published strength (MPa)",
          ylabel="Dynamic gate prediction (MPa)")
    b.legend(loc="lower right", handletextpad=.2)
    methods = {"Direct pooling GBDT": ("Pooled GBDT", TEAL, "o"),
               "Feature-dependent residual correction": ("Residual correction", RED, "^"),
               "Target-only Ridge": ("Target-only Ridge", GOLD, "s")}
    for ax, label, scenario, title in [(c, "c", "Fly ash presence withheld", "Transfer to fly ash mixtures"),
                                      (d, "d", "Slag presence withheld", "Transfer to GGBFS mixtures")]:
        panel(ax, label, title)
        sub = transfer[transfer.scenario == scenario]
        for method, (lab, color, marker) in methods.items():
            selected = sub[(sub.method == method) & sub.shots.isin([5, 10, 20, 40])]
            limits = selected.groupby("shots").mae.quantile([.25, .5, .75]).unstack()
            xx = limits.index.to_numpy()
            ax.plot(xx, limits[.5].to_numpy(), marker=marker, color=color, label=lab,
                    ms=3.5, lw=1.2)
            ax.fill_between(xx, limits[.25].to_numpy(), limits[.75].to_numpy(),
                            color=color, alpha=.12, linewidth=0)
        origin = sub.loc[sub.method == "Source-only GBDT", "mae"].iloc[0]
        ax.axhline(origin, color=GRAY, linestyle="--", lw=.9, label="Source-only GBDT")
        ax.set(xticks=[5, 10, 20, 40], xlabel="Labeled target recipes", ylabel="Target MAE (MPa)")
    c.legend(loc="upper right", fontsize=7.5, labelspacing=.25)
    export(fig, "Fig03_transfer_and_calibration", paths,
           "Fig. 3 | Prediction uncertainty and transfer under distribution shift. (a) Observed coverage requires every measurement for a recipe to lie in its two-sided interval. (b) 631 external 28-day observations harmonized by the compiler to cylinder-equivalent strength. (c,d) Median and interquartile range over adaptation draws evaluated on a fixed target recipe set. One shot is one labeled recipe, preferably at 28 days. The third scenario, jointly withheld fly ash and GGBFS, is included in the source data.")


def design_figure():
    paths = [MODEL/name for name in ("candidates.csv", "design_summary.csv",
                                     "historical_screen.csv")]
    candidates, tab, history = [pd.read_csv(path) for path in paths]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.75), constrained_layout=True)
    a, b, c, d = axes.ravel()
    panel(a, "a", "Candidate trade-off at 30 MPa")
    pool = candidates[(candidates.threshold_mpa == 30) & candidates.in_support &
                      candidates.passes_envelope]
    a.scatter(pool.cement, 100*pool.scm_fraction, s=5, color="#B4CBF3", alpha=.32, lw=0)
    for flag, lab, col, marker in [("deterministic_pareto", "Point-estimate front", DARK, "o"),
                                   ("reliable_pareto", "Lower-bound front", RED, "^")]:
        keep = pool[pool[flag]]
        a.scatter(keep.cement, 100*keep.scm_fraction, label=lab, s=13,
                  marker=marker, color=col, lw=0, alpha=.74)
    a.set(xlabel="Cement content (kg/m³)", ylabel="SCM share of binder (%)")
    a.legend(loc="upper right")
    panel(b, "b", "Strength margin filters candidates")
    for key, lab, col, marker in [("deterministic", "Point estimate", DARK, "o"),
                                  ("reliable", "90% lower bound", RED, "^")]:
        sel = tab[tab.screen == key]
        b.plot(sel.threshold_mpa, sel.pass_count, marker=marker, ms=4,
               label=lab, color=col, linewidth=1.3)
    b.set(xlabel="Required 28-day strength (MPa)", ylabel="Eligible candidates passing")
    b.legend(loc="upper right")
    panel(c, "c", "False acceptances on held-out recipes")
    n = np.arange(tab.threshold_mpa.nunique())
    for j, (key, label, color) in enumerate([("deterministic", "Point estimate", DARK),
                                             ("reliable", "90% lower bound", RED)]):
        sel = tab[tab.screen == key]
        loc = n + (j-.5)*.34
        c.bar(loc, sel.historical_false_acceptance, color=color, width=.30, label=label)
        for x0, k, t in zip(loc, sel.historical_false_acceptance, sel.historical_selected):
            c.text(x0, k+.14, f"{k}/{t}", ha="center", fontsize=7.2, color=color)
    c.set(xticks=n, xticklabels=tab.threshold_mpa.unique(), ylim=(0, 6.1),
          xlabel="Required 28-day strength (MPa)", ylabel="False acceptances (count)")
    panel(d, "d", "Safety–yield trade-off at 30 MPa")
    z = history[(history.threshold_mpa == 30) & history.in_support & history.passes_envelope]
    d.axvline(30, linestyle=":", lw=.75, color=GRAY)
    d.axhline(30, linestyle=":", lw=.75, color=GRAY)
    for mask, lbl, col, mk in [(~z.deterministic_pass, "Screened out", "#A5B5D6", "o"),
                               (z.deterministic_pass & ~z.reliable_pass, "Point only", DARK, "o"),
                               (z.reliable_pass, "Also passed lower bound", RED, "^")]:
        v = z[mask]
        d.scatter(v.strength, v.point_strength, color=col, marker=mk, label=lbl,
                  s=15, alpha=.75, linewidths=0)
    d.set(xlabel="Held-out measured strength (MPa)", ylabel="Point estimate (MPa)")
    d.legend(loc="lower right", handletextpad=.15, labelspacing=.25)
    export(fig, "Fig04_inverse_screening", paths,
           "Fig. 4 | Support-constrained 28-day inverse screening. (a) Two-dimensional projection of three-objective Pareto sets at 30 MPa, with all eligible candidates shown. The third objective is point strength or its lower bound, respectively. (b) Candidate retention versus strength requirement. (c) Counts shown as false acceptances divided by accepted held-out mixtures. (d) Historical holdout at 30 MPa. Candidate interpolation is a numerical search and has no experimental strength labels.")


def aggregate_figure():
    src = ROOT / "data" / "aggregate_evidence.csv"
    data = pd.read_csv(src)
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.65), constrained_layout=True)
    a, b, c = axes
    panel(a, "a", "Zhang et al. (2024)")
    z = data[data.study_id == "Zhang2024"].sort_values("copper_slag_fine_replacement_pct")
    a.plot(z.copper_slag_fine_replacement_pct, z.strength, "-o", color=DARK, lw=1.25, ms=4)
    a.set(xticks=[0,20,30,40], xlabel="Copper slag in fine aggregate\n(vol. %)",
          ylabel="28-day cube strength (MPa)", ylim=(22,33))
    panel(b, "b", "Durai et al. (2024)")
    definitions = [("Control","Control",GRAY), ("C123","C123",GOLD), ("FA45","FA45",DARK),
                   ("CA67","CA67",TEAL), ("CFACA1234567","Combined",RED)]
    for mix, label, col in definitions:
        z = data[(data.study_id == "Durai2024") & (data.mix_id == mix)]
        b.errorbar(z.age, z.strength, yerr=z.strength_sd, label=label,
                   color=col, marker="o", ms=2.7, linewidth=.9, capsize=2)
    b.set(xticks=[7,14,28], xlabel="Curing age (d)", ylabel="Cube strength (MPa)", ylim=(12,29))
    b.legend(ncol=2, loc="upper left", fontsize=7.2, handlelength=.9, columnspacing=.55)
    panel(c, "c", "Romero et al. (2026)")
    for mix, label, col in [("Mix1","Mix 1",GRAY), ("Mix2","Mix 2",RED), ("Mix3","Mix 3",TEAL)]:
        z = data[(data.study_id == "Romero2026") & (data.mix_id == mix)]
        c.plot(z.age, z.strength, label=label, color=col, marker="o", ms=3.5, lw=1)
    c.set(xticks=[7,28,60], xlabel="Curing age (d)", ylabel="Cylinder strength (MPa)",
          ylim=(25,67))
    c.legend(loc="upper left", fontsize=7.2, labelspacing=.25)
    for ax in axes:
        ax.grid(axis="y", color=LIGHT, linewidth=.5)
    export(fig, "Fig06_aggregate_experiments", [src],
           "Fig. 6 | Published experiments on aggregate replacement. (a) Four means from 100 mm cubes as reported by Zhang et al. (b) 150 mm cube means and sample standard deviations calculated from three measured compression loads per mix and age in the Durai et al. workbook. C123 changes the binder, FA45 combines copper slag and foundry sand, CA67 replaces coarse aggregate, and Combined integrates the substitutions. (c) 150 by 300 mm cylinder means for mixes with simultaneous changes in multiple recipe variables from Romero et al. Two cylinders per mix at 7 and 28 days and one at 60 days. Strength values are retained in each study's measurement convention.")


if __name__ == "__main__":
    data_figure()
    internal_figure()
    transfer_figure()
    design_figure()
    fem_figure()
    aggregate_figure()
