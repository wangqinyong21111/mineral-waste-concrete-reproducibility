from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from plot_core import MODEL, ROOT, DARK, TEAL, GOLD, RED, GRAY, LIGHT, panel, export, plt, np, pd


def publication_figure():
    paths = [MODEL/name for name in ("external_study_calibration.csv",
                "external_study_margins.csv", "external_study_bounds.csv")]
    df, margins, _ = [pd.read_csv(path) for path in paths]
    labels = ["Yeh lower bound", "External recipes", "External publications"]
    policies = ["source_lower", "recipe_recalibration", "publication_recalibration"]
    colors = [GRAY, DARK, RED]
    tab = df[df.scope == "All"].set_index("policy").loc[policies]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.74), constrained_layout=True)
    a, b, c = axes
    panel(a, "a", "Coverage by grouping unit")
    yy = np.arange(3)
    for i, (label, color) in enumerate(zip(labels, colors)):
        vals = tab.iloc[i][["row_coverage","recipe_coverage","publication_coverage"]].to_numpy(float)
        a.plot(vals, yy+(i-1)*.19, "o", ms=4.3, color=color, label=label)
    a.axvline(.9, ls="--", color=GRAY, lw=.75)
    a.set(yticks=yy, yticklabels=["Record","Recipe","Publication"], xlim=(.4,1.01),
          xticks=[.5,.7,.9,1.], xlabel="One-sided empirical coverage", ylim=(2.55,-1.15))
    a.legend(loc="upper left", fontsize=7, labelspacing=.20, handletextpad=.1)
    panel(b, "b", "Calibration margins")
    for i, (name, color) in enumerate(zip(policies, colors)):
        if i:
            vals = margins.loc[margins.policy == name, "margin_mpa"].to_numpy()
            b.scatter(np.repeat(i, len(vals))+np.linspace(-.075,.075,len(vals)),
                      vals, s=12, color=color, alpha=.65, linewidths=0)
        b.plot([i-.145, i+.145], [tab.iloc[i].mean_margin_mpa]*2, lw=1.3, color=color)
    b.set(xlim=(-.45, 2.45), xticks=range(3), xticklabels=["Yeh","Recipe","Paper"],
          xlabel="Calibration unit", ylabel="Strength margin (MPa)", ylim=(0,25))
    b.grid(axis="y", color=LIGHT, linewidth=.65)
    panel(c, "c", "Selection at 30 MPa")
    safe = tab.selected_30_mpa-tab.false_acceptance_30_mpa
    c.bar(yy, safe, color="#A8CEF9", width=.55, label="Measured pass")
    c.bar(yy, tab.false_acceptance_30_mpa, bottom=safe, color=RED, width=.55,
          label="Measured below 30 MPa")
    for i, (k, total) in enumerate(zip(tab.false_acceptance_30_mpa, tab.selected_30_mpa)):
        c.text(i, total+10, f"{k}/{total}", color=GRAY, ha="center", va="bottom", fontsize=7.5)
    c.set(xticks=yy, xticklabels=["Yeh","Recipe","Paper"], ylim=(0,620),
          xlabel="Calibration unit", ylabel="Selected external records")
    c.legend(loc="upper right", fontsize=7, labelspacing=.25)
    export(fig, "Fig07_publication_calibration", paths,
        "Fig. 7 | Calibration across held-out external publications. The Yeh-trained point model is frozen. Five folds separate publications. (a) Coverage by record, publication–recipe combination, and whole publication. (b) Margins across folds with record-weighted mean shown by horizontal segments. (c) Number selected by a 30 MPa lower bound and observed failures among those selected. This stress test includes observations outside the original Yeh composition support.")


def composition_figure():
    paths = [ROOT/"data"/"uci_yeh.csv", MODEL/"external_predictions.csv", MODEL/"transfer.csv"]
    yeh, ext, runs = [pd.read_csv(p) for p in paths]
    fig, (a,b) = plt.subplots(1,2, figsize=(7.,3.8), gridspec_kw={"width_ratios":[1.12,1]},
                              constrained_layout=True)
    h = np.sqrt(3)/2
    vertices = np.array([[.5,h],[0.,0.],[1.,0.]])
    for t in [.2, .4, .6, .8]:
        for i in range(3):
            other = [j for j in range(3) if j != i]
            pair = vertices[i]*t + vertices[other]*(1-t)
            a.plot(*pair.T, color=LIGHT, lw=.55, zorder=0)
    a.plot(*vertices[[0,1,2,0]].T, color=GRAY, lw=.85, zorder=1)
    recipe = ["cement","slag","fly_ash","water","superplasticizer","coarse_aggregate","fine_aggregate"]
    for table, label, color, marker in [(ext, "Liu external", RED, "o"),
                                         (yeh, "Yeh", DARK, "s")]:
        normalized = table.drop_duplicates(recipe)[["cement","fly_ash","slag"]].to_numpy(float)
        x,y = (normalized/normalized.sum(axis=1)[:,None] @ vertices).T
        a.scatter(x,y,s=13,c=color,marker=marker,label=label,alpha=.47,linewidths=0)
    a.set(xlim=(-.12,1.12),ylim=(-.16,1.02), aspect="equal")
    a.set_axis_off()
    a.text(.5,h+.045,"Cement",ha="center",va="bottom")
    a.text(.0,-.04,"Fly ash",ha="center",va="top")
    a.text(1.,-.04,"GGBFS",ha="center",va="top")
    a.legend(loc="lower center", bbox_to_anchor=(.5,-.075), ncol=2, handletextpad=.15)
    panel(a, "a", "Binder mass fractions")
    panel(b, "b", "Few-shot change in MAE")
    shots = [5,10,20,40]
    names = ["Fly ash presence withheld","Slag presence withheld","Ternary combinations withheld"]
    values = []
    for name in names:
        sub = runs[runs.scenario == name]
        start = sub.loc[sub.method == "Source-only GBDT","mae"].iloc[0]
        end = sub.loc[sub.method == "Direct pooling GBDT"].groupby("shots").mae.median()
        values.append((end.loc[shots]-start).to_numpy())
    values = np.asarray(values)
    lim = max(1.0, np.abs(values).max())
    palette = LinearSegmentedColormap.from_list("shift", [DARK,"#F7FAFA",RED])
    im = b.imshow(values,aspect="auto",cmap=palette,
                  norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value=values[row,col]
            b.text(col,row,f"{value:+.2f}",ha="center",va="center",
                   color="white" if abs(value)/lim>.63 else "#243744",fontsize=8.5)
    b.set(xticks=np.arange(4), xticklabels=shots, yticks=np.arange(3),
          yticklabels=["Fly ash","GGBFS","Combined"], xlabel="Labeled target recipes",
          ylabel="Withheld composition")
    b.tick_params(length=0)
    for ax in b.spines.values():
        ax.set_visible(False)
    cb = fig.colorbar(im,ax=b,orientation="horizontal",pad=.16,shrink=.9)
    cb.set_label("Pooled − source-only MAE (MPa)")
    export(fig,"Fig10_composition_and_transfer",paths,
        "Fig. 10 | Composition support and few-shot transfer. (a) Cement, fly ash and GGBFS mass shares in the binder for unique recorded recipes. This is a recipe ternary, not an oxide composition ternary; overplotting can occur. (b) Median target MAE of pooled GBDT across adaptation draws minus the source-only GBDT MAE for the same held-out targets. Columns count labeled target recipes.")


if __name__ == "__main__":
    publication_figure()
    composition_figure()
