"""Run independent mix-group validation, domain transfer, and lower-bound screening."""
import argparse
from pathlib import Path
import json
import os
import platform
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from concrete_model import (
    BASE, DERIVED, EXPERTS, GATES, MIX, RSK_EXPERTS, SEED, conformal_cutoff, features,
    group_residual_scores, load_observations, model_set, train_suite,
)
from design import run_design

HERE = Path(__file__).resolve().parent
ALPHAS = [0.5, 0.3, 0.2, 0.1, 0.05]
GROUP = "mix_group"
POINT_COLUMNS = ["source_row", GROUP, "regime", *BASE, "strength"]


def distinct_groups(frame, fraction, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    a, b = next(splitter.split(frame, groups=frame[GROUP]))
    return frame.iloc[a], frame.iloc[b]


def metric(y, prediction):
    return {
        "n": len(y),
        "mae": mean_absolute_error(y, prediction),
        "rmse": mean_squared_error(y, prediction, squared=False),
        "r2": r2_score(y, prediction) if len(y) > 1 and np.ptp(y) else np.nan,
        "bias": np.mean(prediction - y),
    }


def boot_difference(frame, left, right, seed=SEED):
    """Paired mix-cluster percentile bootstrap for test MAE difference."""
    boot = np.random.default_rng(seed)
    cases = pd.DataFrame({"n": 1, "left": (frame[left] - frame["strength"]).abs(),
                          "right": (frame[right] - frame["strength"]).abs()})
    totals = cases.groupby(frame[GROUP]).sum()[["n", "left", "right"]].to_numpy()
    draws = boot.integers(0, len(totals), (2500, len(totals)))
    sums = totals[draws].sum(axis=1)
    differences = (sums[:, 1] - sums[:, 2]) / sums[:, 0]
    quantiles = np.quantile(differences, [0.025, 0.975])
    return {"model": left, "comparator": right, "delta_mae": float(cases.left.mean() - cases.right.mean()),
            "ci95_low": quantiles[0], "ci95_high": quantiles[1], "resamples": len(draws)}


def interval_study(model, calibration, test, field="DynamicContext"):
    cal = model.predict(calibration)[field]
    predicted = model.predict(test)[field]
    y = test["strength"].to_numpy()
    residual = group_residual_scores(calibration, cal)
    lower_only = group_residual_scores(calibration, cal, absolute=False)
    q_lower = conformal_cutoff(lower_only, 0.90)
    records = []
    intervals = pd.DataFrame(index=test.index)
    for alpha in ALPHAS:
        nominal = 1 - alpha
        q = conformal_cutoff(residual, nominal)
        lower, upper = predicted - q, predicted + q
        score = (upper - lower) + (2 / alpha) * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
        detail = test[["regime", GROUP]].assign(covered=(lower <= y) & (y <= upper), score=score,
                                               one_sided_covered=(predicted - q_lower) <= y)
        pct = round(100 * nominal)
        intervals[f"pred_lower_{pct}"], intervals[f"pred_upper_{pct}"] = lower, upper
        for regime in ["All", *sorted(test["regime"].unique())]:
            sub = detail if regime == "All" else detail[detail["regime"] == regime]
            records.append({
                "model": field, "regime": regime, "nominal": nominal, "n": len(sub),
                "groups": sub[GROUP].nunique(), "coverage": sub["covered"].mean(),
                "group_coverage": sub.groupby(GROUP)["covered"].all().mean(),
                "mean_width": 2 * q, "interval_score": sub["score"].mean(),
                "lower90_coverage": sub["one_sided_covered"].mean(),
                "lower90_group_coverage": sub.groupby(GROUP)["one_sided_covered"].all().mean(),
                "cal_groups": len(residual), "cal_q": q, "cal_q_lower90": q_lower,
            })
    intervals["lower_one_sided_90"] = predicted - q_lower
    return pd.DataFrame(records), intervals, q_lower


def leakage_study(frame):
    results = []
    for i in range(12):
        seed = SEED + i
        row = train_test_split(frame, test_size=0.2, random_state=seed)
        group = distinct_groups(frame, 0.2, seed)
        for scheme, (train, test) in {"by_row": row, "by_mix": group}.items():
            model = model_set(seed)["RF"].fit(features(train)[BASE + DERIVED], train["strength"])
            result = metric(test["strength"], model.predict(features(test)[BASE + DERIVED]))
            overlap = test[GROUP].isin(train[GROUP])
            results.append({"scheme": scheme, "repeat": i, "seed": seed,
                            "test_mixes": test[GROUP].nunique(), "overlap_mixes": test.loc[overlap, GROUP].nunique(),
                            "overlap_rows": int(overlap.sum()), "overlap_fraction": overlap.mean(), **result})
    return pd.DataFrame(results)


def permutation_study(model, test):
    result = []
    ingredient_blocks = {"Binder constituents": ["cement", "slag", "fly_ash"],
                         "Water and admixture": ["water", "superplasticizer"],
                         "Aggregates": ["coarse_aggregate", "fine_aggregate"]}
    unique = test.drop_duplicates(GROUP).set_index(GROUP)
    baseline = model.predict(test)[["GBDT", "DynamicContext"]]
    for i in range(16):
        rng = np.random.default_rng(SEED + i)
        shuffled = unique.iloc[rng.permutation(len(unique))].copy()
        shuffled.index = unique.index
        for name in [*ingredient_blocks, "Age"]:
            permuted = test.copy()
            if name == "Age":
                permuted["age"] = rng.permutation(test["age"].to_numpy())
            else:
                cols = ingredient_blocks[name]
                permuted.loc[:, cols] = shuffled.loc[test[GROUP], cols].to_numpy()
            labels = test["strength"]
            predictions = model.predict(permuted)
            for field in baseline.columns:
                delta = mean_absolute_error(labels, predictions[field]) - mean_absolute_error(labels, baseline[field])
                result.append({"block": name, "model": field, "repeat": i, "delta_mae": delta})
    return pd.DataFrame(result)


def noise_study(model, test):
    records = []
    for replicate in range(10):
        stochastic = np.random.default_rng(SEED + replicate).standard_normal((len(test), len(MIX)))
        for noise in [0, 0.01, 0.03, 0.05, 0.10]:
            perturbed = test.copy()
            # Perturb effective recorded ingredients, leaving exact zeros at zero.
            perturbed[MIX] = test[MIX] * np.clip(1 + stochastic * noise, 0.0, None)
            prediction = model.predict(perturbed)
            for field in ("GBDT", "DynamicContext"):
                records.append({"model": field, "relative_noise_sd": noise, "repeat": replicate,
                                **metric(test["strength"], prediction[field])})
    return pd.DataFrame(records)


def few_shot(frame):
    scenarios = {
        "Fly ash presence withheld": frame["fly_ash"] > 0,
        "Slag presence withheld": frame["slag"] > 0,
        "Ternary combinations withheld": (frame["fly_ash"] > 0) & (frame["slag"] > 0),
    }
    records, predictions = [], []
    for i, (scenario, target_rows) in enumerate(scenarios.items()):
        print(f"Transfer: {scenario}", flush=True)
        source, target = frame[~target_rows], frame[target_rows]
        adapt, test = distinct_groups(target, 0.45, SEED + i)
        holdout_suite = train_suite(source, seed=SEED + i, compact=True)
        test_base = holdout_suite.predict(test)
        # Exactly one strength label per chosen mix, prioritising ages nearest 28 d.
        labels = (adapt.assign(age_difference=(adapt["age"] - 28).abs())
                  .sort_values(["age_difference", "source_row"]).drop_duplicates(GROUP))
        adapt_base = holdout_suite.predict(labels)
        x_source, x_labels, x_test = features(source), features(labels), features(test)
        transfer_columns = ["water_binder", "scm_fraction", "slag_fraction", "log_age"]

        def add_prediction(name, shots, repeat, values):
            records.append({"scenario": scenario, "method": name, "shots": shots, "repeat": repeat,
                            "target_test_mixes": test[GROUP].nunique(), "target_adapt_mixes": len(labels),
                            **metric(test["strength"], values)})

        primary = "DynamicContext"
        add_prediction("Source-only dynamic", 0, 0, test_base[primary])
        add_prediction("Source-only GBDT", 0, 0, test_base["GBDT"])
        for ix in test.index:
            predictions.append({"scenario": scenario, "source_row": test.loc[ix, "source_row"],
                                "strength": test.loc[ix, "strength"], "prediction": test_base.loc[ix, primary],
                                "nn_distance": test_base.loc[ix, "nn_distance"],
                                "regime": test.loc[ix, "regime"]})
        shot_sizes = [n for n in (5, 10, 20, 40) if n < len(labels)]
        if len(labels) >= 5:
            shot_sizes.append(len(labels))
        for repeat in range(10):
            rng = np.random.default_rng(SEED + i * 100 + repeat)
            order = rng.permutation(len(labels))
            for shots in shot_sizes:
                if shots == len(labels) and repeat > 0:
                    continue
                selection = order[:shots]
                chosen, x_adapt = labels.iloc[selection], x_labels.iloc[selection]
                y_adapt = chosen["strength"]
                remaining = y_adapt - adapt_base[primary].iloc[selection]
                ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
                ridge.fit(x_adapt[transfer_columns], remaining)
                add_prediction("Feature-dependent residual correction", shots, repeat,
                               test_base[primary] + ridge.predict(x_test[transfer_columns]))
                add_prediction("Mean residual correction", shots, repeat, test_base[primary] + remaining.mean())
                target_only = make_pipeline(StandardScaler(), Ridge(alpha=10))
                target_only.fit(x_adapt[BASE + DERIVED], y_adapt)
                add_prediction("Target-only Ridge", shots, repeat, target_only.predict(x_test[BASE + DERIVED]))
                union = model_set(SEED)["GBDT"].fit(pd.concat([x_source, x_adapt])[BASE + DERIVED],
                                                  pd.concat([source["strength"], y_adapt]))
                add_prediction("Direct pooling GBDT", shots, repeat, union.predict(x_test[BASE + DERIVED]))
    return pd.DataFrame(records), pd.DataFrame(predictions)


def external_validation(path, uci, suite, calibration, output):
    if not path.is_file():
        return
    print("Evaluating independent study file", flush=True)
    external = load_observations(path)
    if "study_id" not in external:
        raise ValueError("External observations must identify a study.")
    # Flag potential overlapping laboratory records at same age with close ingredient values.
    delta = np.abs(external[MIX].to_numpy()[:, None, :] - uci[MIX].to_numpy()[None, :, :])
    mix_overlap = (delta <= np.array([1, 1, 1, 1, 0.2, 2, 2])).all(axis=2)
    age_overlap = external["age"].to_numpy()[:, None] == uci["age"].to_numpy()[None, :]
    external["possible_uci_overlap"] = (mix_overlap & age_overlap).any(axis=1)
    external[["study_id", "source_row", "possible_uci_overlap"]].to_csv(output / "external_overlap.csv", index=False)
    external = external[~external["possible_uci_overlap"]]
    if external.empty:
        return
    proposed = suite.predict(external)
    intervals, bounds, _ = interval_study(suite, calibration, external)
    evidence = pd.concat([external, proposed, bounds], axis=1)
    evidence["in_support"] = evidence["nn_distance"] <= suite.domain.support_limit
    evidence.to_csv(output / "external_predictions.csv", index=False)
    intervals.to_csv(output / "external_intervals.csv", index=False)
    statistics = []
    for study, part in evidence.groupby("study_id"):
        for field in ["GBDT", "RSK", "DynamicContext"]:
            statistics.append({"study_id": study, "model": field, "mixes": part[GROUP].nunique(),
                               "in_support_fraction": part["in_support"].mean(),
                               **metric(part["strength"], part[field])})
    pd.DataFrame(statistics).to_csv(output / "external_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE.parent / "data" / "uci_yeh.csv")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--external", type=Path, default=HERE.parent / "data" / "independent_strength.csv")
    parser.add_argument("--external-only", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    results = args.output
    results.mkdir(parents=True, exist_ok=True)

    source = load_observations(args.input)
    duplicated = source.duplicated(BASE + ["strength"])
    source.loc[duplicated, POINT_COLUMNS].to_csv(results / "exact_duplicate_rows.csv", index=False)
    frame = source.loc[~duplicated].copy()
    pretest, test = distinct_groups(frame, 0.2, SEED)
    train, calib = distinct_groups(pretest, 0.25, SEED + 1)
    assert not set(train[GROUP]) & set(calib[GROUP])
    assert not set(train[GROUP]) & set(test[GROUP])
    assert not set(calib[GROUP]) & set(test[GROUP])
    print(f"Rows raw {len(source)}, unique {len(frame)}, train/cal/test {len(train)}/{len(calib)}/{len(test)}", flush=True)
    splits = pd.concat([part[POINT_COLUMNS].assign(split=name)
                        for name, part in {"train": train, "calibration": calib, "test": test}.items()])
    splits.to_csv(results / "splits.csv", index=False)
    print("Training grouped OOF experts and fusion", flush=True)
    suite = train_suite(train)
    if args.external_only:
        external_validation(args.external, frame, suite, calib, results)
        return
    suite.oof.assign(source_row=train["source_row"]).to_csv(results / "oof_predictions.csv", index=False)
    predicted = suite.predict(test)
    candidate_models = [*suite.models, "RSK", "EqualWeight", "FixedWeight", "Stacking", *GATES]
    cal_results, bounds, q_lower = interval_study(suite, calib, test)
    additional_intervals = [interval_study(suite, calib, test, baseline)[0]
                            for baseline in (suite.best_single, "RSK", "FixedWeight")]
    pd.concat([cal_results, *additional_intervals]).to_csv(results / "intervals.csv", index=False)
    checks = pd.concat([test[POINT_COLUMNS], predicted, bounds], axis=1)
    checks.to_csv(results / "predictions.csv", index=False)
    by_model = [dict(model=name, **metric(test["strength"], predicted[name])) for name in candidate_models]
    pd.DataFrame(by_model).to_csv(results / "point_metrics.csv", index=False)
    pd.DataFrame([boot_difference(checks, "DynamicContext", baseline)
                  for baseline in [suite.best_single, "RSK", "FixedWeight", "DynamicComposition"]]
                 ).to_csv(results / "paired_bootstrap.csv", index=False)
    weights = [{"ensemble": ensemble, "expert": expert, "weight": weight}
               for ensemble, experts, fitted in [("FixedWeight", EXPERTS, suite.fixed), ("RSK", RSK_EXPERTS, suite.rsk)]
               for expert, weight in zip(experts, fitted)]
    pd.DataFrame(weights).to_csv(results / "fixed_weights.csv", index=False)
    print("Evaluating raw-feature ablation and leakage sensitivity", flush=True)
    bare = train_suite(train, compact=True, raw=True).predict(test)
    ablation = [{"features": tag, "model": name, **metric(test["strength"], values[name])}
                for tag, values in [("F1_RAW", bare), ("F2_RAW_PLUS_RATIOS", predicted)]
                for name in ["RF", "SVR", "GPR", "GBDT", "RSK", "FixedWeight"]]
    pd.DataFrame(ablation).to_csv(results / "feature_ablation.csv", index=False)
    leakage_study(frame).to_csv(results / "leakage_audit.csv", index=False)
    permutation_study(suite, test).to_csv(results / "permutation.csv", index=False)
    noise_study(suite, test).to_csv(results / "noise.csv", index=False)
    groups = {name: int(part[GROUP].nunique()) for name, part in
              {"all": frame, "train": train, "calibration": calib, "test": test}.items()}
    run_design(suite, train, checks, q_lower, results, SEED)
    transfer, ood = few_shot(frame)
    transfer.to_csv(results / "transfer.csv", index=False)
    ood.to_csv(results / "transfer_predictions.csv", index=False)
    external_validation(args.external, frame, suite, calib, results)
    runtime = {
        "raw_rows": len(source), "duplicates_removed": int(duplicated.sum()), "groups": groups,
        "seed": SEED, "strongest_single_on_training_OOF_mae": suite.best_single,
        "lower_90_group_cutoff_mpa": q_lower, "design_support_limit": suite.domain.support_limit,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "models_run": list(suite.models), "seconds": round(time.perf_counter() - started, 2),
    }
    (results / "run_metadata.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(runtime, indent=2), flush=True)


if __name__ == "__main__":
    main()
