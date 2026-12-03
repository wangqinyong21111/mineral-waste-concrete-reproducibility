"""Compare constant-width, context-scaled, and quantile-regression group intervals."""
from pathlib import Path

from experiments import GROUP, HERE, SEED, distinct_groups
from concrete_model import (BASE, DERIVED, conformal_cutoff, features,
                            group_residual_scores, load_observations, train_suite)
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def specs(frame, outputs, quantiles):
    center = outputs["DynamicContext"]
    spread = np.sqrt(outputs["gpr_std"] ** 2 + (outputs["expert_range"] / 2) ** 2).clip(lower=1)
    return {
        "Constant residual": (center, center, 1),
        "Context-scaled residual": (center, center, spread),
        "Quantile regression": (*quantiles, 1),
    }


def score_group(frame, lower, upper, scale):
    y = frame["strength"]
    errors = np.maximum(0, np.maximum((lower - y) / scale, (y - upper) / scale))
    return errors.groupby(frame[GROUP]).max()


def evaluate(frame, lower, upper, nominal):
    y = frame["strength"]
    alpha = 1 - nominal
    covered = (lower <= y) & (y <= upper)
    scores = (upper - lower) + (2 / alpha) * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
    return {
        "n_rows": len(frame), "n_mixes": frame[GROUP].nunique(), "coverage_rows": covered.mean(),
        "coverage_mixes": covered.groupby(frame[GROUP]).all().mean(),
        "mean_width_mpa": (upper - lower).mean(), "mean_interval_score": scores.mean(),
    }


def main():
    root = HERE.parent
    source = load_observations(root / "data" / "uci_yeh.csv")
    pool = source.drop_duplicates(BASE + ["strength"])
    ready, test = distinct_groups(pool, 0.2, SEED)
    train, calib = distinct_groups(ready, 0.25, SEED + 1)
    model = train_suite(train, compact=True)
    columns = BASE + DERIVED
    outputs = HERE / "results"
    external_path = outputs / "external_predictions.csv"
    targets = {"UCI grouped test": test}
    if external_path.exists():
        external = load_observations(external_path)
        targets["External full"] = external
        targets["External supported"] = external[external["in_support"]]
        targets["External unsupported"] = external[~external["in_support"]]

    scope, raw_intervals = {}, []
    for name, data in {"Calibration": calib, **targets}.items():
        if not data.empty:
            scope[name] = (data, features(data)[columns], model.predict(data))
    x = features(train)[columns]
    for nominal in [0.90, 0.95]:
        alpha = 1 - nominal
        quantile_models = [GradientBoostingRegressor(
            loss="quantile", alpha=level, n_estimators=170, learning_rate=0.06,
            max_depth=3, random_state=SEED).fit(x, train["strength"]) for level in (alpha / 2, 1 - alpha / 2)]
        all_specs = {}
        for name, (frame, quantities, predicted) in scope.items():
            estimates = [q.predict(quantities) for q in quantile_models]
            qlow, qhigh = (pd.Series(arr, index=frame.index)
                           for arr in (np.minimum(*estimates), np.maximum(*estimates)))
            all_specs[name] = specs(frame, predicted, (qlow, qhigh))
        for method, (lo, hi, scale) in all_specs["Calibration"].items():
            cutoff = conformal_cutoff(score_group(calib, lo, hi, scale), nominal)
            for target in targets.keys() & scope.keys():
                low, high, local_scale = all_specs[target][method]
                lower = low - cutoff * local_scale
                upper = high + cutoff * local_scale
                row = evaluate(targets[target], lower, upper, nominal)
                raw_intervals.append({"target": target, "method": method, "nominal": nominal,
                                      "calibration_cutoff": cutoff, **row})
    pd.DataFrame(raw_intervals).sort_values(["target", "method", "nominal"]).to_csv(
        outputs / "interval_sensitivity.csv", index=False)

    under_shift = {
        "Fly ash presence withheld": pool["fly_ash"] > 0,
        "Slag presence withheld": pool["slag"] > 0,
        "Ternary combinations withheld": (pool["fly_ash"] > 0) & (pool["slag"] > 0),
    }
    records = []
    for index, (name, is_target) in enumerate(under_shift.items()):
        source_train, source_calib = distinct_groups(pool[~is_target], 0.2, SEED + index)
        _, target_test = distinct_groups(pool[is_target], 0.45, SEED + index)
        transfer = train_suite(source_train, seed=SEED + index, compact=True)
        scores = group_residual_scores(source_calib, transfer.predict(source_calib)["DynamicContext"])
        for split, frame in {"Withheld target test": target_test, "Source calibration": source_calib}.items():
            predictions = transfer.predict(frame)["DynamicContext"]
            for nominal in [0.90, 0.95]:
                q = conformal_cutoff(scores, nominal)
                summary = evaluate(frame, predictions - q, predictions + q, nominal)
                records.append({"scenario": name, "split": split, "nominal": nominal,
                                "calibration_mix_count": len(scores), "q_mpa": q, **summary})
    pd.DataFrame(records).to_csv(outputs / "transfer_intervals.csv", index=False)


if __name__ == "__main__":
    main()
