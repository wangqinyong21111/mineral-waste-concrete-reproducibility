"""Local supported composition perturbations around held-out 28-day mixes."""
import numpy as np
import pandas as pd

from experiments import GROUP, HERE, SEED, distinct_groups
from concrete_model import BASE, MIX, features, load_observations, train_suite


def main():
    source = load_observations(HERE.parent / "data" / "uci_yeh.csv")
    unique = source.drop_duplicates(BASE + ["strength"])
    dev, test = distinct_groups(unique, 0.2, SEED)
    train, _ = distinct_groups(dev, 0.25, SEED + 1)
    suite = train_suite(train, compact=True)
    anchor = test.loc[test["age"] == 28].drop_duplicates(GROUP).copy()
    training = train.loc[train["age"] == 28]
    ranges = training[MIX].min(), training[MIX].max()
    fields = ["GBDT", "DynamicContext"]
    parts = []
    for quantity in ["Water-to-binder", "Slag-for-cement", "Fly-ash-for-cement"]:
        lo, hi = anchor.copy(), anchor.copy()
        binder = anchor[["cement", "slag", "fly_ash"]].sum(axis=1)
        if quantity == "Water-to-binder":
            lo["water"] -= 0.02 * binder
            hi["water"] += 0.02 * binder
        else:
            ingredient = {"Slag-for-cement": "slag", "Fly-ash-for-cement": "fly_ash"}[quantity]
            phase_present = lo[ingredient] > 0.02 * binder
            lo, hi, binder = (part.loc[phase_present].copy() for part in (lo, hi, binder))
            lo[ingredient] -= 0.02 * binder
            lo["cement"] += 0.02 * binder
            hi[ingredient] += 0.02 * binder
            hi["cement"] -= 0.02 * binder

        def in_support(endpoint):
            bounded = ((endpoint[MIX] >= ranges[0]) & (endpoint[MIX] <= ranges[1])).all(axis=1)
            distance = suite.domain.distance(endpoint)
            return bounded & (distance <= suite.domain.support_limit)

        valid = in_support(lo) & in_support(hi)
        lo, hi = lo[valid], hi[valid]
        low = suite.predict(lo)[fields]
        high = suite.predict(hi)[fields]
        delta = high - low
        middle = anchor.loc[lo.index]
        ratios = features(middle)[["water_binder", "scm_fraction", "slag_fraction"]]
        records = pd.concat([middle[["source_row", GROUP, "regime", "strength"]], ratios, delta], axis=1)
        records = records.assign(perturbation=quantity, step_total=0.04,
                                 distance_low=suite.domain.distance(lo),
                                 distance_high=suite.domain.distance(hi))
        parts.append(records)
    output = HERE / "results"
    all_records = pd.concat(parts, ignore_index=True).melt(
        id_vars=[*parts[0].columns.drop(fields)], value_vars=fields,
        var_name="model", value_name="change_mpa")
    all_records.to_csv(output / "local_response.csv", index=False)
    all_records.assign(decreases=all_records["change_mpa"] < 0).groupby(
        ["model", "perturbation"]
    ).agg(n=("change_mpa", "size"), median_change_mpa=("change_mpa", "median"),
          iqr_low=("change_mpa", lambda values: np.quantile(values, 0.25)),
          iqr_high=("change_mpa", lambda values: np.quantile(values, 0.75)),
          fraction_decreasing=("decreases", "mean")).to_csv(output / "local_response_summary.csv")


if __name__ == "__main__":
    main()
