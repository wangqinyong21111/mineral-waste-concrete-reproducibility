"""Nested train-only regularisation sensitivity for the exploratory dynamic gate."""
import numpy as np
import pandas as pd

from experiments import GROUP, HERE, SEED, distinct_groups, metric
from concrete_model import BASE, EXPERTS, GATES, SoftmaxGate, features, load_observations, train_suite
from sklearn.model_selection import GroupKFold

PENALTIES = (0.02, 0.005, 0.001, 0.0002)
CONTEXT = ["nn_distance", "expert_range", "gpr_std"]


def context(frame, expert_predictions):
    return pd.concat([features(frame), expert_predictions[CONTEXT]], axis=1)[GATES["DynamicContext"]]


def gate_results(train, target, fold):
    suite = train_suite(train, compact=True)
    predictions = suite.predict(target)
    train_fields = context(train, suite.oof)
    target_fields = context(target, predictions)
    true_y = train["strength"].to_numpy()
    train_experts = suite.oof[EXPERTS].to_numpy()
    test_experts = predictions[EXPERTS].to_numpy()
    fixed = [dict(fold=fold, penalty=np.nan, method="FixedWeight",
                  **metric(target["strength"], predictions["FixedWeight"]))]
    dynamic = []
    for penalty in PENALTIES:
        gate = SoftmaxGate(SEED, penalty=penalty).fit(train_fields, train_experts, true_y, suite.fixed)
        weights = gate.weights(target_fields)
        fusion = (weights * test_experts).sum(axis=1)
        dynamic.append(dict(fold=fold, penalty=penalty, method="DynamicContext",
                            **metric(target["strength"], fusion),
                            **{f"sd_{expert}": weights[:, j].std() for j, expert in enumerate(EXPERTS)}))
    return pd.DataFrame(fixed + dynamic)


def main():
    src = load_observations(HERE.parent / "data" / "uci_yeh.csv").drop_duplicates(BASE + ["strength"])
    pretest, test = distinct_groups(src, 0.2, SEED)
    train, _ = distinct_groups(pretest, 0.25, SEED + 1)
    splits = GroupKFold(n_splits=4)
    parts = []
    for fold, (learn, valid) in enumerate(splits.split(train, groups=train[GROUP]), start=1):
        print(f"Training-only sensitivity fold {fold}", flush=True)
        parts.append(gate_results(train.iloc[learn], train.iloc[valid], fold))
    metrics = pd.concat(parts)
    means = metrics.dropna(subset=["penalty"]).groupby("penalty").agg(
        mean_mae=("mae", "mean"), sd_mae=("mae", "std"), mean_weight_sd=("sd_GPR", "mean"))
    selected = means["mean_mae"].idxmin()
    output = HERE / "results"
    metrics.to_csv(output / "gate_sensitivity_training.csv", index=False)
    means.assign(selected_from_training=means.index == selected).to_csv(output / "gate_sensitivity_summary.csv")
    trial = gate_results(train, test, "Previously held-out test, exploratory")
    trial["selected_from_training"] = trial["penalty"] == selected
    trial.to_csv(output / "gate_sensitivity_test.csv", index=False)


if __name__ == "__main__":
    main()
