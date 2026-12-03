"""Discrete Pareto search over 28 d recipes anchored to training mixes."""
import numpy as np
import pandas as pd

from concrete_model import MIX, features

THRESHOLDS = (25, 30, 35, 40, 45, 50)


def pareto_flags(frame, eligible, strength):
    """Non-dominated rows: minimum cement, maximum SCM fraction and strength."""
    indexes = np.flatnonzero(eligible)
    costs = frame.iloc[indexes][["cement", "scm_fraction", strength]].to_numpy() * [1, -1, -1]
    keep = np.zeros(len(frame), dtype=bool)
    for row, point in enumerate(costs):
        dominated = np.any(np.all(costs <= point, axis=1) & np.any(costs < point, axis=1))
        keep[indexes[row]] = not dominated
    return keep


def candidate_pool(train, seed):
    rng = np.random.default_rng(seed)
    mix28 = train.loc[train["age"] == 28].drop_duplicates("mix_group")
    basis = mix28[MIX + ["age", "regime"]].assign(candidate_origin="Training mix at 28 d")
    scales = mix28[MIX].std().replace(0, 1)
    generated = []
    for regime, group in mix28.groupby("regime"):
        ingredients = group[MIX].to_numpy()
        if len(ingredients) < 2:
            continue
        scaled = ingredients / scales.to_numpy()
        squared = np.sum((scaled[:, None] - scaled[None, :]) ** 2, axis=2)
        neighbours = np.argsort(squared, axis=1)[:, 1:min(len(group), 5)]
        samples = rng.integers(0, len(group), 1200)
        partners = neighbours[samples, rng.integers(0, neighbours.shape[1], len(samples))]
        proportion = rng.uniform(0, 1, size=(len(samples), 1))
        values = proportion * ingredients[samples] + (1 - proportion) * ingredients[partners]
        generated.append(pd.DataFrame(values, columns=MIX).assign(
            age=28, regime=regime, candidate_origin="Within-regime local interpolation"))
    candidates = pd.concat([basis, *generated], ignore_index=True)
    candidates = candidates.round({feature: 3 for feature in MIX}).drop_duplicates(MIX).reset_index(drop=True)
    candidates.insert(0, "candidate_id", np.arange(len(candidates)) + 1)
    return mix28, candidates


def screen(frame, suite, source, cutoff):
    derived = features(frame)
    result = frame.copy()
    result["water_binder"] = derived["water_binder"]
    result["scm_fraction"] = derived["scm_fraction"]
    result["binder"] = frame[["cement", "slag", "fly_ash"]].sum(axis=1)
    result["aggregate_binder"] = (frame["coarse_aggregate"] + frame["fine_aggregate"]) / result["binder"]
    result["total_kg_m3"] = frame[MIX].sum(axis=1)
    result["point_strength"] = cutoff["point"]
    result["lower_90"] = cutoff["lower"]
    result["nn_distance"] = suite.domain.distance(frame)
    result["design_support_limit"] = suite.domain.support_limit
    source_binder = source[["cement", "slag", "fly_ash"]].sum(axis=1)
    source_aggregate_binder = (source["coarse_aggregate"] + source["fine_aggregate"]) / source_binder
    source_mass = source[MIX].sum(axis=1)
    constraints = {
        "water_binder": (0.30, 0.65),
        "binder": tuple(source_binder.quantile([0.025, 0.975])),
        "aggregate_binder": tuple(source_aggregate_binder.quantile([0.025, 0.975])),
        "total_kg_m3": tuple(source_mass.quantile([0.025, 0.975])),
    }
    result["passes_envelope"] = True
    for attr, (lo, hi) in constraints.items():
        result[f"{attr}_min"] = lo
        result[f"{attr}_max"] = hi
        result["passes_envelope"] &= result[attr].between(lo, hi)
    empirical = ((frame[MIX] >= source[MIX].min()) & (frame[MIX] <= source[MIX].max())).all(axis=1)
    result["in_support"] = result["nn_distance"] <= suite.domain.support_limit
    result["passes_envelope"] &= empirical
    return result


def run_design(suite, train, checks, q_lower, output, seed):
    anchor, recipes = candidate_pool(train, seed)
    points = suite.predict(recipes)["DynamicContext"]
    base = screen(recipes, suite, anchor, {"point": points, "lower": points - q_lower})
    test_at_28 = checks[checks["age"] == 28].copy()
    # Conservative retrospective pass: require all available 28 d repeats to reach the target.
    retrospective = (test_at_28.groupby("mix_group", sort=False, as_index=False)
                     .agg({**dict.fromkeys(MIX + ["source_row", "age", "regime", "DynamicContext",
                                                 "lower_one_sided_90"], "first"),
                           "strength": "min"}))
    retrospective = screen(retrospective, suite, anchor, {"point": retrospective["DynamicContext"],
                                                           "lower": retrospective["lower_one_sided_90"]})
    candidate_tables, history, summaries = [], [], []
    for threshold in THRESHOLDS:
        candidates = base.assign(threshold_mpa=threshold)
        eligible = candidates["in_support"] & candidates["passes_envelope"]
        historical = retrospective.assign(threshold_mpa=threshold)
        historical["observed_pass"] = historical["strength"] >= threshold
        history_eligible = historical["in_support"] & historical["passes_envelope"]
        for label, pred in {"deterministic": "point_strength", "reliable": "lower_90"}.items():
            accepted = eligible & (candidates[pred] >= threshold)
            candidates[f"{label}_pass"] = accepted
            candidates[f"{label}_pareto"] = pareto_flags(candidates, accepted, pred)
            historical[f"{label}_pass"] = history_eligible & (historical[pred] >= threshold)
            passed = historical[historical[f"{label}_pass"]]
            summaries.append({
                "threshold_mpa": threshold, "screen": label, "candidates": len(candidates),
                "eligible_candidates": eligible.sum(), "pass_count": accepted.sum(),
                "pareto_count": candidates[f"{label}_pareto"].sum(),
                "historical_test_mixes": len(historical), "historical_eligible_mixes": history_eligible.sum(),
                "historical_selected": len(passed), "historical_false_acceptance": (~passed["observed_pass"]).sum(),
                "historical_observed_passes": int((history_eligible & historical["observed_pass"]).sum()),
            })
        candidate_tables.append(candidates)
        history.append(historical)
    pd.concat(candidate_tables).to_csv(output / "candidates.csv", index=False)
    pd.concat(history).to_csv(output / "historical_screen.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "design_summary.csv", index=False)
