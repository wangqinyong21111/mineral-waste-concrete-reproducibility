"""Cross-fit calibration by independent publication, using the frozen Yeh model."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "external_predictions.csv"
LEVEL = .90


def quantile(scores):
    scores = np.sort(np.asarray(scores))
    k = math.ceil((len(scores) + 1)*LEVEL)
    return max(0.0, float(scores[k - 1])) if k <= len(scores) else np.inf


def analyse():
    df = pd.read_csv(SRC)
    df["publication"] = df.source_url.str.strip().str.rstrip("/").str.lower()
    if df.publication.isna().any():
        raise ValueError("Missing provenance")
    df["score"] = df.DynamicContext - df.strength
    df["fold"] = -1
    df["source_lower"] = df.lower_one_sided_90
    policies = ["source_lower", "recipe_recalibration", "publication_recalibration"]
    margins = []
    splitter = GroupKFold(5)
    for i, (cal_ids, test_ids) in enumerate(splitter.split(df, groups=df.publication), 1):
        cal, test = df.iloc[cal_ids], df.iloc[test_ids]
        if not set(cal.publication).isdisjoint(test.publication):
            raise RuntimeError("Publication overlap")
        df.loc[test.index, "fold"] = i
        definitions = {
            "recipe_recalibration": cal.groupby(["publication", "mix_group"]).score.max(),
            "publication_recalibration": cal.groupby("publication").score.max()
        }
        for policy, scores in definitions.items():
            margin = quantile(scores)
            df.loc[test.index, policy] = test.DynamicContext - margin
            margins.append(dict(fold=i, policy=policy, calibration_units=len(scores),
                                test_publications=test.publication.nunique(), margin_mpa=margin))
    if (df.fold < 1).any() or df[policies].isna().any().any():
        raise RuntimeError("Incomplete external holdout")
    results = []
    for policy in policies:
        for scope, part in [("All", df), ("Inside support", df[df.in_support]),
                            ("Outside support", df[~df.in_support])]:
            part = part.copy()
            part["covered"] = part.strength >= part[policy]
            study_ok = part.groupby("publication").covered.all()
            recipe_ok = part.groupby(["publication", "mix_group"]).covered.all()
            accepted = part[policy] >= 30
            results.append(dict(policy=policy, scope=scope, observations=len(part),
                                recipes=len(recipe_ok), publications=len(study_ok),
                                row_coverage=part.covered.mean(), recipe_coverage=recipe_ok.mean(),
                                publication_coverage=study_ok.mean(),
                                mean_margin_mpa=(part.DynamicContext-part[policy]).mean(),
                                selected_30_mpa=int(accepted.sum()),
                                false_acceptance_30_mpa=int((accepted & (part.strength<30)).sum())))
    pd.DataFrame(results).to_csv(HERE/"results"/"external_study_calibration.csv", index=False)
    pd.DataFrame(margins).to_csv(HERE/"results"/"external_study_margins.csv", index=False)
    df[["source_row", "publication", "mix_id", "fold", "in_support", "strength", "DynamicContext"] +
       policies].to_csv(HERE/"results"/"external_study_bounds.csv", index=False)


if __name__ == "__main__":
    analyse()
