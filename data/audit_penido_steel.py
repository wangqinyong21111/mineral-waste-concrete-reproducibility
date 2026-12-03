"""Recalculate a 28-day steel-slag aggregate benchmark with original-study groups."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://github.com/cidengcnpq/concrete_compressive_strength_1/raw/refs/heads/main/"
FILES = {
    "Banco de Dados_VsF.xlsx": "4f25906bb8c0c74ba33b4ae547c249c78211637bbf93539987f15a6b1182a182",
    "Banco_28.xlsx": "4349698d6643771ea27d0f4ed7aae5bff0f44a6a406f66e8fc68c40c57f50d78",
    "DF_Laboratorio_Adap.xlsx": "3d2c4acfc59e7c65ee29e974b574eae7b4f698bc962149d439fe1de099f74c65",
}
FIELDS = ["Cement", "Fine steel slag aggregate", "Coarse steel slag aggregate", "Natural fine aggregate",
          "Natural coarse aggregate", "Water/cement", "Mix water",
          "Admixture (%)", "Pozzolanic additions", "Cementitious additions", "Filler"]


def ensure_inputs(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        location = folder / name
        if not location.exists():
            with urlopen(BASE + quote(name), timeout=30) as remote:
                data = remote.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unrecognized file content: {name}")
            location.write_bytes(data)
        if hashlib.sha256(location.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum differs from inspected original: {name}")


def build_data(folder):
    master = folder / "Banco de Dados_VsF.xlsx"
    workbook = load_workbook(master, read_only=True, data_only=True)
    transformed = list(workbook["Dados Transformados"].iter_rows(min_row=2, max_row=407, values_only=True))
    detailed_28 = list(workbook["28D"].values)[1:]
    workbook.close()
    source_rows = [(row[2:14], float(row[16]), row[17]) for row in detailed_28]
    assert all(row[14] == 28 and row[17] for row in detailed_28)
    author_28 = load_workbook(folder / "Banco_28.xlsx", read_only=True, data_only=True)
    training_reference = np.asarray(list(author_28.active.values)[1:], dtype=float)
    author_28.close()
    x = np.array([row[0] for row in source_rows], dtype=float)
    y = np.array([row[1] for row in source_rows])
    groups = np.array([row[2] for row in source_rows])
    assert len(transformed) == 406 and len(x) == 146
    assert np.allclose(x, training_reference[:, :12]) and np.allclose(y, training_reference[:, -1])

    external = load_workbook(folder / "DF_Laboratorio_Adap.xlsx", read_only=True, data_only=True)
    author_lab = np.asarray(list(external.worksheets[0].values)[1:], dtype=float)
    original_lab = np.asarray(list(external.worksheets[1].values)[1:], dtype=float)
    external.close()
    assert len(author_lab) == 20 and np.all(author_lab[:, -2] == 28)
    assert np.allclose(author_lab[:, -1], original_lab[:, -1])
    keep = [index for index in range(12) if index != 7]
    mortar_pct_over_100 = int(np.count_nonzero(x[:, 7] > 100))
    return x[:, keep], y, groups, author_lab[:, keep], author_lab[:, -1], original_lab[:, -2], mortar_pct_over_100


def metrics(observed, predicted):
    return {
        "mae_mpa": float(mean_absolute_error(observed, predicted)),
        "rmse_mpa": float(np.sqrt(mean_squared_error(observed, predicted))),
        "r2": float(r2_score(observed, predicted)),
        "bias_mpa_pred_minus_observed": float(np.mean(predicted - observed)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Temporary directory for unredistributed author workbooks")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "external_validation/penido_steel_audit.json")
    args = parser.parse_args()
    ensure_inputs(args.input_dir)
    x, y, groups, lab_x, lab_y, lab_y_raw, mortar_pct_over_100 = build_data(args.input_dir)
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random forest": RandomForestRegressor(n_estimators=240, min_samples_leaf=2, random_state=42, n_jobs=2),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=150, max_depth=2, random_state=42),
    }

    # Union original-study groups if a recipe was replicated across those studies.
    connected = {name: {name} for name in np.unique(groups)}
    owners = {}
    for row, name in zip(x, groups):
        key = tuple(round(value, 5) for value in row)
        previous = owners.setdefault(key, name)
        if previous != name:
            merged = connected[name] | connected[previous]
            for source in merged:
                connected[source] = merged
    cv_groups = np.array([min(connected[name]) for name in groups])
    exact_lab_overlap = int(sum(tuple(round(value, 5) for value in row) in owners for row in lab_x))
    assert exact_lab_overlap == 0

    results = {}
    for name, prototype in models.items():
        predictions = np.empty_like(y)
        for train, test in LeaveOneGroupOut().split(x, y, cv_groups):
            model = clone(prototype).fit(x[train], y[train])
            predictions[test] = model.predict(x[test])
        results[name] = {"held_out_study_cv": metrics(y, predictions)}
    selected_model = min(results, key=lambda name: results[name]["held_out_study_cv"]["rmse_mpa"])
    fitted = clone(models[selected_model]).fit(x, y)
    lab_prediction = fitted.predict(lab_x)
    selected_lab = metrics(lab_y, lab_prediction)

    stats = {
        "source_paper": "10.1016/j.conbuildmat.2022.127896",
        "source_repo": "https://github.com/cidengcnpq/concrete_compressive_strength_1",
        "training_rows_28d": len(y),
        "original_research_groups": len(set(groups)),
        "effective_cv_groups": len(set(cv_groups)),
        "research_group_sizes": dict(sorted(Counter(groups).items())),
        "lab_rows_28d": len(lab_y),
        "exact_lab_recipe_overlap": exact_lab_overlap,
        "literature_strength_range_mpa_source_adjusted": [float(y.min()), float(y.max())],
        "lab_strength_range_mpa_source_adjusted": [float(lab_y.min()), float(lab_y.max())],
        "lab_strength_range_mpa_as_measured": [float(lab_y_raw.min()), float(lab_y_raw.max())],
        "full_steel_slag_substitution_training_count": int(sum((x[:, 3] == 0) & (x[:, 4] == 0))),
        "full_steel_slag_substitution_lab_count": int(sum((lab_x[:, 3] == 0) & (lab_x[:, 4] == 0))),
        "feature_columns": FIELDS,
        "source_mortar_percentage_above_100_count": mortar_pct_over_100,
        "pre_fit_exclusion": "Mortar fraction column excluded from all models due to inconsistent calculation across author workbooks and values exceeding 100% in Banco_28.",
        "method": "Leave-one-original-study-out. Tied recipes connect studies after rounding predictors at 5 decimals. Selection uses only literature-fold RMSE. The lab is untouched until final evaluation.",
        "cross_validation": results,
        "selected_model": selected_model,
        "held_out_lab_selected_model": selected_lab,
        "held_out_lab_training_mean_baseline": metrics(lab_y, np.full_like(lab_y, y.mean())),
        "included_scope": "Additional steelmaking-slag aggregate analysis. Models and data were not reused for the SCM model.",
    }
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
