"""Fixed-protocol point prediction and grouped out-of-fold expert fusion."""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

MIX = ["cement", "slag", "fly_ash", "water", "superplasticizer",
       "coarse_aggregate", "fine_aggregate"]
BASE = MIX + ["age"]
DERIVED = ["water_binder", "scm_fraction", "slag_fraction", "log_age", "sp_binder"]
EXPERTS = ["RF", "SVR", "GPR"]
RSK_EXPERTS = ["RF", "SVR", "KNN"]
GATES = {
    "DynamicAgeWater": ["log_age", "water_binder"],
    "DynamicComposition": ["log_age", "water_binder", "scm_fraction", "slag_fraction"],
    "DynamicContext": ["log_age", "water_binder", "scm_fraction", "slag_fraction",
                       "nn_distance", "expert_range", "gpr_std"],
}
SEED = 20261201


def load_observations(path):
    frame = pd.read_csv(path)
    frame[BASE + ["strength"]] = frame[BASE + ["strength"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[BASE + ["strength"]].to_numpy()).all():
        raise ValueError("All model inputs and strength observations must be finite.")
    if (frame[MIX] < 0).any().any() or (frame[["age", "strength"]] <= 0).any().any():
        raise ValueError("Mix amounts must be nonnegative; age and strength must be positive.")
    if "source_row" not in frame:
        frame["source_row"] = np.arange(1, len(frame) + 1)
    frame["mix_group"] = (frame[MIX].round(3).astype(str).agg("|".join, axis=1))
    slag = frame["slag"] > 0
    ash = frame["fly_ash"] > 0
    frame["regime"] = np.select([slag & ash, slag, ash], ["Ternary", "Slag only", "Fly ash only"],
                                default="Portland only")
    return frame.reset_index(drop=True)


def features(frame):
    x = frame[BASE].copy()
    binder = x["cement"] + x["slag"] + x["fly_ash"]
    if (binder <= 0).any():
        raise ValueError("Binder must be positive.")
    x["water_binder"] = x["water"] / binder
    x["scm_fraction"] = (x["slag"] + x["fly_ash"]) / binder
    x["slag_fraction"] = x["slag"] / binder
    x["log_age"] = np.log1p(x["age"])
    x["sp_binder"] = x["superplasticizer"] / binder
    return x


def model_set(seed):
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=5)),
        "RF": RandomForestRegressor(n_estimators=140, min_samples_leaf=2, random_state=seed, n_jobs=1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=140, min_samples_leaf=2, random_state=seed, n_jobs=1),
        "GBDT": GradientBoostingRegressor(n_estimators=170, max_depth=3, learning_rate=0.06,
                                           random_state=seed),
        "SVR": make_pipeline(StandardScaler(), SVR(C=60, epsilon=1.0, gamma=0.12)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=6, weights="distance")),
        "GPR": make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=Matern(length_scale=3.0, nu=1.5) + WhiteKernel(noise_level=0.07),
            optimizer=None, normalize_y=True, random_state=seed)),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(32, 16), activation="tanh", alpha=0.05, learning_rate_init=0.005,
            max_iter=1800, early_stopping=False, random_state=seed)),
    }
    optional = {
        "XGBoost": ("xgboost", "XGBRegressor", dict(n_estimators=220, max_depth=4,
                     learning_rate=0.05, n_jobs=1, random_state=seed, verbosity=0)),
        "LightGBM": ("lightgbm", "LGBMRegressor", dict(n_estimators=220, num_leaves=15,
                     learning_rate=0.05, n_jobs=1, random_state=seed, verbosity=-1)),
        "CatBoost": ("catboost", "CatBoostRegressor", dict(iterations=220, depth=5,
                     learning_rate=0.05, thread_count=1, random_seed=seed, verbose=False,
                     allow_writing_files=False)),
    }
    import importlib
    for name, (module, estimator, parameters) in optional.items():
        try:
            cls = getattr(importlib.import_module(module), estimator)
        except ImportError:
            continue
        models[name] = cls(**parameters)
    return models


def fit_fixed(matrix, y):
    count = matrix.shape[1]
    result = minimize(
        lambda w: np.mean((matrix @ w - y) ** 2), np.full(count, 1 / count),
        jac=lambda w: 2 * matrix.T @ (matrix @ w - y) / len(y),
        method="SLSQP", bounds=[(0, 1)] * count,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(f"Simplex optimisation failed: {result.message}")
    return result.x


class SoftmaxGate:
    """Single-hidden-layer gate. Optimises squared OOF fusion error plus L2."""

    def __init__(self, seed, width=6, penalty=0.02):
        self.seed, self.width, self.penalty = seed, width, penalty

    def parts(self, beta):
        d, h, m = self.num_features, self.width, self.num_experts
        cut = d * h
        return (beta[:cut].reshape(d, h), beta[cut:cut + h],
                beta[cut + h:cut + h + h * m].reshape(h, m), beta[-m:])

    def fit(self, x, matrix, y, fixed):
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x)
        self.num_features, self.num_experts = z.shape[1], matrix.shape[1]
        d, h, m = self.num_features, self.width, self.num_experts
        rng = np.random.default_rng(self.seed)
        centre = np.concatenate([np.zeros(d * h + h + h * m), np.log(np.maximum(fixed, 0.02))])
        initial = centre + rng.normal(0, 0.08, len(centre))
        scale = max(np.var(y), 1.0)

        def objective(beta):
            input_weight, hidden_bias, output_weight, output_bias = self.parts(beta)
            hidden = np.tanh(z @ input_weight + hidden_bias)
            weights = softmax(hidden @ output_weight + output_bias, axis=1)
            predicted = (weights * matrix).sum(axis=1)
            residual = predicted - y
            delta = beta - centre
            loss = np.mean(residual**2) / scale + self.penalty * (delta @ delta)
            grad_out = ((2 / (len(y) * scale)) * residual[:, None]
                        * weights * (matrix - predicted[:, None]))
            grad_hidden = (grad_out @ output_weight.T) * (1 - hidden**2)
            grad = np.concatenate([(z.T @ grad_hidden).ravel(), grad_hidden.sum(axis=0),
                                   (hidden.T @ grad_out).ravel(), grad_out.sum(axis=0)])
            return loss, grad + 2 * self.penalty * delta

        result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                          options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
        if not result.success:
            raise RuntimeError(f"Gate optimisation failed: {result.message}")
        self.beta = result.x
        return self

    def weights(self, x):
        a, b, c, d = self.parts(self.beta)
        return softmax(np.tanh(self.scaler.transform(x) @ a + b) @ c + d, axis=1)


class NeighbourDomain:
    """Distance to the third nearest distinct training mix in scaled ingredient space."""

    def fit(self, frame):
        unique = frame.drop_duplicates("mix_group")[MIX]
        self.scaler = StandardScaler().fit(unique)
        self.nn = NearestNeighbors(n_neighbors=min(4, len(unique))).fit(self.scaler.transform(unique))
        distances, _ = self.nn.kneighbors(self.scaler.transform(unique))
        self.support_limit = float(np.quantile(distances[:, -1], 0.95))
        return self

    def distance(self, frame):
        k = min(3, self.nn.n_samples_fit_)
        distances, _ = self.nn.kneighbors(self.scaler.transform(frame[MIX]), n_neighbors=k)
        return distances[:, -1]


def base_outputs(models, x, frame, domain):
    result = {}
    for name, model in models.items():
        if name == "GPR":
            mean, std = model.predict(x, return_std=True)
            result[name], result["gpr_std"] = mean, std
        else:
            result[name] = model.predict(x)
    output = pd.DataFrame(result, index=frame.index)
    output["expert_range"] = output[EXPERTS].max(axis=1) - output[EXPERTS].min(axis=1)
    output["nn_distance"] = domain.distance(frame)
    return output


@dataclass
class ModelSuite:
    models: dict
    domain: NeighbourDomain
    best_single: str
    fixed: np.ndarray
    rsk: np.ndarray
    gates: dict
    stacking: Ridge
    oof: pd.DataFrame
    feature_columns: list

    def predict(self, frame):
        x = features(frame)
        output = base_outputs(self.models, x[self.feature_columns], frame, self.domain)
        return fuse(output, x, self.fixed, self.rsk, self.stacking, self.gates)


def fuse(output, x, fixed, rsk, stacking, gates):
    matrix = output[EXPERTS].to_numpy()
    output["EqualWeight"] = matrix.mean(axis=1)
    output["FixedWeight"] = matrix @ fixed
    output["RSK"] = output[RSK_EXPERTS].to_numpy() @ rsk
    output["Stacking"] = stacking.predict(matrix)
    context = pd.concat([x, output[["nn_distance", "expert_range", "gpr_std"]]], axis=1)
    for name, gate in gates.items():
        weights = gate.weights(context[GATES[name]])
        output[name] = (weights * matrix).sum(axis=1)
        for index, expert in enumerate(EXPERTS):
            output[f"{name}_weight_{expert}"] = weights[:, index]
    return output


def train_suite(frame, seed=SEED, compact=False, raw=False):
    columns = BASE if raw else BASE + DERIVED
    x = features(frame)
    y = frame["strength"]
    groups = frame["mix_group"]
    model_names = list(model_set(seed))
    if compact:
        model_names = EXPERTS + ["KNN", "GBDT"]
    cv = GroupKFold(n_splits=5)
    fold_parts = []
    for number, (train, holdout) in enumerate(cv.split(x, y, groups), start=1):
        candidates = model_set(seed)
        models = {name: candidates[name].fit(x.iloc[train][columns], y.iloc[train])
                  for name in model_names}
        domain = NeighbourDomain().fit(frame.iloc[train])
        fold = base_outputs(models, x.iloc[holdout][columns], frame.iloc[holdout], domain)
        fold["oof_fold"] = number
        fold_parts.append(fold)
    oof = pd.concat(fold_parts).loc[frame.index]
    best = min(model_names, key=lambda name: np.mean(np.abs(oof[name] - y)))
    fixed = fit_fixed(oof[EXPERTS].to_numpy(), y.to_numpy())
    rsk = fit_fixed(oof[RSK_EXPERTS].to_numpy(), y.to_numpy())
    stacking = Ridge(alpha=10).fit(oof[EXPERTS].to_numpy(), y.to_numpy())
    context = pd.concat([x, oof[["nn_distance", "expert_range", "gpr_std"]]], axis=1)
    gates = {name: SoftmaxGate(seed).fit(context[gate_columns], oof[EXPERTS].to_numpy(),
                                       y.to_numpy(), fixed)
             for name, gate_columns in GATES.items()}
    final = model_set(seed)
    fitted = {name: final[name].fit(x[columns], y) for name in model_names}
    oof = fuse(oof, x, fixed, rsk, stacking, gates)
    return ModelSuite(fitted, NeighbourDomain().fit(frame), best, fixed, rsk, gates,
                      stacking, oof, columns)


def conformal_cutoff(scores, coverage):
    """Finite-sample group rank; infinity when the requested rank exceeds calibration size."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(ordered) + 1) * coverage - 1e-12)
    return float(ordered[rank - 1]) if rank <= len(ordered) else np.inf


def group_residual_scores(frame, predicted, absolute=True):
    residual = predicted - frame["strength"]
    source = residual.abs() if absolute else residual.clip(lower=0)
    return source.groupby(frame["mix_group"]).max()
