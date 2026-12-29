from __future__ import annotations

import itertools
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
from deslib.base import BaseDS
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


class PoolConfiguration(Enum):
    PERCEPTRON = 1
    RF = 2
    SVM = 3
    HETEROGENOUS = 4


TrainSplitData = tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
]


@dataclass
class RunContext:
    dataset: str
    seed: int
    pool_configuration: PoolConfiguration


@dataclass
class EvaluationResults:
    # Identification
    method: str
    dataset: str
    seed: int
    pool_configuration: PoolConfiguration

    # Quality metrics
    accuracy: float | None = None
    f1_macro: float | None = None
    balanced_accuracy: float | None = None
    MCC: float | None = None

    # DES metrics
    mean_dynamic_pool_size: float | None = None
    oracle_accuracy: float | None = None

    # Performance (seconds, except mean_inference_time = ms per sample)
    pool_training_time: float | None = None
    method_fit_time: float | None = None
    hyper_parameter_search_time: float | None = None
    mean_inference_time: float | None = None

    # Run status
    status: str = "ok"
    error: str | None = None


@dataclass
class PoolBundle:
    pool: Any
    X_dsel: npt.NDArray[np.float64]
    y_dsel: npt.NDArray[np.int64]
    pool_training_time: float
    oracle_accuracy: float


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def _members(pool: Any) -> list[Any]:
    return list(pool.estimators_) if hasattr(pool, "estimators_") else list(pool)


def _oracle_accuracy(pool: Any, X: np.ndarray, y: np.ndarray) -> float:
    preds = np.column_stack([m.predict(X) for m in _members(pool)])
    return float((preds == y[:, None]).any(axis=1).mean())


def _calibrated_perceptron(seed: int) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        Perceptron(max_iter=1000, tol=1e-3, random_state=seed),
        cv=3,
        method="sigmoid",
    )


def _stratified_bootstrap(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = [
        rng.choice(np.flatnonzero(y == c), size=int((y == c).sum()), replace=True)
        for c in np.unique(y)
    ]
    return np.concatenate(idx)


def create_pool(
    config: PoolConfiguration,
    data: TrainSplitData,
    seed: int,
    dsel_size: float = 0.25,
    n_estimators: int = 100,
) -> PoolBundle:
    X_train, X_test, y_train, y_test = data
    X_pool, X_dsel, y_pool, y_dsel = train_test_split(
        X_train, y_train, test_size=dsel_size, stratify=y_train, random_state=seed
    )

    start = perf_counter()
    if config is PoolConfiguration.PERCEPTRON:
        pool: Any = BaggingClassifier(
            estimator=_calibrated_perceptron(seed),
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
        ).fit(X_pool, y_pool)

    elif config is PoolConfiguration.RF:
        # Bagged unpruned trees: the same thing a random forest builds,
        # but as a BaggingClassifier so DESLib handles it uniformly.
        pool = BaggingClassifier(
            estimator=DecisionTreeClassifier(max_features="sqrt", random_state=seed),
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
        ).fit(X_pool, y_pool)

    elif config is PoolConfiguration.SVM:
        from sklearn.svm import LinearSVC

        pool = BaggingClassifier(
            estimator=CalibratedClassifierCV(
                LinearSVC(random_state=seed), cv=3, method="sigmoid"
            ),
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
        ).fit(X_pool, y_pool)

    elif config is PoolConfiguration.HETEROGENOUS:
        rng = np.random.default_rng(seed)
        base_learners = [
            DecisionTreeClassifier(max_depth=5, random_state=seed),
            GaussianNB(),
            LogisticRegression(max_iter=1000),
            KNeighborsClassifier(n_neighbors=5),
            _calibrated_perceptron(seed),
        ]
        pool = []
        for i in range(n_estimators):
            member = clone(base_learners[i % len(base_learners)])
            rows = _stratified_bootstrap(y_pool, rng)
            pool.append(member.fit(X_pool[rows], y_pool[rows]))
    else:
        raise ValueError(f"Unknown pool configuration: {config}")
    pool_time = perf_counter() - start

    return PoolBundle(
        pool=pool,
        X_dsel=X_dsel,
        y_dsel=y_dsel,
        pool_training_time=pool_time,
        oracle_accuracy=_oracle_accuracy(pool, X_test, y_test),
    )


def _tune(
    build: Callable[..., Any],
    param_grid: dict[str, list] | None,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, Any], float]:
    if not param_grid:
        return {}, 0.0

    start = perf_counter()
    keys = list(param_grid)
    best_params: dict[str, Any] = {}
    best_score = -np.inf
    for values in itertools.product(*param_grid.values()):
        params = dict(zip(keys, values))
        model = build(**params)
        model.fit(X_fit, y_fit)
        score = accuracy_score(y_val, model.predict(X_val))
        if score > best_score:
            best_score, best_params = score, params
    return best_params, perf_counter() - start


def _instrument_select(model: Any) -> list[np.ndarray]:
    sizes: list[np.ndarray] = []
    original = getattr(model, "select", None)
    if original is None:
        return sizes

    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        try:
            arr = np.asarray(out)
            if arr.ndim == 2:
                sizes.append(arr.sum(axis=1))
            elif arr.ndim == 1:
                sizes.append(np.ones(len(arr)))
        except Exception:
            pass
        return out

    model.select = wrapper
    return sizes


def _predict_and_score(
    model: Any, X_test: np.ndarray, y_test: np.ndarray
) -> tuple[dict[str, float], float, float]:
    sizes = _instrument_select(model)
    start = perf_counter()
    y_pred = model.predict(X_test)
    elapsed = perf_counter() - start

    pool_size = float(np.concatenate(sizes).mean()) if sizes else float("nan")
    return compute_metrics(y_test, y_pred), 1000.0 * elapsed / len(X_test), pool_size


def _failed(method: str, ctx: RunContext, exc: Exception) -> EvaluationResults:
    return EvaluationResults(
        method=method,
        dataset=ctx.dataset,
        seed=ctx.seed,
        pool_configuration=ctx.pool_configuration,
        status="failed",
        error=f"{type(exc).__name__}: {exc}",
    )


def run_deslib_method(
    method: str,
    factory: Callable[..., BaseDS],
    bundle: PoolBundle,
    data: TrainSplitData,
    context: RunContext,
    param_grid: dict[str, list] | None = None,
) -> EvaluationResults:
    try:
        _, X_test, _, y_test = data

        # 1. Tune on a slice of DSEL only.
        X_fit, X_val, y_fit, y_val = train_test_split(
            bundle.X_dsel,
            bundle.y_dsel,
            test_size=0.3,
            stratify=bundle.y_dsel,
            random_state=context.seed,
        )
        best_params, tune_time = _tune(
            lambda **p: factory(bundle.pool, **p),
            param_grid,
            X_fit,
            y_fit,
            X_val,
            y_val,
        )

        # 2. Fit the final selector on the whole DSEL.
        selector = factory(bundle.pool, **best_params)
        start = perf_counter()
        selector.fit(bundle.X_dsel, bundle.y_dsel)
        fit_time = perf_counter() - start

        # 3. Predict and score.
        metrics, infer_ms, pool_size = _predict_and_score(selector, X_test, y_test)

        return EvaluationResults(
            method=method,
            dataset=context.dataset,
            seed=context.seed,
            pool_configuration=context.pool_configuration,
            mean_dynamic_pool_size=pool_size,
            oracle_accuracy=bundle.oracle_accuracy,
            pool_training_time=bundle.pool_training_time,
            method_fit_time=fit_time,
            hyper_parameter_search_time=tune_time,
            mean_inference_time=infer_ms,
            **metrics,  # type: ignore
        )
    except Exception as exc:  # keep the batch alive
        return _failed(method, context, exc)


def run_cbes_method(
    method: str,
    cbes_factory: Callable[..., Any],
    data: TrainSplitData,
    context: RunContext,
    param_grid: dict[str, list] | None = None,
    val_size: float = 0.25,
) -> EvaluationResults:
    try:
        X_train, X_test, y_train, y_test = data

        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train,
            y_train,
            test_size=val_size,
            stratify=y_train,
            random_state=context.seed,
        )
        best_params, tune_time = _tune(
            cbes_factory, param_grid, X_fit, y_fit, X_val, y_val
        )

        model = cbes_factory(**best_params)
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_time = perf_counter() - start

        start = perf_counter()
        y_pred = model.predict(X_test)
        infer_ms = 1000.0 * (perf_counter() - start) / len(X_test)
        metrics = compute_metrics(y_test, y_pred)

        oracle_fn = getattr(model, "oracle_accuracy", None)
        oracle = float(oracle_fn(X_test, y_test)) if callable(oracle_fn) else None  # type: ignore
        pool_size = getattr(model, "mean_selected_experts", float("nan"))

        return EvaluationResults(
            method=method,
            dataset=context.dataset,
            seed=context.seed,
            pool_configuration=context.pool_configuration,
            mean_dynamic_pool_size=float(pool_size),
            oracle_accuracy=oracle,
            pool_training_time=None,
            method_fit_time=fit_time,
            hyper_parameter_search_time=tune_time,
            mean_inference_time=infer_ms,
            **metrics,  # type: ignore
        )
    except Exception as exc:
        return _failed(method, context, exc)
