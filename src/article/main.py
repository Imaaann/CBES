from __future__ import annotations

import io
import re
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from deslib.dcs import APosteriori, APriori, LCA, MCB, MLA, OLA, Rank
from deslib.des import (
    DESKL,
    DESKNN,
    DESMI,
    DESP,
    KNOP,
    KNORAE,
    KNORAU,
    METADES,
    RRC,
    DESClustering,
    Exponential,
    Logarithmic,
    MinimumDifference,
)
from deslib.static import SingleBest, StackedClassifier, StaticSelection
from scipy.io import loadmat
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import validate_data  # type: ignore

from article.evaluate import (
    PoolConfiguration,
    RunContext,
    create_pool,
    run_cbes_method,
    run_deslib_method,
)
from article.preprocess import (
    DatasetPreprocessReport,
    DatasetSpec,
    PreprocessConfig,
    PreprocessError,
    pre_process_dataset,
)
from cbes.CBES import CBES

# shortcut: deslib 0.3.7 calls BaseEstimator._validate_data removed in sklearn 1.6+.
if not hasattr(BaseEstimator, "_validate_data"):
    BaseEstimator._validate_data = validate_data  # type: ignore

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / "results"
FH_DES_BASE = "https://raw.githubusercontent.com/redavtalab/FH-DES/main/DataSets"

UCI_DATASETS = (
    "Audit",
    "Banana",
    "Banknote",
    "Blood",
    "Breast",
    "Car",
    "Datausermodeling",
    "Faults",
    "German",
    "Haberman",
    "Heart",
    "ILPD",
    "Ionosphere",
    "Laryngeal1",
    "Laryngeal3",
    "Lithuanian",
    "Liver",
    "Mammographic",
    "Monk2",
    "Phoneme",
    "Pima",
    "Sonar",
    "Statlog",
    "Steel",
    "Thyroid",
    "Vehicle",
    "Vertebral",
    "Voice3",
    "Weaning",
    "Wine",
)

OPENML_DATASETS: dict[str, tuple[str, str]] = {
    "BNG(trains)": (
        "https://openml.org/data/v1/download/2169/BNG(trains).arff",
        "class",
    ),
    "BNG(mushroom)": (
        "https://openml.org/data/v1/download/1840/BNG(mushroom).arff",
        "class",
    ),
    "pokerhand": ("https://openml.org/data/v1/download/2423/pokerhand.arff", "class"),
    "walking-activity": (
        "https://openml.org/data/v1/download/1592317/walking-activity.arff",
        "Class",
    ),
    "Asteroid_Dataset": (
        "https://openml.org/data/v1/download/21799723/Asteroid_Dataset.arff",
        "pha",
    ),
}

ID_COLUMNS: dict[str, list[str]] = {
    "Asteroid_Dataset": ["spkid", "full_name"],
}

ALL_DATASETS = (*UCI_DATASETS, *OPENML_DATASETS.keys())

# Oracle is omitted because deslib.static.Oracle.predict requires y_test;
# oracle_accuracy is already logged on every row via PoolBundle.
METHODS = {
    "SingleBest": SingleBest,
    # Pass explicit meta_classifier because deslib's default uses removed LogisticRegression(multi_class=...).
    "StackedClassifier": lambda pool_classifiers, random_state=None, **kw: StackedClassifier(
        pool_classifiers=pool_classifiers,
        meta_classifier=LogisticRegression(max_iter=1000),
        random_state=random_state,
        **kw,
    ),
    "StaticSelection": StaticSelection,
    "META-DES": METADES,
    "KNORA-E": KNORAE,
    "KNORA-U": KNORAU,
    "DES-P": DESP,
    "KNOP": KNOP,
    "DES-RRC": RRC,
    "DES-KL": DESKL,
    "DES-Exponential": Exponential,
    "DES-Logarithmic": Logarithmic,
    "DES-MinimumDifference": MinimumDifference,
    "DES-Clustering": DESClustering,
    "DES-KNN": DESKNN,
    "DES-MI": DESMI,
    "Rank": Rank,
    "OLA": OLA,
    "LCA": LCA,
    "MLA": MLA,
    "MCB": MCB,
    "A-Priori": APriori,
    "A-Posteriori": APosteriori,
}

# min_class_count=15 ensures >=2 samples per class after train/test (0.75) -> dsel (0.25) -> val (0.30).
# shortcut: max_rows=10_000 caps 1M-row OpenML sets for DESLib kNN runtime; raise for full-scale runs.
PREPROCESS_CONFIG = PreprocessConfig(
    max_missing_column_fraction=0.5,
    min_class_count=15,
    max_categories=30,
    max_rows=10_000,
    min_rows=50,
    row_loss_threshold=0.5,
    test_size=0.25,
    random_state=42,
)

SEEDS = (42,)
CBES_METHOD_NAME = "CBES"
CBES_N_CLUSTERS = 5
CBES_POOL_SIZE = 100
CBES_PARAM_GRID: dict[str, list[float]] = {
    "background_weight": [0.05, 0.1, 0.2],
    "competence_margin": [0.0, 0.05, 0.1],
    "graph_temperature": [0.5, 1.0, 2.0],
}
METRIC_COLS = [
    "accuracy",
    "f1_macro",
    "balanced_accuracy",
    "MCC",
    "mean_dynamic_pool_size",
    "oracle_accuracy",
    "pool_training_time",
    "method_fit_time",
    "hyper_parameter_search_time",
    "mean_inference_time",
]


def _read_arff(url: str, target_col: str) -> pd.DataFrame:
    cols: list[str] = []
    with urllib.request.urlopen(url, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            low = line.lower()
            if low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('[^']+'|\"[^\"]+\"|\S+)", line, re.I)
                if m:
                    cols.append(m.group(1).strip("'\""))
            elif low.startswith("@data"):
                break
        df = pd.read_csv(
            resp, names=cols, na_values="?", quotechar="'", skip_blank_lines=True
        )
    df = df.rename(columns={target_col: "target"})
    return df[[c for c in df.columns if c != "target"] + ["target"]]


def download_dataset(name: str, data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{name}.csv"
    if path.exists():
        return path

    if name in OPENML_DATASETS:
        url, target_col = OPENML_DATASETS[name]
        df = _read_arff(url, target_col)
    else:
        raw = urllib.request.urlopen(f"{FH_DES_BASE}/{name}.mat", timeout=30).read()
        arr = loadmat(io.BytesIO(raw))["dataset"]
        cols = [f"f{i}" for i in range(arr.shape[1] - 1)] + ["target"]
        df = pd.DataFrame(arr, columns=cols)

    df.to_csv(path, index=False)
    return path


def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_spec(name: str, df: pd.DataFrame, target: str = "target") -> DatasetSpec:
    id_cols = [c for c in ID_COLUMNS.get(name, []) if c in df.columns]
    features = [c for c in df.columns if c != target and c not in id_cols]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in features if c not in num_cols]
    return DatasetSpec(
        name=name,
        id_columns=id_cols,
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
        ordinal_columns={},
        target=target,
    )


def preprocess(
    df: pd.DataFrame,
    spec: DatasetSpec,
    config: PreprocessConfig = PREPROCESS_CONFIG,
) -> DatasetPreprocessReport:
    return pre_process_dataset(df, spec, config)


def build_cbes_base_estimators(pool_cfg: PoolConfiguration) -> list[BaseEstimator]:
    if pool_cfg is PoolConfiguration.PERCEPTRON:
        return [Perceptron(max_iter=1000, tol=1e-3)]
    if pool_cfg is PoolConfiguration.RF:
        return [DecisionTreeClassifier(max_features="sqrt")]
    if pool_cfg is PoolConfiguration.SVM:
        return [LinearSVC()]
    if pool_cfg is PoolConfiguration.HETEROGENOUS:
        return [
            DecisionTreeClassifier(max_depth=5),
            GaussianNB(),
            LogisticRegression(max_iter=1000),
            KNeighborsClassifier(n_neighbors=5),
            Perceptron(max_iter=1000, tol=1e-3),
        ]
    raise ValueError(f"Unknown pool configuration: {pool_cfg}")


def _build_cbes(pool_cfg: PoolConfiguration, seed: int, **kw: Any) -> CBES:
    estimators = build_cbes_base_estimators(pool_cfg)
    n_replicas = max(1, CBES_POOL_SIZE // (CBES_N_CLUSTERS * len(estimators)))
    return CBES(
        base_estimators=estimators,
        n_clusters=CBES_N_CLUSTERS,
        n_replicas=n_replicas,
        random_state=seed,
        **kw,
    )


def evaluate_dataset(
    name: str,
    report: DatasetPreprocessReport,
    seeds: tuple[int, ...] = SEEDS,
    pools: tuple[PoolConfiguration, ...] = tuple(PoolConfiguration),
    cbes_param_grid: dict[str, list[float]] = CBES_PARAM_GRID,
) -> pd.DataFrame:
    data = (report.X_train, report.X_test, report.y_train, report.y_test)
    rows = []
    for seed in seeds:
        for pool_cfg in pools:
            bundle = create_pool(pool_cfg, data, seed=seed)
            ctx = RunContext(dataset=name, seed=seed, pool_configuration=pool_cfg)
            for method_name, cls in METHODS.items():
                res = run_deslib_method(
                    method=method_name,
                    factory=lambda pool, cls=cls, s=seed, **kw: cls(
                        pool_classifiers=pool, random_state=s, **kw
                    ),
                    bundle=bundle,
                    data=data,
                    context=ctx,
                )
                row = asdict(res)
                row["pool_configuration"] = pool_cfg.name
                rows.append(row)

            cbes_res = run_cbes_method(
                method=CBES_METHOD_NAME,
                cbes_factory=lambda cfg=pool_cfg, s=seed, **kw: _build_cbes(
                    cfg, s, **kw
                ),
                data=data,
                context=ctx,
                param_grid=cbes_param_grid,
            )
            cbes_row = asdict(cbes_res)
            cbes_row["pool_configuration"] = pool_cfg.name
            rows.append(cbes_row)
    return pd.DataFrame(rows)


def save_results(name: str, df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}_DES.csv"
    df.to_csv(path, index=False)
    return path


def aggregate_results(
    frames: list[pd.DataFrame], results_dir: Path = RESULTS_DIR
) -> dict[str, Path]:
    if not frames:
        return {}
    results_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(frames, ignore_index=True)
    ok = combined[combined["status"] == "ok"]

    all_path = results_dir / "all_DES.csv"
    combined.to_csv(all_path, index=False)

    dm = ok.groupby(["dataset", "method"])[METRIC_COLS].agg(["mean", "std"])
    dm.columns = [f"{m}_{s}" for m, s in dm.columns]
    dm_path = results_dir / "agg_dataset_method_DES.csv"
    dm.reset_index().to_csv(dm_path, index=False)

    dmp = ok.groupby(["dataset", "method", "pool_configuration"])[METRIC_COLS].agg(
        ["mean", "std"]
    )
    dmp.columns = [f"{m}_{s}" for m, s in dmp.columns]
    dmp_path = results_dir / "agg_dataset_method_pool_DES.csv"
    dmp.reset_index().to_csv(dmp_path, index=False)

    ranks = (
        ok.groupby(["dataset", "method"])["accuracy"]
        .mean()
        .groupby(level=0)
        .rank(ascending=False)
        .groupby(level=1)
        .mean()
        .rename("mean_accuracy_rank")
    )
    m = ok.groupby("method")[METRIC_COLS].agg(["mean", "std"])
    m.columns = [f"{c}_{s}" for c, s in m.columns]
    m_path = results_dir / "agg_method_DES.csv"
    m.join(ranks).sort_values("mean_accuracy_rank").reset_index().to_csv(
        m_path, index=False
    )

    return {
        "all": all_path,
        "dataset_method": dm_path,
        "dataset_method_pool": dmp_path,
        "method": m_path,
    }


def main(
    datasets: tuple[str, ...] = ALL_DATASETS,
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    frames: list[pd.DataFrame] = []
    for name in datasets:
        try:
            path = download_dataset(name)
            df = load_dataset(path)
            spec = build_spec(name, df)
            report = preprocess(df, spec)
            res_df = evaluate_dataset(name, report, seeds=seeds)
            save_results(name, res_df)
            frames.append(res_df)
            ok_count = int((res_df["status"] == "ok").sum())
            print(f"[ok] {name}: {ok_count}/{len(res_df)} runs succeeded")
        except (PreprocessError, Exception) as exc:
            print(f"[skip] {name}: {type(exc).__name__}: {exc}")

    paths = aggregate_results(frames)
    print(f"Aggregated {len(frames)} datasets -> {[p.name for p in paths.values()]}")


if __name__ == "__main__":
    main()
