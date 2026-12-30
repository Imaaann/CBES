from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from article.main import (
    CBES_METHOD_NAME,
    CBES_N_CLUSTERS,
    CBES_PARAM_GRID,
    CBES_POOL_SIZE,
    DATA_DIR,
    METHODS,
    PREPROCESS_CONFIG,
    RESULTS_DIR,
    SEEDS,
    build_spec,
    download_dataset,
    load_dataset,
    preprocess,
)
from article.preprocess import _clean_dataset
from cbes.CBES import CBES

FINAL_DIR = RESULTS_DIR / "final"
ABLATION_CACHE = RESULTS_DIR / "ablation_CBES.csv"
SCALABILITY_CACHE = RESULTS_DIR / "scalability_CBES.csv"
SENSITIVITY_CACHE = RESULTS_DIR / "sensitivity_CBES.csv"

ABLATION_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
ABLATION_VARIANTS: tuple[str, ...] = ("CBES-C", "CBES-B", "CBES-G", "CBES-H")

# Match publication serif aesthetic of FH-DES.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def _heterogeneous_templates() -> list[BaseEstimator]:
    return [
        DecisionTreeClassifier(max_depth=5),
        GaussianNB(),
        LogisticRegression(max_iter=1000),
        KNeighborsClassifier(n_neighbors=5),
        Perceptron(max_iter=1000, tol=1e-3),
    ]


def _make_ablation_model(variant: str, seed: int) -> CBES:
    # graph_temperature=1e-6 yields an exact identity graph (no smoothing)
    # without modifying src/cbes/CBES.py.
    if variant == "CBES-C":
        return CBES(
            base_estimators=[Perceptron(max_iter=1000, tol=1e-3)],
            n_clusters=CBES_N_CLUSTERS,
            n_replicas=20,
            background_weight=0.0,
            competence_margin=0.05,
            graph_temperature=1e-6,
            random_state=seed,
        )
    if variant == "CBES-B":
        return CBES(
            base_estimators=[Perceptron(max_iter=1000, tol=1e-3)],
            n_clusters=CBES_N_CLUSTERS,
            n_replicas=20,
            background_weight=0.1,
            competence_margin=0.05,
            graph_temperature=1e-6,
            random_state=seed,
        )
    if variant == "CBES-G":
        return CBES(
            base_estimators=[Perceptron(max_iter=1000, tol=1e-3)],
            n_clusters=CBES_N_CLUSTERS,
            n_replicas=20,
            background_weight=0.1,
            competence_margin=0.05,
            graph_temperature=1.0,
            random_state=seed,
        )
    if variant == "CBES-H":
        return CBES(
            base_estimators=_heterogeneous_templates(),
            n_clusters=CBES_N_CLUSTERS,
            n_replicas=4,
            background_weight=0.1,
            competence_margin=0.05,
            graph_temperature=1.0,
            random_state=seed,
        )
    raise ValueError(f"Unknown ablation variant: {variant}")


def load_or_run_ablation(
    datasets: list[str],
    seeds: tuple[int, ...] = ABLATION_SEEDS,
    cache_path: Path = ABLATION_CACHE,
    recompute: bool = False,
) -> pd.DataFrame:
    if cache_path.exists() and not recompute:
        return pd.read_csv(cache_path)

    print(
        f"[ablation] Running CBES-only ablation: {len(datasets)} datasets x "
        f"{len(ABLATION_VARIANTS)} variants x {len(seeds)} seeds..."
    )
    rows: list[dict[str, Any]] = []
    for name in datasets:
        df = load_dataset(download_dataset(name, DATA_DIR))
        rep = preprocess(df, build_spec(name, df))
        X_train, X_test, y_train, y_test = (
            rep.X_train,
            rep.X_test,
            rep.y_train,
            rep.y_test,
        )
        for variant in ABLATION_VARIANTS:
            for seed in seeds:
                model = _make_ablation_model(variant, seed)
                t0 = perf_counter()
                model.fit(X_train, y_train)
                fit_time = perf_counter() - t0
                t0 = perf_counter()
                y_pred = model.predict(X_test)
                infer_ms = 1000.0 * (perf_counter() - t0) / len(X_test)
                rows.append(
                    {
                        "dataset": name,
                        "variant": variant,
                        "seed": seed,
                        "accuracy": float(accuracy_score(y_test, y_pred)),
                        "oracle_accuracy": float(model.oracle_accuracy(X_test, y_test)),
                        "mean_selected_experts": float(model.mean_selected_experts),
                        "expert_count": len(model.experts_),
                        "fit_time": fit_time,
                        "inference_time_ms": infer_ms,
                    }
                )
        print(f"  [ablation ok] {name}")

    out = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)
    return out


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def _bonferroni_dunn(
    pivot_acc: pd.DataFrame, control: str, alpha: float = 0.05
) -> tuple[float, float, float, pd.DataFrame]:
    """Friedman test + Bonferroni-Dunn post-hoc against control (Demšar 2006)."""
    methods = list(pivot_acc.columns)
    n_datasets, k = pivot_acc.shape
    ranks = pivot_acc.rank(axis=1, ascending=False, method="average")
    avg_ranks = ranks.mean(axis=0)

    friedman_stat, friedman_p = stats.friedmanchisquare(
        *[pivot_acc[m].to_numpy() for m in methods]
    )

    se = float(np.sqrt(k * (k + 1) / (6.0 * n_datasets)))
    z_crit = float(stats.norm.isf(alpha / (2.0 * (k - 1))))
    cd = z_crit * se

    ctrl_rank = float(avg_ranks[control])
    rows = []
    for m in methods:
        r = float(avg_ranks[m])
        diff = r - ctrl_rank
        z = diff / se
        p_raw = float(2.0 * stats.norm.sf(abs(z)))
        p_bonf = min(1.0, p_raw * (k - 1))
        rows.append(
            {
                "method": m,
                "average_rank": r,
                "rank_diff_vs_control": diff,
                "bd_z": z,
                "bd_p_raw": p_raw,
                "bd_p_bonferroni": p_bonf,
                "bd_significant": bool(abs(diff) > cd) if m != control else False,
            }
        )
    return float(friedman_stat), float(friedman_p), cd, pd.DataFrame(rows)


def _sign_test_counts(
    pivot_acc: pd.DataFrame, baseline: str, tol: float = 1e-12
) -> tuple[float, pd.DataFrame]:
    """FH-DES Eq. (10) sign test: baseline vs every other column."""
    n_datasets = len(pivot_acc)
    nc = n_datasets / 2.0 + 1.645 * np.sqrt(n_datasets) / 2.0
    base_vals = pivot_acc[baseline].to_numpy()
    rows = []
    for m in pivot_acc.columns:
        if m == baseline:
            continue
        diff = base_vals - pivot_acc[m].to_numpy()
        wins = int(np.sum(diff > tol))
        ties = int(np.sum(np.abs(diff) <= tol))
        losses = int(np.sum(diff < -tol))
        n_eff = wins + losses
        p_val = (
            float(stats.binomtest(wins, n_eff, 0.5, alternative="greater").pvalue)
            if n_eff > 0
            else 1.0
        )
        rows.append(
            {
                "method": m,
                "sign_wins": wins,
                "sign_ties": ties,
                "sign_losses": losses,
                "sign_nc": nc,
                "sign_p_value": p_val,
                "sign_significant": bool(wins >= nc),
            }
        )
    return float(nc), pd.DataFrame(rows)


def _fmt_pct_mean_std(mean: float, std: float) -> str:
    if pd.isna(std):
        return f"{100.0 * mean:.2f}"
    return f"{100.0 * mean:.2f}({100.0 * std:.2f})"


# ---------------------------------------------------------------------------
# Table builders (FH-DES Tables I-VI + supporting tables)
# ---------------------------------------------------------------------------


def build_setup_parameters(out_dir: Path) -> pd.DataFrame:
    rows = [
        ("Perceptron", "Maximum iteration", "1000"),
        ("Perceptron", "Tolerance", "1e-3"),
        ("CalibratedClassifierCV", "CV", "3"),
        ("CalibratedClassifierCV", "Calibration method", "sigmoid"),
        ("Bagging", "Number of estimators", "100"),
        ("Bagging", "Bootstrap", "True"),
        ("Bagging", "Max samples", "1.0"),
        (
            "Pool configurations",
            "Pools evaluated",
            "PERCEPTRON, RF (DecisionTree sqrt), SVM (LinearSVC), HETEROGENOUS (DT/GNB/LR/KNN/Perceptron)",
        ),
        ("Data split", "Train / Test", "75% / 25% (stratified)"),
        ("Data split", "DSEL (from train)", "25% of train (stratified)"),
        ("Data split", "DESLib tuning val slice", "30% of DSEL (stratified)"),
        ("Data split", "Seeds", ",".join(str(s) for s in SEEDS)),
        (
            "Preprocessing",
            "max_missing_col / min_class_count / max_categories / max_rows / row_loss_threshold",
            f"{PREPROCESS_CONFIG.max_missing_column_fraction} / {PREPROCESS_CONFIG.min_class_count} / "
            f"{PREPROCESS_CONFIG.max_categories} / {PREPROCESS_CONFIG.max_rows} / "
            f"{PREPROCESS_CONFIG.row_loss_threshold}",
        ),
        ("KNN-based DS", "K (DESLib 0.3.7 default)", "7"),
        ("META-DES", "Kp (DESLib 0.3.7 default)", "5"),
        ("META-DES", "Hc (DESLib 0.3.7 default)", "1.0 (100%)"),
        ("META-DES", "selection_threshold", "0.5"),
        ("DES-Clustering", "n_clusters", "5"),
        ("StackedClassifier", "meta_classifier", "LogisticRegression(max_iter=1000)"),
        ("CBES", "n_clusters", str(CBES_N_CLUSTERS)),
        ("CBES", "n_replicas", "20 (single template) / 4 (5 heterogeneous templates) -> 100 experts"),
        ("CBES", "Internal competence split", "25% of train (stratified)"),
        ("CBES", "background_weight grid", str(CBES_PARAM_GRID["background_weight"])),
        ("CBES", "competence_margin grid", str(CBES_PARAM_GRID["competence_margin"])),
        ("CBES", "graph_temperature grid", str(CBES_PARAM_GRID["graph_temperature"])),
        ("CBES", "Tuning validation split", "25% of train (stratified)"),
        ("CBES", "Grid search criterion", "Validation accuracy (27 combinations)"),
    ]
    df = pd.DataFrame(rows, columns=["Method", "Parameter Name", "Value"])
    df.to_csv(out_dir / "setup_parameters.csv", index=False)
    return df


def _compute_imbalance_ratio(name: str) -> float:
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        return np.nan
    df = load_dataset(path)
    spec = build_spec(name, df)
    res = _clean_dataset(df.copy(), spec, PREPROCESS_CONFIG)
    if res["keep"]:
        _, _, y_train, y_test = res["dataset"]
        counts = np.bincount(np.concatenate([y_train, y_test]))
    else:
        counts = df[spec.target].dropna().value_counts().to_numpy()
    nonzero = counts[counts > 0]
    return round(float(nonzero.max() / nonzero.min()), 2) if len(nonzero) >= 2 else np.nan


def build_datasets_table(out_dir: Path) -> pd.DataFrame:
    prep = pd.read_csv(RESULTS_DIR / "dataset_preprocess_report.csv")
    rows = []
    for idx, r in enumerate(prep.itertuples(index=False), start=1):
        name = str(r.dataset)
        rows.append(
            {
                "ID": idx,
                "Dataset": name,
                "Source": r.source,
                "Instances": int(r.rows_after),
                "Features": int(r.cols_after) - 1,
                "Encoded Features": (
                    int(r.encoded_features) if pd.notna(r.encoded_features) else np.nan
                ),
                "Classes": int(r.n_classes),
                "Imbalance Ratio": _compute_imbalance_ratio(name),
                "Rows Lost": int(r.rows_before) - int(r.rows_after),
                "Row Loss (%)": float(r.row_loss_pct),
                "Role": "comparison" if bool(r.evaluated) else "excluded",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "datasets.csv", index=False)
    return df


def build_excluded_datasets_table(out_dir: Path) -> pd.DataFrame:
    prep = pd.read_csv(RESULTS_DIR / "dataset_preprocess_report.csv")
    excl = prep[~prep["evaluated"]].copy()
    reasons = []
    for r in excl.itertuples(index=False):
        if not bool(r.keep):
            reasons.append(
                f"Rejected in preprocessing: row loss {r.row_loss_pct:.2f}% >= "
                f"{100 * PREPROCESS_CONFIG.row_loss_threshold:.0f}% threshold "
                f"({int(r.rows_before) - int(r.rows_after)} rows dropped)"
            )
        elif pd.notna(r.min_train_class_count) and float(r.min_train_class_count) < 2:
            reasons.append(
                f"Skipped in evaluation split: minimum train class count is "
                f"{int(r.min_train_class_count)} (< 2 required for stratified split)"
            )
        else:
            reasons.append("Skipped during evaluation")
    out = pd.DataFrame(
        {
            "Dataset": excl["dataset"].values,
            "Source": excl["source"].values,
            "Keep": excl["keep"].values,
            "Rows Before": excl["rows_before"].values,
            "Rows After": excl["rows_after"].values,
            "Row Loss (%)": excl["row_loss_pct"].values,
            "Dropped Classes": excl["dropped_classes"].fillna("").values,
            "Min Class Count (Post-Cap)": excl["min_class_count_post_cap"].values,
            "Min Train Class Count": excl["min_train_class_count"].values,
            "Reason": reasons,
        }
    )
    out.to_csv(out_dir / "excluded_datasets.csv", index=False)
    return out


def build_main_accuracy_table(
    all_df: pd.DataFrame, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = all_df[all_df["status"] == "ok"].copy()
    method_order = [m for m in METHODS if m in ok["method"].unique()]
    if CBES_METHOD_NAME in ok["method"].unique():
        method_order.append(CBES_METHOD_NAME)

    datasets = sorted(ok["dataset"].unique())
    stats_dm = ok.groupby(["dataset", "method"])["accuracy"].agg(["mean", "std"])
    oracle_dm = ok.groupby("dataset")["oracle_accuracy"].agg(["mean", "std"])

    pivot_mean = (
        ok.groupby(["dataset", "method"])["accuracy"]
        .mean()
        .unstack("method")[method_order]
        .loc[datasets]
    )
    avg_acc = pivot_mean.mean(axis=0)
    avg_rank = pivot_mean.rank(axis=1, ascending=False, method="average").mean(axis=0)

    table_rows = []
    for ds in datasets:
        row: dict[str, str] = {
            "Datasets": ds,
            "Oracle": _fmt_pct_mean_std(
                float(oracle_dm.loc[ds, "mean"]), float(oracle_dm.loc[ds, "std"])
            ),
        }
        for m in method_order:
            row[m] = _fmt_pct_mean_std(
                float(stats_dm.loc[(ds, m), "mean"]),
                float(stats_dm.loc[(ds, m), "std"]),
            )
        table_rows.append(row)

    avg_row = {"Datasets": "Average", "Oracle": f"{100.0 * oracle_dm['mean'].mean():.2f}"}
    rank_row = {"Datasets": "Ave Rank", "Oracle": ""}
    for m in method_order:
        avg_row[m] = f"{100.0 * float(avg_acc[m]):.2f}"
        rank_row[m] = f"{float(avg_rank[m]):.2f}"
    table_rows.extend([avg_row, rank_row])

    table_df = pd.DataFrame(table_rows)
    table_df.to_csv(out_dir / "main_accuracy.csv", index=False)
    return table_df, pivot_mean


def build_ablation_accuracy_table(
    abl_df: pd.DataFrame, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = [v for v in ABLATION_VARIANTS if v in abl_df["variant"].unique()]
    datasets = sorted(abl_df["dataset"].unique())
    stats_dv = abl_df.groupby(["dataset", "variant"])["accuracy"].agg(["mean", "std"])
    pivot_mean = (
        abl_df.groupby(["dataset", "variant"])["accuracy"]
        .mean()
        .unstack("variant")[variants]
        .loc[datasets]
    )
    avg_acc = pivot_mean.mean(axis=0)
    avg_rank = pivot_mean.rank(axis=1, ascending=False, method="average").mean(axis=0)

    table_rows = []
    for ds in datasets:
        row: dict[str, str] = {"Datasets": ds}
        for v in variants:
            row[v] = _fmt_pct_mean_std(
                float(stats_dv.loc[(ds, v), "mean"]),
                float(stats_dv.loc[(ds, v), "std"]),
            )
        table_rows.append(row)

    avg_row = {"Datasets": "Average"}
    rank_row = {"Datasets": "Ave Rank"}
    for v in variants:
        avg_row[v] = f"{100.0 * float(avg_acc[v]):.2f}"
        rank_row[v] = f"{float(avg_rank[v]):.2f}"
    table_rows.extend([avg_row, rank_row])

    table_df = pd.DataFrame(table_rows)
    table_df.to_csv(out_dir / "ablation_accuracy.csv", index=False)
    return table_df, pivot_mean


def build_secondary_metrics_table(all_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    ok = all_df[all_df["status"] == "ok"].copy()
    metrics = ["f1_macro", "balanced_accuracy", "MCC"]
    rows_by_method: dict[str, dict[str, float]] = {}
    for metric in metrics:
        piv = ok.groupby(["dataset", "method"])[metric].mean().unstack("method")
        avg = piv.mean(axis=0)
        rnk = piv.rank(axis=1, ascending=False, method="average").mean(axis=0)
        for m in piv.columns:
            rows_by_method.setdefault(m, {})[f"{metric}_mean"] = float(avg[m])
            rows_by_method[m][f"{metric}_rank"] = float(rnk[m])

    out = (
        pd.DataFrame.from_dict(rows_by_method, orient="index")
        .reset_index()
        .rename(columns={"index": "method"})
        .sort_values("f1_macro_rank")
    )
    out.to_csv(out_dir / "secondary_metrics.csv", index=False)
    return out


def build_timing_table(all_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    ok = all_df[all_df["status"] == "ok"].copy()
    cols = [
        "pool_training_time",
        "method_fit_time",
        "hyper_parameter_search_time",
        "mean_inference_time",
    ]
    agg = ok.groupby("method")[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = agg.reset_index().sort_values("mean_inference_time_mean")
    agg.to_csv(out_dir / "timing.csv", index=False)
    return agg


def build_pool_size_oracle_gap_table(all_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    ok = all_df[all_df["status"] == "ok"].copy()
    ok["oracle_gap"] = ok["oracle_accuracy"] - ok["accuracy"]
    agg = (
        ok.groupby("method", as_index=False)
        .agg(
            mean_dynamic_pool_size=("mean_dynamic_pool_size", "mean"),
            std_dynamic_pool_size=("mean_dynamic_pool_size", "std"),
            oracle_accuracy_mean=("oracle_accuracy", "mean"),
            accuracy_mean=("accuracy", "mean"),
            oracle_gap_mean=("oracle_gap", "mean"),
            oracle_gap_std=("oracle_gap", "std"),
        )
        .sort_values("oracle_gap_mean")
    )
    agg.to_csv(out_dir / "pool_size_oracle_gap.csv", index=False)
    return agg


def build_statistical_tests_table(
    pivot_main: pd.DataFrame, out_dir: Path, control: str = CBES_METHOD_NAME
) -> tuple[float, float, float, float, pd.DataFrame]:
    f_stat, f_p, cd, bd_df = _bonferroni_dunn(pivot_main, control=control)
    nc, sign_df = _sign_test_counts(pivot_main, baseline=control)
    merged = bd_df.merge(sign_df, on="method", how="left").sort_values("average_rank")
    merged["friedman_stat"] = f_stat
    merged["friedman_p_value"] = f_p
    merged["bd_cd_alpha_0_05"] = cd
    merged["control_method"] = control
    merged["n_datasets"] = len(pivot_main)
    merged["sign_nc"] = merged["sign_nc"].fillna(nc)
    merged.to_csv(out_dir / "statistical_tests.csv", index=False)
    return f_stat, f_p, cd, nc, merged


def build_scalability_table_if_present(out_dir: Path) -> pd.DataFrame | None:
    if not SCALABILITY_CACHE.exists():
        print(
            f"[skip] scalability.csv & fig_scalability.png: {SCALABILITY_CACHE.name} "
            "not found (results.py only uses existing CSVs and does not re-run baseline models)."
        )
        return None
    scal_df = pd.read_csv(SCALABILITY_CACHE)
    agg = (
        scal_df.groupby(["dataset", "n_samples", "method"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            fit_time_s_mean=("fit_time_s", "mean"),
            inference_time_ms_mean=("inference_time_ms", "mean"),
            inference_time_ms_std=("inference_time_ms", "std"),
            expert_count=("expert_count", "mean"),
            n_stored_units=("n_stored_units", "mean"),
        )
        .sort_values(["dataset", "n_samples", "method"])
    )
    agg["accuracy_pct_fmt"] = [
        _fmt_pct_mean_std(m, s)
        for m, s in zip(agg["accuracy_mean"], agg["accuracy_std"])
    ]
    agg.to_csv(out_dir / "scalability.csv", index=False)
    return agg


# ---------------------------------------------------------------------------
# Plot builders (FH-DES Figs. 8-12, DES-ML Fig. 14, accuracy vs inference)
# ---------------------------------------------------------------------------


def plot_cd_diagram(
    pivot_acc: pd.DataFrame,
    control: str | None,
    title: str,
    out_path: Path,
    alpha: float = 0.05,
) -> None:
    """Bonferroni-Dunn Critical Difference diagram in FH-DES Figs. 8 / 11 style."""
    n_datasets, k = pivot_acc.shape
    avg_ranks = pivot_acc.rank(axis=1, ascending=False, method="average").mean(axis=0)
    avg_ranks = avg_ranks.sort_values()
    names = list(avg_ranks.index)
    vals = avg_ranks.to_numpy(dtype=float)

    if control is None:
        control = names[0]

    se = np.sqrt(k * (k + 1) / (6.0 * n_datasets))
    z_crit = float(stats.norm.isf(alpha / (2.0 * (k - 1))))
    cd = z_crit * se

    half = (k + 1) // 2
    fig_h = max(2.6, 0.25 * max(half, 3) + 1.55)
    fig_w = 8.6 if k > 10 else 6.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0.2, k + 0.8)
    ax.set_axis_off()

    y_axis = 0.0
    step = 0.34 if k > 10 else 0.42
    max_stack = max(half, k - half)
    y_min = -0.35 - max_stack * step
    ax.set_ylim(y_min, 0.95)

    # Rank axis (1 on left = best, k on right = worst)
    ax.plot([1, k], [y_axis, y_axis], color="black", lw=1.1)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.11], color="black", lw=0.9)
        ax.text(tick, y_axis + 0.16, str(tick), ha="center", va="bottom", fontsize=8)

    # CD reference bar above axis
    cd_left = 1.0
    cd_right = min(float(k), cd_left + cd)
    y_cd = 0.58
    ax.plot([cd_left, cd_right], [y_cd, y_cd], color="black", lw=1.8)
    ax.plot([cd_left, cd_left], [y_cd - 0.08, y_cd + 0.08], color="black", lw=1.4)
    ax.plot([cd_right, cd_right], [y_cd - 0.08, y_cd + 0.08], color="black", lw=1.4)
    ax.text(
        (cd_left + cd_right) / 2.0,
        y_cd + 0.10,
        f"CD = {cd:.2f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )

    x_left_label = 0.42
    x_right_label = k + 0.58

    left_items = list(zip(names[:half], vals[:half]))
    right_items = list(zip(names[half:], vals[half:]))

    for i, (m, r) in enumerate(left_items):
        y_lbl = y_axis - 0.35 - i * step
        weight = "bold" if m == control else "normal"
        color = "#c92a2a" if m == control else "black"
        ax.plot([r, r], [y_axis, y_lbl], color=color, lw=0.8)
        ax.plot([x_left_label + 0.05, r], [y_lbl, y_lbl], color=color, lw=0.8)
        ax.text(
            x_left_label,
            y_lbl,
            f"{m} ({r:.2f})",
            ha="right",
            va="center",
            fontsize=7.5 if k > 10 else 8.5,
            fontweight=weight,
            color=color,
        )

    for i, (m, r) in enumerate(reversed(right_items)):
        y_lbl = y_axis - 0.35 - i * step
        weight = "bold" if m == control else "normal"
        color = "#c92a2a" if m == control else "black"
        ax.plot([r, r], [y_axis, y_lbl], color=color, lw=0.8)
        ax.plot([r, x_right_label - 0.05], [y_lbl, y_lbl], color=color, lw=0.8)
        ax.text(
            x_right_label,
            y_lbl,
            f"{m} ({r:.2f})",
            ha="left",
            va="center",
            fontsize=7.5 if k > 10 else 8.5,
            fontweight=weight,
            color=color,
        )

    # Thick black horizontal bar connecting methods not significantly different from control
    ctrl_rank = float(avg_ranks[control])
    equiv = vals[np.abs(vals - ctrl_rank) <= cd]
    if len(equiv) > 1:
        y_bar = y_axis - 0.14
        ax.plot([equiv.min(), equiv.max()], [y_bar, y_bar], color="black", lw=3.0)

    ax.set_title(title, pad=8, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def plot_win_tie_loss(
    pivot_acc: pd.DataFrame,
    baseline: str,
    title: str,
    out_path: Path,
    rotate_x: bool = True,
) -> None:
    """Stacked Win-Tie-Loss bar chart with sign-test nc line (FH-DES Figs. 9/10/12)."""
    nc, sign_df = _sign_test_counts(pivot_acc, baseline=baseline)
    n_datasets = len(pivot_acc)
    sign_df = sign_df.sort_values(["sign_wins", "sign_ties"], ascending=[False, False])

    labels = list(sign_df["method"])
    wins = sign_df["sign_wins"].to_numpy()
    ties = sign_df["sign_ties"].to_numpy()
    losses = sign_df["sign_losses"].to_numpy()

    x = np.arange(len(labels))
    fig_w = max(5.2, 0.42 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, 4.2))
    bar_w = 0.62 if len(labels) > 6 else 0.48

    ax.bar(x, wins, width=bar_w, color="#2b6cb0", label="Win", edgecolor="white", lw=0.4)
    ax.bar(
        x,
        ties,
        width=bar_w,
        bottom=wins,
        color="#ed8936",
        label="Tie",
        edgecolor="white",
        lw=0.4,
    )
    ax.bar(
        x,
        losses,
        width=bar_w,
        bottom=wins + ties,
        color="#2f9e44",
        label="Loss",
        edgecolor="white",
        lw=0.4,
    )

    for xi, w, t, lo in zip(x, wins, ties, losses):
        if w >= 2:
            ax.text(
                xi,
                w / 2.0,
                str(w),
                ha="center",
                va="center",
                color="white",
                fontsize=6.5,
                fontweight="bold",
            )
        if t >= 2:
            ax.text(
                xi,
                w + t / 2.0,
                str(t),
                ha="center",
                va="center",
                color="black",
                fontsize=6.0,
            )
        if lo >= 2:
            ax.text(
                xi,
                w + t + lo / 2.0,
                str(lo),
                ha="center",
                va="center",
                color="white",
                fontsize=6.5,
                fontweight="bold",
            )

    ax.axhline(nc, color="#c92a2a", linestyle="--", linewidth=1.4, label=f"$n_c$ = {nc:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=55 if rotate_x and len(labels) > 5 else 0,
        ha="right" if rotate_x and len(labels) > 5 else "center",
    )
    ax.set_ylim(0, n_datasets * 1.18)
    ax.set_ylabel("# Datasets")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper center", frameon=True, ncol=4)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    fig.savefig(out_path)
    plt.close(fig)


def plot_selected_experts_per_dataset(all_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of CBES mean selected experts per dataset (DES-ML Fig. 14 style)."""
    cbes = all_df[(all_df["status"] == "ok") & (all_df["method"] == CBES_METHOD_NAME)]
    by_ds = cbes.groupby("dataset")["mean_dynamic_pool_size"].mean().sort_values()

    x = np.arange(len(by_ds))
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(x, by_ds.values, width=0.68, color="#2b6cb0", edgecolor="white", lw=0.4)
    overall_mean = float(by_ds.mean())
    ax.axhline(
        overall_mean,
        color="#c92a2a",
        linestyle="--",
        lw=1.3,
        label=f"Mean = {overall_mean:.1f} / {CBES_POOL_SIZE}",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(by_ds.index, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean Selected Experts (out of 100)")
    ax.set_title(
        "CBES Mean Selected Experts per Dataset (DES-ML Fig. 14 style)", fontweight="bold"
    )
    ax.set_ylim(0, CBES_POOL_SIZE * 0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_accuracy_vs_inference(all_df: pd.DataFrame, out_path: Path) -> None:
    ok = all_df[all_df["status"] == "ok"]
    agg = ok.groupby("method", as_index=False).agg(
        accuracy=("accuracy", "mean"),
        inference_ms=("mean_inference_time", "mean"),
    )
    agg = agg.sort_values("accuracy", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    for r in agg.itertuples(index=False):
        is_cbes = r.method == CBES_METHOD_NAME
        ax.scatter(
            r.inference_ms,
            100.0 * r.accuracy,
            s=130 if is_cbes else 48,
            color="#c92a2a" if is_cbes else "#2b6cb0",
            marker="*" if is_cbes else "o",
            zorder=5 if is_cbes else 3,
            edgecolor="white",
            lw=0.6,
        )

    ax.set_xscale("log")
    ax.set_xlim(6e-3, 18)
    ax.set_ylim(76.6, 83.6)

    # Separate non-overlapping callout labels for the dense ~1 ms/sample cluster.
    cluster = agg[(agg["inference_ms"] >= 0.7) & (agg["inference_ms"] <= 1.5)]
    isolated = agg[(agg["inference_ms"] < 0.7) | (agg["inference_ms"] > 1.5)]

    for r in isolated.itertuples(index=False):
        is_cbes = r.method == CBES_METHOD_NAME
        if r.method == "DES-KNN":
            dx, dy, ha, va = (0, 8, "center", "bottom")
        elif r.method == "StaticSelection":
            dx, dy, ha, va = (0, -10, "center", "top")
        elif is_cbes:
            ax.annotate(
                f"{r.method} ({100.0 * r.accuracy:.2f}%)",
                xy=(r.inference_ms, 100.0 * r.accuracy),
                xytext=(0.055, 82.05),
                textcoords="data",
                ha="right",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#c92a2a",
                arrowprops={"arrowstyle": "-", "color": "#c92a2a", "lw": 0.9, "shrinkA": 3, "shrinkB": 5},
            )
            continue
        else:
            dx, dy, ha, va = (8, 5, "left", "center")
        ax.annotate(
            f"{r.method} ({100.0 * r.accuracy:.2f}%)" if is_cbes else r.method,
            (r.inference_ms, 100.0 * r.accuracy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.5 if is_cbes else 7.4,
            fontweight="bold" if is_cbes else "normal",
            color="#c92a2a" if is_cbes else "#212529",
        )

    # Place cluster labels alternating cleanly to the left (0.45 ms) and right (1.95 ms)
    # with evenly spaced y-positions in each band so zero labels collide.
    c_sorted = cluster.sort_values("accuracy", ascending=True).reset_index(drop=True)
    y_bands = [
        (76.95, 77.75, c_sorted[c_sorted["accuracy"] < 0.785]),
        (79.65, 80.75, c_sorted[(c_sorted["accuracy"] >= 0.785) & (c_sorted["accuracy"] < 0.81)]),
        (81.15, 83.40, c_sorted[c_sorted["accuracy"] >= 0.81]),
    ]
    for y_lo, y_hi, sub in y_bands:
        if sub.empty:
            continue
        ys = np.linspace(y_lo, y_hi, len(sub)) if len(sub) > 1 else [100.0 * float(sub["accuracy"].iloc[0])]
        for i, (r, y_txt) in enumerate(zip(sub.itertuples(index=False), ys)):
            # Put higher-density top band split left/right; small bands on right.
            on_left = len(sub) >= 6 and i % 2 == 0
            x_txt = 0.34 if on_left else 2.05
            ha = "right" if on_left else "left"
            ax.annotate(
                f"{r.method} ({100.0 * r.accuracy:.2f}%)",
                xy=(r.inference_ms, 100.0 * r.accuracy),
                xytext=(x_txt, y_txt),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=6.9,
                color="#212529",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#adb5bd",
                    "lw": 0.65,
                    "shrinkA": 2,
                    "shrinkB": 3,
                },
            )

    ax.set_xlabel("Mean Inference Time (ms/sample, log scale)")
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_title("Accuracy vs Inference Time Across All 33 Datasets", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    fig.savefig(out_path)
    plt.close(fig)


def plot_scalability(scal_agg: pd.DataFrame, out_path: Path) -> None:
    datasets = list(scal_agg["dataset"].unique())
    fig, axes = plt.subplots(
        len(datasets), 3, figsize=(12.2, 3.6 * len(datasets)), squeeze=False
    )
    colors = {"Oracle": "#495057", "META-DES": "#2b6cb0", CBES_METHOD_NAME: "#c92a2a"}
    markers = {"Oracle": "^", "META-DES": "s", CBES_METHOD_NAME: "o"}

    for row_i, ds in enumerate(datasets):
        sub = scal_agg[scal_agg["dataset"] == ds]

        ax = axes[row_i, 0]
        for method in ["Oracle", "META-DES", CBES_METHOD_NAME]:
            m_df = sub[sub["method"] == method].sort_values("n_samples")
            if m_df.empty:
                continue
            ax.plot(
                m_df["n_samples"],
                100.0 * m_df["accuracy_mean"],
                marker=markers[method],
                color=colors[method],
                label=method,
                lw=1.6,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Training / DSEL Samples (log)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{ds}: Accuracy vs Size", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=True)

        ax = axes[row_i, 1]
        for method in ["META-DES", CBES_METHOD_NAME]:
            m_df = sub[sub["method"] == method].sort_values("n_samples")
            ax.plot(
                m_df["n_samples"],
                m_df["inference_time_ms_mean"],
                marker=markers[method],
                color=colors[method],
                label=method,
                lw=1.6,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training / DSEL Samples (log)")
        ax.set_ylabel("Inference Time (ms/sample, log)")
        ax.set_title(f"{ds}: Inference Time vs Size", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=True)

        ax = axes[row_i, 2]
        md_df = sub[sub["method"] == "META-DES"].sort_values("n_samples")
        cb_df = sub[sub["method"] == CBES_METHOD_NAME].sort_values("n_samples")
        ax.plot(
            md_df["n_samples"],
            md_df["n_stored_units"],
            marker="s",
            color=colors["META-DES"],
            label="META-DES stored DSEL samples ($O(n)$)",
            lw=1.6,
        )
        ax.plot(
            cb_df["n_samples"],
            cb_df["expert_count"],
            marker="o",
            color=colors[CBES_METHOD_NAME],
            label="CBES total experts ($O(C\\cdot R)$)",
            lw=1.6,
        )
        ax.plot(
            cb_df["n_samples"],
            cb_df["n_stored_units"],
            marker="d",
            linestyle="--",
            color="#e8590c",
            label="CBES centroids ($O(C)$)",
            lw=1.5,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training / DSEL Samples (log)")
        ax.set_ylabel("Count (log)")
        ax.set_title(f"{ds}: Model Complexity vs Size", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_hyperparameter_sensitivity_if_present(out_path: Path) -> bool:
    if not SENSITIVITY_CACHE.exists():
        print(
            f"[skip] {out_path.name}: {SENSITIVITY_CACHE.name} not found "
            "(results.py only uses existing CSVs)."
        )
        return False
    sens_df = pd.read_csv(SENSITIVITY_CACHE)
    params = ["n_clusters", "background_weight", "competence_margin"]
    labels = {
        "n_clusters": "Number of Clusters ($C$)",
        "background_weight": "Background Weight ($w_b$)",
        "competence_margin": "Competence Margin ($\\delta$)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))
    for ax, param in zip(axes, params):
        sub = sens_df[sens_df["parameter"] == param]
        agg = sub.groupby("value")["accuracy"].agg(["mean", "std"]).reset_index()
        ax.plot(agg["value"], 100.0 * agg["mean"], marker="o", color="#2b6cb0", lw=1.8)
        n_ds = sub["dataset"].nunique()
        ax.fill_between(
            agg["value"],
            100.0 * (agg["mean"] - agg["std"] / np.sqrt(n_ds)),
            100.0 * (agg["mean"] + agg["std"] / np.sqrt(n_ds)),
            color="#2b6cb0",
            alpha=0.18,
            label="Mean $\\pm$ SE",
        )
        ax.set_xlabel(labels[param])
        ax.set_ylabel("Mean Accuracy (%)")
        ax.set_title(f"Sensitivity: {param}", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def generate_all(recompute_ablation: bool = False) -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    all_df = pd.read_csv(RESULTS_DIR / "all_DES.csv")
    datasets = sorted(all_df[all_df["status"] == "ok"]["dataset"].unique())

    print("[1/3] Building tables from existing CSVs...")
    build_setup_parameters(FINAL_DIR)
    build_datasets_table(FINAL_DIR)
    build_excluded_datasets_table(FINAL_DIR)
    _, pivot_main = build_main_accuracy_table(all_df, FINAL_DIR)
    build_secondary_metrics_table(all_df, FINAL_DIR)
    build_timing_table(all_df, FINAL_DIR)
    build_pool_size_oracle_gap_table(all_df, FINAL_DIR)
    f_stat, f_p, cd, nc, _ = build_statistical_tests_table(pivot_main, FINAL_DIR)
    print(
        f"  Friedman chi2={f_stat:.2f}, p={f_p:.2e} | "
        f"Bonferroni-Dunn CD={cd:.2f} | Sign-test nc={nc:.2f} (N={len(pivot_main)})"
    )

    abl_df = load_or_run_ablation(datasets, recompute=recompute_ablation)
    _, pivot_abl = build_ablation_accuracy_table(abl_df, FINAL_DIR)
    scal_agg = build_scalability_table_if_present(FINAL_DIR)

    print("[2/3] Generating figures...")
    plot_cd_diagram(
        pivot_main,
        control=CBES_METHOD_NAME,
        title="Bonferroni-Dunn CD Diagram — All Methods (Control: CBES)",
        out_path=FINAL_DIR / "fig_cd_all_methods.png",
    )
    plot_win_tie_loss(
        pivot_main,
        baseline=CBES_METHOD_NAME,
        title=f"Win-Tie-Loss: CBES vs DES/DCS Baselines ($n_c$ = {nc:.2f})",
        out_path=FINAL_DIR / "fig_wtl_all_methods.png",
    )

    abl_ranks = pivot_abl.rank(axis=1, ascending=False, method="average").mean(axis=0)
    abl_order = list(abl_ranks.sort_values().index)
    best_var, runnerup_var = abl_order[0], abl_order[1]
    nc_abl = len(pivot_abl) / 2.0 + 1.645 * np.sqrt(len(pivot_abl)) / 2.0

    plot_cd_diagram(
        pivot_abl,
        control=best_var,
        title=f"Bonferroni-Dunn CD Diagram — CBES Variants (Best: {best_var})",
        out_path=FINAL_DIR / "fig_cd_variants.png",
    )
    plot_win_tie_loss(
        pivot_abl,
        baseline=best_var,
        title=f"Win-Tie-Loss: {best_var} vs Other CBES Variants ($n_c$ = {nc_abl:.2f})",
        out_path=FINAL_DIR / "fig_wtl_variants_best.png",
        rotate_x=False,
    )
    plot_win_tie_loss(
        pivot_abl,
        baseline=runnerup_var,
        title=f"Win-Tie-Loss: {runnerup_var} vs Other CBES Variants ($n_c$ = {nc_abl:.2f})",
        out_path=FINAL_DIR / "fig_wtl_variants_runnerup.png",
        rotate_x=False,
    )

    plot_selected_experts_per_dataset(all_df, FINAL_DIR / "fig_selected_experts.png")
    plot_accuracy_vs_inference(all_df, FINAL_DIR / "fig_accuracy_vs_inference.png")
    if scal_agg is not None:
        plot_scalability(scal_agg, FINAL_DIR / "fig_scalability.png")
    plot_hyperparameter_sensitivity_if_present(
        FINAL_DIR / "fig_hyperparameter_sensitivity.png"
    )

    print(f"[3/3] Done! Outputs written to {FINAL_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build paper tables and figures from existing CSV results "
        "(only runs CBES ablation if ablation_CBES.csv is missing or --recompute-ablation is set)."
    )
    parser.add_argument(
        "--recompute-ablation",
        action="store_true",
        help="Re-run CBES-only ablation experiments.",
    )
    args = parser.parse_args()
    generate_all(recompute_ablation=args.recompute_ablation)


if __name__ == "__main__":
    main()
