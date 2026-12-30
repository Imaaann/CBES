from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from article.main import (
    ALL_DATASETS,
    DATA_DIR,
    OPENML_DATASETS,
    PREPROCESS_CONFIG,
    RESULTS_DIR,
    build_spec,
    download_dataset,
    load_dataset,
)
from article.preprocess import (
    CleanDatasetReport,
    PreprocessConfig,
    _build_transformer,
    _check_specification_validity,
    _clean_dataset,
)


def _format_cleaning_steps(report: CleanDatasetReport) -> str:
    parts: list[str] = []
    for step in report.reports:
        details: list[str] = []
        if step.dropped_cols:
            details.append(f"cols={sorted(step.dropped_cols)}")
        if step.dropped_rows > 0:
            details.append(f"rows=-{step.dropped_rows}")
        if details:
            parts.append(f"{step.step}({', '.join(details)})")
    return "; ".join(parts)


def summarize_dataset(
    name: str,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    config: PreprocessConfig = PREPROCESS_CONFIG,
) -> dict[str, object]:
    path = download_dataset(name, data_dir=data_dir)
    df = load_dataset(path)
    spec = build_spec(name, df)
    _check_specification_validity(df, spec)

    raw_n_classes = int(df[spec.target].dropna().nunique())
    results = _clean_dataset(df.copy(), spec, config)
    clean_report: CleanDatasetReport = results["report"]

    rows_before, cols_before = clean_report.shape_before
    rows_after, cols_after = clean_report.shape_after
    row_loss_pct = round(100.0 * (1.0 - rows_after / rows_before), 2)

    row: dict[str, object] = {
        "dataset": name,
        "source": "OpenML" if name in OPENML_DATASETS else "UCI",
        "keep": clean_report.keep,
        "evaluated": (results_dir / f"{name}_DES.csv").exists(),
        "rows_before": rows_before,
        "cols_before": cols_before,
        "rows_after": rows_after,
        "cols_after": cols_after,
        "row_loss_pct": row_loss_pct,
        "n_train": np.nan,
        "n_test": np.nan,
        "numerical_cols": len(spec.numerical_columns),
        "categorical_cols": len(spec.categorical_columns),
        "encoded_features": np.nan,
        "n_classes": raw_n_classes,
        "min_class_count_post_cap": np.nan,
        "min_train_class_count": np.nan,
        "duped_features_diff_target": clean_report.duped_rows,
        "dropped_classes": ",".join(
            str(c) for c in sorted(clean_report.dropped_classes, key=str)
        ),
        "cleaning_steps": _format_cleaning_steps(clean_report),
    }

    if results["keep"]:
        X_train, X_test, y_train, y_test = results["dataset"]
        col_transformer = _build_transformer(spec)
        col_transformer.fit(X_train)
        encoder = results["encoder"]
        y_all = np.concatenate([y_train, y_test])

        row["n_train"] = len(y_train)
        row["n_test"] = len(y_test)
        row["encoded_features"] = len(col_transformer.get_feature_names_out())
        row["n_classes"] = len(encoder.classes_)
        row["min_class_count_post_cap"] = int(np.bincount(y_all).min())
        row["min_train_class_count"] = int(np.bincount(y_train).min())

    for step in clean_report.reports:
        if step.dropped_cols:
            row[f"{step.step}_dropped_cols"] = ",".join(sorted(step.dropped_cols))
        if step.dropped_rows > 0:
            row[f"{step.step}_dropped_rows"] = step.dropped_rows

    return row


def build_report(
    datasets: tuple[str, ...] = ALL_DATASETS,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    config: PreprocessConfig = PREPROCESS_CONFIG,
) -> pd.DataFrame:
    rows = [
        summarize_dataset(name, data_dir=data_dir, results_dir=results_dir, config=config)
        for name in datasets
    ]
    return pd.DataFrame(rows)


def main(
    datasets: tuple[str, ...] = ALL_DATASETS,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    output_path: Path | None = None,
) -> Path:
    df = build_report(datasets=datasets, data_dir=data_dir, results_dir=results_dir)
    out = output_path or (results_dir / "dataset_preprocess_report.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} dataset rows -> {out}")
    return out


if __name__ == "__main__":
    main()
