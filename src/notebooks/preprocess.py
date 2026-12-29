import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


@dataclass
class DatasetSpec:
    name: str
    id_columns: list[str]
    numerical_columns: list[str]
    categorical_columns: list[str]
    ordinal_columns: dict[str, list[str]]
    target: str

    def get_columns(self):
        return (
            [self.target]
            + self.id_columns
            + self.categorical_columns
            + self.numerical_columns
            + list(self.ordinal_columns.keys())
        )

    def update_cols(self, new_cols: set[str]):
        self.id_columns = [c for c in self.id_columns if c in new_cols]
        self.numerical_columns = [c for c in self.numerical_columns if c in new_cols]
        self.categorical_columns = [
            c for c in self.categorical_columns if c in new_cols
        ]
        self.ordinal_columns = {
            key: value for key, value in self.ordinal_columns.items() if key in new_cols
        }


@dataclass(frozen=True)
class PreprocessConfig:
    max_missing_column_fraction: float
    min_class_count: int
    max_categories: int
    max_rows: int
    min_rows: int
    row_loss_threshold: float
    test_size: float
    random_state: int


class PreprocessReport:
    dataset: str
    step: str
    shape_before: tuple[int, int]
    shape_after: tuple[int, int]
    dropped_cols: set[str]
    dropped_rows: int

    def __init__(self, name: str, step: str, initial_shape: tuple[int, int]) -> None:
        self.dataset = name
        self.step = step
        self.shape_before = initial_shape
        self.shape_after = (-1, -1)
        self.dropped_cols = set()
        self.dropped_rows = -1

    def register_change(
        self, new_shape: tuple[int, int], dropped_cols: set[str] | None = None
    ):
        if dropped_cols:
            self.dropped_cols = dropped_cols

        self.shape_after = new_shape
        new_rows, _ = new_shape
        old_rows, _ = self.shape_before
        self.dropped_rows = old_rows - new_rows


@dataclass
class CleanDatasetReport:
    dataset: str
    shape_before: tuple[int, int]
    shape_after: tuple[int, int]
    duped_rows: int
    dropped_classes: set[Any]
    reports: list[PreprocessReport]
    keep: bool


@dataclass
class DatasetPreprocessReport:
    X_train: npt.NDArray[np.float64]
    X_test: npt.NDArray[np.float64]
    y_train: npt.NDArray[np.int64]
    y_test: npt.NDArray[np.int64]

    cleaning_report: CleanDatasetReport
    output_columns: npt.NDArray[np.str_]
    label: LabelEncoder
    col_transformer: ColumnTransformer


class PreprocessError(ValueError):
    """Errors that may happen in the preprocess algorithm"""


def pre_process_dataset(
    df: pd.DataFrame, specification: DatasetSpec, config: PreprocessConfig
):
    _check_specification_validity(df, specification)
    data = df.copy()
    specification = copy.deepcopy(specification)
    results = _clean_dataset(data, specification, config)

    if not results["keep"]:
        report = results["report"]
        raise PreprocessError(
            f"Dataset has been skipped {specification.name}, report: {report}"
        )

    X_train, X_test, y_train, y_test = results["dataset"]
    col_transformer = _build_transformer(specification)
    X_train = np.asarray(col_transformer.fit_transform(X_train))
    X_test = np.asarray(col_transformer.transform(X_test))

    output_columns = col_transformer.get_feature_names_out()

    result = DatasetPreprocessReport(
        X_train,
        X_test,
        y_train,
        y_test,
        results["report"],
        output_columns,
        results["encoder"],
        col_transformer,
    )

    return result


def _build_transformer(specification: DatasetSpec):
    transformers = []

    if specification.numerical_columns:
        transformers.append(("num", StandardScaler(), specification.numerical_columns))

    if specification.categorical_columns:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                specification.categorical_columns,
            )
        )

    if specification.ordinal_columns:
        ordinal_cols = list(specification.ordinal_columns.keys())
        ordinal_categories = [specification.ordinal_columns[c] for c in ordinal_cols]
        transformers.append(
            (
                "ord",
                Pipeline(
                    [
                        (
                            "encode",
                            OrdinalEncoder(
                                categories=ordinal_categories,
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                ordinal_cols,
            )
        )

    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
        sparse_threshold=0,
    )


def _clean_dataset(
    data: pd.DataFrame, specification: DatasetSpec, config: PreprocessConfig
):
    reports: list[PreprocessReport] = []

    # Step 1: Dropping ID Columns
    report = PreprocessReport(specification.name, "DROP_IDS", data.shape)
    data = data.drop(columns=specification.id_columns)
    report.register_change(data.shape, set(specification.id_columns))
    reports.append(report)

    # Step 2: Remove rows with missing target
    report = PreprocessReport(specification.name, "DROP_TARGET_NAN", data.shape)
    data = data.dropna(subset=[specification.target])
    report.register_change(data.shape)
    reports.append(report)

    # Step 3:  Remove columns with missing > fraction
    report = PreprocessReport(specification.name, "REMOVE_NAN_COLS", data.shape)
    nan_ratios = data.isna().mean()
    nan_columns = nan_ratios[
        nan_ratios >= config.max_missing_column_fraction
    ].index.to_list()
    data = data.drop(columns=nan_columns)
    report.register_change(data.shape, set(nan_columns))
    reports.append(report)

    # Step 4: Remove rows with any missing values
    report = PreprocessReport(specification.name, "REMOVE_NAN_ROWS", data.shape)
    data = data.dropna()
    report.register_change(data.shape)
    reports.append(report)

    # Step 5: Remove constant columns
    report = PreprocessReport(specification.name, "DROP_CONST_COLS", data.shape)
    nun = data.drop(columns=specification.target).nunique()
    low_variance_cols = nun[nun <= 1].index.to_list()
    data = data.drop(columns=low_variance_cols)
    report.register_change(data.shape, set(low_variance_cols))
    reports.append(report)

    # Step 5.5: Update the specification for the dataset after columns update
    specification.update_cols(set(data.columns))

    # Step 6: Drop categorical columns with too many classes
    report = PreprocessReport(specification.name, "DROP_MANY_CAT", data.shape)
    many_cats_cols = set()
    for cat_col in specification.categorical_columns:
        uniques = data[cat_col].unique()

        if len(uniques) > config.max_categories:
            many_cats_cols.add(cat_col)

    data = data.drop(columns=many_cats_cols)
    report.register_change(data.shape, set(many_cats_cols))
    reports.append(report)

    # Step 6.5: Update the specification again
    specification.update_cols(set(data.columns))

    # Step 7: Drop duplicate rows
    report = PreprocessReport(specification.name, "REMOVE_DUPLICATES", data.shape)
    data = data.drop_duplicates()
    report.register_change(data.shape)
    reports.append(report)

    # Step 8: Log duplicates except target
    identical_except_target = int(
        data.drop(columns=specification.target).duplicated().sum()
    )

    # Step 9: Drop classes with less than N samples
    report = PreprocessReport(specification.name, "REMOVE_LOW_CLASSES", data.shape)
    class_counts = data[specification.target].value_counts()
    dropped_classes = set(class_counts[class_counts < config.min_class_count].index)
    data = data[data[specification.target].map(class_counts) >= config.min_class_count]
    report.register_change(data.shape)
    reports.append(report)

    # Step 10: Check if the dataset is above the threshold and finalize
    rows, cols = data.shape

    row_loss = 1 - rows / reports[0].shape_before[0]
    keep = all(
        (
            rows >= config.min_rows,
            data[specification.target].nunique() >= 2,
            row_loss < config.row_loss_threshold,
            cols > 0,
        )
    )

    final = CleanDatasetReport(
        dataset=specification.name,
        shape_before=reports[0].shape_before,
        shape_after=(rows, cols),
        duped_rows=identical_except_target,
        dropped_classes=dropped_classes,
        reports=reports,
        keep=keep,
    )

    if keep:
        if rows > config.max_rows:
            data, _ = train_test_split(
                data,
                train_size=config.max_rows,
                stratify=data[specification.target],
                random_state=config.random_state,
            )

        X = data.drop(columns=specification.target)
        y = data[specification.target]

        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=y,
        )

        return {
            "keep": keep,
            "report": final,
            "dataset": (X_train, X_test, y_train, y_test),
            "encoder": label_encoder,
        }

    return {"keep": keep, "report": final, "dataset": None}


def _check_specification_validity(df: pd.DataFrame, specification: DatasetSpec):
    all_columns = specification.get_columns()
    errors: list[str] = []

    if not len(all_columns) == len(set(all_columns)):
        errors.append("Columns are overlapping between themselves")

    if not set(all_columns).issubset(df.columns):
        errors.append(
            f"non-existent specified columns: {set(all_columns) - set(df.columns)}"
        )

    for ordinal, values in specification.ordinal_columns.items():
        if ordinal not in df.columns:
            continue

        data_values = df[ordinal].unique()
        data_values = data_values[~pd.isna(data_values)]

        offending = set(data_values) - set(values)
        if offending:
            errors.append(
                f"Data contains values missing from the declared order in {ordinal}: {offending}"
            )

    if len(errors) >= 1:
        error_string = "\n".join(errors)
        raise PreprocessError(
            f"In dataset {specification.name}, {len(errors)} Errors Reported: \n\n{error_string}"
        )
