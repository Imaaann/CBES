import collections
from dataclasses import dataclass

import pandas as pd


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


@dataclass(frozen=True)
class PreprocessConfig:
    max_missing_column_fraction: float
    min_class_count: int
    max_categories: int
    max_rows: int
    max_row_loss_fraction: float
    test_size: float
    random_state: int


class PreprocessReport:
    dataset: str
    step: str | list[str]
    shape_before: tuple[int, int]
    shape_after: tuple[int, int]
    dropped_cols: set[str]
    dropped_rows: int

    def __init__(
        self, name: str, step: str | list[str], initial_shape: tuple[int, int]
    ) -> None:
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


class PreprocessError(ValueError):
    """Errors that may happen in the preprocess algorithm"""


def pre_process_dataset(
    df: pd.DataFrame, specification: DatasetSpec, config: PreprocessConfig
):
    _check_specification_validity(df, specification)
    data = df.copy()

    pass


def _clean_dataset(
    data: pd.DataFrame, specification: DatasetSpec, config: PreprocessConfig
):
    reports: list[PreprocessReport] = []

    # Step 1: Dropping ID Columns
    report = PreprocessReport(specification.name, "DROP_IDS", data.shape)
    data = data.drop(columns=specification.id_columns)
    report.register_change(data.shape, set(specification.id_columns))

    pass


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
