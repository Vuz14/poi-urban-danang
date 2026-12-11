from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class SchemaIssue:
    severity: str
    field: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    name: str
    row_count: int
    issues: tuple[SchemaIssue, ...]

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


CANONICAL_POI_COLUMNS = {
    "RestaurantID",
    "Global_ID",
    "District",
    "Category",
    "Lat",
    "Lon",
    "LLM_Input_Text",
    "Image_URL",
    "Source",
}

REQUIRED_POI_COLUMNS = {"Lat", "Lon"}
REQUIRED_VOID_COLUMNS = {"Global_ID", "Lat", "Lon"}


def _missing_columns(columns: Iterable[str], required: set[str]) -> list[str]:
    available = set(columns)
    return sorted(required - available)


def validate_poi_frame(df: pd.DataFrame, name: str = "poi") -> ValidationReport:
    issues: list[SchemaIssue] = []
    for column in _missing_columns(df.columns, REQUIRED_POI_COLUMNS):
        issues.append(SchemaIssue("error", column, "required coordinate column is missing"))
    for column in ("Lat", "Lon"):
        if column in df.columns:
            numeric = pd.to_numeric(df[column], errors="coerce")
            missing = int(numeric.isna().sum())
            if missing:
                issues.append(SchemaIssue("error", column, f"{missing} rows have non-numeric coordinates"))
    if "Global_ID" in df.columns:
        duplicates = int(df["Global_ID"].duplicated().sum())
        if duplicates:
            issues.append(SchemaIssue("warning", "Global_ID", f"{duplicates} duplicate IDs"))
    if "Category" not in df.columns:
        issues.append(SchemaIssue("warning", "Category", "missing; loader will fill Unknown"))
    return ValidationReport(name=name, row_count=len(df), issues=tuple(issues))


def validate_void_frame(df: pd.DataFrame, name: str = "void") -> ValidationReport:
    issues: list[SchemaIssue] = []
    for column in _missing_columns(df.columns, REQUIRED_VOID_COLUMNS):
        issues.append(SchemaIssue("error", column, "required void column is missing"))
    return ValidationReport(name=name, row_count=len(df), issues=tuple(issues))


def report_to_dict(report: ValidationReport) -> dict:
    return {
        "name": report.name,
        "row_count": report.row_count,
        "is_valid": report.is_valid,
        "issues": [issue.__dict__ for issue in report.issues],
    }

