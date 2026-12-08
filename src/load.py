"""Read and validate the study CSVs.

`load_data(data_dir)` returns `(jokes_df, ratings_df)` ready for analysis, or
raises `DataValidationError` listing every problem found (file, column and the
offending rows), so the app can show a clear message instead of a traceback.

The internal `simulated` flag is dropped here and never leaves this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

VALID_PROMPTS = ("A", "B", "C", "D")
INTERNAL_COLUMNS = ("simulated",)

JOKE_COLUMNS = (
    "joke_id",
    "prompt",
    "prompt_label",
    "joke_text",
    "joke_cluster",
    "surprise_score",
)
RATING_COLUMNS = (
    "participant_id",
    "joke_id",
    "prompt",
    "funny_1to5",
    "heard_before",
    "makes_sense",
    "bland",
)
BOOL_COLUMNS = ("heard_before", "makes_sense", "bland")

_TRUE = {"true", "yes", "1", "1.0"}
_FALSE = {"false", "no", "0", "0.0"}
_MAX_ROWS_SHOWN = 8


@dataclass
class Issue:
    file: str
    column: str | None
    message: str
    rows: list[int] = field(default_factory=list)  # CSV line numbers (header = line 1)
    values: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        where = f"{self.file}"
        if self.column:
            where += f", column '{self.column}'"
        text = f"{where}: {self.message}"
        if self.rows:
            shown = [
                f"line {r} ({v!r})" if v != "" else f"line {r} (empty)"
                for r, v in zip(self.rows[:_MAX_ROWS_SHOWN], self.values[:_MAX_ROWS_SHOWN])
            ]
            more = len(self.rows) - _MAX_ROWS_SHOWN
            text += " — " + ", ".join(shown) + (f", and {more} more" if more > 0 else "")
        return text


class DataValidationError(Exception):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("\n".join(str(i) for i in issues))


# --------------------------------------------------------------------------- helpers


def _line_numbers(mask: pd.Series) -> list[int]:
    # DataFrame index is 0-based and the header is line 1, so data row i is line i + 2.
    return [int(i) + 2 for i in mask[mask].index]


def _bad(df: pd.DataFrame, mask: pd.Series, col: str) -> tuple[list[int], list[str]]:
    return _line_numbers(mask), [str(v) for v in df.loc[mask, col]]


def _parse_bool(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (parsed bools, mask of values that could not be parsed)."""
    s = series.astype(str).str.strip().str.lower()
    parsed = pd.Series(pd.NA, index=series.index, dtype="boolean")
    parsed[s.isin(_TRUE)] = True
    parsed[s.isin(_FALSE)] = False
    return parsed, parsed.isna()


def _read_csv(path: Path, name: str, issues: list[Issue]) -> pd.DataFrame | None:
    if not path.exists():
        issues.append(Issue(name, None, f"file not found at {path}"))
        return None
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True)
    except Exception as exc:  # malformed CSV, encoding problems, empty file...
        issues.append(Issue(name, None, f"could not be read as CSV ({exc})"))
        return None
    df.columns = [c.strip() for c in df.columns]
    return df


def _check_columns(df: pd.DataFrame, required: tuple[str, ...], name: str, issues: list[Issue]) -> bool:
    missing = [c for c in required if c not in df.columns]
    for col in missing:
        issues.append(Issue(name, col, "required column is missing"))
    if not missing and df.empty:
        issues.append(Issue(name, None, "has a header but no data rows"))
        return False
    return not missing


# --------------------------------------------------------------------------- validation


def _clean_jokes(raw: pd.DataFrame, issues: list[Issue], name: str = "jokes.csv") -> pd.DataFrame:
    df = raw.drop(columns=[c for c in INTERNAL_COLUMNS if c in raw.columns]).copy()
    for col in ("joke_id", "prompt", "joke_cluster", "prompt_label", "joke_text"):
        df[col] = df[col].astype(str).str.strip()
    df["prompt"] = df["prompt"].str.upper()

    empty = df["joke_id"] == ""
    if empty.any():
        issues.append(Issue(name, "joke_id", "joke_id is empty", *_bad(df, empty, "joke_id")))

    dup = df["joke_id"].duplicated(keep=False) & ~empty
    if dup.any():
        issues.append(Issue(name, "joke_id", "joke_id appears more than once", *_bad(df, dup, "joke_id")))

    bad_prompt = ~df["prompt"].isin(VALID_PROMPTS)
    if bad_prompt.any():
        issues.append(
            Issue(name, "prompt", f"prompt must be one of {', '.join(VALID_PROMPTS)}", *_bad(df, bad_prompt, "prompt"))
        )

    empty_cluster = df["joke_cluster"] == ""
    if empty_cluster.any():
        issues.append(
            Issue(name, "joke_cluster", "joke_cluster is empty", *_bad(df, empty_cluster, "joke_cluster"))
        )

    surprise = pd.to_numeric(df["surprise_score"], errors="coerce")
    bad_surprise = surprise.isna()
    if bad_surprise.any():
        issues.append(
            Issue(name, "surprise_score", "surprise_score must be a number", *_bad(df, bad_surprise, "surprise_score"))
        )
    df["surprise_score"] = surprise.astype(float)
    return df


def _clean_ratings(
    raw: pd.DataFrame, jokes: pd.DataFrame, issues: list[Issue], name: str = "ratings.csv"
) -> pd.DataFrame:
    df = raw.drop(columns=[c for c in INTERNAL_COLUMNS if c in raw.columns]).copy()
    for col in ("participant_id", "joke_id", "prompt"):
        df[col] = df[col].astype(str).str.strip()
    df["prompt"] = df["prompt"].str.upper()

    empty_pid = df["participant_id"] == ""
    if empty_pid.any():
        issues.append(
            Issue(name, "participant_id", "participant_id is empty", *_bad(df, empty_pid, "participant_id"))
        )

    bad_prompt = ~df["prompt"].isin(VALID_PROMPTS)
    if bad_prompt.any():
        issues.append(
            Issue(name, "prompt", f"prompt must be one of {', '.join(VALID_PROMPTS)}", *_bad(df, bad_prompt, "prompt"))
        )

    funny = pd.to_numeric(df["funny_1to5"], errors="coerce")
    bad_funny = funny.isna() | ~funny.isin([1, 2, 3, 4, 5])
    if bad_funny.any():
        issues.append(
            Issue(name, "funny_1to5", "funny_1to5 must be a whole number from 1 to 5", *_bad(df, bad_funny, "funny_1to5"))
        )
    df["funny_1to5"] = funny

    for col in BOOL_COLUMNS:
        parsed, bad = _parse_bool(df[col])
        if bad.any():
            issues.append(
                Issue(name, col, "must be True/False, yes/no or 1/0", *_bad(df, bad, col))
            )
        df[col] = parsed

    known = set(jokes["joke_id"])
    unknown = ~df["joke_id"].isin(known)
    if unknown.any():
        issues.append(
            Issue(name, "joke_id", "joke_id does not exist in jokes.csv", *_bad(df, unknown, "joke_id"))
        )
    else:
        # Every rating's prompt must match the prompt of the joke it rates.
        joke_prompt = df["joke_id"].map(jokes.drop_duplicates("joke_id").set_index("joke_id")["prompt"])
        mismatch = (joke_prompt != df["prompt"]) & ~bad_prompt
        if mismatch.any():
            issues.append(
                Issue(
                    name,
                    "prompt",
                    "prompt does not match the joke's prompt in jokes.csv",
                    *_bad(df, mismatch, "prompt"),
                )
            )

    dup = df.duplicated(["participant_id", "joke_id"], keep=False)
    if dup.any():
        pairs = (df.loc[dup, "participant_id"] + "/" + df.loc[dup, "joke_id"]).tolist()
        issues.append(
            Issue(name, "participant_id, joke_id", "the same participant rated the same joke twice", _line_numbers(dup), pairs)
        )
    return df


def prepare(jokes_raw: pd.DataFrame, ratings_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate raw (string) frames and return analysis-ready (jokes, ratings).

    Raises DataValidationError listing every problem found.
    """
    issues: list[Issue] = []
    jokes_ok = _check_columns(jokes_raw, JOKE_COLUMNS, "jokes.csv", issues)
    ratings_ok = _check_columns(ratings_raw, RATING_COLUMNS, "ratings.csv", issues)
    if not (jokes_ok and ratings_ok):
        raise DataValidationError(issues)

    jokes = _clean_jokes(jokes_raw, issues)
    ratings = _clean_ratings(ratings_raw, jokes, issues)
    if issues:
        raise DataValidationError(issues)

    ratings["funny_1to5"] = ratings["funny_1to5"].astype(int)
    for col in BOOL_COLUMNS:
        ratings[col] = ratings[col].astype(bool)

    joke_info = jokes[["joke_id", "joke_cluster", "surprise_score", "joke_text", "prompt_label"]]
    ratings = ratings.merge(joke_info, on="joke_id", how="left", validate="many_to_one")

    jokes = jokes.sort_values(["prompt", "joke_id"]).reset_index(drop=True)
    ratings = ratings.sort_values(["participant_id", "prompt", "joke_id"]).reset_index(drop=True)
    return jokes, ratings


def load_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read `jokes.csv` and `ratings.csv` from `data_dir`, validate and merge them."""
    data_dir = Path(data_dir)
    issues: list[Issue] = []
    jokes_raw = _read_csv(data_dir / "jokes.csv", "jokes.csv", issues)
    ratings_raw = _read_csv(data_dir / "ratings.csv", "ratings.csv", issues)
    if issues:
        raise DataValidationError(issues)
    return prepare(jokes_raw, ratings_raw)
