"""Tests for loading, validation and metrics.

The core fixture is 2 participants x 4 jokes with answers worked out by hand:

    joke  prompt cluster  surprise | P1: funny heard sense bland | P2: funny heard sense bland
    A01   A      A-c0     1.0      |     1     T     T     T     |     2     T     T     T
    A02   A      A-c0     2.0      |     2     T     T     F     |     3     F     T     T
    B01   B      B-c0     3.0      |     4     F     T     F     |     5     F     T     F
    B02   B      B-c1     4.0      |     3     F     F     F     |     4     F     T     T
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import metrics as m
from src.load import DataValidationError, load_data, prepare

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _jokes_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "joke_id": ["A01", "A02", "B01", "B02"],
            "prompt": ["A", "A", "B", "B"],
            "prompt_label": ["Prompt A", "Prompt A", "Prompt B", "Prompt B"],
            "joke_text": ["joke a1", "joke a2", "joke b1", "joke b2"],
            "joke_cluster": ["A-c0", "A-c0", "B-c0", "B-c1"],
            "surprise_score": ["1.0", "2.0", "3.0", "4.0"],
            "simulated": ["True"] * 4,
        }
    )


def _ratings_raw() -> pd.DataFrame:
    rows = [
        # participant, joke, prompt, funny, heard, sense, bland  (mixed boolean spellings on purpose)
        ("P1", "A01", "A", "1", "True", "True", "True"),
        ("P1", "A02", "A", "2", "yes", "yes", "no"),
        ("P1", "B01", "B", "4", "0", "1", "False"),
        ("P1", "B02", "B", "3", "False", "False", "False"),
        ("P2", "A01", "A", "2", "TRUE", "true", "1"),
        ("P2", "A02", "A", "3", "no", "True", "True"),
        ("P2", "B01", "B", "5", "False", "True", "False"),
        ("P2", "B02", "B", "4", "False", "True", "yes"),
    ]
    df = pd.DataFrame(
        rows, columns=["participant_id", "joke_id", "prompt", "funny_1to5", "heard_before", "makes_sense", "bland"]
    )
    df["simulated"] = "True"
    return df


@pytest.fixture
def data():
    return prepare(_jokes_raw(), _ratings_raw())


@pytest.fixture
def ratings(data):
    return data[1]


# --------------------------------------------------------------------------- loading + validation


def test_booleans_parse_from_mixed_spellings(ratings):
    assert ratings["heard_before"].tolist() == [True, True, False, False, True, False, False, False]
    assert ratings["bland"].dtype == bool


def test_merge_adds_surprise_and_cluster(ratings):
    row = ratings[(ratings["participant_id"] == "P1") & (ratings["joke_id"] == "B02")].iloc[0]
    assert row["surprise_score"] == 4.0
    assert row["joke_cluster"] == "B-c1"


def test_rejects_funny_score_of_6():
    raw = _ratings_raw()
    raw.loc[3, "funny_1to5"] = "6"
    with pytest.raises(DataValidationError) as exc:
        prepare(_jokes_raw(), raw)
    issue = exc.value.issues[0]
    assert issue.file == "ratings.csv"
    assert issue.column == "funny_1to5"
    assert issue.rows == [5]  # data row 3 is CSV line 5
    assert issue.values == ["6"]


def test_rejects_unknown_joke_id():
    raw = _ratings_raw()
    raw.loc[0, "joke_id"] = "Z99"
    with pytest.raises(DataValidationError) as exc:
        prepare(_jokes_raw(), raw)
    issues = [i for i in exc.value.issues if i.column == "joke_id"]
    assert len(issues) == 1
    assert issues[0].values == ["Z99"]
    assert "Z99" in str(exc.value)


@pytest.mark.parametrize(
    "column, bad_value",
    [("prompt", "E"), ("heard_before", "maybe"), ("funny_1to5", "2.5"), ("funny_1to5", "")],
)
def test_rejects_other_bad_values(column, bad_value):
    raw = _ratings_raw()
    raw.loc[1, column] = bad_value
    with pytest.raises(DataValidationError) as exc:
        prepare(_jokes_raw(), raw)
    assert any(i.column == column for i in exc.value.issues)


def test_rejects_missing_column():
    with pytest.raises(DataValidationError) as exc:
        prepare(_jokes_raw().drop(columns="surprise_score"), _ratings_raw())
    assert exc.value.issues[0].column == "surprise_score"


def test_missing_files_raise_validation_error(tmp_path):
    with pytest.raises(DataValidationError) as exc:
        load_data(tmp_path)
    assert {i.file for i in exc.value.issues} == {"jokes.csv", "ratings.csv"}


# --------------------------------------------------------------------------- 1. prompt_summary


def test_prompt_summary_means_and_percentages(ratings):
    s = m.prompt_summary(ratings).set_index("prompt")
    assert list(s.index) == ["A", "B"]

    assert s.loc["A", "mean_funny"] == pytest.approx(2.0)
    assert s.loc["B", "mean_funny"] == pytest.approx(4.0)
    assert s.loc["A", "pct_bland"] == pytest.approx(75.0)
    assert s.loc["B", "pct_bland"] == pytest.approx(25.0)
    assert s.loc["A", "pct_heard_before"] == pytest.approx(75.0)
    assert s.loc["B", "pct_heard_before"] == pytest.approx(0.0)
    assert s.loc["A", "pct_makes_sense"] == pytest.approx(100.0)
    assert s.loc["B", "pct_makes_sense"] == pytest.approx(75.0)
    assert s.loc["A", "mean_surprise"] == pytest.approx(1.5)
    assert s.loc["B", "mean_surprise"] == pytest.approx(3.5)
    assert s.loc["A", "unique_jokes"] == 1 and s.loc["A", "n_jokes"] == 2
    assert s.loc["B", "unique_jokes"] == 2 and s.loc["B", "n_jokes"] == 2


def test_prompt_summary_confidence_interval(ratings):
    s = m.prompt_summary(ratings).set_index("prompt")
    # Prompt A scores 1, 2, 2, 3: sd = sqrt(2/3), n = 4
    half = stats.t.ppf(0.975, 3) * np.sqrt(2 / 3) / 2
    assert s.loc["A", "ci_low"] == pytest.approx(2.0 - half)
    assert s.loc["A", "ci_high"] == pytest.approx(2.0 + half)


# --------------------------------------------------------------------------- 2 + 3. joke_summary, funny_zone


def test_joke_summary(ratings):
    j = m.joke_summary(ratings).set_index("joke_id")
    assert j.loc["A02", "mean_funny"] == pytest.approx(2.5)
    assert j.loc["B02", "pct_makes_sense"] == pytest.approx(50.0)
    assert j.loc["A02", "pct_heard_before"] == pytest.approx(50.0)
    assert j.loc["B01", "surprise_score"] == 3.0


def test_funny_zone_flags_expected_jokes(ratings):
    fz = m.funny_zone(m.joke_summary(ratings))
    # Median surprise is 2.5, so B01 and B02 are surprising; B02 makes sense to only 50%.
    assert fz.surprise_cutoff == pytest.approx(2.5)
    assert fz.jokes.loc[fz.jokes["in_zone"], "joke_id"].tolist() == ["B01"]
    assert fz.n_in_zone == 1

    by = fz.by_prompt.set_index("prompt")
    assert by.loc["A", "n_in_zone"] == 0 and by.loc["A", "share_in_zone"] == 0
    assert by.loc["B", "n_in_zone"] == 1 and by.loc["B", "share_in_zone"] == pytest.approx(50.0)


def test_funny_zone_fixed_cutoff(ratings):
    fz = m.funny_zone(m.joke_summary(ratings), surprise_cutoff=1.5)
    assert sorted(fz.jokes.loc[fz.jokes["in_zone"], "joke_id"]) == ["A02", "B01"]


# --------------------------------------------------------------------------- 4. theory_test


def test_theory_test_recovers_inverted_u():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(8):
        for j in range(30):
            s = 1 + j * 0.2
            sense, heard = j % 3 != 0, j % 4 == 0
            funny = 3 - 0.5 * (s - 4) ** 2 + 0.8 * sense - 0.4 * heard + rng.normal(0, 0.3)
            rows.append((f"P{p}", s, funny, sense, heard))
    df = pd.DataFrame(rows, columns=["participant_id", "surprise_score", "funny_1to5", "makes_sense", "heard_before"])
    t = m.theory_test(df)
    assert t.ok
    assert t.quad_coef == pytest.approx(-0.5, abs=0.05)
    assert t.quad_p < 0.001
    assert t.peak_surprise == pytest.approx(4.0, abs=0.2)
    assert t.peak_in_range
    assert set(t.coefficients["term"]) == {"Intercept", "Surprise", "Surprise²", "Makes sense", "Heard before"}
    assert 0 < t.r2 <= 1


def test_theory_test_needs_two_participants(ratings):
    t = m.theory_test(ratings[ratings["participant_id"] == "P1"])
    assert not t.ok


# --------------------------------------------------------------------------- 5. prompt_comparison


def test_prompt_comparison(ratings):
    pc = m.prompt_comparison(ratings)
    assert pc.kruskal_df == 1
    assert 0 <= pc.kruskal_p <= 1
    assert len(pc.pairwise) == 1
    row = pc.pairwise.iloc[0]
    assert (row["prompt_a"], row["prompt_b"]) == ("A", "B")
    assert row["p_holm"] >= row["p_raw"]
    assert pc.bland_table.loc["A", "bland"] == 3 and pc.bland_table.loc["B", "bland"] == 1


def test_holm_correction_with_several_prompts():
    jokes, ratings = load_data(DATA_DIR)
    pc = m.prompt_comparison(ratings)
    assert len(pc.pairwise) == 6
    assert (pc.pairwise["p_holm"] >= pc.pairwise["p_raw"] - 1e-12).all()


# --------------------------------------------------------------------------- 6. rater_agreement


def test_icc2k_matches_shrout_fleiss_example():
    # Shrout & Fleiss (1979), Table 2: 6 targets x 4 judges, ICC(2,k) = 0.62
    x = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])
    assert m.icc2k(x) == pytest.approx(0.620, abs=0.001)


def test_rater_agreement_runs(ratings):
    ra = m.rater_agreement(ratings)
    assert ra.ok and ra.n_raters == 2 and ra.n_targets == 4


# --------------------------------------------------------------------------- simulated never escapes


def _all_frames(jokes, ratings):
    js = m.joke_summary(ratings)
    fz = m.funny_zone(js)
    pc = m.prompt_comparison(ratings)
    return {
        "jokes": jokes,
        "ratings": ratings,
        "prompt_summary": m.prompt_summary(ratings),
        "joke_summary": js,
        "funny_zone.jokes": fz.jokes,
        "funny_zone.by_prompt": fz.by_prompt,
        "theory_test.coefficients": m.theory_test(ratings).coefficients,
        "prompt_comparison.pairwise": pc.pairwise,
        "prompt_comparison.bland_table": pc.bland_table,
        "rater_prompt_matrix": m.rater_prompt_matrix(ratings),
    }


@pytest.mark.parametrize("source", ["fixture", "real data"])
def test_simulated_column_never_reaches_output(source, data):
    jokes, ratings = data if source == "fixture" else load_data(DATA_DIR)
    for name, frame in _all_frames(jokes, ratings).items():
        cols = [str(c).lower() for c in frame.columns] + [str(frame.index.name).lower()]
        assert "simulated" not in cols, f"'simulated' leaked into {name}"


def test_real_data_shape():
    jokes, ratings = load_data(DATA_DIR)
    assert ratings["joke_id"].isin(jokes["joke_id"]).all()
    assert ratings["funny_1to5"].between(1, 5).all()
