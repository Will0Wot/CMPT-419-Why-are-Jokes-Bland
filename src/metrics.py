"""All calculations for the dashboard. Pure functions: DataFrames in, results out.

Every function takes the merged ratings frame produced by `load.load_data`
(one row per participant per joke) or the per-joke frame from `joke_summary`.
Percentages are on a 0-100 scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROMPT_ORDER = ["A", "B", "C", "D"]
SENSE_THRESHOLD = 70.0  # % of raters who said the punchline makes sense


def ordered_prompts(prompts) -> list[str]:
    present = set(prompts)
    known = [p for p in PROMPT_ORDER if p in present]
    return known + sorted(present - set(known))


def _pct(series: pd.Series) -> float:
    return float(series.astype(float).mean() * 100) if len(series) else float("nan")


# --------------------------------------------------------------------------- 1. per prompt


def t_interval(values, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean and two-sided t confidence interval. CI is NaN with fewer than 2 values."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(x.mean())
    if n < 2:
        return mean, float("nan"), float("nan")
    se = x.std(ddof=1) / np.sqrt(n)
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * se)
    return mean, mean - half, mean + half


def prompt_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per prompt: mean funniness with 95% t-interval, rater percentages, surprise, variety."""
    rows = []
    for prompt in ordered_prompts(df["prompt"].unique()):
        g = df[df["prompt"] == prompt]
        mean, lo, hi = t_interval(g["funny_1to5"])
        jokes = g.drop_duplicates("joke_id")
        rows.append(
            {
                "prompt": prompt,
                "prompt_label": jokes["prompt_label"].iloc[0] if "prompt_label" in jokes else prompt,
                "n_ratings": len(g),
                "mean_funny": mean,
                "ci_low": lo,
                "ci_high": hi,
                "pct_bland": _pct(g["bland"]),
                "pct_heard_before": _pct(g["heard_before"]),
                "pct_makes_sense": _pct(g["makes_sense"]),
                "mean_surprise": float(jokes["surprise_score"].mean()),  # each joke counted once
                "n_jokes": int(jokes["joke_id"].nunique()),
                "unique_jokes": int(jokes["joke_cluster"].nunique()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2. per joke


def joke_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per joke: mean funniness, % makes sense, % heard before, % bland and surprise score."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "joke_id", "prompt", "prompt_label", "joke_text", "joke_cluster", "surprise_score",
                "n_ratings", "mean_funny", "pct_makes_sense", "pct_heard_before", "pct_bland",
            ]
        )
    keys = ["joke_id", "prompt", "prompt_label", "joke_text", "joke_cluster", "surprise_score"]
    keys = [k for k in keys if k in df.columns]
    out = (
        df.groupby(keys, sort=False, observed=True)
        .agg(
            n_ratings=("funny_1to5", "size"),
            mean_funny=("funny_1to5", "mean"),
            pct_makes_sense=("makes_sense", "mean"),
            pct_heard_before=("heard_before", "mean"),
            pct_bland=("bland", "mean"),
        )
        .reset_index()
    )
    for col in ("pct_makes_sense", "pct_heard_before", "pct_bland"):
        out[col] = out[col].astype(float) * 100
    order = {p: i for i, p in enumerate(ordered_prompts(out["prompt"].unique()))}
    out = out.sort_values(["prompt", "joke_id"], key=lambda s: s.map(order) if s.name == "prompt" else s)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- 3. funny zone


def zone_surprise_cutoff(jokes_df: pd.DataFrame) -> float:
    """Median surprise across every joke in the study: the funny zone's left edge."""
    return float(jokes_df["surprise_score"].median())


@dataclass
class FunnyZone:
    jokes: pd.DataFrame  # joke_df plus an `in_zone` column
    by_prompt: pd.DataFrame  # prompt, n_jokes, n_in_zone, share_in_zone (0-100)
    surprise_cutoff: float
    sense_cutoff: float
    n_in_zone: int
    n_jokes: int


def funny_zone(
    joke_df: pd.DataFrame,
    surprise_cutoff: float | None = None,
    sense_cutoff: float = SENSE_THRESHOLD,
) -> FunnyZone:
    """Flag jokes that are surprising (surprise above the median) AND make sense (>= 70%).

    `surprise_cutoff` defaults to the median surprise of `joke_df`. The app passes the
    median of the full joke set so the zone does not move when prompts are filtered.
    """
    jokes = joke_df.copy()
    if surprise_cutoff is None:
        surprise_cutoff = float(jokes["surprise_score"].median()) if len(jokes) else float("nan")
    jokes["in_zone"] = (jokes["surprise_score"] > surprise_cutoff) & (jokes["pct_makes_sense"] >= sense_cutoff)

    rows = []
    for prompt in ordered_prompts(jokes["prompt"].unique()):
        g = jokes[jokes["prompt"] == prompt]
        n_in = int(g["in_zone"].sum())
        rows.append(
            {
                "prompt": prompt,
                "n_jokes": len(g),
                "n_in_zone": n_in,
                "share_in_zone": n_in / len(g) * 100 if len(g) else float("nan"),
            }
        )
    by_prompt = pd.DataFrame(rows, columns=["prompt", "n_jokes", "n_in_zone", "share_in_zone"])
    return FunnyZone(
        jokes=jokes,
        by_prompt=by_prompt,
        surprise_cutoff=float(surprise_cutoff),
        sense_cutoff=float(sense_cutoff),
        n_in_zone=int(jokes["in_zone"].sum()),
        n_jokes=len(jokes),
    )


# --------------------------------------------------------------------------- 4. theory test

_TERM_NAMES = {
    "Intercept": "Intercept",
    "surprise": "Surprise",
    "surprise_sq": "Surprise²",
    "makes_sense": "Makes sense",
    "heard_before": "Heard before",
}


@dataclass
class TheoryTest:
    ok: bool
    message: str = ""
    coefficients: pd.DataFrame = field(default_factory=pd.DataFrame)
    r2: float = float("nan")
    adj_r2: float = float("nan")
    n_obs: int = 0
    n_clusters: int = 0
    dropped_terms: list[str] = field(default_factory=list)
    quad_coef: float = float("nan")
    quad_p: float = float("nan")
    peak_surprise: float = float("nan")  # vertex of the fitted parabola
    peak_in_range: bool = False
    surprise_range: tuple[float, float] = (float("nan"), float("nan"))
    curve: pd.DataFrame = field(default_factory=pd.DataFrame)  # surprise, predicted_funny


def theory_test(df: pd.DataFrame, cluster_col: str = "participant_id") -> TheoryTest:
    """OLS of funny_1to5 ~ surprise + surprise² + makes_sense + heard_before.

    Standard errors are clustered by participant; with few clusters, inference uses a
    t distribution with (clusters - 1) degrees of freedom. A negative surprise² term
    (an inverted U) is what incongruity-resolution theory predicts.
    """
    data = pd.DataFrame(
        {
            "funny": df["funny_1to5"].astype(float).to_numpy(),
            "surprise": df["surprise_score"].astype(float).to_numpy(),
            "makes_sense": df["makes_sense"].astype(int).to_numpy(),
            "heard_before": df["heard_before"].astype(int).to_numpy(),
            "cluster": df[cluster_col].astype(str).to_numpy(),
        }
    )
    n_clusters = data["cluster"].nunique()
    if len(data) < 10:
        return TheoryTest(ok=False, message="Not enough ratings to fit the model (need at least 10).")
    if n_clusters < 2:
        return TheoryTest(
            ok=False,
            message="Select at least two participants: standard errors are clustered by participant.",
            n_obs=len(data),
            n_clusters=n_clusters,
        )
    if data["surprise"].nunique() < 3:
        return TheoryTest(ok=False, message="Need at least three distinct surprise scores to fit a curve.")

    # Centre surprise so the linear and squared terms are not collinear. The squared
    # coefficient, the fit and the predictions are identical to the uncentred model.
    centre = float(data["surprise"].mean())
    data["surprise_c"] = data["surprise"] - centre
    data["surprise_sq"] = data["surprise_c"] ** 2

    terms = ["surprise_c", "surprise_sq"]
    dropped = []
    for col in ("makes_sense", "heard_before"):
        if data[col].nunique() > 1:
            terms.append(col)
        else:
            dropped.append(_TERM_NAMES[col])

    model = smf.ols("funny ~ " + " + ".join(terms), data=data).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(data["cluster"])[0]}, use_t=True
    )

    ci = model.conf_int()
    coef = pd.DataFrame(
        {
            "term": [_TERM_NAMES[t.replace("surprise_c", "surprise")] for t in model.params.index],
            "coef": model.params.to_numpy(),
            "std_err": model.bse.to_numpy(),
            "t": model.tvalues.to_numpy(),
            "p_value": model.pvalues.to_numpy(),
            "ci_low": ci[0].to_numpy(),
            "ci_high": ci[1].to_numpy(),
        }
    )

    b1 = float(model.params["surprise_c"])
    b2 = float(model.params["surprise_sq"])
    lo, hi = float(data["surprise"].min()), float(data["surprise"].max())
    peak = centre - b1 / (2 * b2) if b2 != 0 else float("nan")

    # Fitted curve: vary surprise, hold the binary predictors at their sample means.
    grid = np.linspace(lo, hi, 100)
    pred_frame = pd.DataFrame({"surprise_c": grid - centre, "surprise_sq": (grid - centre) ** 2})
    for col in ("makes_sense", "heard_before"):
        if col in terms:
            pred_frame[col] = data[col].mean()
    curve = pd.DataFrame({"surprise": grid, "predicted_funny": model.predict(pred_frame).to_numpy()})

    return TheoryTest(
        ok=True,
        coefficients=coef,
        r2=float(model.rsquared),
        adj_r2=float(model.rsquared_adj),
        n_obs=int(model.nobs),
        n_clusters=int(n_clusters),
        dropped_terms=dropped,
        quad_coef=b2,
        quad_p=float(model.pvalues["surprise_sq"]),
        peak_surprise=float(peak),
        peak_in_range=bool(b2 < 0 and lo <= peak <= hi),
        surprise_range=(lo, hi),
        curve=curve,
    )


# --------------------------------------------------------------------------- 5. prompt comparison


@dataclass
class PromptComparison:
    kruskal_h: float = float("nan")
    kruskal_p: float = float("nan")
    kruskal_df: int = 0
    pairwise: pd.DataFrame = field(default_factory=pd.DataFrame)
    chi2: float = float("nan")
    chi2_p: float = float("nan")
    chi2_df: int = 0
    bland_table: pd.DataFrame = field(default_factory=pd.DataFrame)  # prompt x (bland, not bland)
    message: str = ""


def prompt_comparison(df: pd.DataFrame, alpha: float = 0.05) -> PromptComparison:
    """Kruskal-Wallis + pairwise Mann-Whitney (Holm) on funniness; chi-square on % bland."""
    prompts = ordered_prompts(df["prompt"].unique())
    groups = {p: df.loc[df["prompt"] == p, "funny_1to5"].to_numpy(dtype=float) for p in prompts}
    result = PromptComparison()
    if len(prompts) < 2:
        result.message = "Select at least two prompts to compare them."
        return result

    all_values = np.concatenate(list(groups.values()))
    if np.unique(all_values).size > 1:
        h, p = stats.kruskal(*groups.values())
        result.kruskal_h, result.kruskal_p = float(h), float(p)
    else:
        result.kruskal_h, result.kruskal_p = 0.0, 1.0
    result.kruskal_df = len(prompts) - 1

    rows = []
    for a, b in combinations(prompts, 2):
        x, y = groups[a], groups[b]
        if np.unique(np.concatenate([x, y])).size > 1:
            u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        else:
            u, p = len(x) * len(y) / 2, 1.0
        rows.append(
            {
                "prompt_a": a,
                "prompt_b": b,
                "mean_a": float(x.mean()),
                "mean_b": float(y.mean()),
                "u_stat": float(u),
                # rank-biserial correlation: >0 means prompt_a tends to be rated funnier
                "rank_biserial": float(2 * u / (len(x) * len(y)) - 1),
                "p_raw": float(p),
            }
        )
    pairwise = pd.DataFrame(rows)
    reject, p_holm, _, _ = multipletests(pairwise["p_raw"], alpha=alpha, method="holm")
    pairwise["p_holm"] = p_holm
    pairwise["significant"] = reject
    result.pairwise = pairwise

    table = (
        pd.crosstab(df["prompt"], df["bland"].astype(bool))
        .reindex(index=prompts, columns=[True, False], fill_value=0)
        .rename(columns={True: "bland", False: "not_bland"})
    )
    table.index.name = "prompt"
    table.columns.name = None
    result.bland_table = table
    if (table.sum(axis=0) > 0).all():
        chi2, p, dof, _ = stats.chi2_contingency(table.to_numpy())
        result.chi2, result.chi2_p, result.chi2_df = float(chi2), float(p), int(dof)
    else:
        result.chi2, result.chi2_p, result.chi2_df = 0.0, 1.0, len(prompts) - 1
    return result


# --------------------------------------------------------------------------- 6. rater agreement


@dataclass
class RaterAgreement:
    ok: bool
    icc: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    n_targets: int = 0
    n_raters: int = 0
    method: str = ""
    message: str = ""

    @property
    def label(self) -> str:
        """Koo & Li (2016) reliability bands."""
        if not self.ok or np.isnan(self.icc):
            return "not available"
        if self.icc < 0.5:
            return "poor"
        if self.icc < 0.75:
            return "moderate"
        if self.icc < 0.9:
            return "good"
        return "excellent"


def icc2k(matrix: np.ndarray) -> float:
    """ICC(2,k): two-way random effects, absolute agreement, mean of k raters.

    `matrix` is targets (rows) x raters (columns) with no missing values.
    Shrout & Fleiss (1979): (MSR - MSE) / (MSR + (MSC - MSE) / n).
    """
    x = np.asarray(matrix, dtype=float)
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    denom = msr + (msc - mse) / n
    return float((msr - mse) / denom) if denom != 0 else float("nan")


def rater_agreement(df: pd.DataFrame) -> RaterAgreement:
    """ICC(2,k) for funniness: jokes are targets, participants are raters.

    Uses pingouin when it is installed, otherwise the ANOVA formula in `icc2k`.
    Jokes not rated by every selected participant are left out.
    """
    wide = df.pivot_table(index="joke_id", columns="participant_id", values="funny_1to5", aggfunc="mean")
    wide = wide.dropna(axis=0, how="any")
    n, k = wide.shape
    if k < 2:
        return RaterAgreement(ok=False, n_targets=n, n_raters=k, message="Needs at least two participants.")
    if n < 2:
        return RaterAgreement(ok=False, n_targets=n, n_raters=k, message="Needs at least two jokes rated by everyone.")

    try:
        import pingouin as pg  # optional

        long = wide.reset_index().melt(id_vars="joke_id", var_name="rater", value_name="score")
        res = pg.intraclass_corr(data=long, targets="joke_id", raters="rater", ratings="score")
        row = res.set_index("Type").loc["ICC2k"]
        ci = row["CI95%"]
        return RaterAgreement(
            ok=True, icc=float(row["ICC"]), ci_low=float(ci[0]), ci_high=float(ci[1]),
            n_targets=n, n_raters=k, method="pingouin",
        )
    except ImportError:
        pass

    return RaterAgreement(ok=True, icc=icc2k(wide.to_numpy()), n_targets=n, n_raters=k, method="ANOVA formula")


def rater_prompt_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Mean funniness for each participant (rows) x prompt (columns)."""
    m = df.pivot_table(index="participant_id", columns="prompt", values="funny_1to5", aggfunc="mean")
    m = m.reindex(columns=ordered_prompts(m.columns))
    m.columns.name = "prompt"
    return m.sort_index()


def rater_means(df: pd.DataFrame) -> pd.Series:
    """Mean funniness each participant gave across all the jokes they rated."""
    return df.groupby("participant_id")["funny_1to5"].mean().sort_index()


# --------------------------------------------------------------------------- headline numbers


def overall_kpis(df: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Numbers for the KPI row."""
    best = summary.loc[summary["mean_funny"].idxmax()] if len(summary) else None
    return {
        "n_ratings": int(len(df)),
        "n_participants": int(df["participant_id"].nunique()),
        "n_jokes": int(df["joke_id"].nunique()),
        "mean_funny": float(df["funny_1to5"].mean()) if len(df) else float("nan"),
        "pct_bland": _pct(df["bland"]),
        "best_prompt": None if best is None else best["prompt"],
        "best_prompt_mean": float("nan") if best is None else float(best["mean_funny"]),
    }
