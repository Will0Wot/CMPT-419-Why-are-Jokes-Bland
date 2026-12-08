"""Write the paper's tables as LaTeX, straight from the data and src/metrics.py.

Run from the project folder:  .venv/bin/python paper/make_tables.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics as m  # noqa: E402
from src.load import load_data  # noqa: E402

OUT = ROOT / "paper" / "tables"


def _p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _num(x: float, digits: int) -> str:
    text = f"{x:.{digits}f}"
    return text.replace("-", "$-$")


def prompt_table(ratings, jokes) -> str:
    summary = m.prompt_summary(ratings)
    zone = m.funny_zone(m.joke_summary(ratings), surprise_cutoff=m.zone_surprise_cutoff(jokes))
    in_zone = zone.by_prompt.set_index("prompt")["n_in_zone"]
    rows = []
    for r in summary.itertuples():
        rows.append(
            f"{r.prompt} & {r.mean_funny:.2f} & {r.ci_low:.2f}--{r.ci_high:.2f} & {r.pct_bland:.0f} & "
            f"{r.pct_heard_before:.0f} & {r.pct_makes_sense:.0f} & {r.mean_surprise:.2f} & "
            f"{r.unique_jokes}/{r.n_jokes} & {in_zone[r.prompt]}/{r.n_jokes} \\\\"
        )
    return "\n".join(rows) + "\n"


def regression_table(ratings) -> str:
    t = m.theory_test(ratings)
    rows = []
    for r in t.coefficients.itertuples():
        term = r.term.replace("²", "$^2$")
        rows.append(
            f"{term} & {_num(r.coef, 3)} & {r.std_err:.3f} & {_num(r.t, 2)} & {_p(r.p_value)} & "
            f"[{_num(r.ci_low, 3)}, {_num(r.ci_high, 3)}] \\\\"
        )
    rows.append("\\midrule")
    rows.append(
        f"\\multicolumn{{6}}{{l}}{{$N = {t.n_obs}$ ratings, {t.n_clusters} participant clusters, "
        f"$R^2 = {t.r2:.3f}$, peak at surprise {t.peak_surprise:.2f}}} \\\\"
    )
    return "\n".join(rows) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jokes, ratings = load_data(ROOT / "data")
    (OUT / "prompt_summary.tex").write_text(prompt_table(ratings, jokes))
    (OUT / "regression.tex").write_text(regression_table(ratings))
    for f in sorted(OUT.glob("*.tex")):
        print(f"--- {f.name}\n{f.read_text()}")


if __name__ == "__main__":
    main()
