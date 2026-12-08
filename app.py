"""Why are AI jokes so bland? Results dashboard.

Run with:  streamlit run app.py
Every number, chart and headline is computed from data/jokes.csv and data/ratings.csv.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src import charts as ch
from src import metrics as m
from src import narrative as nar
from src.load import INTERNAL_COLUMNS, DataValidationError, load_data

DATA_DIR = Path(os.environ.get("HUMOUR_DATA_DIR", Path(__file__).resolve().parent / "data"))
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
}

st.set_page_config(layout="wide", page_title="Why Are AI Jokes So Bland? — Results")


# --------------------------------------------------------------------------- data


def _file_stamp(data_dir: Path) -> tuple:
    """Changes whenever a CSV is replaced or edited, so the cache reloads it."""
    stamps = []
    for name in ("jokes.csv", "ratings.csv"):
        path = data_dir / name
        stamps.append((name, path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else (name, None, None))
    return tuple(stamps)


@st.cache_data(show_spinner="Loading the study data…")
def get_data(data_dir: str, stamp_key: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_data(data_dir)


def _md_escape(text: str) -> str:
    for char in "\\`*_[]<>#|":
        text = text.replace(char, "\\" + char)
    return text


try:
    jokes, ratings = get_data(str(DATA_DIR), _file_stamp(DATA_DIR))
except DataValidationError as err:
    st.title("Why are AI jokes so bland?")
    st.error(
        "**The data files could not be loaded.** Fix these problems in `data/` and refresh the page:\n\n"
        + "\n".join(f"- {_md_escape(str(issue))}" for issue in err.issues)
    )
    st.stop()
except Exception as err:  # never show a raw traceback
    st.title("Why are AI jokes so bland?")
    st.error(f"**Unexpected problem while reading the data:** {_md_escape(str(err))}")
    st.stop()

labels = jokes.drop_duplicates("prompt").set_index("prompt")["prompt_label"].to_dict()


def prompt_name(p: str) -> str:
    return ch.prompt_name(p, labels)


# --------------------------------------------------------------------------- sidebar filters

with st.sidebar:
    st.header("Filters")
    all_prompts = m.ordered_prompts(ratings["prompt"].unique())
    sel_prompts = st.multiselect("Prompts", all_prompts, default=all_prompts, format_func=lambda p: f"Prompt {p}")
    all_people = sorted(ratings["participant_id"].unique())
    sel_people = st.multiselect("Participants", all_people, default=all_people)
    st.caption("Every chart, number and headline updates with these filters.")
    st.divider()
    st.markdown(
        "**Prompts**\n\n"
        + "\n".join(f"- **{p}**: {_md_escape(labels.get(p, ''))}" for p in all_prompts)
    )
    st.caption(
        "Data comes from `data/jokes.csv` and `data/ratings.csv`. "
        "Replace them with files that have the same columns and refresh to update the dashboard."
    )

if not sel_prompts or not sel_people:
    st.title("Why are AI jokes so bland?")
    st.warning("Select at least one prompt and one participant in the sidebar.")
    st.stop()

df = ratings[ratings["prompt"].isin(sel_prompts) & ratings["participant_id"].isin(sel_people)]

# --------------------------------------------------------------------------- metrics (all from metrics.py)

summary = m.prompt_summary(df)
joke_df = m.joke_summary(df)
zone = m.funny_zone(joke_df, surprise_cutoff=m.zone_surprise_cutoff(jokes))
theory = m.theory_test(df)
comparison = m.prompt_comparison(df)
agreement = m.rater_agreement(df)
heat = m.rater_prompt_matrix(df)
kpis = m.overall_kpis(df, summary)

# Keep the scatter axes fixed to the full study so filtering never rescales them.
pad = 0.3
x_range = (jokes["surprise_score"].min() - pad, jokes["surprise_score"].max() + pad)


def chart_block(title: str, fig, key: str, subtitle: str | None = None, caption: str | None = None,
                data: pd.DataFrame | None = None, column_config: dict | None = None) -> None:
    st.markdown(f"##### {title}")
    if subtitle:
        st.caption(subtitle)
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key)
    if caption:
        st.caption(caption)
    if data is not None:
        with st.expander("Show data"):
            st.dataframe(data, hide_index=True, column_config=column_config)


def fmt_p_cell(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


PCT = lambda label: st.column_config.NumberColumn(label, format="%.0f%%")  # noqa: E731
NUM2 = lambda label: st.column_config.NumberColumn(label, format="%.2f")  # noqa: E731

summary_view = summary.rename(columns={"prompt_label": "label"})
summary_config = {
    "prompt": "Prompt", "label": "Wording", "n_ratings": "Ratings",
    "mean_funny": NUM2("Mean funniness"), "ci_low": NUM2("95% CI low"), "ci_high": NUM2("95% CI high"),
    "pct_bland": PCT("Bland"), "pct_heard_before": PCT("Heard before"), "pct_makes_sense": PCT("Makes sense"),
    "mean_surprise": NUM2("Mean surprise"), "n_jokes": "Jokes", "unique_jokes": "Distinct jokes",
}

# --------------------------------------------------------------------------- header

st.title("Why are AI jokes so bland?")
st.markdown(nar.study_description(df))
with st.container(border=True):
    st.markdown(f"**Do AI jokes miss the funny zone?** {nar.headline(summary, zone)}")

tab_overview, tab_raters, tab_theory, tab_jokes = st.tabs(
    ["Overview", "Rater responses", "Theory test", "Jokes"]
)

# --------------------------------------------------------------------------- tab 1: overview

with tab_overview:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total ratings", f"{kpis['n_ratings']:,}",
              help=f"{kpis['n_participants']} participants × {kpis['n_jokes']} jokes", border=True)
    k2.metric("Mean funniness", f"{kpis['mean_funny']:.2f} / 5", help="1 = not funny, 5 = very funny", border=True)
    k3.metric("Rated bland", f"{kpis['pct_bland']:.0f}%", help="Share of all ratings that called the joke bland",
              border=True)
    k4.metric("Funniest prompt", f"Prompt {kpis['best_prompt']}", delta=f"{kpis['best_prompt_mean']:.2f} / 5 mean",
              delta_color="off", delta_arrow="off", help=prompt_name(kpis["best_prompt"]), border=True)

    chart_block(
        nar.zone_title(zone),
        ch.funny_zone_map(zone.jokes, zone.surprise_cutoff, zone.sense_cutoff, labels, x_range),
        key="zone",
        subtitle=nar.zone_subtitle(zone),
        caption="Incongruity theory says a joke is funny when the punchline is unexpected but still makes "
        "sense once you get it: the top-right corner. Hover over a bubble to read the joke.",
        data=zone.by_prompt,
        column_config={"prompt": "Prompt", "n_jokes": "Jokes", "n_in_zone": "In funny zone",
                       "share_in_zone": PCT("Share in funny zone")},
    )

    chart_block(
        nar.funniness_title(summary),
        ch.funniness_by_prompt(summary, labels),
        key="funniness",
        subtitle="Mean rating on a 1–5 scale; whiskers show the 95% confidence interval (t-interval).",
        data=summary_view[["prompt", "label", "n_ratings", "mean_funny", "ci_low", "ci_high"]],
        column_config=summary_config,
    )

# --------------------------------------------------------------------------- tab 2: rater responses

with tab_raters:
    left, right = st.columns(2, gap="large")
    with left:
        chart_block(
            nar.raters_title(summary),
            ch.rater_responses(summary, labels),
            key="responses",
            subtitle="Share of ratings in which the rater ticked each box.",
            data=summary_view[["prompt", "label", "pct_bland", "pct_heard_before", "pct_makes_sense"]],
            column_config=summary_config,
        )
    with right:
        chart_block(
            nar.variety_title(summary),
            ch.variety(summary, labels),
            key="variety",
            subtitle="Jokes in the same cluster are the same joke reworded, so they count once.",
            caption=nar.VARIETY_REFERENCE,
            data=summary_view[["prompt", "label", "n_jokes", "unique_jokes"]],
            column_config=summary_config,
        )

    left, right = st.columns([3, 2], gap="large")
    with left:
        chart_block(
            nar.heatmap_title(agreement),
            ch.rater_heatmap(heat),
            key="heatmap",
            subtitle="Mean funniness each participant gave to each prompt's jokes.",
            caption=nar.heatmap_caption(agreement, m.rater_means(df)),
            data=heat.round(2).reset_index(),
        )
    with right:
        st.markdown("##### Reading the rater results")
        st.markdown(
            "- **Bland** and **heard before** are two signs of a stale joke.\n"
            "- **Makes sense** is the other half of the funny zone: a surprise only works if it resolves.\n"
            "- **ICC** (intraclass correlation) checks whether raters agree on *which* jokes are funnier. "
            "A low value means taste varies a lot from person to person, so averages hide real disagreement."
        )

# --------------------------------------------------------------------------- tab 3: theory test

with tab_theory:
    chart_block(
        nar.theory_title(theory),
        ch.theory_chart(joke_df, theory.curve, theory.peak_surprise if theory.peak_in_range else None, labels),
        key="theory",
        caption=nar.theory_caption(theory),
        data=joke_df[["joke_id", "prompt", "surprise_score", "mean_funny"]],
        column_config={"joke_id": "Joke", "prompt": "Prompt", "surprise_score": NUM2("Surprise"),
                       "mean_funny": NUM2("Mean funniness")},
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Regression: what predicts a funny rating?")
        if theory.ok:
            st.caption(
                "funny_1to5 ~ surprise + surprise² + makes_sense + heard_before · "
                f"{theory.n_obs} ratings · standard errors clustered by {theory.n_clusters} participants "
                f"(t with {theory.n_clusters - 1} df) · R² = {theory.r2:.2f}, adjusted R² = {theory.adj_r2:.2f}"
            )
            st.dataframe(
                theory.coefficients.assign(p_value=theory.coefficients["p_value"].map(fmt_p_cell)),
                hide_index=True,
                column_config={
                    "term": "Term", "coef": st.column_config.NumberColumn("Coef.", format="%.3f"),
                    "std_err": st.column_config.NumberColumn("SE", format="%.3f", help="Cluster-robust standard error"),
                    "t": st.column_config.NumberColumn("t", format="%.2f"),
                    "p_value": st.column_config.TextColumn("p"),
                    "ci_low": st.column_config.NumberColumn("CI low", format="%.3f", help="95% confidence interval"),
                    "ci_high": st.column_config.NumberColumn("CI high", format="%.3f", help="95% confidence interval"),
                },
            )
            if theory.dropped_terms:
                st.caption(
                    f"Left out because they do not vary in the selected data: {', '.join(theory.dropped_terms)}."
                )
            st.markdown(nar.regression_interpretation(theory))
            st.caption("Surprise is centred on its mean before squaring; this leaves the surprise² term and the "
                       "fitted curve unchanged and makes the linear term the slope at average surprise.")
        else:
            st.info(theory.message)

    with right:
        st.markdown("##### Do the prompts differ?")
        if comparison.message:
            st.info(comparison.message)
        else:
            st.markdown(nar.comparison_interpretation(comparison))
            pw = comparison.pairwise.assign(
                pair=lambda d: d["prompt_a"] + " vs " + d["prompt_b"],
                p_raw=lambda d: d["p_raw"].map(fmt_p_cell),
                p_holm=lambda d: d["p_holm"].map(fmt_p_cell),
            )
            st.dataframe(
                pw[["pair", "mean_a", "mean_b", "rank_biserial", "p_raw", "p_holm", "significant"]],
                hide_index=True,
                column_config={
                    "pair": "Pair", "mean_a": NUM2("Mean 1"), "mean_b": NUM2("Mean 2"),
                    "rank_biserial": st.column_config.NumberColumn(
                        "Effect", format="%.2f",
                        help="Rank-biserial correlation, −1 to 1. Above 0: the first prompt tends to be rated funnier."),
                    "p_raw": st.column_config.TextColumn("p", help="Two-sided Mann–Whitney U test"),
                    "p_holm": st.column_config.TextColumn("p (Holm)", help="Adjusted for multiple comparisons with Holm's method"),
                    "significant": st.column_config.CheckboxColumn("Sig.", help="Significant at 0.05 after Holm correction"),
                },
            )
            st.markdown(nar.bland_interpretation(comparison, summary))
            bland = comparison.bland_table.reset_index()
            st.dataframe(
                bland, hide_index=True,
                column_config={"prompt": "Prompt", "bland": "Called bland", "not_bland": "Not bland"},
            )
        st.caption(
            "These tests treat each rating as independent, although the same people rated every prompt, "
            "so read them as a guide rather than proof."
        )

# --------------------------------------------------------------------------- tab 4: jokes

with tab_jokes:
    st.markdown("##### Every joke and its scores")
    query = st.text_input("Search jokes", placeholder="Search by joke text, ID or cluster")
    table = zone.jokes[
        ["joke_id", "prompt", "prompt_label", "joke_text", "joke_cluster", "surprise_score", "mean_funny",
         "pct_makes_sense", "pct_heard_before", "pct_bland", "in_zone", "n_ratings"]
    ]
    if query:
        q = query.strip().lower()
        hit = (
            table["joke_text"].str.lower().str.contains(q, regex=False)
            | table["joke_id"].str.lower().str.contains(q, regex=False)
            | table["joke_cluster"].str.lower().str.contains(q, regex=False)
        )
        table = table[hit]
    # Belt and braces: internal columns never reach the screen or a download.
    table = table.drop(columns=[c for c in INTERNAL_COLUMNS if c in table.columns])

    st.caption(f"{len(table)} of {len(zone.jokes)} jokes shown. Click a column header to sort.")
    st.dataframe(
        table,
        hide_index=True,
        # Wording is in the sidebar and in the CSV download; the letter keeps the table narrow.
        column_order=[c for c in table.columns if c != "prompt_label"],
        column_config={
            "joke_id": "ID", "prompt": "Prompt", "prompt_label": "Prompt wording",
            "joke_text": st.column_config.TextColumn("Joke", width="large"),
            "joke_cluster": "Cluster", "surprise_score": NUM2("Surprise"), "mean_funny": NUM2("Mean funniness"),
            "pct_makes_sense": PCT("Makes sense"), "pct_heard_before": PCT("Heard before"), "pct_bland": PCT("Bland"),
            "in_zone": st.column_config.CheckboxColumn("In funny zone"), "n_ratings": "Ratings",
        },
    )
    st.download_button(
        "Download these jokes as CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="ai_jokes_scores.csv",
        mime="text/csv",
    )
