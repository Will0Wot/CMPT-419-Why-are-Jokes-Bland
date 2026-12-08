"""Plain-English titles and captions written from the metric results.

Nothing here computes statistics: it only reads the outputs of `metrics.py` and
turns them into sentences, so every headline updates when the data changes.
"""

from __future__ import annotations

import math

import pandas as pd

from .metrics import FunnyZone, PromptComparison, RaterAgreement, TheoryTest

MIDPOINT = 3.0  # midpoint of the 1-5 funniness scale


def fmt_p(p: float) -> str:
    if p is None or math.isnan(p):
        return "p = n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _join(items: list[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _prompts_phrase(prompts: list[str]) -> str:
    return ("prompt " if len(prompts) == 1 else "prompts ") + _join(prompts)


def _argmax(summary: pd.DataFrame, col: str) -> pd.Series:
    return summary.loc[summary[col].idxmax()]


def _argmin(summary: pd.DataFrame, col: str) -> pd.Series:
    return summary.loc[summary[col].idxmin()]


# --------------------------------------------------------------------------- header


def study_description(ratings: pd.DataFrame) -> str:
    n_people = ratings["participant_id"].nunique()
    n_prompts = ratings["prompt"].nunique()
    per_prompt = ratings.drop_duplicates("joke_id").groupby("prompt").size()
    if n_prompts == 1:
        jokes = f"{per_prompt.iloc[0]} jokes from prompt {per_prompt.index[0]}"
    elif per_prompt.nunique() == 1:
        jokes = f"{per_prompt.iloc[0]} jokes from each of {n_prompts} prompts"
    else:
        jokes = f"{ratings['joke_id'].nunique()} jokes from {n_prompts} prompts"
    return (
        f"{n_people} participant{'s' if n_people != 1 else ''} rated {jokes} "
        f"({len(ratings):,} ratings) for funniness, blandness, familiarity and whether the punchline made sense."
    )


def headline(summary: pd.DataFrame, zone: FunnyZone) -> str:
    """The one-paragraph answer to: do AI jokes miss the funny zone?"""
    share = zone.n_in_zone / zone.n_jokes * 100 if zone.n_jokes else float("nan")
    if zone.n_in_zone == 0:
        first = f"Yes: none of the {zone.n_jokes} jokes is both surprising and makes sense."
    else:
        verb = "is" if zone.n_in_zone == 1 else "are"
        sense = "makes" if zone.n_in_zone == 1 else "make"
        lead = "Mostly, yes: only" if share < 50 else "Mostly, no:"
        first = (
            f"{lead} {zone.n_in_zone} of {zone.n_jokes} jokes ({share:.0f}%) {verb} both surprising "
            f"and {sense} sense."
        )

    if len(summary) < 2:
        p = summary.iloc[0]
        return f"{first} Prompt {p['prompt']} jokes average {p['mean_funny']:.2f}/5."

    most_surprising = _argmax(summary, "mean_surprise")
    least_sense = _argmin(summary, "pct_makes_sense")
    least_surprising = _argmin(summary, "mean_surprise")
    if most_surprising["prompt"] == least_sense["prompt"]:
        second = (
            f"Prompt {most_surprising['prompt']} is the most surprising but makes sense to only "
            f"{most_surprising['pct_makes_sense']:.0f}% of raters"
        )
        if least_surprising["prompt"] != most_surprising["prompt"]:
            makes_sense = least_surprising["pct_makes_sense"] >= zone.sense_cutoff
            second += (
                f", while prompt {least_surprising['prompt']} "
                + ("makes sense but " if makes_sense else "")
                + f"is the least surprising and {least_surprising['pct_bland']:.0f}% bland"
            )
        second += "."
    else:
        best = _argmax(summary, "mean_funny")
        second = f"Prompt {best['prompt']} is rated funniest ({best['mean_funny']:.2f}/5)."
    return f"{first} {second}"


# --------------------------------------------------------------------------- chart titles


def zone_title(zone: FunnyZone) -> str:
    if zone.n_jokes == 0:
        return "No jokes to show"
    if zone.n_in_zone == 0:
        return f"None of the {zone.n_jokes} jokes lands in the funny zone"
    by = zone.by_prompt
    top = by.loc[by["n_in_zone"] == by["n_in_zone"].max(), "prompt"].tolist()
    lead = "Only " if zone.n_in_zone / zone.n_jokes < 0.5 else ""
    verb = "lands" if zone.n_in_zone == 1 else "land"
    title = f"{lead}{zone.n_in_zone} of {zone.n_jokes} jokes {verb} in the funny zone"
    if len(by) > 1 and len(top) < len(by):
        title += f"; most come from {_prompts_phrase(top)}"
    return title


def zone_subtitle(zone: FunnyZone) -> str:
    return (
        f"Funny zone: surprise above {zone.surprise_cutoff:.2f} (the median joke) and makes sense to "
        f"at least {zone.sense_cutoff:.0f}% of raters. Bubble size shows mean funniness."
    )


def funniness_title(summary: pd.DataFrame) -> str:
    if len(summary) == 1:
        p = summary.iloc[0]
        return f"Prompt {p['prompt']} jokes average {p['mean_funny']:.2f} out of 5"
    best, worst = _argmax(summary, "mean_funny"), _argmin(summary, "mean_funny")
    title = (
        f"Prompt {best['prompt']} is rated funniest ({best['mean_funny']:.2f}/5), "
        f"prompt {worst['prompt']} least funny ({worst['mean_funny']:.2f})"
    )
    if summary["mean_funny"].max() < MIDPOINT:
        title += ", and all sit below the midpoint of 3"
    return title


def raters_title(summary: pd.DataFrame) -> str:
    if len(summary) == 1:
        p = summary.iloc[0]
        return (
            f"Prompt {p['prompt']}: {p['pct_bland']:.0f}% bland, {p['pct_heard_before']:.0f}% heard before, "
            f"{p['pct_makes_sense']:.0f}% make sense"
        )
    least_bland = _argmin(summary, "pct_bland")
    least_sense = _argmin(summary, "pct_makes_sense")
    most_heard = _argmax(summary, "pct_heard_before")
    if least_bland["prompt"] == least_sense["prompt"]:
        return f"Prompt {least_bland['prompt']} jokes are the least bland but make the least sense"
    return (
        f"Prompt {least_bland['prompt']} jokes are the least bland ({least_bland['pct_bland']:.0f}%); "
        f"prompt {most_heard['prompt']} jokes were most often heard before ({most_heard['pct_heard_before']:.0f}%)"
    )


def variety_title(summary: pd.DataFrame) -> str:
    if len(summary) == 1:
        p = summary.iloc[0]
        return f"Prompt {p['prompt']} gave {p['unique_jokes']} distinct jokes out of {p['n_jokes']}"
    share = summary["unique_jokes"] / summary["n_jokes"]
    lo, hi = summary.loc[share.idxmin()], summary.loc[share.idxmax()]
    if share.min() == share.max():
        if share.min() == 1:
            return "No prompt repeated itself: every joke was different"
        return f"Every prompt repeats itself to the same degree: {lo['unique_jokes']} distinct jokes out of {lo['n_jokes']}"
    return (
        f"Prompt {lo['prompt']} repeats itself most: {lo['unique_jokes']} distinct jokes out of {lo['n_jokes']}; "
        f"prompt {hi['prompt']} gave {hi['unique_jokes']} out of {hi['n_jokes']}"
    )


VARIETY_REFERENCE = (
    "For reference, the 2023 study of ChatGPT humour found that over 90% of 1,008 generated jokes "
    "were the same 25 jokes repeated."
)


def theory_title(t: TheoryTest) -> str:
    if not t.ok:
        return "The theory test needs more data"
    significant = t.quad_p < 0.05
    if t.quad_coef < 0 and significant and t.peak_in_range:
        return "Funniness rises with surprise and then falls: the inverted U that incongruity theory predicts"
    if t.quad_coef < 0 and significant:
        return "Funniness curves downward with surprise, but the peak lies outside the range of these jokes"
    if t.quad_coef < 0:
        return "Only a weak hint of an inverted U: the curve bends down, but not significantly"
    return "No inverted U: funniness does not drop off at high surprise"


def theory_caption(t: TheoryTest) -> str:
    if not t.ok:
        return t.message
    direction = "bends downward" if t.quad_coef < 0 else "bends upward"
    strength = "a statistically significant" if t.quad_p < 0.05 else "not a statistically significant"
    text = (
        f"The surprise² coefficient is {t.quad_coef:.3f} ({fmt_p(t.quad_p)}): the curve {direction}, "
        f"and that is {strength} bend."
    )
    if t.peak_in_range:
        text += (
            f" Predicted funniness peaks at a surprise score of about {t.peak_surprise:.1f} and falls for "
            "more surprising punchlines."
        )
    text += (
        " Line: model prediction for a rater with average sense and familiarity responses; "
        "dots: each joke's mean rating."
    )
    return text


def regression_interpretation(t: TheoryTest) -> str:
    if not t.ok:
        return t.message
    coef = t.coefficients.set_index("term")
    parts = []
    for term, good, bad in (
        ("Makes sense", "a punchline that makes sense adds", "a punchline that makes sense costs"),
        ("Heard before", "a joke the rater has heard before adds", "a joke the rater has heard before costs"),
    ):
        if term in coef.index:
            b, p = coef.loc[term, "coef"], coef.loc[term, "p_value"]
            verb = good if b >= 0 else bad
            sig = "" if p < 0.05 else " (not significant)"
            parts.append(f"{verb} {abs(b):.2f} points{sig}")
    effects = _join(parts)
    text = f"Holding the other terms fixed, {effects}; " if effects else ""
    text += f"together the terms explain {t.r2:.0%} of the variation in individual ratings."
    return text[0].upper() + text[1:]


def comparison_interpretation(pc: PromptComparison) -> str:
    if pc.message:
        return pc.message
    differs = pc.kruskal_p < 0.05
    text = (
        f"Funniness {'differs' if differs else 'does not differ significantly'} across prompts "
        f"(Kruskal–Wallis H = {pc.kruskal_h:.2f}, {fmt_p(pc.kruskal_p)})"
    )
    sig = pc.pairwise[pc.pairwise["significant"]]
    if len(sig):
        pairs = [f"{r.prompt_a} vs {r.prompt_b}" for r in sig.itertuples()]
        text += f"; after Holm correction, only {_join(pairs)} {'is' if len(pairs) == 1 else 'are'} significant."
    else:
        text += "; no pair of prompts differs after Holm correction."
    return text


def bland_interpretation(pc: PromptComparison, summary: pd.DataFrame) -> str:
    if pc.message:
        return pc.message
    hi, lo = _argmax(summary, "pct_bland"), _argmin(summary, "pct_bland")
    differs = pc.chi2_p < 0.05
    return (
        f"How often a joke is called bland {'depends on' if differs else 'does not depend significantly on'} "
        f"the prompt (χ² = {pc.chi2:.1f}, df = {pc.chi2_df}, {fmt_p(pc.chi2_p)}), ranging from "
        f"{hi['pct_bland']:.0f}% for prompt {hi['prompt']} to {lo['pct_bland']:.0f}% for prompt {lo['prompt']}."
    )


def heatmap_title(agreement: RaterAgreement) -> str:
    if not agreement.ok:
        return "Mean funniness by rater and prompt"
    verb = {
        "poor": "Raters barely agree on which jokes are funny",
        "moderate": "Raters partly agree on which jokes are funny",
        "good": "Raters largely agree on which jokes are funny",
        "excellent": "Raters agree closely on which jokes are funny",
    }[agreement.label]
    return f"{verb} (ICC = {agreement.icc:.2f})"


def heatmap_caption(agreement: RaterAgreement, rater_means: pd.Series) -> str:
    if not agreement.ok:
        return f"Rater agreement is not available: {agreement.message}"
    text = (
        f"ICC(2,k) = {agreement.icc:.2f} ({agreement.label} agreement on the Koo & Li 2016 bands) across "
        f"{agreement.n_raters} raters and {agreement.n_targets} jokes. It measures how reliably the panel's "
        "average rating tells the jokes apart: 1 means perfectly, 0 means no better than noise."
    )
    if len(rater_means) > 1:
        text += (
            f" {rater_means.idxmin()} is the toughest rater ({rater_means.min():.2f} on average) and "
            f"{rater_means.idxmax()} the most generous ({rater_means.max():.2f})."
        )
    return text
