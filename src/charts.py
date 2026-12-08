"""Plotly figure builders. No calculations: every number arrives from `metrics.py`.

One colour and one marker shape per prompt, used in every chart. The four colours
were checked with a colour-vision-deficiency validator for every pair (so they
also work on scatter plots), against the white chart surface. Shapes give a second
channel on the scatter plots, and every chart has a table view in the app.
"""

from __future__ import annotations

import textwrap

import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------------------------------- design tokens

PROMPT_COLORS = {"A": "#6a4ce2", "B": "#56b4e9", "C": "#008a17", "D": "#f2a600"}
PROMPT_SYMBOLS = {"A": "circle", "B": "square", "C": "diamond", "D": "triangle-up"}
FALLBACK_COLOR = "#8a8a8a"

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
TRACK = "#efefef"
ZONE_FILL = "rgba(25, 25, 25, 0.05)"  # neutral wash: a hue here would read as a prompt
ZONE_EDGE = "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

# Sequential blue, light -> dark, for magnitude (heatmap).
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

BAR_WIDTH = 0.36  # share of each category band; with ROW_PX rows this keeps bars near 20px
ROW_PX = 56


def color(prompt: str) -> str:
    return PROMPT_COLORS.get(prompt, FALLBACK_COLOR)


def symbol(prompt: str) -> str:
    return PROMPT_SYMBOLS.get(prompt, "circle")


def prompt_name(prompt: str, labels: dict[str, str] | None = None) -> str:
    label = (labels or {}).get(prompt)
    return f"{prompt} · {label}" if label else f"Prompt {prompt}"


def _wrap(text: str, width: int = 60) -> str:
    return "<br>".join(textwrap.wrap(str(text), width)) or ""


def _layout(fig: go.Figure, height: int, legend: bool = False, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=8, r=16, t=8 if not legend else 40, b=8),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK_2),
        showlegend=legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(color=INK, size=12), title_text="", itemclick="toggleothers",
        ),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, color=INK, size=12), align="left"),
        barcornerradius=4,
    )
    axis = dict(
        automargin=True, showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=True, linecolor=AXIS, linewidth=1, ticks="",
        tickfont=dict(color=INK_2), title_font=dict(color=INK_2, size=12),
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _prompt_axis_labels(prompts, labels) -> list[str]:
    return [f"<b>{p}</b>  {textwrap.shorten((labels or {}).get(p, ''), 34, placeholder='…')}" for p in prompts]


# --------------------------------------------------------------------------- 2. funny-zone map (hero)


def funny_zone_map(
    zone_jokes: pd.DataFrame,
    surprise_cutoff: float,
    sense_cutoff: float,
    labels: dict[str, str] | None = None,
    x_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Surprise (x) vs % makes sense (y); colour + shape = prompt, size = mean funniness."""
    fig = go.Figure()
    if x_range is None:
        lo, hi = zone_jokes["surprise_score"].min(), zone_jokes["surprise_score"].max()
        x_range = (lo - 0.3, hi + 0.3)
    y_top = 105

    # The funny zone: surprising (right of the median) and makes sense (>= threshold).
    fig.add_shape(
        type="rect", x0=surprise_cutoff, x1=x_range[1], y0=sense_cutoff, y1=y_top,
        fillcolor=ZONE_FILL, line=dict(color=ZONE_EDGE, width=1), layer="below",
    )
    fig.add_annotation(
        x=x_range[1], y=y_top, xref="x", yref="y", xanchor="right", yanchor="top",
        text="<b>Funny zone</b><br>surprising and makes sense", showarrow=False, align="right",
        font=dict(color=INK, size=12), xshift=-8, yshift=-6,
    )

    for prompt in zone_jokes["prompt"].unique():
        g = zone_jokes[zone_jokes["prompt"] == prompt]
        sizes = 9 + (g["mean_funny"].clip(1, 5) - 1) / 4 * 26  # 1/5 -> 9px, 5/5 -> 35px
        custom = pd.DataFrame(
            {
                "id": g["joke_id"],
                "text": g["joke_text"].map(_wrap),
                "funny": g["mean_funny"],
                "sense": g["pct_makes_sense"],
                "heard": g["pct_heard_before"],
                "zone": g["in_zone"].map({True: "In the funny zone", False: "Outside the funny zone"}),
            }
        )
        fig.add_trace(
            go.Scatter(
                x=g["surprise_score"], y=g["pct_makes_sense"], mode="markers",
                name=prompt_name(prompt, labels),
                marker=dict(
                    color=color(prompt), symbol=symbol(prompt), size=sizes, opacity=0.9,
                    line=dict(color=SURFACE, width=2),
                ),
                customdata=custom.to_numpy(),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> · " + prompt_name(prompt, labels) + "<br>"
                    "%{customdata[1]}<br><br>"
                    "Surprise %{x:.2f} · Makes sense %{y:.0f}%<br>"
                    "Mean funniness %{customdata[2]:.2f}/5 · Heard before %{customdata[4]:.0f}%<br>"
                    "<i>%{customdata[5]}</i><extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text="Surprise score (GPT-2 punchline surprisal; higher = more surprising)", range=list(x_range))
    fig.update_yaxes(title_text="Raters who said the punchline makes sense", range=[-4, y_top + 1],
                     ticksuffix="%", tickvals=[0, 20, 40, 60, 80, 100])
    return _layout(fig, height=520, legend=True, margin=dict(l=8, r=16, t=48, b=8))


# --------------------------------------------------------------------------- 3. funniness by prompt


def funniness_by_prompt(summary: pd.DataFrame, labels: dict[str, str] | None = None) -> go.Figure:
    """Horizontal bars of mean funniness from the scale floor (1) with 95% CI whiskers."""
    prompts = summary["prompt"].tolist()
    y = _prompt_axis_labels(prompts, labels)
    fig = go.Figure(
        go.Bar(
            y=y, x=summary["mean_funny"] - 1, base=1, orientation="h", width=BAR_WIDTH,
            marker=dict(color=[color(p) for p in prompts]),
            error_x=dict(
                type="data", symmetric=False,
                array=summary["ci_high"] - summary["mean_funny"],
                arrayminus=summary["mean_funny"] - summary["ci_low"],
                color=INK, thickness=1.5, width=5,
            ),
            customdata=summary[["prompt", "mean_funny", "ci_low", "ci_high", "n_ratings"]].to_numpy(),
            hovertemplate=(
                "<b>Prompt %{customdata[0]}</b><br>Mean funniness %{customdata[1]:.2f}/5<br>"
                "95% CI %{customdata[2]:.2f} to %{customdata[3]:.2f}<br>%{customdata[4]} ratings<extra></extra>"
            ),
        )
    )
    # Value at the bar tip, placed past the whisker so the two never collide.
    for label, row in zip(y, summary.itertuples()):
        fig.add_annotation(
            x=(row.ci_high if pd.notna(row.ci_high) else row.mean_funny) + 0.06, y=label,
            text=f"{row.mean_funny:.2f}", showarrow=False, xanchor="left", font=dict(color=INK, size=13),
            bgcolor=SURFACE, borderpad=1,
        )
    fig.add_vline(x=3, line=dict(color=AXIS, width=1))
    fig.add_annotation(x=3, y=1, yref="paper", text="scale midpoint", showarrow=False,
                       xanchor="left", yanchor="top", xshift=4, font=dict(color=INK_2, size=11))
    fig.update_xaxes(range=[1, 5.3], tickvals=[1, 2, 3, 4, 5],
                     ticktext=["1 not funny", "2", "3", "4", "5 very funny"], title_text="Mean funniness rating")
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    return _layout(fig, height=ROW_PX * len(prompts) + 70)


# --------------------------------------------------------------------------- 4. what raters said

RESPONSE_MEASURES = {
    "pct_bland": "Called it bland",
    "pct_heard_before": "Had heard it before",
    "pct_makes_sense": "Punchline makes sense",
}


def rater_responses(summary: pd.DataFrame, labels: dict[str, str] | None = None) -> go.Figure:
    """Grouped bars: for each rater response, one bar per prompt."""
    fig = go.Figure()
    measures = list(RESPONSE_MEASURES)
    for row in summary.itertuples():
        fig.add_trace(
            go.Bar(
                x=[RESPONSE_MEASURES[m] for m in measures],
                y=[getattr(row, m) for m in measures],
                name=prompt_name(row.prompt, labels),
                marker=dict(color=color(row.prompt)),
                hovertemplate="<b>Prompt " + row.prompt + "</b><br>%{x}: %{y:.0f}% of ratings<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.42, bargroupgap=0.1)
    fig.update_yaxes(range=[0, 100], ticksuffix="%", title_text="Share of ratings")
    fig.update_xaxes(showgrid=False)
    return _layout(fig, height=400, legend=True, margin=dict(l=8, r=16, t=64, b=8))


# --------------------------------------------------------------------------- 5. variety


def variety(summary: pd.DataFrame, labels: dict[str, str] | None = None) -> go.Figure:
    """Distinct jokes (clusters) per prompt, drawn over a track showing jokes generated."""
    prompts = summary["prompt"].tolist()
    y = _prompt_axis_labels(prompts, labels)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(y=y, x=summary["n_jokes"], orientation="h", width=BAR_WIDTH, marker=dict(color=TRACK),
               hoverinfo="skip", showlegend=False)
    )
    fig.add_trace(
        go.Bar(
            y=y, x=summary["unique_jokes"], orientation="h", width=BAR_WIDTH,
            marker=dict(color=[color(p) for p in prompts]),
            customdata=summary[["prompt", "unique_jokes", "n_jokes"]].to_numpy(),
            hovertemplate=(
                "<b>Prompt %{customdata[0]}</b><br>%{customdata[1]} distinct jokes "
                "out of %{customdata[2]} generated<extra></extra>"
            ),
            showlegend=False,
        )
    )
    for label, row in zip(y, summary.itertuples()):
        fig.add_annotation(x=row.n_jokes, y=label, text=f"{row.unique_jokes} of {row.n_jokes}",
                           showarrow=False, xanchor="left", xshift=6, font=dict(color=INK, size=13))
    fig.update_layout(barmode="overlay")
    x_max = summary["n_jokes"].max() if len(summary) else 10
    fig.update_xaxes(range=[0, x_max * 1.18], title_text="Distinct jokes (rewordings of one joke count once)",
                     dtick=2 if x_max <= 12 else None)
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    return _layout(fig, height=ROW_PX * len(prompts) + 70)


# --------------------------------------------------------------------------- 6. theory test


def theory_chart(
    joke_df: pd.DataFrame,
    curve: pd.DataFrame,
    peak_surprise: float | None = None,
    labels: dict[str, str] | None = None,
) -> go.Figure:
    """Mean funniness per joke against surprise, with the fitted quadratic overlaid."""
    fig = go.Figure()
    for prompt in joke_df["prompt"].unique():
        g = joke_df[joke_df["prompt"] == prompt]
        fig.add_trace(
            go.Scatter(
                x=g["surprise_score"], y=g["mean_funny"], mode="markers", name=prompt_name(prompt, labels),
                marker=dict(color=color(prompt), symbol=symbol(prompt), size=13, line=dict(color=SURFACE, width=2)),
                customdata=pd.DataFrame({"id": g["joke_id"], "text": g["joke_text"].map(_wrap)}).to_numpy(),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>%{customdata[1]}<br><br>"
                    "Surprise %{x:.2f} · Mean funniness %{y:.2f}/5<extra></extra>"
                ),
            )
        )
    if curve is not None and len(curve):
        fig.add_trace(
            go.Scatter(
                x=curve["surprise"], y=curve["predicted_funny"], mode="lines", name="Fitted curve (regression)",
                line=dict(color=INK, width=2, shape="spline"),
                hovertemplate="Surprise %{x:.2f}<br>Predicted funniness %{y:.2f}/5<extra></extra>",
            )
        )
    if peak_surprise is not None and pd.notna(peak_surprise):
        fig.add_vline(x=peak_surprise, line=dict(color=AXIS, width=1))
        fig.add_annotation(x=peak_surprise, y=1, yref="paper", yanchor="top", xanchor="left", xshift=4,
                           text=f"peak ≈ {peak_surprise:.1f}", showarrow=False, font=dict(color=INK_2, size=11))
    fig.update_xaxes(title_text="Surprise score (GPT-2 punchline surprisal)")
    fig.update_yaxes(title_text="Mean funniness (1–5)")
    return _layout(fig, height=460, legend=True, margin=dict(l=8, r=16, t=48, b=8))


# --------------------------------------------------------------------------- 7. rater heatmap


def rater_heatmap(matrix: pd.DataFrame) -> go.Figure:
    """Participants x prompts, cell = mean funniness, sequential blue."""
    z = matrix.to_numpy()
    fig = go.Figure(
        go.Heatmap(
            z=z, x=[f"Prompt {c}" for c in matrix.columns], y=matrix.index.tolist(),
            colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
            xgap=2, ygap=2,
            texttemplate="%{z:.1f}", textfont=dict(size=12),
            colorbar=dict(title=dict(text="Mean<br>funniness", font=dict(color=INK_2, size=12)),
                          thickness=12, outlinewidth=0, tickfont=dict(color=INK_2)),
            hovertemplate="<b>%{y}</b> · %{x}<br>Mean funniness %{z:.2f}/5<extra></extra>",
        )
    )
    fig.update_xaxes(side="top", showgrid=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    return _layout(fig, height=34 * len(matrix) + 70, margin=dict(l=8, r=8, t=30, b=8))
