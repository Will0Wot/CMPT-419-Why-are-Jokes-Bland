"""Build the paper's figures from the data, using the dashboard's own chart code.

Run from the project folder:  .venv/bin/python paper/make_figures.py

Each Plotly figure is restyled for print (fixed size, larger type, short legend
names), written to a standalone HTML page and printed to a vector PDF with headless
Google Chrome.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import charts as ch  # noqa: E402
from src import metrics as m  # noqa: E402
from src.load import load_data  # noqa: E402

OUT = ROOT / "paper" / "figures"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PRINT_FONT = 15  # px; figures are scaled to ~0.65 in the column, so this lands near 7.5pt


def _short_legend(fig) -> None:
    for trace in fig.data:
        if trace.name and " · " in trace.name:
            trace.name = f"Prompt {trace.name.split(' · ')[0]}"
        elif trace.name == "Fitted curve (regression)":
            trace.name = "Fitted quadratic"


def _print_style(fig, width: int, height: int) -> None:
    _short_legend(fig)
    fig.update_layout(
        width=width,
        height=height,
        font=dict(size=PRINT_FONT),
        legend=dict(font=dict(size=PRINT_FONT), itemwidth=30),
        margin=dict(l=8, r=12, t=40, b=8),
    )
    fig.update_xaxes(title_font=dict(size=PRINT_FONT), tickfont=dict(size=PRINT_FONT - 1))
    fig.update_yaxes(title_font=dict(size=PRINT_FONT), tickfont=dict(size=PRINT_FONT - 1))
    for ann in fig.layout.annotations:
        ann.font.size = PRINT_FONT - 1


def _chrome(args: list[str], timeout: int = 90) -> None:
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions",
             f"--user-data-dir={profile}", *args],
            check=True, timeout=timeout, capture_output=True,
        )


def to_pdf(fig, name: str, width: int, height: int) -> Path:
    _print_style(fig, width, height)
    html = OUT / f"{name}.html"
    page_css = (
        f"<style>@page {{ size: {width}px {height}px; margin: 0; }} "
        f"html, body {{ margin: 0; padding: 0; width: {width}px; height: {height}px; overflow: hidden; }}</style>"
    )
    fig.write_html(html, include_plotlyjs=True, full_html=True, config={"staticPlot": True})
    html.write_text(html.read_text().replace("<head>", "<head>" + page_css, 1))
    pdf = OUT / f"{name}.pdf"
    _chrome(["--no-pdf-header-footer", "--virtual-time-budget=5000", f"--print-to-pdf={pdf}", html.as_uri()])
    html.unlink()
    return pdf


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jokes, ratings = load_data(ROOT / "data")
    labels = jokes.drop_duplicates("prompt").set_index("prompt")["prompt_label"].to_dict()
    joke_df = m.joke_summary(ratings)
    zone = m.funny_zone(joke_df, surprise_cutoff=m.zone_surprise_cutoff(jokes))
    theory = m.theory_test(ratings)

    pad = 0.3
    x_range = (jokes["surprise_score"].min() - pad, jokes["surprise_score"].max() + pad)
    zone_fig = ch.funny_zone_map(zone.jokes, zone.surprise_cutoff, zone.sense_cutoff, labels, x_range)
    zone_fig.update_xaxes(title_text="Surprise score (GPT-2 punchline surprisal)")
    zone_fig.update_yaxes(title_text="Raters saying it makes sense")
    print(to_pdf(zone_fig, "funny_zone", 520, 400))

    theory_fig = ch.theory_chart(joke_df, theory.curve, theory.peak_surprise, labels)
    theory_fig.update_yaxes(title_text="Mean funniness (1 to 5)")
    # Label the fitted curve directly so the legend fits on one row.
    theory_fig.update_traces(showlegend=False, selector=dict(mode="lines"))
    # Placed in the empty band just right of the peak line and under the curve.
    theory_fig.add_annotation(x=theory.peak_surprise + 0.1, y=2.5, text="fitted<br>curve", align="left",
                              showarrow=False, xanchor="left", yanchor="middle", font=dict(color=ch.INK))
    print(to_pdf(theory_fig, "theory", 520, 320))

    # Rater heatmap, transposed so it is wide rather than tall: prompts as rows, raters as columns.
    matrix = m.rater_prompt_matrix(ratings)
    heat_fig = ch.rater_heatmap(matrix.T)
    heat_fig.data[0].x = list(matrix.index)
    heat_fig.data[0].y = [f"Prompt {p}" for p in matrix.columns]
    heat_fig.data[0].textfont.size = PRINT_FONT - 1
    heat_fig.data[0].colorbar.title.font.size = PRINT_FONT - 1
    heat_fig.data[0].colorbar.tickfont.size = PRINT_FONT - 2
    print(to_pdf(heat_fig, "rater_heatmap", 520, 210))


if __name__ == "__main__":
    main()
