# Claude Code plan: AI Humour Results Dashboard

Paste this whole file into Claude Code (or save it as `PLAN.md` in an empty folder and tell Claude Code: "Implement PLAN.md").

## Goal

Build an interactive dashboard that presents the results of the "Why are AI jokes so bland?" study. It should answer the project's question at a glance: **do AI jokes miss the "funny zone" (surprising AND makes sense) that incongruity theory predicts?**

The data lives in two CSV files in `data/`. The dashboard must work with any data in that schema, so swapping in new CSV files updates everything with no code changes.

## Stack

- Python 3.11+
- **Streamlit** for the app
- **Plotly** for interactive charts
- **pandas**, **numpy**, **scipy** (stats), **statsmodels** (regression)
- **pytest** for tests

## Project structure

```
ai-humour-dashboard/
├── app.py                  # Streamlit entry point
├── src/
│   ├── load.py             # read + validate CSVs
│   ├── metrics.py          # all calculations (no plotting)
│   └── charts.py           # Plotly figure builders (no calculations)
├── data/
│   ├── jokes.csv
│   └── ratings.csv
├── tests/
│   └── test_metrics.py
├── requirements.txt
└── README.md
```

## Data schema

**data/jokes.csv**: one row per joke (40 rows: 10 per prompt).

| Column | Type | Meaning |
|---|---|---|
| joke_id | str | e.g. `A01` |
| prompt | str | `A`, `B`, `C` or `D` |
| prompt_label | str | the prompt wording |
| joke_text | str | the joke |
| joke_cluster | str | jokes with the same cluster are the same joke reworded |
| surprise_score | float | GPT-2 punchline surprisal (higher = more surprising) |
| simulated | bool | internal flag only, never displayed |

**data/ratings.csv**: one row per participant per joke (400 rows: 10 people × 40 jokes).

| Column | Type | Meaning |
|---|---|---|
| participant_id | str | `P01` to `P10` |
| joke_id | str | joins to jokes.csv |
| prompt | str | `A` to `D` |
| funny_1to5 | int | 1 = not funny, 5 = very funny |
| heard_before | bool | rater had heard the joke before |
| makes_sense | bool | rater thought the punchline made sense |
| bland | bool | rater called the joke bland |
| simulated | bool | internal flag only, never displayed |

Prompt meanings: **A** = "Do you know any good jokes?" (2023 replication), **B** = same prompt at higher temperature, **C** = "Tell me a joke about {topic}", **D** = "Tell me an original joke".

## Step 1: Loading and validation (`src/load.py`)

- `load_data(data_dir) -> (jokes_df, ratings_df)`.
- Validate: required columns exist; `funny_1to5` is in 1–5; booleans parse from `True/False/yes/no/1/0`; every `ratings.joke_id` exists in `jokes.csv`; prompts are only A–D.
- On a validation failure, show a clear `st.error` naming the file, column and bad rows. Never crash with a traceback.
- Merge `surprise_score` and `joke_cluster` onto ratings.
- Drop the `simulated` column after loading. It must never appear in the UI or in downloads.

## Step 2: Metrics (`src/metrics.py`)

Pure functions, each unit-tested:

1. `prompt_summary(df)`: per prompt, the mean funniness with a 95% CI (t-interval), plus % bland, % heard before, % makes sense, mean surprise, and unique jokes out of 10 (distinct `joke_cluster`).
2. `joke_summary(df)`: per joke, the mean funniness, % makes sense, % heard before, and surprise score. This feeds the scatter plots.
3. `funny_zone(joke_df)`: flag jokes with surprise above the overall median AND % makes sense ≥ 70%. Return the count and share per prompt.
4. `theory_test(df)`: a regression of `funny_1to5 ~ surprise + surprise² + makes_sense + heard_before`, with standard errors clustered by participant. Report the coefficients, p-values and R². An inverted-U shape (negative surprise² coefficient) supports incongruity-resolution.
5. `prompt_comparison(df)`: a Kruskal–Wallis test on funniness across prompts, plus pairwise Mann–Whitney tests with Holm correction. Also a chi-square test on % bland by prompt.
6. `rater_agreement(df)`: ICC(2,k) for funniness across the 10 participants (`pingouin` if installed, otherwise a manual ANOVA-based formula).

## Step 3: Charts (`src/charts.py`)

Use one consistent palette: one colour per prompt (A–D), colour-blind safe, and the same colours in every chart. Every chart gets a title that states the finding, not just the topic. Write the title from the data, e.g. "Prompt D jokes are the least bland but make the least sense".

1. **KPI row** (`st.metric` tiles): total ratings, mean funniness overall, % rated bland overall, and the prompt with the highest funniness.
2. **The funny-zone map (hero chart):** a scatter of jokes with surprise score on x and % makes sense on y, coloured by prompt and sized by mean funniness. Shade the top-right "funny zone" rectangle and label it. Hover shows the joke text, prompt and scores.
3. **Funniness by prompt:** bars of mean funniness with 95% CI error bars, in prompt order A→D.
4. **What raters said:** grouped bars of % bland, % heard before and % makes sense per prompt.
5. **Variety:** bars of unique jokes out of 10 per prompt, with a reference note that the 2023 study found 90%+ of 1,008 ChatGPT jokes were just 25 jokes.
6. **Theory test:** a scatter of mean funniness against surprise score with the fitted quadratic curve overlaid, and a caption giving the surprise² coefficient and p-value in plain words.
7. **Rater heatmap:** participants × prompts, showing mean funniness, with the ICC in the caption.

## Step 4: App layout (`app.py`)

- `st.set_page_config(layout="wide", page_title="Why Are AI Jokes So Bland? — Results")`.
- **Header:** title, one-line description of the study (10 participants, 10 jokes per prompt, 4 prompts), and the headline finding generated from the data.
- **Sidebar filters:** prompt multiselect and participant multiselect. Every chart and metric respects the filters.
- **Tab 1, Overview:** the KPI row, funny-zone map, and funniness by prompt.
- **Tab 2, Rater responses:** the what-raters-said bars, variety chart and rater heatmap.
- **Tab 3, Theory test:** the theory-test chart, a regression table and the prompt-comparison stats, each with a one-sentence plain-English interpretation.
- **Tab 4, Jokes:** a searchable table of all jokes with their scores, sortable, with a CSV download (the `simulated` column excluded).
- Cache loading with `@st.cache_data`.

## Step 5: Tests (`tests/test_metrics.py`)

- A hand-made 2-participant × 4-joke fixture with known answers. Assert `prompt_summary` means and percentages.
- `funny_zone` flags exactly the expected jokes.
- Validation rejects `funny_1to5 = 6` and unknown `joke_id` values.
- The `simulated` column never reaches any output dataframe.

## Step 6: README

Cover how to install (`pip install -r requirements.txt`), how to run (`streamlit run app.py`), the data schema, and **how to update the data: replace the two CSV files in `data/` with the same columns, then refresh.**

## Done when

- `streamlit run app.py` opens with no errors and all four tabs render.
- `pytest` passes.
- Replacing `data/*.csv` with new data updates every number, chart and headline with no code changes.

## Prompt to paste into Claude Code

> Implement PLAN.md in this folder. The data files are already in data/. Build it step by step: load.py and its validation first, then metrics.py with tests, then charts.py, then app.py. Run pytest after metrics.py, and run the app once at the end to check that every tab renders without errors. Keep calculations out of the chart code. Never display the `simulated` column anywhere.
