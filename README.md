# Why are AI jokes so bland? Results dashboard

An interactive Streamlit dashboard for the study's results. It answers one question at a glance:
**do AI jokes miss the "funny zone" (surprising *and* makes sense) that incongruity theory predicts?**

Every number, chart title and headline is computed from the two CSV files in `data/`, so new data
updates the whole dashboard with no code changes.

## Install

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`pingouin` is optional. If it is installed, the rater-agreement ICC comes from pingouin (with a
95% CI); otherwise the dashboard uses the equivalent ANOVA formula.

## Run

Streamlit is installed inside `.venv`, so activate it first in each new terminal window
(otherwise zsh reports `command not found: streamlit`):

```bash
source .venv/bin/activate
streamlit run app.py
```

Or run it without activating: `.venv/bin/streamlit run app.py`.

Run the tests with:

```bash
pytest
```

(or `.venv/bin/pytest` without activating).

## What's in the dashboard

| Tab | Contents |
|---|---|
| Overview | KPI tiles, the funny-zone map (surprise against "makes sense", sized by funniness), mean funniness by prompt with 95% CIs |
| Rater responses | % bland / heard before / makes sense by prompt, variety (distinct jokes out of 10), rater × prompt heatmap with ICC(2,k) |
| Theory test | Mean funniness against surprise with the fitted quadratic, the regression table (SEs clustered by participant), Kruskal–Wallis + Holm-corrected Mann–Whitney tests, chi-square on blandness |
| Jokes | Searchable, sortable table of every joke and its scores, with CSV download |

The sidebar filters (prompts, participants) apply to every chart, number and headline. The
funny zone's surprise cutoff is the median surprise of **all** jokes in `jokes.csv`, so the zone
stays put when you filter.

## Data schema

**`data/jokes.csv`**: one row per joke.

| Column | Type | Meaning |
|---|---|---|
| joke_id | text | e.g. `A01`; must be unique |
| prompt | text | `A`, `B`, `C` or `D` |
| prompt_label | text | the prompt wording |
| joke_text | text | the joke |
| joke_cluster | text | jokes with the same cluster are the same joke reworded |
| surprise_score | number | GPT-2 punchline surprisal (higher = more surprising) |
| simulated | bool | optional internal flag; dropped on load and never displayed or downloaded |

**`data/ratings.csv`**: one row per participant per joke.

| Column | Type | Meaning |
|---|---|---|
| participant_id | text | e.g. `P01` |
| joke_id | text | must exist in `jokes.csv` |
| prompt | text | `A` to `D`; must match the joke's prompt |
| funny_1to5 | whole number | 1 = not funny, 5 = very funny |
| heard_before | bool | rater had heard the joke before |
| makes_sense | bool | rater thought the punchline made sense |
| bland | bool | rater called the joke bland |
| simulated | bool | optional internal flag; dropped on load and never displayed or downloaded |

Booleans can be written as `True/False`, `yes/no` or `1/0` (any capitalisation).

Prompts: **A** = "Do you know any good jokes?" (2023 replication), **B** = the same prompt at a
higher temperature, **C** = "Tell me a joke about {topic}", **D** = "Tell me an original joke".

## How to update the data

1. Replace `data/jokes.csv` and `data/ratings.csv` with your new files, keeping the same column names.
2. Refresh the dashboard in your browser.

That's it: the app notices the files changed and recomputes everything. If a file has a problem
(a missing column, a funniness score outside 1–5, a `joke_id` that isn't in `jokes.csv`, an unknown
prompt, a value that isn't a boolean, a duplicate rating), the dashboard shows a message naming the
file, the column and the CSV line numbers to fix instead of crashing.

## The write-up

`paper/main.pdf` is a 4-page write-up in IEEE conference style. Its tables and figures are built
from the data, so after new data arrives, rebuild them and recompile (then update the numbers quoted
in the text, which are typed by hand):

```bash
.venv/bin/python paper/make_tables.py
.venv/bin/python paper/make_figures.py   # needs Google Chrome
cd paper && pdflatex main && pdflatex main
```

## Project layout

```
app.py              Streamlit entry point (layout only)
src/load.py         read + validate the CSVs, drop the internal flag, merge joke info onto ratings
src/metrics.py      every calculation (pure functions, unit-tested)
src/narrative.py    chart titles, captions and the headline, written from the metric results
src/charts.py       Plotly figure builders (no calculations)
tests/              pytest suite with a hand-checked 2-participant × 4-joke fixture
data/               jokes.csv and ratings.csv
```

## Methods notes

- **Mean funniness CI**: t-interval on the individual ratings for each prompt.
- **Funny zone**: surprise above the median of all jokes **and** at least 70% of raters said the punchline makes sense.
- **Theory test**: OLS of `funny_1to5 ~ surprise + surprise² + makes_sense + heard_before`, standard errors
  clustered by participant, with t tests on (participants − 1) degrees of freedom. Surprise is centred
  before squaring; this leaves the surprise² coefficient and the fitted curve unchanged. A negative
  surprise² coefficient (an inverted U) supports incongruity-resolution theory.
- **Prompt comparison**: Kruskal–Wallis across prompts, pairwise Mann–Whitney U with Holm correction,
  and a chi-square test of blandness by prompt. These treat ratings as independent, so read them as a guide.
- **Rater agreement**: ICC(2,k), two-way random effects, absolute agreement, average of k raters
  (Shrout & Fleiss 1979), interpreted with the Koo & Li (2016) bands.
- **Colours**: one colour and marker shape per prompt, checked for colour-blind separation across every pair.
