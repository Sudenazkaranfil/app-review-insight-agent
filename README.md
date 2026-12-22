# App Review Insight Agent

**Turn thousands of Google Play reviews into a verified, weekly, team-ready report: for any app or game.**

Give it one or more Play Store app ids (or just type a game's name in the UI). It collects the newest
reviews in several languages, classifies every review with an LLM into **structured, schema-validated
JSON**, measures how accurate the LLM is against **human labels**, and writes a weekly Markdown report
per app plus a cross-app comparison, with charts and clearly labeled AI suggestions for dev, product
and marketing teams.

Demo data: **Critical Strike** (Vertigo Games), **Royal Match** (Dream Games) and **Brawl Stars**
(Supercell), 300 Turkish + 300 English reviews each (1,800 reviews).

![Dashboard](docs/screenshots/overview.png)

---

## Why a game studio would want this

- **Reviews are the loudest free signal a live game gets**, but at hundreds per day across languages
  nobody reads them all. Crash spikes after an update, a pay-to-win backlash or a matchmaking bug
  often show up in reviews days before they show up in dashboards.
- **Different teams need different cuts** of the same data: dev wants reproducible bugs with
  severity, product wants feature requests and design complaints, marketing/community wants
  sentiment and the issues players talk about publicly.
- **LLMs make this cheap, but only useful if you can trust them.** This project treats the LLM as a
  component that must be *measured*: every label is schema-validated, and accuracy is reported against
  a human-labeled sample, including where the model disagrees.

## Architecture

```mermaid
flowchart LR
    A[config/apps.yaml<br/>or CLI / UI search] --> B[collect.py<br/>google-play-scraper]
    B --> C[(data/raw_reviews.csv)]
    C --> D[classify.py<br/>batches of 120 · retry + backoff]
    P[prompts/classify.txt] --> D
    D <--> G[Gemini API<br/>JSON mode]
    D --> V{Pydantic<br/>validation}
    V -->|valid| E[(data/classified.jsonl<br/>cache)]
    V -->|invalid| D
    E --> F[report.py + charts.py]
    F --> R[reports/*_weekly_report.md<br/>reports/comparison.md]
    F --> I[insights.py<br/>AI suggestions, cached]
    E --> S[app.py<br/>Streamlit dashboard]
    E --> N[notify.py<br/>Slack digest + spike alerts]
    W[GitHub Actions<br/>every Monday] -.runs.-> B
    C --> L[sample_labels.py] --> H[(labels_sample.csv<br/>human labels)]
    H --> X[evaluate.py] --> Y[reports/evaluation.md]
    E --> X
```

| Module | Responsibility |
|---|---|
| `src/collect.py` | Fetch newest reviews per app × language; merge into `raw_reviews.csv`; Play Store search |
| `src/schemas.py` | Pydantic schema for the LLM output + tolerant parsing/validation |
| `src/llm.py` | Thin `LLMClient` interface + Gemini implementation (JSON mode, throttling, timeout) |
| `src/classify.py` | Batching, retry with exponential backoff, JSONL cache, resumable runs |
| `src/sample_labels.py` / `src/evaluate.py` | Stratified human-labeling sample; accuracy, precision/recall, kappa, confusion matrix, disagreements |
| `src/analytics.py` | Pure pandas aggregations shared by reports and UI |
| `src/report.py` / `src/charts.py` / `src/insights.py` | Markdown reports, matplotlib charts, AI suggestions |
| `src/notify.py` | Weekly Slack digest with per-language week-over-week changes and spike alerts |
| `src/pipeline.py` | CLI entry point: collect → classify → report → notify |
| `.github/workflows/weekly.yml` | Scheduled weekly run that commits refreshed data and reports |
| `app.py` | Streamlit dashboard |

### Output schema (per review)

```json
{
  "review_id": "…",
  "category": "bug | feature_request | complaint | praise | other",
  "topics": ["performance", "crashes", "matchmaking", "cheating", "ads", "monetization",
             "controls", "graphics", "servers_lag", "updates", "content", "other"],
  "sentiment": "positive | neutral | negative",
  "severity": "low | medium | high | null (only for bug / complaint)",
  "summary_en": "One short English sentence."
}
```

## Key design decisions

1. **Two layers of output validation.** Gemini is called in JSON mode with the Pydantic schema as
   `response_schema`, and the answer is validated again with Pydantic. Small, safe deviations are
   repaired (unknown topic → `other`, severity on praise → `null`, hallucinated or duplicate review
   ids dropped); real violations (invalid category, broken JSON) trigger a retry.
2. **Cache-first, resumable classification.** Each batch is appended to `data/classified.jsonl` as
   soon as it succeeds. Re-runs only send reviews that are not cached, so a crash, a rate limit or a
   weekly re-run never pays twice.
3. **Error-aware retries.** Rate limits (429), server errors (5xx), network resets and invalid model
   output are retried with exponential backoff. Permanent errors (wrong model, bad key) stop the
   run. When the *daily* quota runs out, classification stops without retrying, the reports are
   still built from the reviews classified so far, and the rest are picked up on the next run (the
   weekly workflow then shows a "Partial classification" warning instead of failing).
4. **Batch size chosen from the quota, not by habit.** The free tier counts *requests per day*, not
   tokens. Batches of 120 reviews classify all 1,800 reviews in 15 requests with a single model, so
   all labels come from one consistent model.
5. **LLM behind an interface.** Everything depends on a small `LLMClient` protocol. Tests use a fake
   client (no network), and switching to another provider means changing one file.
6. **Verification is part of the pipeline.** The labeling sample is stratified across apps and
   languages and deliberately does **not** contain the LLM's answers, so the human labeler isn't
   anchored by the model.
7. **Facts vs. AI opinions are separated.** Numbers, rankings and comparison findings are computed
   with pandas. Only the team suggestions come from the LLM, and they are labeled
   "🤖 AI-generated" in reports and UI.

## Setup

```bash
git clone https://github.com/Sudenazkaranfil/app-review-insight-agent
cd app-review-insight-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your key in .env
```

Get a free Gemini API key at <https://aistudio.google.com/apikey>. The key is read from `.env`
(`GEMINI_API_KEY`), which is git-ignored. Models are configurable with `GEMINI_MODEL` (classification)
and `GEMINI_INSIGHTS_MODEL` (report suggestions).

## How to run

```bash
# Everything: collect -> classify -> report (apps, languages and count from config/apps.yaml)
python -m src.pipeline --config config/apps.yaml

# Any other app, ad hoc
python -m src.pipeline --app com.supercell.clashroyale --lang en de --count 100

# Individual steps
python -m src.collect --config config/apps.yaml
python -m src.classify --limit 40           # quick test on 40 reviews
python -m src.sample_labels --n 50          # creates data/labels_sample.csv (empty labels)
python -m src.evaluate                      # after filling in human_category / human_sentiment
python -m src.report                        # or --no-llm to skip AI suggestions

# Dashboard
streamlit run app.py

# Slack digest (prints the message if SLACK_WEBHOOK_URL is not set)
python -m src.notify --dry-run

# Tests (no API calls)
pytest -q
```

Labeling instructions: [`docs/labeling_guide.md`](docs/labeling_guide.md).

## Results

### LLM vs. human labels

50 reviews were sampled (stratified: 3 apps × 2 languages) and labeled by hand **without seeing the
LLM's output**. Model: `gemini-3.7-flash`, batches of 120 reviews, all 1,800 reviews labeled by
the same model.

| Field | Accuracy | Cohen's κ | Notes |
|---|---:|---:|---|
| Category (5 classes) | **92.0%** (46/50) | **0.87** | all 4 bugs found (precision & recall 1.00) |
| Sentiment (3 classes) | **92.0%** (46/50) | **0.85** | `neutral` is the hardest class (recall 0.57) |

What the disagreements show (full list in [`reports/evaluation.md`](reports/evaluation.md)):
- 3 of the 4 category errors are **mixed reviews** ("great game, but characters move slowly"): the
  human and the model picked different halves of the same review. The 4th is "nerf Edgar pls…":
  complaint (human) vs. feature request (LLM). These boundaries are ambiguous for humans too, so they
  point to the labeling guideline more than to model failures.
- No confusion between clearly different classes (e.g. bug ↔ praise).
- Caveat: bugs are rare (5–9% of reviews), so the sample holds only 4 of them. A per-class claim
  about bugs needs a sample that oversamples predicted bugs (see Next steps).

### What the reports found

From [`reports/comparison.md`](reports/comparison.md) (computed with pandas, not the LLM):

- **Royal Match** has the most negative sentiment (33%) and a large **language gap: 51% of Turkish
  reviews are negative vs. 15% of English ones**. Top issues: level difficulty / content (14% of all
  reviews), monetization ("money trap", reduced gold rewards) and ads that don't match the gameplay.
- **Critical Strike**'s problems are dominated by **monetization (42% of its bug + complaint
  reviews)** and ads, more than technical issues.
- **Brawl Stars** has the most bug reports (9%) and the most high-severity problems (85); its top
  issue is **matchmaking (31% of its bug + complaint reviews)**, plus brawler balance and server lag,
  as expected for a competitive game. Its language gap is reversed: 39% of English vs. 21% of
  Turkish reviews are negative.

Per-app reports: [Critical Strike](reports/critical_strike_weekly_report.md) ·
[Royal Match](reports/royal_match_weekly_report.md) · [Brawl Stars](reports/brawl_stars_weekly_report.md)

![Topics by app](reports/charts/comparison_topics.png)


## Screenshots

| Overview | Top issues |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Issues](docs/screenshots/issues.png) |
| **Compare apps** | **Weekly report + AI suggestions** |
| ![Compare](docs/screenshots/compare.png) | ![Report](docs/screenshots/report.png) |
| **Reviews table** | |
| ![Reviews](docs/screenshots/reviews.png) | |

The sidebar search box finds any Google Play app by name; **Analyze** then collects, classifies and
reports on it with a progress bar.


## Limitations

- **Small evaluation sample.** 50 reviews labeled by one person: enough to catch systematic errors,
  not to give tight confidence intervals. Topics and severity are not evaluated yet.
- **Ambiguous classes.** Many reviews mix praise and criticism; the "most actionable wins" rule helps,
  but humans also disagree on bug vs. complaint (e.g. "rewards not granted": a bug or a design choice?).
- **Short reviews.** About a third of reviews are under 15 characters ("nice 👍"), which carry little
  information beyond sentiment.
- **Language filter is imperfect.** Google Play's language parameter is a hint: some reviews in the
  "en" set are in other languages (e.g. Russian). The LLM handles them, but per-language stats are
  approximate.
- **Not a random sample of all users.** Newest reviews over a few weeks; review writers skew toward
  very happy or very unhappy players, and star ratings can contradict the text ("5★: don't play this").
- **Free-tier limits.** 20 requests/day per model; large batches make it fit but cost some
  per-review attention, and runs can take more than one day.
- **LLM suggestions are not facts.** They are generated from aggregated numbers and summaries, cited
  where possible, and always labeled as AI-generated.


## Automation: weekly runs, Slack digest, version tracking

**Scheduled weekly runs.** [`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) runs every
Monday (and on demand via *Run workflow*): tests → collect → classify (only uncached reviews) →
reports → Slack digest, then commits the refreshed `data/` and `reports/` back to the repo. Because
the cache makes every step idempotent, a weekly run only pays for the new reviews.
Setup: add `GEMINI_API_KEY` (and optionally `SLACK_WEBHOOK_URL`) under
*Settings → Secrets and variables → Actions*.

**Slack digest with spike alerts.** `python -m src.notify` (or the pipeline's `notify` step) posts one
section per app: last-7-day volume and rating, negative and bug share per language with the change vs.
the previous week, the week's top issues, and a 🚨 alert when a share rises by ≥10 percentage points
(only when both weeks have ≥20 reviews). Without `SLACK_WEBHOOK_URL` it prints the message;
`--dry-run` always prints.

```text
*Royal Match*: 349 reviews in the last 7 days, avg 4.08★
• [en] negative 15% · bugs 1% · n=300
• [tr] negative 55% (+12 pp) · bugs 6% (+2 pp) · n=49
• Top issues this week: complaint · content (29), complaint · monetization (25), complaint · ads (28)
🚨 Spike: [tr] negative reviews up from 43% to 55%
```

Week-over-week numbers are computed **per language on purpose**. Each language's "newest N reviews"
covers a different time span (English Royal Match reviews fit in 5 days, Turkish ones span 6 weeks),
so pooling languages turned a change in *language mix* into a fake 24-point "improvement"
(Simpson's paradox). Per language, the real signal shows up: Turkish negativity is rising.

**Tracking issues across app versions.** Each weekly report has a *By app version* table
(reviews, rating, negative / bug / crash share per version), so a regression on a new release shows
up as a jump in its row.

## Next steps

- **Better verification:** oversample rare classes (bugs) by predicted label, a larger and
  double-labeled sample (inter-annotator agreement), and evaluating `topics` and `severity`, not
  only category and sentiment.
- **Issue clustering:** group similar `summary_en` texts with embeddings to find specific issues
  ("rewards not granted after ads") rather than broad topics.
- **Time-based collection:** fetch all reviews since the last run (instead of the newest N per
  language) so every language covers the same period.
- **Storage:** move from CSV/JSONL to a database (e.g. SQLite/BigQuery) once history grows.
- **More stores:** add the App Store with the same schema.
