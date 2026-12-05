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
| `src/pipeline.py` | CLI entry point: collect → classify → report |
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
   output are retried with exponential backoff. Permanent errors (wrong model, bad key) and the
   *daily* quota stop the run immediately instead of burning time and quota.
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

# Tests (no API calls)
pytest -q
```

Labeling instructions: [`docs/labeling_guide.md`](docs/labeling_guide.md).

## Results

<!-- RESULTS -->

## Screenshots

<!-- SCREENSHOTS -->

## Limitations

<!-- LIMITATIONS -->

## Next steps

- **Scheduled weekly runs:** the pipeline is idempotent, so a cron job or GitHub Action
  (`python -m src.pipeline`) can refresh data and reports every Monday.
- **Slack / email delivery:** post the "At a glance" table and top issues to a team channel, with a
  link to the full report.
- **Track issues across app versions:** `app_version` is already collected; compare issue rates
  before/after a release to catch regressions (e.g. crash mentions doubling on version X).
- **Alerting:** notify when high-severity bug volume or negative share jumps week over week.
- **Better verification:** a larger and double-labeled sample (inter-annotator agreement), and
  evaluating `topics` and `severity`, not only category and sentiment.
- **Issue clustering:** group similar `summary_en` texts with embeddings to find specific issues
  ("rewards not granted after ads") rather than broad topics.
- **More stores:** add the App Store with the same schema.
