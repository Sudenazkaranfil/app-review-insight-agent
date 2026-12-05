"""Compare the LLM's labels with human labels from data/labels_sample.csv.

Usage:
    python -m src.evaluate

Prints and saves (reports/evaluation.md): accuracy, per-class precision/recall/F1,
confusion matrices and every disagreement, for both `category` and `sentiment`.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix

from src.classify import load_cache
from src.config import CLASSIFIED_JSONL, LABELS_SAMPLE_CSV, REPORTS_DIR, setup_logging
from src.schemas import CATEGORIES, SENTIMENTS

logger = logging.getLogger(__name__)

FIELDS = {"category": CATEGORIES, "sentiment": SENTIMENTS}


def load_eval_frame(labels_path: Path = LABELS_SAMPLE_CSV,
                    cache_path: Path = CLASSIFIED_JSONL) -> pd.DataFrame:
    """Join human labels with LLM labels; keep rows that have both."""
    human = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    for field, allowed in FIELDS.items():
        col = f"human_{field}"
        human[col] = human[col].str.strip().str.lower().str.replace(" ", "_")
        bad = human[(human[col] != "") & ~human[col].isin(allowed)]
        if len(bad):
            logger.warning("Ignoring invalid %s values: %s (allowed: %s)",
                           col, sorted(bad[col].unique()), allowed)
            human.loc[bad.index, col] = ""
    cache = load_cache(cache_path)
    llm = pd.DataFrame([{"review_id": k, "llm_category": v["category"],
                         "llm_sentiment": v["sentiment"], "llm_summary": v["summary_en"]}
                        for k, v in cache.items()])
    df = human.merge(llm, on="review_id", how="left")
    missing = df["llm_category"].isna().sum()
    if missing:
        logger.warning("%d sampled reviews have no LLM label yet (run classification)", missing)
    return df.dropna(subset=["llm_category"])


def evaluate_field(df: pd.DataFrame, field: str) -> dict:
    """Metrics for one field, using only rows the human labeled for that field."""
    rows = df[df[f"human_{field}"] != ""]
    y_true, y_pred = rows[f"human_{field}"], rows[f"llm_{field}"]
    labels = [l for l in FIELDS[field] if l in set(y_true) | set(y_pred)]
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                      index=[f"human:{l}" for l in labels], columns=[f"llm:{l}" for l in labels])
    return {
        "n": len(rows),
        "accuracy": accuracy_score(y_true, y_pred) if len(rows) else float("nan"),
        "kappa": cohen_kappa_score(y_true, y_pred) if len(rows) > 1 else float("nan"),
        "report": classification_report(y_true, y_pred, labels=labels, zero_division=0),
        "confusion": cm,
        "disagreements": rows[y_true != y_pred][
            ["review_id", "app_name", "language", "text", f"human_{field}", f"llm_{field}", "llm_summary"]],
    }


def to_markdown(results: dict[str, dict]) -> str:
    """Render the evaluation results as a Markdown report."""
    out = ["# LLM vs. human labels: evaluation\n"]
    for field, r in results.items():
        out += [f"## {field.capitalize()}\n",
                f"- Labeled reviews: **{r['n']}**",
                f"- Accuracy: **{r['accuracy']:.1%}**",
                f"- Cohen's kappa: **{r['kappa']:.2f}** (agreement beyond chance)\n",
                "### Per-class precision / recall\n", "```", r["report"].rstrip(), "```\n",
                "### Confusion matrix (rows = human, columns = LLM)\n",
                r["confusion"].to_markdown(), "",
                f"### Disagreements ({len(r['disagreements'])})\n"]
        for d in r["disagreements"].itertuples():
            text = str(d.text).replace("\n", " ")[:200]
            out.append(f"- **{d.app_name} [{d.language}]** human=`{getattr(d, 'human_' + field)}` "
                       f"llm=`{getattr(d, 'llm_' + field)}`: \"{text}\" (LLM summary: {d.llm_summary})")
        out.append("")
    return "\n".join(out)


def main() -> None:
    setup_logging()
    df = load_eval_frame()
    results = {f: evaluate_field(df, f) for f in FIELDS}
    if all(r["n"] == 0 for r in results.values()):
        raise SystemExit("No human labels found yet. Fill human_category / human_sentiment "
                         f"in {LABELS_SAMPLE_CSV} first.")
    md = to_markdown(results)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "evaluation.md").write_text(md, encoding="utf-8")
    print(md)
    logger.info("Saved reports/evaluation.md")


if __name__ == "__main__":
    main()
