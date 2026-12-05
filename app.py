"""Streamlit dashboard for the App Review Insight Agent.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics as an
from src.classify import CLASSIFIED_JSONL, classify_reviews, load_labeled
from src.collect import DEFAULT_COUNTRY, AppSpec, CollectConfig, collect, search_apps
from src.config import RAW_REVIEWS_CSV, REPORTS_DIR
from src.report import app_report, slug

st.set_page_config(page_title="App Review Insight Agent", page_icon="🎮", layout="wide")

# ---------- Look & feel ---------------------------------------------------------------
# Dark-mode categorical order (fixed: colors follow the entity, never its rank).
PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
CATEGORY_COLORS = {"bug": "#eb6263", "complaint": "#e76624", "feature_request": "#9887ef",
                   "praise": "#338ced", "other": "#7a7a7a"}
SENTIMENT_COLORS = {"positive": "#338ced", "neutral": "#6b6b6b", "negative": "#eb6263"}
INK, INK_2, GRID, SURFACE = "#efefef", "#9c9c9c", "#303030", "#191919"

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem;}
.hero {padding: 1.1rem 1.4rem; border-radius: 16px; margin-bottom: 1rem;
       background: linear-gradient(120deg, #2a1f5c 0%, #1b2f5e 55%, #13363f 100%);
       border: 1px solid #ffffff14;}
.hero h1 {font-size: 1.7rem; margin: 0; color: #fff;}
.hero p {margin: .25rem 0 0; color: #c9c9e3;}
.kpi {background: #191919; border: 1px solid #2c2c2c; border-radius: 14px; padding: .8rem 1rem;
      border-top: 3px solid var(--accent, #7C5CFF);}
.kpi .label {color: #9c9c9c; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {color: #efefef; font-size: 1.6rem; font-weight: 700; line-height: 1.3;}
.kpi .sub {color: #9c9c9c; font-size: .78rem;}
.issue {background: #191919; border: 1px solid #2c2c2c; border-left: 4px solid var(--accent);
        border-radius: 12px; padding: .8rem 1rem; margin-bottom: .7rem;}
.issue h4 {margin: 0 0 .3rem; color: #efefef;}
.issue .meta {color: #9c9c9c; font-size: .82rem; margin-bottom: .4rem;}
.issue blockquote {margin: .35rem 0; padding-left: .7rem; border-left: 2px solid #3a3a3a; color: #d6d6d6;}
.issue .en {color: #9c9c9c; font-style: italic; font-size: .85rem;}
.pill {display:inline-block; padding: 1px 9px; border-radius: 999px; font-size: .75rem;
       background: #2a2a2a; color: #efefef; margin-right: 4px;}
.ai-box {background: #1d1830; border: 1px solid #4a3b8c; border-radius: 12px; padding: .9rem 1.1rem;}
</style>
""",
    unsafe_allow_html=True,
)


def kpi(col, label: str, value: str, sub: str = "", accent: str = "#7C5CFF") -> None:
    col.markdown(f'<div class="kpi" style="--accent:{accent}"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(color=INK_2, size=12), title_font=dict(color=INK, size=15),
                      margin=dict(l=10, r=20, t=50, b=10), legend_title_text="",
                      hoverlabel=dict(bgcolor="#262626", font_color=INK))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


# ---------- Data ------------------------------------------------------------------------
def _mtime(p) -> float:
    return os.path.getmtime(p) if os.path.exists(p) else 0.0


@st.cache_data(show_spinner=False)
def get_data(_raw_mtime: float, _cache_mtime: float) -> pd.DataFrame:
    return load_labeled() if os.path.exists(RAW_REVIEWS_CSV) else pd.DataFrame()


def data() -> pd.DataFrame:
    return get_data(_mtime(RAW_REVIEWS_CSV), _mtime(CLASSIFIED_JSONL))


@st.cache_data(show_spinner=False, ttl=3600)
def cached_search(q: str) -> list[dict]:
    return search_apps(q, n_hits=6)


# ---------- Sidebar: analyze any app -------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔍 Analyze any Google Play app")
    query = st.text_input("Game or app name", placeholder="e.g. Clash Royale")
    picked = None
    if query:
        try:
            hits = cached_search(query)
        except Exception as exc:  # noqa: BLE001
            hits = []
            st.error(f"Search failed: {exc}")
        if hits:
            labels = {f"{h['title']} · {h['developer']}": h for h in hits}
            choice = st.radio("Results", list(labels), label_visibility="collapsed")
            picked = labels[choice]
            c1, c2 = st.columns([1, 3])
            c1.image(picked["icon"], width=56)
            c2.caption(f"`{picked['app_id']}`  \n⭐ {picked['score'] or 0:.1f} · {picked['installs']}")
        else:
            st.info("No results.")
    langs = st.multiselect("Review languages", ["tr", "en", "de", "es", "fr", "pt"], default=["tr", "en"])
    count = st.slider("Reviews per language", 20, 300, 100, step=20,
                      help="Free Gemini tier: ~20 reviews per request, ~10 requests/minute.")
    if st.button("🚀 Analyze", type="primary", disabled=picked is None or not langs, use_container_width=True):
        status = st.status(f"Analyzing {picked['title']}…", expanded=True)
        try:
            status.write("📥 Fetching reviews from Google Play…")
            cfg = CollectConfig(apps=[AppSpec(picked["app_id"], picked["title"])],
                                languages={l: DEFAULT_COUNTRY.get(l, "us") for l in langs}, count=count)
            raw = collect(cfg)
            app_rows = raw[raw["app_id"] == picked["app_id"]]
            status.write(f"🧠 Classifying {len(app_rows)} reviews with Gemini…")
            bar = st.progress(0.0)
            from src.llm import GeminiClient

            client = GeminiClient()
            classify_reviews(app_rows, client, model_name=client.model,
                             progress=lambda d, t: bar.progress(d / max(t, 1), text=f"Batch {d}/{t}"))
            status.write("📝 Writing the weekly report…")
            get_data.clear()
            df_new = data()
            from src.config import get_insights_model_name

            app_report(df_new[df_new["app_id"] == picked["app_id"]], picked["title"],
                       GeminiClient(model=get_insights_model_name()))
            status.update(label="Done ✅", state="complete")
            st.session_state["app"] = picked["title"]
        except Exception as exc:  # noqa: BLE001
            status.update(label="Failed", state="error")
            st.error(str(exc))

df_all = data()
if df_all.empty:
    st.markdown('<div class="hero"><h1>🎮 App Review Insight Agent</h1>'
                '<p>Search for a game in the sidebar and press Analyze to get started.</p></div>',
                unsafe_allow_html=True)
    st.stop()

apps = sorted(df_all["app_name"].unique())
APP_COLORS = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(apps)}

with st.sidebar:
    st.divider()
    st.markdown("### 🎛️ Filters")
    default_app = st.session_state.get("app", apps[0])
    app_name = st.selectbox("App", apps, index=apps.index(default_app) if default_app in apps else 0)
    f_lang = st.multiselect("Language", sorted(df_all["language"].unique()))
    f_cat = st.multiselect("Category", list(CATEGORY_COLORS))
    f_topic = st.multiselect("Topic", sorted(df_all["topics"].explode().dropna().unique()))
    dmin, dmax = df_all["date"].min().date(), df_all["date"].max().date()
    f_dates = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)


def apply_filters(d: pd.DataFrame) -> pd.DataFrame:
    if f_lang:
        d = d[d["language"].isin(f_lang)]
    if f_cat:
        d = d[d["category"].isin(f_cat)]
    if f_topic:
        d = d[d["topics"].apply(lambda t: any(x in t for x in f_topic))]
    if isinstance(f_dates, tuple) and len(f_dates) == 2:
        d = d[(d["date"].dt.date >= f_dates[0]) & (d["date"].dt.date <= f_dates[1])]
    return d


df_f = apply_filters(df_all)
df = df_f[df_f["app_name"] == app_name]

def eval_note() -> str:
    """Show the measured accuracy only if a human-vs-LLM evaluation has been run."""
    p = REPORTS_DIR / "evaluation.md"
    if not p.exists():
        return ""
    m = re.search(r"Accuracy: \*\*([\d.]+%)\*\*", p.read_text(encoding="utf-8"))
    return f" · category accuracy vs. human labels: {m.group(1)}" if m else ""


# ---------- Header & KPIs ------------------------------------------------------------------
st.markdown(f'<div class="hero"><h1>🎮 {app_name}</h1><p>{len(df)} classified reviews · '
            f'{df_all[df_all["app_name"] == app_name]["app_id"].iloc[0]} · labeled by Gemini'
            f'{eval_note()}</p></div>', unsafe_allow_html=True)
if df.empty:
    st.warning("No reviews match the filters.")
    st.stop()

s = an.summary(df)
k = st.columns(5)
kpi(k[0], "Avg rating", f"{s['avg_rating']:.2f} ★", f"{s['n']} reviews", "#d28e05")
kpi(k[1], "Positive", f"{s['pct_positive']:.0%}", "sentiment", "#338ced")
kpi(k[2], "Negative", f"{s['pct_negative']:.0%}", "sentiment", "#eb6263")
kpi(k[3], "Bug reports", f"{s['n_bugs']}", f"{s['pct_crash']:.0%} mention crashes", "#e76624")
kpi(k[4], "High severity", f"{s['n_high']}", "blocking / quitting", "#e24d8b")
st.write("")

tab_over, tab_issues, tab_reviews, tab_cmp, tab_report = st.tabs(
    ["📊 Overview", "🔥 Top issues", "💬 Reviews", "⚖️ Compare apps", "📄 Weekly report"])

# ---------- Overview ------------------------------------------------------------------------
with tab_over:
    c1, c2 = st.columns(2)
    daily = df.groupby(df["date"].dt.date).agg(avg=("rating", "mean"), n=("rating", "size")).reset_index()
    fig = px.line(daily, x="date", y="avg", markers=True, title="Average rating per day",
                  custom_data=["n"], color_discrete_sequence=["#338ced"])
    fig.update_traces(line_width=2, marker_size=8,
                      hovertemplate="%{x}<br>%{y:.2f} ★<br>%{customdata[0]} reviews<extra></extra>")
    fig.update_yaxes(range=[1, 5.2], title=None)
    fig.update_xaxes(title=None)
    c1.plotly_chart(style_fig(fig), use_container_width=True)

    cats = an.category_counts(df).reset_index()
    fig = px.bar(cats, x="count", y="category", orientation="h", title="Review categories",
                 color="category", color_discrete_map=CATEGORY_COLORS, text="count")
    fig.update_layout(showlegend=False, yaxis=dict(categoryorder="total ascending", title=None),
                      xaxis_title=None)
    fig.update_traces(hovertemplate="%{y}: %{x}<extra></extra>", textposition="outside")
    c2.plotly_chart(style_fig(fig), use_container_width=True)

    c3, c4 = st.columns(2)
    topics = an.topic_counts(df).head(10).reset_index()
    topics.columns = ["topic", "count"]
    fig = px.bar(topics, x="count", y="topic", orientation="h", text="count",
                 title="Problem topics (bug + complaint reviews)", color_discrete_sequence=["#338ced"])
    fig.update_layout(yaxis=dict(categoryorder="total ascending", title=None), xaxis_title=None)
    fig.update_traces(hovertemplate="%{y}: %{x}<extra></extra>", textposition="outside")
    c3.plotly_chart(style_fig(fig), use_container_width=True)

    sent = df.groupby(["language", "sentiment"]).size().reset_index(name="n")
    sent["share"] = sent["n"] / sent.groupby("language")["n"].transform("sum")
    fig = px.bar(sent, x="share", y="language", color="sentiment", orientation="h",
                 title="Sentiment by language", color_discrete_map=SENTIMENT_COLORS,
                 category_orders={"sentiment": ["negative", "neutral", "positive"]}, custom_data=["n"])
    fig.update_traces(marker_line_color=SURFACE, marker_line_width=2,
                      hovertemplate="%{fullData.name}: %{x:.0%} (%{customdata[0]})<extra></extra>")
    fig.update_layout(xaxis=dict(tickformat=".0%", title=None), yaxis_title=None, bargap=0.45,
                      legend=dict(orientation="h", y=1.08, x=0))
    c4.plotly_chart(style_fig(fig), use_container_width=True)

# ---------- Issues ---------------------------------------------------------------------------
with tab_issues:
    st.caption("Ranked by severity-weighted volume (high = 3, medium = 2, low = 1).")
    for i, issue in enumerate(an.top_issues(df, k=5, n_examples=2), 1):
        color = CATEGORY_COLORS[issue["category"]]
        quotes = "".join(
            f'<blockquote>“{e["text"][:260]}” <span class="pill">{e["language"]}</span>'
            f'<span class="pill">{e["rating"]}★</span><div class="en">→ {e["summary_en"]}</div></blockquote>'
            for e in issue["examples"])
        st.markdown(f'<div class="issue" style="--accent:{color}"><h4>{i}. {issue["issue"]}</h4>'
                    f'<div class="meta">{issue["reviews"]} reviews ({issue["share"]:.0%}) · '
                    f'{issue["high"]} high severity · avg {issue["avg_rating"]:.1f} ★</div>{quotes}</div>',
                    unsafe_allow_html=True)

# ---------- Reviews table -----------------------------------------------------------------------
with tab_reviews:
    q = st.text_input("Search in reviews", placeholder="e.g. crash, reklam, lag")
    t = df if not q else df[df["text"].str.contains(q, case=False, na=False)
                           | df["summary_en"].str.contains(q, case=False, na=False)]
    show = t[["date", "language", "rating", "text", "category", "sentiment", "severity",
              "topics", "summary_en", "app_version", "thumbs_up"]].sort_values("date", ascending=False)
    show = show.assign(topics=show["topics"].apply(", ".join))
    st.dataframe(show, use_container_width=True, hide_index=True, height=520,
                 column_config={
                     "date": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD"),
                     "rating": st.column_config.NumberColumn("★", format="%d"),
                     "text": st.column_config.TextColumn("Review", width="large"),
                     "summary_en": st.column_config.TextColumn("English summary", width="medium"),
                 })
    st.download_button("⬇️ Download CSV", show.to_csv(index=False).encode(), f"{slug(app_name)}_reviews.csv")

# ---------- Compare ------------------------------------------------------------------------------
with tab_cmp:
    sel = st.multiselect("Apps to compare", apps, default=apps)
    dc = df_f[df_f["app_name"].isin(sel)]
    if len(sel) < 2 or dc.empty:
        st.info("Pick at least two apps.")
    else:
        rows = []
        for a in sel:
            d = dc[dc["app_name"] == a]
            sa = an.summary(d)
            rows.append({"App": a, "Reviews": sa["n"], "Avg ★": round(sa["avg_rating"], 2),
                         "Negative": sa["pct_negative"], "Bugs": (d["category"] == "bug").mean(),
                         "Crashes": sa["pct_crash"], "Ads": d["topics"].apply(lambda t: "ads" in t).mean(),
                         "Top issue": (an.top_issues(d, k=1) or [{"issue": "-"}])[0]["issue"]})
        cmp = pd.DataFrame(rows)
        pct_cols = ["Negative", "Bugs", "Crashes", "Ads"]
        cmp[pct_cols] = (cmp[pct_cols] * 100).round()
        st.dataframe(cmp, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100)
            for c in pct_cols})
        c1, c2 = st.columns(2)
        cs = an.share_table(dc, "category").reset_index().melt(id_vars="category", var_name="app", value_name="share")
        fig = px.bar(cs, x="share", y="category", color="app", barmode="group", orientation="h",
                     title="Category share by app", color_discrete_map=APP_COLORS)
        fig.update_traces(hovertemplate="%{fullData.name}: %{x:.0%}<extra></extra>")
        fig.update_layout(xaxis=dict(tickformat=".0%", title=None), yaxis_title=None,
                          legend=dict(orientation="h", y=-0.15))
        c1.plotly_chart(style_fig(fig, 400), use_container_width=True)
        ts = an.topic_share_by_app(dc).head(8)
        fig = px.imshow(ts, text_auto=".0%", color_continuous_scale="Blues", aspect="auto",
                        title="Problem topics (share of each app's bug + complaint reviews)")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
        c2.plotly_chart(style_fig(fig, 400), use_container_width=True)

# ---------- Weekly report --------------------------------------------------------------------------
with tab_report:
    path = REPORTS_DIR / f"{slug(app_name)}_weekly_report.md"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        st.download_button("⬇️ Download Markdown report", text, path.name)
        if "AI-generated" in text:
            ai = text.split("## Suggestions for the teams", 1)[1]
            st.markdown("#### 🤖 AI-generated suggestions")
            with st.container(border=True):
                st.markdown(ai.strip().replace("> 🤖", "🤖"))
        with st.expander("Full report (Markdown)"):
            st.markdown(re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text))  # charts are shown in Overview
    else:
        st.info("No report yet. Run `python -m src.report` or analyze the app from the sidebar.")
