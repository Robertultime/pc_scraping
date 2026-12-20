"""Streamlit dashboard: ``streamlit run app.py`` (or ``python -m pc_scraping app``)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from pc_scraping import db, history, pipeline, scoring

st.set_page_config(page_title="Laptop deals", layout="wide")


@st.cache_data(show_spinner="Matching laptops with benchmarks…")
def load_prepared() -> pd.DataFrame:
    return pipeline.prepared()


@st.cache_data
def load_prices(ids: tuple[int, ...]) -> pd.DataFrame:
    return db.load_prices(list(ids))


try:
    prepared = load_prepared()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filters")
    lo, hi = int(prepared["Price"].min()), int(prepared["Price"].max())
    max_price = st.slider("Maximum price (€)", lo, hi, min(1500, hi), step=50)
    min_confidence = st.select_slider(
        "Benchmark coverage", options=[0.0, 0.5, 1.0], value=1.0,
        format_func={0.0: "Any", 0.5: "CPU or GPU known", 1.0: "CPU and GPU known"}.get,
        help="Share of the core benchmarks (CPU, GPU) found for the laptop. Missing ones are estimated.",
    )
    top = st.number_input("Rows to show", 5, 200, 25, step=5)
    include_suspicious = st.toggle(
        "Show suspicious prices", value=False,
        help="Prices under 30 % of what laptops with similar GPU and CPU scores usually cost: usually a marketplace error.",
    )

    st.header("What matters to you")
    weights = {
        key: st.slider(scoring.WEIGHT_LABELS[key], 0, 20, default, key=key)
        for key, default in scoring.DEFAULT_WEIGHTS.items()
    }
    if st.button("Reset weights"):
        for key in scoring.DEFAULT_WEIGHTS:
            st.session_state.pop(key, None)
        st.rerun()

    st.caption("Last scrapes: " + " · ".join(f"{src} {day}" for src, day in db.latest_scrapes().items()))
    st.caption("Refresh the data with `python -m pc_scraping scrape`.")

if not any(weights.values()):
    st.warning("Give at least one criterion a weight above 0.")
    st.stop()

scored = scoring.final_score(prepared, weights)
best = scoring.best_deals(scored, max_price=max_price, min_confidence=min_confidence, top=int(top),
                          include_suspicious=include_suspicious)
best = best.assign(Coverage=best["Confidence"] * 100)

# ----------------------------------------------------------------- header
st.title("Laptop deals")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Laptops compared", f"{len(scored):,}")
c2.metric("GPU benchmarked", f"{(scored['GPU_match'].notna() | scored['GPU_match_nbc'].notna()).mean():.0%}")
c3.metric("CPU benchmarked", f"{(scored['CPU_match'].notna() | scored['CPU_match_nbc'].notna()).mean():.0%}")
c4.metric("Under your budget", f"{(scored['Price'] <= max_price).sum():,}")

tab_best, tab_drops, tab_chart, tab_history, tab_coverage, tab_method = st.tabs(
    ["Best deals", "Price drops", "Score vs price", "Price history", "Benchmark coverage", "How the score works"]
)

score_cols = [k for k, v in weights.items() if v > 0]
with tab_best:
    st.caption("Sorted by **value**: how much higher the score is than what laptops at the same price usually get.")
    st.dataframe(
        best[["Img_url", "Name", "Price", "Note_diff", "Note_Finale", "Coverage", "CPU_match", "GPU_match",
              "RAM_Go", "Mem_Go", "Res_w", "Res_h", "Screen_Hz", "Panel", "Seller", "Offers", "PC_url", *score_cols]],
        hide_index=True,
        width="stretch",
        column_config={
            "Img_url": st.column_config.ImageColumn("", width="small"),
            "PC_url": st.column_config.LinkColumn("Link", display_text="Open"),
            "Price": st.column_config.NumberColumn("Price", format="%.0f €"),
            "Note_diff": st.column_config.NumberColumn("Value", format="%+.3f"),
            "Note_Finale": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.2f"),
            "Coverage": st.column_config.NumberColumn("Coverage", format="%.0f%%",
                                                         help="Share of CPU/GPU benchmarks actually found"),
            "CPU_match": "CPU (PassMark)",
            "GPU_match": "GPU (PassMark)",
            "Offers": "Found on",
            **{k: st.column_config.ProgressColumn(scoring.WEIGHT_LABELS[k].split(" (")[0], min_value=0, max_value=1, format="%.2f")
               for k in score_cols},
        },
    )

with tab_drops:
    d1, d2, d3 = st.columns(3)
    min_drop = d1.slider("Minimum drop (%)", 5, 50, 10, step=5)
    window = d2.slider("Compared with the highest price of the last (days)", 7, 90, 30, step=1)
    recent = d3.slider("Drop happened in the last (days)", 1, 30, 7)
    candidates = scored if include_suspicious else scored[~scored["Suspicious_price"]]
    drops = history.price_drops(candidates, load_prices(tuple(candidates["laptop_id"].astype(int))), window_days=window,
                                min_drop=min_drop / 100, recent_days=recent)
    if drops.empty:
        st.info("No sudden price drop with these settings. Drops need at least two scrapes on different days.")
    else:
        drops = drops[drops["Price"] <= max_price]
        st.caption(f"{len(drops)} laptops under your budget whose price just fell.")
        drops = drops.merge(scored[["laptop_id", "Note_Finale", "Note_diff"]], on="laptop_id", how="left")
        st.dataframe(
            drops[["Img_url", "Name", "Price", "Previous", "Recent_high", "Drop", "Dropped_on", "Note_Finale", "Note_diff",
                   "Seller", "PC_url"]].assign(Drop=drops["Drop"] * 100),
            hide_index=True, width="stretch",
            column_config={
                "Img_url": st.column_config.ImageColumn("", width="small"),
                "PC_url": st.column_config.LinkColumn("Link", display_text="Open"),
                "Price": st.column_config.NumberColumn("Now", format="%.0f €"),
                "Previous": st.column_config.NumberColumn("Before", format="%.0f €"),
                "Recent_high": st.column_config.NumberColumn("Recent high", format="%.0f €"),
                "Drop": st.column_config.NumberColumn("Drop", format="-%.0f%%"),
                "Dropped_on": st.column_config.DateColumn("Since"),
                "Note_Finale": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.2f"),
                "Note_diff": st.column_config.NumberColumn("Value", format="%+.3f"),
            },
        )

with tab_chart:
    view = scored[scored["Confidence"] >= min_confidence]
    points = alt.Chart(view).mark_circle(size=45, opacity=0.55).encode(
        x=alt.X("Price:Q", title="Price (€)", scale=alt.Scale(type="log", zero=False, nice=False)),
        y=alt.Y("Note_Finale:Q", title="Score"),
        color=alt.condition(alt.datum.Price <= max_price, alt.value("#3b6fd8"), alt.value("#b8b8b8")),
        tooltip=["Name", alt.Tooltip("Price:Q", format=".0f"), alt.Tooltip("Note_Finale:Q", format=".3f"),
                 alt.Tooltip("Note_diff:Q", format="+.3f"), "CPU_match", "GPU_match"],
    )
    curve = alt.Chart(view.sort_values("Price")).mark_line(color="#d8573b", strokeWidth=2).encode(
        x="Price:Q", y=alt.Y("Expected:Q")
    )
    st.altair_chart((points + curve).interactive(), width="stretch")
    st.caption("Red line: the score laptops usually get for their price. Points above it are good value.")

with tab_history:
    pool = pd.concat([best, scored.sort_values("Note_diff", ascending=False)]).drop_duplicates("laptop_id")
    labels = dict(zip(pool["laptop_id"], pool["Name"] + " · " + pool["Price"].round().astype(int).astype(str) + " €"))
    chosen = st.multiselect("Laptops", list(labels), default=list(best["laptop_id"].head(3)), format_func=labels.get)
    hist = history.step_series(load_prices(tuple(int(i) for i in chosen))) if chosen else pd.DataFrame()
    if hist.empty:
        st.write("Pick one or more laptops.")
    else:
        hist["Laptop"] = hist["laptop_id"].map(labels)
        st.altair_chart(
            alt.Chart(hist).mark_line(point=True, interpolate="step-after").encode(
                x="Date:T", y=alt.Y("Price:Q", title="Price (€)", scale=alt.Scale(zero=False)), color=alt.Color("Laptop:N", legend=alt.Legend(orient="bottom", columns=1, labelLimit=0)),
                tooltip=["Name", "Date:T", alt.Tooltip("Price:Q", format=".0f"), "Seller"],
            ),
            width="stretch",
        )
        st.caption("Prices are stored only when they change; the line is flat between changes.")

with tab_coverage:
    st.write("Laptops whose CPU or GPU could not be matched to a PassMark score. "
             "Add a line to `CPU_OVERRIDES` / `GPU_OVERRIDES` in `pc_scraping/matching.py` to fix one.")
    left, right = st.columns(2)
    for col, box in (("GPU", left), ("CPU", right)):
        unmatched = scored[f"{col}_match"].isna() & scored[f"{col}_match_nbc"].isna()
        missing = scored.loc[unmatched, col].value_counts().rename("Laptops")
        box.subheader(f"Unmatched {col}s ({missing.sum()})")
        box.dataframe(missing, width="stretch")

with tab_method:
    st.markdown(
        """
**Score** is a weighted average of sub-scores between 0 and 1 (weights in the sidebar):

* **GPU, CPU multi-thread, CPU single-thread** average two sources when both are known: PassMark and
  Notebookcheck (3DMark Time Spy for GPUs, Cinebench R23 for CPUs, measured on real laptops).
  **CPU efficiency** is PassMark's CPU Mark per watt. Each benchmark is put
  on a log scale and stretched between the 2nd and 98th percentile of the laptops listed, so one extreme
  machine cannot squash everyone else.
* **RAM and storage** use a smooth curve that rewards the first gigabytes most (8 → 16 Go matters more
  than 32 → 64 Go).
* **Resolution** goes from 0 at 1366×768 to 1 at 3840×2400 (log of the pixel count).
* **Screen quality** mixes the panel type (OLED > IPS > VA > TN) and the refresh rate (60 → 165 Hz).

When a benchmark is missing, an unknown GPU gets a low estimate (most are basic integrated graphics) and
anything else gets the median, and **Coverage** drops.

Laptops come from comparez-malin.fr and ledenicheur.fr. When both list the same model (same manufacturer
reference in the name), they are merged: specs from the more detailed listing, price and link from the cheaper. Filter on coverage to only trust real data.

**Value** compares each laptop's score with the score laptops of the same price usually get (red line in
*Score vs price*, the median score per price band). It is refitted on every snapshot, so it follows the market.
"""
    )
