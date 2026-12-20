"""Streamlit dashboard: ``streamlit run app.py`` (or ``python -m pc_scraping app``)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from pc_scraping import config, pipeline, scoring, storage

st.set_page_config(page_title="Laptop deals", layout="wide")


@st.cache_data(show_spinner="Matching laptops with benchmarks…")
def load_prepared() -> pd.DataFrame:
    return pipeline.prepared()


@st.cache_data
def load_price_history() -> pd.DataFrame:
    return storage.load_history(config.LAPTOPS_DIR)


def snapshot_date(folder) -> str:
    files = storage.snapshot_files(folder)
    return files[-1].stem if files else "none"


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

    st.header("What matters to you")
    weights = {
        key: st.slider(scoring.WEIGHT_LABELS[key], 0, 20, default, key=key)
        for key, default in scoring.DEFAULT_WEIGHTS.items()
    }
    if st.button("Reset weights"):
        for key in scoring.DEFAULT_WEIGHTS:
            st.session_state.pop(key, None)
        st.rerun()

    st.caption(
        f"Laptops: {snapshot_date(config.LAPTOPS_DIR)} · CPU bench: {snapshot_date(config.CPU_BENCH_DIR)} · "
        f"GPU bench: {snapshot_date(config.GPU_BENCH_DIR)}"
    )
    st.caption("Refresh the data with `python -m pc_scraping scrape`.")

if not any(weights.values()):
    st.warning("Give at least one criterion a weight above 0.")
    st.stop()

scored = scoring.final_score(prepared, weights)
best = scoring.best_deals(scored, max_price=max_price, min_confidence=min_confidence, top=int(top))
best = best.assign(Coverage=best["Confidence"] * 100)

# ----------------------------------------------------------------- header
st.title("Laptop deals")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Laptops compared", f"{len(scored):,}")
c2.metric("GPU matched", f"{scored['GPU_match'].notna().mean():.0%}")
c3.metric("CPU matched", f"{scored['CPU_match'].notna().mean():.0%}")
c4.metric("Under your budget", f"{(scored['Price'] <= max_price).sum():,}")

tab_best, tab_chart, tab_history, tab_coverage, tab_method = st.tabs(
    ["Best deals", "Score vs price", "Price history", "Benchmark coverage", "How the score works"]
)

score_cols = [k for k, v in weights.items() if v > 0]
with tab_best:
    st.caption("Sorted by **value**: how much higher the score is than what laptops at the same price usually get.")
    st.dataframe(
        best[["Img_url", "Name", "Price", "Note_diff", "Note_Finale", "Coverage", "CPU_match", "GPU_match",
              "RAM_Go", "Mem_Go", "Res_w", "Res_h", "Screen_Hz", "Panel", "Seller", "PC_url", *score_cols]],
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
            **{k: st.column_config.ProgressColumn(scoring.WEIGHT_LABELS[k].split(" (")[0], min_value=0, max_value=1, format="%.2f")
               for k in score_cols},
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
    history = load_price_history()
    if history["Date"].nunique() < 2:
        st.info("Only one snapshot so far. Run the scraper on several days to build a price history.")
    else:
        choices = st.multiselect("Laptops", best["Name"].tolist(), default=best["Name"].head(3).tolist())
        urls = best.set_index("Name").loc[choices, "PC_url"] if choices else []
        hist = history[history["PC_url"].isin(urls)]
        hist = hist.groupby(["Date", "Name"], as_index=False)["Price"].min()
        if hist.empty:
            st.write("No history for these laptops.")
        else:
            st.altair_chart(
                alt.Chart(hist).mark_line(point=True).encode(
                    x="Date:T", y=alt.Y("Price:Q", title="Lowest price (€)"), color="Name:N",
                    tooltip=["Name", "Date:T", alt.Tooltip("Price:Q", format=".0f")],
                ),
                width="stretch",
            )

with tab_coverage:
    st.write("Laptops whose CPU or GPU could not be matched to a PassMark score. "
             "Add a line to `CPU_OVERRIDES` / `GPU_OVERRIDES` in `pc_scraping/matching.py` to fix one.")
    left, right = st.columns(2)
    for col, box in (("GPU", left), ("CPU", right)):
        missing = scored.loc[scored[f"{col}_match"].isna(), col].value_counts().rename("Laptops")
        box.subheader(f"Unmatched {col}s ({missing.sum()})")
        box.dataframe(missing, width="stretch")

with tab_method:
    st.markdown(
        """
**Score** is a weighted average of sub-scores between 0 and 1 (weights in the sidebar):

* **GPU, CPU multi-thread, CPU single-thread, CPU efficiency** come from PassMark. Each benchmark is put
  on a log scale and stretched between the 2nd and 98th percentile of the laptops listed, so one extreme
  machine cannot squash everyone else.
* **RAM and storage** use a smooth curve that rewards the first gigabytes most (8 → 16 Go matters more
  than 32 → 64 Go).
* **Resolution** goes from 0 at 1366×768 to 1 at 3840×2400 (log of the pixel count).
* **Screen quality** mixes the panel type (OLED > IPS > VA > TN) and the refresh rate (60 → 165 Hz).

When a benchmark is missing, an unknown GPU gets a low estimate (most are basic integrated graphics) and
anything else gets the median, and **Coverage** drops. Filter on coverage to only trust real data.

**Value** compares each laptop's score with the score laptops of the same price usually get (red line in
*Score vs price*, the median score per price band). It is refitted on every snapshot, so it follows the market.
"""
    )
