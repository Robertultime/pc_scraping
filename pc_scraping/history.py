"""Price history and sudden price drops."""
from __future__ import annotations

import pandas as pd


def price_drops(current: pd.DataFrame, prices: pd.DataFrame, window_days: int = 30,
                min_drop: float = 0.10, recent_days: int = 7) -> pd.DataFrame:
    """Laptops whose current price is at least ``min_drop`` below their highest
    price of the previous ``window_days``, when the drop happened in the last
    ``recent_days`` days.

    ``prices`` holds one row per price change (see db.load_prices), so the
    highest price in the window is the max over the changes in the window
    plus the price that was in force when the window started.
    """
    cols = ["laptop_id", "Name", "Source", "Price", "Previous", "Recent_high", "Drop", "Dropped_on", "Seller", "PC_url", "Img_url"]
    if current.empty or prices.empty:
        return pd.DataFrame(columns=cols)
    today = prices["Last_seen"].max()  # day of the latest scrape
    rows = []
    for laptop_id, hist in prices.groupby("laptop_id"):
        hist = hist.sort_values("Date")
        if len(hist) < 2:
            continue
        now = hist.iloc[-1]
        before = hist.iloc[:-1]
        start = now["Date"] - pd.Timedelta(days=window_days)
        in_window = before[before["Date"] >= start]
        carried = before[before["Date"] < start].tail(1)  # price in force when the window opened
        reference = pd.concat([carried, in_window])
        if reference.empty:
            continue
        high = reference["Price"].max()
        drop = 1 - now["Price"] / high
        if drop >= min_drop and now["Date"] >= today - pd.Timedelta(days=recent_days):
            rows.append({"laptop_id": laptop_id, "Previous": before.iloc[-1]["Price"], "Recent_high": high,
                         "Drop": drop, "Dropped_on": now["Date"]})
    if not rows:
        return pd.DataFrame(columns=cols)
    drops = pd.DataFrame(rows).merge(current, on="laptop_id")
    return drops[cols].sort_values("Drop", ascending=False).reset_index(drop=True)


def step_series(prices: pd.DataFrame) -> pd.DataFrame:
    """Turn price changes into a series that also has a point on the last day
    each laptop was seen, so charts draw flat lines up to today."""
    if prices.empty:
        return prices
    ends = prices.sort_values("Date").groupby("laptop_id").tail(1).copy()
    ends["Date"] = ends["Last_seen"]
    return pd.concat([prices, ends]).drop_duplicates(["laptop_id", "Date"], keep="last").sort_values(["laptop_id", "Date"])
