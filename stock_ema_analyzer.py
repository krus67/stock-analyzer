"""
Stock EMA + RSI Multi-Period Forward Performance Analyzer
=========================================================
This script:
  1. Downloads historical stock price data
  2. Calculates a customizable EMA (default 89) and 14-day RSI
  3. Lets you set an RSI threshold (e.g. 30)
  4. Shows forward performance at 30, 60, 90, and 252 (1-year)
     trading days across 4 EMA/RSI scenarios
  5. Identifies "Buy Zone" entries with multi-period returns
  6. Creates an interactive dark-mode chart (HTML) with hover tooltips

SETUP (one-time):
  pip install yfinance pandas plotly

USAGE:
  python stock_ema_analyzer.py
  Type "quit" to exit.
"""

# ──────────────────────────────────────────────
# STEP 1: Import libraries
# ──────────────────────────────────────────────

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import numpy as np

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import webbrowser
import os

# ──────────────────────────────────────────────
# Forward return periods (in trading days)
# ──────────────────────────────────────────────
# You can edit this list to add/remove periods.
# 252 trading days ≈ 1 calendar year.

FORWARD_PERIODS = [30, 60, 90, 252]
PERIOD_LABELS   = {30: "30d", 60: "60d", 90: "90d", 252: "1yr"}


def calculate_rsi(prices, period=14):
    """
    Calculate the Relative Strength Index (RSI).
    Uses Wilder's smoothing method (exponential with alpha = 1/period).
    """
    delta = prices.diff()
    gain  = delta.where(delta > 0, 0.0)
    loss  = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    rs  = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def find_buy_zones(rsi_series, threshold):
    """
    Find "Buy Zone" entry points — the FIRST day RSI crosses below
    the threshold in each new dip.
    """
    below = rsi_series < threshold
    entries = below & (~below.shift(1, fill_value=False))
    return entries


def merge_close_entries(buy_entries, min_gap_days=45, forward_periods=None):
    """
    Merge buy zone entries that are too close together.

    WHY:
      If RSI dips below 30 twice within a few weeks, those are really
      part of the same pullback — not two separate buying opportunities.
      Merging them gives a cleaner view and prevents chart overlap.

    HOW:
      We walk through entries in order. If the next entry is within
      min_gap_days of the current group, it gets absorbed into that
      group. The merged entry uses:
        - Date: the first entry's date (when you'd actually buy)
        - Price: average entry price across the group
        - RSI: average RSI across the group
        - Returns: average of each forward return period
        - A new "Entries" column showing how many were merged

    PARAMETER:
      min_gap_days: entries closer than this get merged (default 45).
    """
    if len(buy_entries) == 0:
        return buy_entries

    if forward_periods is None:
        forward_periods = [30, 60, 90, 252]

    groups = []
    current_group = [0]  # Start with the first entry

    for i in range(1, len(buy_entries)):
        days_apart = (buy_entries.index[i] - buy_entries.index[current_group[-1]]).days
        if days_apart < min_gap_days:
            current_group.append(i)  # Too close — merge into current group
        else:
            groups.append(current_group)
            current_group = [i]
    groups.append(current_group)  # Don't forget the last group

    # Build the merged DataFrame
    merged_rows = []
    for group_indices in groups:
        group = buy_entries.iloc[group_indices]
        merged = {
            "Date":      group.index[0],           # Use first entry's date
            "Close":     group["Close"].mean(),
            "RSI":       group["RSI"].mean(),
            "EMA":       group["EMA"].mean(),
            "Above_EMA": group["Above_EMA"].iloc[0],
            "Entries":   len(group_indices),        # How many were merged
        }
        for p in forward_periods:
            col = f"Return_{p}d"
            if col in group.columns:
                merged[col] = group[col].mean()
        merged_rows.append(merged)

    merged_df = pd.DataFrame(merged_rows)
    merged_df = merged_df.set_index("Date")
    merged_df.index = pd.DatetimeIndex(merged_df.index)
    return merged_df


def print_multi_period_stats(label, group, periods, labels):
    """
    Print avg return, median, and win rate for multiple forward periods
    in a compact table row format.

    NEW PYTHON CONCEPT — "dictionary comprehension":
      {key: value for key in iterable}
    It builds a dictionary in one line. We use it below to grab
    the column for each period and compute stats on it.
    """
    if len(group) == 0:
        print(f"  │  {label}")
        print(f"  │    No data points in this scenario")
        return

    print(f"  │  {label}")

    # Header row
    header = "  │    {:>18}".format("")
    for p in periods:
        header += f"  {labels[p]:>8}"
    print(header)

    # Avg return row
    row_avg = "  │    {'Avg return':>18}"
    # We have to use a workaround since we can't put braces in f-strings easily
    row_avg = "  │    " + f"{'Avg return':>18}"
    for p in periods:
        col = f"Return_{p}d"
        if col in group.columns and group[col].notna().sum() > 0:
            row_avg += f"  {group[col].mean():>+7.2f}%"
        else:
            row_avg += f"  {'N/A':>8}"
    print(row_avg)

    # Median row
    row_med = "  │    " + f"{'Median':>18}"
    for p in periods:
        col = f"Return_{p}d"
        if col in group.columns and group[col].notna().sum() > 0:
            row_med += f"  {group[col].median():>+7.2f}%"
        else:
            row_med += f"  {'N/A':>8}"
    print(row_med)

    # Win rate row
    row_win = "  │    " + f"{'Win rate (>0%)':>18}"
    for p in periods:
        col = f"Return_{p}d"
        if col in group.columns and group[col].notna().sum() > 0:
            wr = (group[col] > 0).mean() * 100
            row_win += f"  {wr:>7.1f}%"
        else:
            row_win += f"  {'N/A':>8}"
    print(row_win)

    # Sample size row
    row_n = "  │    " + f"{'Sample size':>18}"
    for p in periods:
        col = f"Return_{p}d"
        if col in group.columns:
            n = group[col].notna().sum()
            row_n += f"  {n:>8}"
        else:
            row_n += f"  {'N/A':>8}"
    print(row_n)


# ──────────────────────────────────────────────
# STEP 2: Main loop
# ──────────────────────────────────────────────

while True:
    print("\n" + "─" * 55)
    ticker = input('Enter a stock ticker (e.g. AAPL) or "quit" to exit: ').strip().upper()

    if ticker == "QUIT":
        print("Goodbye!")
        break

    years = input("How many years of history? (default 5): ").strip()
    years = int(years) if years else 5

    ema_input = input("EMA period in days? (default 89): ").strip()
    ema_period = int(ema_input) if ema_input else 89

    rsi_input = input("RSI threshold — above/below this number (default 30): ").strip()
    rsi_threshold = float(rsi_input) if rsi_input else 30.0

    # ──────────────────────────────────────────
    # STEP 3: Download data
    # ──────────────────────────────────────────

    print(f"\nDownloading {years} years of data for {ticker}...")

    end_date   = datetime.today()
    start_date = end_date - timedelta(days=years * 365)

    data = yf.download(ticker, start=start_date, end=end_date, progress=False)

    if data.empty:
        print(f"ERROR: No data found for '{ticker}'. Check the ticker symbol.")
        continue

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    print(f"Got {len(data)} trading days of data "
          f"({data.index[0].strftime('%Y-%m-%d')} → {data.index[-1].strftime('%Y-%m-%d')})")

    # ──────────────────────────────────────────
    # STEP 4: Calculate indicators
    # ──────────────────────────────────────────

    data["EMA"] = data["Close"].ewm(span=ema_period, adjust=False).mean()
    data["RSI"] = calculate_rsi(data["Close"], period=14)

    # Always calculate the three standard EMAs for the chart
    # (the user's chosen EMA above is used for the actual analysis logic)
    CHART_EMAS = {
        34:  {"color": "#39ff14", "label": "34 EMA", "type": "ema"},
        89:  {"color": "#ff6b35", "label": "89 EMA", "type": "ema"},
        200: {"color": "#a855f7", "label": "200 SMA", "type": "sma"},
    }
    for period, info in CHART_EMAS.items():
        if info["type"] == "sma":
            # SMA = simple average of the last N closing prices
            data[f"EMA_{period}"] = data["Close"].rolling(window=period).mean()
        else:
            data[f"EMA_{period}"] = data["Close"].ewm(span=period, adjust=False).mean()

    print(f"Calculated {ema_period}-day EMA (analysis), 34/89 EMAs, 200 SMA (chart), and 14-day RSI.")

    # ──────────────────────────────────────────
    # STEP 5: Calculate forward returns for ALL periods
    # ──────────────────────────────────────────
    # Instead of one forward period, we now loop through all of them.
    # Each creates a new column: Return_30d, Return_60d, Return_90d, Return_252d

    for p in FORWARD_PERIODS:
        future_col = f"Close_{p}d"
        return_col = f"Return_{p}d"
        data[future_col] = data["Close"].shift(-p)
        data[return_col]  = ((data[future_col] - data["Close"]) / data["Close"]) * 100

    print(f"Calculated forward returns for: {', '.join(PERIOD_LABELS[p] for p in FORWARD_PERIODS)}")

    # ──────────────────────────────────────────
    # STEP 6: Categorize into 4 scenarios
    # ──────────────────────────────────────────

    data["Above_EMA"] = data["Close"] > data["EMA"]
    data["RSI_Above"] = data["RSI"] > rsi_threshold

    # Use the shortest period (30d) as the baseline for filtering valid rows
    analysis = data.dropna(subset=["Return_30d", "RSI"])

    above_ema_rsi_above = analysis[(analysis["Above_EMA"]) & (analysis["RSI_Above"])]
    above_ema_rsi_below = analysis[(analysis["Above_EMA"]) & (~analysis["RSI_Above"])]
    below_ema_rsi_above = analysis[(~analysis["Above_EMA"]) & (analysis["RSI_Above"])]
    below_ema_rsi_below = analysis[(~analysis["Above_EMA"]) & (~analysis["RSI_Above"])]

    # ──────────────────────────────────────────
    # STEP 6b: Find Buy Zone entries
    # ──────────────────────────────────────────

    data["Buy_Signal"] = find_buy_zones(data["RSI"], rsi_threshold)
    raw_buy_entries = data[data["Buy_Signal"] & data["Return_30d"].notna()].copy()

    # Merge entries that are within 45 days of each other — they're
    # part of the same pullback and would overlap on the chart.
    buy_entries = merge_close_entries(raw_buy_entries, min_gap_days=45,
                                      forward_periods=FORWARD_PERIODS)

    # ──────────────────────────────────────────
    # STEP 7: Print results
    # ──────────────────────────────────────────

    print("\n" + "=" * 70)
    print(f"  {ticker} — {ema_period} EMA + RSI({rsi_threshold:.0f}) | Multi-Period Forward Performance")
    print("=" * 70)

    # Overall stats
    print(f"\n  OVERALL ({len(analysis)} trading days)")
    overall_header = f"  {'':>18}"
    for p in FORWARD_PERIODS:
        overall_header += f"  {PERIOD_LABELS[p]:>8}"
    print(overall_header)

    row = f"  {'Avg return':>18}"
    for p in FORWARD_PERIODS:
        col = f"Return_{p}d"
        valid = analysis[col].dropna()
        row += f"  {valid.mean():>+7.2f}%" if len(valid) > 0 else f"  {'N/A':>8}"
    print(row)

    row = f"  {'Median':>18}"
    for p in FORWARD_PERIODS:
        col = f"Return_{p}d"
        valid = analysis[col].dropna()
        row += f"  {valid.median():>+7.2f}%" if len(valid) > 0 else f"  {'N/A':>8}"
    print(row)

    # 4-way breakdown
    print(f"\n  ┌──────────────────────────────────────────────────────────────┐")
    print_multi_period_stats(
        f"ABOVE EMA + RSI > {rsi_threshold:.0f}  ({len(above_ema_rsi_above)} days)",
        above_ema_rsi_above, FORWARD_PERIODS, PERIOD_LABELS)
    print(f"  ├──────────────────────────────────────────────────────────────┤")
    print_multi_period_stats(
        f"ABOVE EMA + RSI ≤ {rsi_threshold:.0f}  ({len(above_ema_rsi_below)} days)",
        above_ema_rsi_below, FORWARD_PERIODS, PERIOD_LABELS)
    print(f"  ├──────────────────────────────────────────────────────────────┤")
    print_multi_period_stats(
        f"BELOW EMA + RSI > {rsi_threshold:.0f}  ({len(below_ema_rsi_above)} days)",
        below_ema_rsi_above, FORWARD_PERIODS, PERIOD_LABELS)
    print(f"  ├──────────────────────────────────────────────────────────────┤")
    print_multi_period_stats(
        f"BELOW EMA + RSI ≤ {rsi_threshold:.0f}  ({len(below_ema_rsi_below)} days)",
        below_ema_rsi_below, FORWARD_PERIODS, PERIOD_LABELS)
    print(f"  └──────────────────────────────────────────────────────────────┘")

    # ── Buy Zone Results ──
    print(f"\n  {'=' * 70}")
    print(f"  BUY ZONE ENTRIES (RSI crossed below {rsi_threshold:.0f})")
    print(f"  {'=' * 70}")

    if len(buy_entries) == 0:
        print(f"  No buy zone entries found in this period.")
    else:
        merged_note = ""
        if len(raw_buy_entries) > len(buy_entries):
            merged_note = f" (merged from {len(raw_buy_entries)} raw signals)"
        print(f"\n  Found {len(buy_entries)} distinct entry points{merged_note}:\n")

        # Summary stats across all periods
        summary_header = f"  {'':>18}"
        for p in FORWARD_PERIODS:
            summary_header += f"  {PERIOD_LABELS[p]:>8}"
        print(summary_header)

        row = f"  {'Avg return':>18}"
        for p in FORWARD_PERIODS:
            col = f"Return_{p}d"
            valid = buy_entries[col].dropna()
            row += f"  {valid.mean():>+7.2f}%" if len(valid) > 0 else f"  {'N/A':>8}"
        print(row)

        row = f"  {'Median':>18}"
        for p in FORWARD_PERIODS:
            col = f"Return_{p}d"
            valid = buy_entries[col].dropna()
            row += f"  {valid.median():>+7.2f}%" if len(valid) > 0 else f"  {'N/A':>8}"
        print(row)

        row = f"  {'Win rate':>18}"
        for p in FORWARD_PERIODS:
            col = f"Return_{p}d"
            valid = buy_entries[col].dropna()
            row += f"  {(valid > 0).mean() * 100:>7.1f}%" if len(valid) > 0 else f"  {'N/A':>8}"
        print(row)

        row = f"  {'Best':>18}"
        for p in FORWARD_PERIODS:
            col = f"Return_{p}d"
            valid = buy_entries[col].dropna()
            row += f"  {valid.max():>+7.2f}%" if len(valid) > 0 else f"  {'N/A':>8}"
        print(row)

        row = f"  {'Worst':>18}"
        for p in FORWARD_PERIODS:
            col = f"Return_{p}d"
            valid = buy_entries[col].dropna()
            row += f"  {valid.min():>+7.2f}%" if len(valid) > 0 else f"  {'N/A':>8}"
        print(row)

        # Detailed entry table
        period_headers = "".join(f" {PERIOD_LABELS[p]:>8}" for p in FORWARD_PERIODS)
        print(f"\n  {'Date':<12} {'Price':>9} {'RSI':>5} {'EMA':>7} {'#':>3}{period_headers}")
        print(f"  {'─'*12} {'─'*9} {'─'*5} {'─'*7} {'─'*3}" + "".join(f" {'─'*8}" for _ in FORWARD_PERIODS))

        for idx, row_data in buy_entries.iterrows():
            date_str = idx.strftime("%Y-%m-%d")
            price    = row_data["Close"]
            rsi_val  = row_data["RSI"]
            ema_pos  = "Above" if row_data["Above_EMA"] else "Below"
            n_merged = int(row_data["Entries"])

            returns_str = ""
            for p in FORWARD_PERIODS:
                col = f"Return_{p}d"
                val = row_data.get(col, np.nan)
                if pd.notna(val):
                    returns_str += f" {val:>+7.2f}%"
                else:
                    returns_str += f" {'N/A':>8}"

            print(f"  {date_str:<12} ${price:>8.2f} {rsi_val:>5.1f} {ema_pos:>7} {n_merged:>3}{returns_str}")

    # ──────────────────────────────────────────────────────────
    # STEP 8: Interactive dark-mode chart with Plotly
    # ──────────────────────────────────────────────────────────
    # Now 4 panels: Price+EMA, RSI, 30-day returns, and a
    # multi-period comparison bar chart for buy zone entries.

    # ── Dark mode colors ──
    BG_COLOR    = "#1a1a2e"
    PANEL_COLOR = "#16213e"
    TEXT_COLOR  = "#e0e0e0"
    GRID_COLOR  = "#2a2a4a"
    PRICE_COLOR = "#00d4ff"
    EMA_COLOR   = "#ff6b35"
    RSI_COLOR   = "#a855f7"
    GREEN       = "#39ff14"
    RED         = "#ff4d6a"
    BUY_MARKER  = "#ffea00"

    # Colors for each forward period in the multi-period chart
    PERIOD_COLORS = {30: "#00d4ff", 60: "#a855f7", 90: "#ff6b35", 252: "#39ff14"}

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.13, 0.13, 0.19],
        subplot_titles=[
            f"{ticker} — Price with {ema_period}-Day EMA",
            "RSI (14-Day)",
            "30-Day Forward Return (%)",
            "Buy Zone Entries — Multi-Period Returns"
        ]
    )

    # ═══════════════════════════════════════════
    # PANEL 1: Price + EMA + Buy Zone markers
    # ═══════════════════════════════════════════

    fig.add_trace(go.Scatter(
        x=data.index, y=data["Close"],
        name=f"{ticker} Close",
        line=dict(color=PRICE_COLOR, width=1.2),
        hovertemplate="%{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra></extra>"
    ), row=1, col=1)

    # Three EMA lines — click them in the legend to toggle on/off.
    for ema_p, ema_info in CHART_EMAS.items():
        col_name = f"EMA_{ema_p}"
        fig.add_trace(go.Scatter(
            x=data.index, y=data[col_name],
            name=ema_info["label"],
            line=dict(color=ema_info["color"], width=1.3, dash="dot"),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{ema_info['label']}: $%{{y:.2f}}<extra></extra>"
        ), row=1, col=1)

    # Green/red fill between price and the analysis EMA (user's chosen period)
    fig.add_trace(go.Scatter(
        x=data.index, y=data["EMA"],
        line=dict(width=0),
        showlegend=False, hoverinfo="skip"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["Close"].where(data["Close"] >= data["EMA"]),
        fill="tonexty",
        fillcolor="rgba(57, 255, 20, 0.07)",
        line=dict(width=0),
        showlegend=False, hoverinfo="skip"
    ), row=1, col=1)

    # Buy Zone markers with multi-period hover tooltips
    if len(buy_entries) > 0:
        hover_texts = []
        for idx, row_data in buy_entries.iterrows():
            ema_pos = "Above" if row_data["Above_EMA"] else "Below"
            n_merged = int(row_data["Entries"])
            merged_note = f"  ({n_merged} signals merged)" if n_merged > 1 else ""
            text = (
                f"<b>BUY ZONE ENTRY</b>{merged_note}<br>"
                f"Date: {idx.strftime('%Y-%m-%d')}<br>"
                f"Avg Entry Price: ${row_data['Close']:.2f}<br>"
                f"Avg RSI: {row_data['RSI']:.1f}<br>"
                f"EMA Position: {ema_pos}<br>"
                f"<br><b>Forward Returns:</b><br>"
            )
            for p in FORWARD_PERIODS:
                col = f"Return_{p}d"
                val = row_data.get(col, np.nan)
                lbl = PERIOD_LABELS[p]
                if pd.notna(val):
                    text += f"  {lbl}: {val:+.2f}%<br>"
                else:
                    text += f"  {lbl}: N/A (not enough data)<br>"
            hover_texts.append(text)

        fig.add_trace(go.Scatter(
            x=buy_entries.index, y=buy_entries["Close"],
            mode="markers",
            name=f"Buy Zone (RSI < {rsi_threshold:.0f})",
            marker=dict(symbol="diamond", size=12, color=BUY_MARKER,
                        line=dict(color="#333", width=1.5)),
            hovertemplate="%{text}<extra></extra>",
            text=hover_texts
        ), row=1, col=1)

    # ═══════════════════════════════════════════
    # PANEL 2: RSI
    # ═══════════════════════════════════════════

    fig.add_trace(go.Scatter(
        x=data.index, y=data["RSI"],
        name="RSI (14)", line=dict(color=RSI_COLOR, width=1),
        hovertemplate="%{x|%Y-%m-%d}<br>RSI: %{y:.1f}<extra></extra>"
    ), row=2, col=1)

    fig.add_hline(y=rsi_threshold, line_dash="dash", line_color=BUY_MARKER,
                  line_width=1, row=2, col=1,
                  annotation_text=f"Threshold ({rsi_threshold:.0f})",
                  annotation_font_color=BUY_MARKER, annotation_font_size=10)
    fig.add_hline(y=70, line_dash="dot", line_color=RED,
                  line_width=0.8, opacity=0.4, row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=GREEN,
                  line_width=0.8, opacity=0.4, row=2, col=1)

    # Buy zone fill
    fig.add_trace(go.Scatter(
        x=data.index, y=[rsi_threshold] * len(data),
        line=dict(width=0), showlegend=False, hoverinfo="skip"
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["RSI"].where(data["RSI"] < rsi_threshold, rsi_threshold),
        fill="tonexty", fillcolor="rgba(255, 234, 0, 0.15)",
        line=dict(width=0), name="Buy Zone", hoverinfo="skip"
    ), row=2, col=1)

    if len(buy_entries) > 0:
        fig.add_trace(go.Scatter(
            x=buy_entries.index, y=buy_entries["RSI"],
            mode="markers",
            marker=dict(symbol="diamond", size=10, color=BUY_MARKER,
                        line=dict(color="#333", width=1.5)),
            hovertemplate="%{text}<extra></extra>",
            text=hover_texts, showlegend=False
        ), row=2, col=1)

    # ═══════════════════════════════════════════
    # PANEL 3: 30-Day Forward returns (area chart)
    # ═══════════════════════════════════════════
    # With thousands of data points, bars become an unreadable mess.
    # An area chart with green fill above zero and red fill below
    # is much clearer at this density.

    # Positive returns — green area above zero
    pos_returns = analysis["Return_30d"].clip(lower=0)
    fig.add_trace(go.Scatter(
        x=analysis.index, y=pos_returns,
        fill="tozeroy",
        fillcolor="rgba(57, 255, 20, 0.45)",
        line=dict(color="#39ff14", width=0.5),
        name="Positive 30d",
        hovertemplate="%{x|%Y-%m-%d}<br>30d Return: %{y:+.2f}%<extra></extra>"
    ), row=3, col=1)

    # Negative returns — red area below zero
    neg_returns = analysis["Return_30d"].clip(upper=0)
    fig.add_trace(go.Scatter(
        x=analysis.index, y=neg_returns,
        fill="tozeroy",
        fillcolor="rgba(255, 77, 106, 0.45)",
        line=dict(color="#ff4d6a", width=0.5),
        name="Negative 30d",
        hovertemplate="%{x|%Y-%m-%d}<br>30d Return: %{y:+.2f}%<extra></extra>"
    ), row=3, col=1)

    # Mark buy zone entries as vertical lines on the returns panel
    if len(buy_entries) > 0:
        for idx, row_data in buy_entries.iterrows():
            fig.add_vline(
                x=idx.timestamp() * 1000,  # Plotly needs ms timestamp for date vlines
                line_dash="solid", line_color=BUY_MARKER,
                line_width=2, opacity=0.7, row=3, col=1
            )
        # Invisible scatter for the legend entry
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color=BUY_MARKER, width=2),
            name="Buy Zone Entry"
        ), row=3, col=1)

    fig.add_hline(y=0, line_color=TEXT_COLOR, line_width=0.5, opacity=0.5, row=3, col=1)
    overall_avg_30 = analysis["Return_30d"].mean()
    fig.add_hline(y=overall_avg_30, line_dash="dash", line_color="#4fc3f7",
                  line_width=1, row=3, col=1,
                  annotation_text=f"Overall Avg: {overall_avg_30:+.2f}%",
                  annotation_font_color="#4fc3f7", annotation_font_size=10)
    if len(buy_entries) > 0:
        bz_avg_30 = buy_entries["Return_30d"].mean()
        fig.add_hline(y=bz_avg_30, line_dash="dash", line_color=BUY_MARKER,
                      line_width=1, row=3, col=1,
                      annotation_text=f"Buy Zone Avg: {bz_avg_30:+.2f}%",
                      annotation_font_color=BUY_MARKER, annotation_font_size=10,
                      annotation_position="bottom left")

    # ═══════════════════════════════════════════
    # PANEL 4: Multi-period comparison for Buy Zone entries
    # ═══════════════════════════════════════════
    # This panel shows grouped bars for each buy zone entry,
    # one bar per forward period, so you can visually compare
    # how returns compound over time.

    if len(buy_entries) > 0:
        # To get clean side-by-side bars, we offset each period's x-position
        # by a few days. With 4 periods, we center them around the entry date.
        num_periods = len(FORWARD_PERIODS)
        bar_width_days = 8
        gap_days = 3
        total_group_width = bar_width_days * num_periods + gap_days * (num_periods - 1)
        offsets = []
        for i in range(num_periods):
            offset = -total_group_width / 2 + bar_width_days / 2 + i * (bar_width_days + gap_days)
            offsets.append(timedelta(days=offset))

        bar_width_ms = bar_width_days * 24 * 60 * 60 * 1000

        for i, p in enumerate(FORWARD_PERIODS):
            col = f"Return_{p}d"
            lbl = PERIOD_LABELS[p]
            valid = buy_entries[col].dropna()

            # Shift x-positions so bars don't overlap
            shifted_x = valid.index + offsets[i]

            fig.add_trace(go.Bar(
                x=shifted_x,
                y=valid,
                name=f"{lbl} Return",
                width=bar_width_ms,
                marker=dict(
                    color=PERIOD_COLORS.get(p, "#ffffff"),
                    opacity=1.0
                ),
                hovertemplate=(
                    f"<b>{lbl} Return</b><br>"
                    "%{x|%Y-%m-%d}<br>"
                    "Return: %{y:+.2f}%<extra></extra>"
                ),
                offsetgroup=None  # Disable Plotly's auto-grouping
            ), row=4, col=1)

        fig.add_hline(y=0, line_color=TEXT_COLOR, line_width=0.5,
                      opacity=0.5, row=4, col=1)
    else:
        # Empty placeholder if no buy entries
        fig.add_trace(go.Bar(
            x=[data.index[0]], y=[0],
            marker_color=PANEL_COLOR, showlegend=False, hoverinfo="skip"
        ), row=4, col=1)
        fig.add_annotation(
            text="No buy zone entries found",
            xref="x4", yref="y4",
            x=data.index[len(data)//2], y=0,
            showarrow=False, font=dict(color=TEXT_COLOR, size=14),
            row=4, col=1
        )

    # ═══════════════════════════════════════════
    # Apply dark mode layout
    # ═══════════════════════════════════════════

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=PANEL_COLOR,
        font=dict(color=TEXT_COLOR, size=12),
        title=dict(
            text=f"{ticker} — {ema_period} EMA + RSI Analysis (Multi-Period)",
            font=dict(size=18, color=TEXT_COLOR),
            x=0.5
        ),
        legend=dict(
            bgcolor="rgba(22, 33, 62, 0.8)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(size=10)
        ),
        hovermode="x unified",
        bargap=0.15,
        autosize=True,
        margin=dict(l=60, r=30, t=60, b=40),
    )

    for i in range(1, 5):
        fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False, row=i, col=1)
        fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, row=i, col=1)

    fig.update_yaxes(range=[0, 100], row=2, col=1)

    # Style subplot titles
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(size=13, color=TEXT_COLOR)

    fig.update_xaxes(title_text="Date", row=4, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="Return (%)", row=3, col=1)
    fig.update_yaxes(title_text="Return (%)", row=4, col=1)

    # Save as fullscreen dark HTML
    # write_html with full_html=False gives us just the chart div,
    # then we wrap it in our own HTML with dark background styling.
    chart_filename = f"{ticker}_ema_rsi_analysis.html"
    chart_div = fig.to_html(full_html=False, include_plotlyjs="cdn")

    full_html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{ticker} — EMA + RSI Analysis</title>
    <style>
        html, body {{
            margin: 0;
            padding: 0;
            background-color: {BG_COLOR};
            overflow: hidden;
            width: 100%;
            height: 100%;
        }}
        .chart-container {{
            width: 100vw;
            height: 100vh;
        }}
    </style>
</head>
<body>
    <div class="chart-container">
        {chart_div}
    </div>
    <script>
        function resizeChart() {{
            var gd = document.querySelector('.plotly-graph-div');
            if (gd) {{
                Plotly.relayout(gd, {{
                    width: window.innerWidth,
                    height: window.innerHeight
                }});
            }}
        }}
        window.addEventListener('load', resizeChart);
        window.addEventListener('resize', resizeChart);
    </script>
</body>
</html>"""

    with open(chart_filename, "w") as f:
        f.write(full_html)
    print(f"\nInteractive chart saved as '{chart_filename}'")

    filepath = os.path.abspath(chart_filename)
    webbrowser.open(f"file://{filepath}")
    print("Chart opened in your browser!")

    print(f"\nDone with {ticker}! Ready for the next one.")
