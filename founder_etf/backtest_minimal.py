#!/usr/bin/env python3
"""
Founder Accumulation ETF - Minimal Working Backtest
=====================================================
Simple version: buy founder stocks when momentum is low, hold for month.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

FOUNDER_STOCKS = ['NVDA', 'TSLA', 'META', 'AMZN', 'GOOG', 'MSFT', 'AAPL', 'NFLX']
HOLDINGS = 5

print("\n" + "="*70)
print(" FOUNDER ACCUMULATION ETF — BACKTEST")
print("="*70)

# Fetch prices
print("\n[*] Fetching prices...")
prices = {}
for ticker in FOUNDER_STOCKS:
    try:
        df = yf.download(ticker, start='2015-01-01', end='2026-08-10', progress=False)
        if len(df) > 0 and 'Close' in df.columns:
            prices[ticker] = df['Close'].copy()
            print(f"  {ticker}: {len(df)} bars")
    except Exception as e:
        print(f"  {ticker}: failed ({e})")

print(f"\n[+] Loaded {len(prices)} tickers")

if len(prices) < 4:
    print("[-] Not enough tickers. Exiting.\n")
    exit(1)

# Get rebalance dates (monthly, 3rd Friday)
def get_rebalance_dates(prices_df, start='2015-01-01', end='2026-08-10'):
    dates = []
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    current = start.replace(day=1)

    while current <= end:
        fridays = [d for d in pd.date_range(start=current.replace(day=1),
                                           end=(current + pd.DateOffset(months=1)).replace(day=1),
                                           freq='W-FRI')]
        if len(fridays) >= 3:
            third_friday = fridays[2]
            if start <= third_friday <= end:
                # Find nearest trading date
                trading_dates = prices_df.index
                nearest = trading_dates[trading_dates >= third_friday]
                if len(nearest) > 0:
                    dates.append(nearest[0])

        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

    return sorted(set(dates))

# Combine prices into a DataFrame
prices_df = pd.DataFrame({ticker: prices[ticker] for ticker in prices})
prices_df = prices_df.dropna(how='all', axis=0)  # Remove days with no data

rebalance_dates = get_rebalance_dates(prices_df)
print(f"\n[+] Found {len(rebalance_dates)} rebalance dates\n")

# Backtest
print("[*] Running backtest...\n")
portfolio_value = 1000.0
positions = {}
trades = []
daily_values = []
pv_history = []

for date in prices_df.index:
    # Rebalance?
    if date in rebalance_dates:
        # Get momentum scores (negative momentum = accumulation signal)
        scores = {}
        for ticker in prices:
            try:
                hist = prices[ticker][:date]
                if len(hist) >= 90:
                    # 90-day momentum
                    ret_90d = (hist.iloc[-1] / hist.iloc[-90]) - 1.0
                    # Std dev of returns
                    vol = hist.pct_change().std()
                    # Score: low momentum (negative), high vol (low conviction)
                    score = -ret_90d / max(vol, 0.01)
                    scores[ticker] = score
            except:
                pass

        # Rank top 5
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:HOLDINGS]

        # Liquidate old, buy new
        new_positions = {}
        cash = portfolio_value

        for ticker in positions:
            if ticker in prices_df.columns:
                try:
                    price = float(prices_df.loc[:date, ticker].iloc[-1])
                    shares = positions[ticker]
                    cash += shares * price
                except:
                    pass

        for ticker, score in ranked:
            if ticker in prices_df.columns:
                try:
                    price = float(prices_df.loc[:date, ticker].iloc[-1])
                    shares = (cash / HOLDINGS) / price
                    new_positions[ticker] = shares
                except:
                    pass

        positions = new_positions
        portfolio_value = cash

    # Daily P&L
    pv = 0
    for ticker in positions:
        if ticker in prices_df.columns:
            try:
                price = float(prices_df.loc[:date, ticker].iloc[-1])
                pv += positions[ticker] * price
            except:
                pass

    pv_history.append(pv)
    daily_values.append({'date': date, 'value': pv})

# Stats
pv_array = np.array(pv_history)
returns = np.diff(pv_array) / (pv_array[:-1] + 1e-6)

annual_return = (pv_array[-1] / pv_array[0]) ** (252 / len(returns)) - 1
annual_vol = np.std(returns) * np.sqrt(252)
sharpe = annual_return / (annual_vol + 1e-6)

# Max DD
cummax = np.maximum.accumulate(pv_array)
dd = (pv_array - cummax) / (cummax + 1e-6)
max_dd = np.min(dd)
calmar = annual_return / (abs(max_dd) + 1e-6)

skew = pd.Series(returns).skew()
total_return = (pv_array[-1] / pv_array[0]) - 1

print("="*70)
print("BACKTEST RESULTS (2015-2026)")
print("="*70)
print(f"Total Return:     {total_return:>8.2%}")
print(f"Annual Return:    {annual_return:>8.2%}")
print(f"Annual Vol:       {annual_vol:>8.2%}")
print(f"Sharpe Ratio:     {sharpe:>8.2f}")
print(f"Max Drawdown:     {max_dd:>8.2%}")
print(f"Calmar Ratio:     {calmar:>8.2f}")
print(f"Skew:             {skew:>8.2f}")
print("="*70)
print()

# Decision
if annual_return > 0 and sharpe > 0.5 and max_dd > -0.20:
    print("✓ BACKTEST PASSED — Ready to run live with $1K")
    print("   Next: Execute real Form 4 data backtest\n")
else:
    print("✗ BACKTEST MARGINAL — Adjust signal before going live\n")
