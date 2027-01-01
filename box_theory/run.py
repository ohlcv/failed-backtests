"""
M4 — Robustness suite for The Box Theory.
  1. Base config full-period.
  2. Inversion placebo (flip the John Wick direction).
  3. Cost ladder (0x / 1x / 2x drag).
  4. Parameter sweep (give the strategy its best honest shot).
  5. Best-config IS(2010-19)/OOS(2020-26) + inversion of the best config.
"""
import pandas as pd, numpy as np, itertools
from concurrent.futures import ProcessPoolExecutor
import strategy as S
from strategy import Params, backtest
from metrics import summarize, print_row

BARS = pd.read_parquet("data/bars5.parquet")
BOXES = pd.read_parquet("data/boxes.parquet")

IS_END = pd.Timestamp("2020-01-01", tz="America/New_York")


def run_cfg(kw):
    p = Params(**kw)
    tr = backtest(BARS, BOXES, p)
    return kw, tr


def split(tr):
    if len(tr) == 0:
        return tr, tr
    is_ = tr[tr.day < IS_END]; oos = tr[tr.day >= IS_END]
    return is_, oos


def cost_variant(tr, mult):
    """Re-price commission+slippage. Base already has 1x baked; approximate
    scaling by adjusting per-leg drag. We rebuild drag = mult*base."""
    if len(tr) == 0:
        return tr
    t = tr.copy()
    # base drag per trade ~ n_legs*(commission + entry/exit slippage).
    # entry slippage 1 tick + exit slippage(stop/eod) already in prices; here we
    # add/remove commission & a slippage proxy = n_legs * (COMM + 2*tickval) * (mult-1)
    per_leg = S.COMMISSION_RT + 2 * S.TICK_VAL
    t["pnl_usd"] = t["pnl_usd"] - (mult - 1.0) * t["n_legs"] * per_leg
    return t


if __name__ == "__main__":
    print("="*96)
    print("BASE CONFIG (5m wick, mid+runner, wick-tail stop, qualifier ON)")
    print("="*96)
    _, base = run_cfg({})
    print_row(summarize(base, "base full 2010-26"))
    bi, bo = split(base)
    print_row(summarize(bi, "  base IS 2010-19"))
    print_row(summarize(bo, "  base OOS 2020-26"))

    print("\n--- INVERSION PLACEBO (flip John Wick direction) ---")
    _, inv = run_cfg({"invert": True})
    print_row(summarize(inv, "inverted full"))

    print("\n--- COST LADDER (base config) ---")
    for m in [0.0, 1.0, 2.0]:
        print_row(summarize(cost_variant(base, m), f"cost x{m:.0f}"))

    print("\n" + "="*96)
    print("PARAMETER SWEEP — searching for ANY profitable honest config")
    print("="*96)
    grid = {
        "wick_ratio": [0.5, 1.0, 2.0],
        "stop_mode": ["wick", "box"],
        "target_mode": ["mid_runner", "opposite", "r_mult"],
        "use_qualifier": [True, False],
    }
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    print(f"{len(combos)} configs...")
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for kw, tr in ex.map(run_cfg, combos):
            s = summarize(tr, str(kw))
            i_, o_ = split(tr)
            s["net_IS"] = summarize(i_)["net"]; s["net_OOS"] = summarize(o_)["net"]
            s["PF_OOS"] = summarize(o_)["PF"]
            results.append(s)
    R = pd.DataFrame(results).sort_values("net", ascending=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    cols = ["label","trades","net","avg","win%","PF","sharpe","maxDD","calmar","net_IS","net_OOS","PF_OOS"]
    print("\nTOP 10 by full-period net:")
    print(R[cols].head(10).to_string(index=False))
    print("\nBEST config by OOS net:")
    print(R.sort_values("net_OOS", ascending=False)[cols].head(5).to_string(index=False))
    R.to_parquet("data/sweep.parquet")
    print("\nsaved sweep.parquet")
