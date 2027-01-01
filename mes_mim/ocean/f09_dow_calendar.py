#!/usr/bin/env python3
"""OCEAN family f09_dow_calendar — calendar conditioning of a plain ORB base (MES 1-lot).

VERDICT: DEAD. No calendar bucket passes the survival bar, the 2010-2016 vs
2017-2022 half-split, or the +/-1-day definition-shift plateau demand.

Base engine (exact, causal):
  * OR = first 6 five-min bars (09:30-10:00): or_hi / or_lo from omni2_lib.
  * From bar 6 through bar 76, the FIRST bar whose CLOSE > or_hi -> LONG, or
    CLOSE < or_lo -> SHORT, entered at that bar's close (market, slippage in
    friction). One trade per day. No ER gate (family spec: plain base).
  * Optional stop: entry -/+ max(stop_mult*ATR(entry bar), FLOOR=5pt), house
    style (omni4_preserve.py). Checked intrabar only on bars strictly AFTER
    the entry bar. fric("stop") = 0.66 pt.
  * Otherwise ride to the 16:00 close: exit at bar-77 close, fric("eod")=0.66.
  * Sessions independent; no intraday state crosses days.

Calendar conditioning (computed from the exchange session calendar, known
ex-ante, on the FULL session list before window filtering):
  * dow        : weekday of the session (Mon..Fri)
  * mpos/mneg  : session rank from month start / month end (1-indexed)
  * gap        : calendar days since previous session (>=3 => post-weekend,
                 includes post-holiday)
Filters tested: single-DOW, month-start first-N, month-end last-N,
post-weekend. Config = (stop_mult, calendar filter). 16 configs total.

Windows: dev = dates <= 2022-12-31, holdout = 2023-01-01.., all = everything.
Defaults = PRE-REGISTERED config (best-of-family, still DEAD on dev):
  month-end last-3 sessions, stop_mult=2.0.
"""
import sys, json, argparse, math
sys.path.insert(0, "data/mes_mim")
import numpy as np, pandas as pd
import omni2_lib as L
from omni2_lib import ORN, FLOOR, fric, DPP

# ---------------- PRE-REGISTERED CONFIG (defaults; family verdict = DEAD) ----------------
PRE = dict(stop=2.0, filt="mneg3")

# full sweep actually run during dev exploration (order preserved):
SWEEP = [
    # Stage A: base engine, no calendar filter (4)
    dict(stop=None, filt="all"), dict(stop=1.5, filt="all"),
    dict(stop=2.0, filt="all"),  dict(stop=2.5, filt="all"),
    # Stage B: calendar slices on stop=2.0 base (8)
    dict(stop=2.0, filt="dow0"), dict(stop=2.0, filt="dow1"),
    dict(stop=2.0, filt="dow2"), dict(stop=2.0, filt="dow3"),
    dict(stop=2.0, filt="dow4"),
    dict(stop=2.0, filt="mpos3"), dict(stop=2.0, filt="mneg3"),
    dict(stop=2.0, filt="postwknd"),
    # Stage C: month-end definition shifts + stop neighbors (4)
    dict(stop=2.0, filt="mneg2"), dict(stop=2.0, filt="mneg4"),
    dict(stop=1.5, filt="mneg3"), dict(stop=2.5, filt="mneg3"),
]

DOWNM = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def build_cal(S_all):
    """Calendar features from the full session calendar (known ex-ante)."""
    by_month = {}
    for s in S_all:
        d = s["date"]
        by_month.setdefault((d.year, d.month), []).append(d)
    cal = {}
    for ym, ds in by_month.items():
        n = len(ds)
        for j, d in enumerate(ds):
            cal[d] = dict(mpos=j + 1, mneg=n - j)
    prev = None
    for s in S_all:
        d = s["date"]
        cal[d]["gap"] = (d - prev).days if prev else 99
        cal[d]["dow"] = d.weekday()
        prev = d
    return cal


def keep(date, filt, cal):
    f = cal[date]
    if filt == "all":
        return True
    if filt.startswith("dow"):
        return f["dow"] == int(filt[3])
    if filt.startswith("mpos"):
        return f["mpos"] <= int(filt[4:])
    if filt.startswith("mneg"):
        return f["mneg"] <= int(filt[4:])
    if filt == "postwknd":
        return f["gap"] >= 3
    raise ValueError(filt)


def sim_day(s, stop):
    """Plain ORB breakout, one trade/day, ride to close. Causal per docstring."""
    h, l, c, atr = s["h"], s["l"], s["c"], s["atr"]
    orh, orl = s["or_hi"], s["or_lo"]
    if not (orh > orl):
        return None
    pos = 0; entry = sl = np.nan; ebar = -1
    for b in range(ORN, 78):
        if pos != 0 and b > ebar:
            if stop is not None:
                hit = (l[b] <= sl) if pos > 0 else (h[b] >= sl)
                if hit:
                    return (s["date"], pos * (sl - entry) - fric("stop"), "stop")
            if b == 77:
                return (s["date"], pos * (c[77] - entry) - fric("eod"), "eod")
            continue
        if pos == 0 and b < 77:
            side = 1 if c[b] > orh else (-1 if c[b] < orl else 0)
            if side:
                pos = side; entry = c[b]; ebar = b
                if stop is not None:
                    sl = entry - side * max(stop * atr[b], FLOOR)
    return None


def run(S, stop, filt, cal):
    rows = []
    for s in S:
        if not keep(s["date"], filt, cal):
            continue
        r = sim_day(s, stop)
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows, columns=["date", "pts", "kind"])


def stats(tr):
    out = dict(net_usd=0.0, mar=0.0, trades=0, hit=0.0, maxdd_usd=0.0,
               yearly={}, top3_month_share=float("nan"), expectancy_pts=0.0,
               yrs_pos=0, n_yrs=0, max_yr_share=float("nan"),
               h1_usd=0.0, h2_usd=0.0)
    if len(tr) == 0:
        return out
    tr = tr.sort_values("date").reset_index(drop=True)
    usd = tr["pts"].to_numpy() * DPP
    net = float(usd.sum())
    eq = np.cumsum(usd)
    dd = float((eq - np.maximum.accumulate(eq)).min())
    dts = pd.to_datetime(tr["date"].astype(str))
    yr = dts.dt.year.to_numpy()
    ys = pd.Series(usd).groupby(yr).sum()
    ms = pd.Series(usd).groupby(dts.dt.strftime("%Y-%m").to_numpy()).sum()
    out.update(
        net_usd=round(net, 2),
        mar=round(net / abs(dd), 3) if dd < 0 else float("inf"),
        trades=int(len(tr)),
        hit=round(float((tr["pts"] > 0).mean()), 4),
        maxdd_usd=round(dd, 2),
        yearly={str(int(k)): round(float(v), 2) for k, v in ys.items()},
        top3_month_share=round(float(ms.nlargest(3).sum() / net), 3) if net > 0 else float("nan"),
        expectancy_pts=round(float(tr["pts"].mean()), 4),
        yrs_pos=int((ys > 0).sum()), n_yrs=int(len(ys)),
        max_yr_share=round(float(ys.max() / net), 3) if net > 0 else float("nan"),
        h1_usd=round(float(usd[yr <= 2016].sum()), 2),
        h2_usd=round(float(usd[yr >= 2017].sum()), 2),
    )
    return out


def survival(st):
    return (st["net_usd"] > 0
            and st["mar"] >= 1.0
            and st["trades"] >= 80
            and st["n_yrs"] > 0 and st["yrs_pos"] / st["n_yrs"] >= 0.60
            and not math.isnan(st["max_yr_share"]) and st["max_yr_share"] <= 0.50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--stop", type=float, default=PRE["stop"],
                    help="ATR stop multiple; <=0 => no stop")
    ap.add_argument("--filt", default=PRE["filt"],
                    help="all | dow0..dow4 | mposN | mnegN | postwknd")
    a = ap.parse_args()
    stop = None if (a.stop is not None and a.stop <= 0) else a.stop

    S_all = L.load()
    cal = build_cal(S_all)          # calendar features from full session list (ex-ante)
    if a.window == "dev":
        S = [s for s in S_all if str(s["date"]) <= "2022-12-31"]
    elif a.window == "holdout":
        S = [s for s in S_all if str(s["date"]) >= "2023-01-01"]
    else:
        S = S_all
    print(f"f09_dow_calendar  window={a.window}  sessions={len(S)}")
    print("FAMILY VERDICT: DEAD (no calendar bucket survives half-split + "
          "definition-shift + survival bar; see sweep)")

    cfg = dict(stop=stop, filt=a.filt)
    st = stats(run(S, cfg["stop"], cfg["filt"], cal))
    print(f"\n== CONFIG {cfg} (pre-registered = month-end last3, stop 2.0xATR) ==")
    print(f"net_usd={st['net_usd']:.0f}  MAR={st['mar']}  trades={st['trades']}  "
          f"hit={st['hit']:.1%}  maxDD={st['maxdd_usd']:.0f}  exp_pts={st['expectancy_pts']}")
    print(f"yearly: {st['yearly']}")
    print(f"yrs_pos={st['yrs_pos']}/{st['n_yrs']}  max_yr_share={st['max_yr_share']}  "
          f"top3_month_share={st['top3_month_share']}")
    print(f"half-split: 2010-2016=${st['h1_usd']:.0f}  2017-2022=${st['h2_usd']:.0f}")
    print(f"survival_bar_pass={survival(st)}")

    out = {k: st[k] for k in ["net_usd", "mar", "trades", "hit", "maxdd_usd",
                              "yearly", "top3_month_share", "expectancy_pts"]}
    if isinstance(out["mar"], float) and math.isinf(out["mar"]):
        out["mar"] = None
    path = f"data/f09_dow_calendar_{a.window}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"wrote {path}")

    # ---- full sweep table: DEV ONLY ----
    if a.window == "dev":
        print(f"\n== FULL SWEEP (dev only) — {len(SWEEP)} configs "
              f"(4 base + 8 calendar slices + 4 month-end shift/stop checks) ==")
        print(f"{'stop':>4} {'filter':>8} | {'trades':>6} {'net$':>8} {'MAR':>6} {'hit%':>5} "
              f"{'maxDD$':>8} {'yrs+':>5} {'maxYr%':>6} {'H1$10-16':>9} {'H2$17-22':>9} "
              f"{'exp_pts':>7}")
        for cf in SWEEP:
            r = stats(run(S, cf["stop"], cf["filt"], cal))
            mys = "  nan" if math.isnan(r["max_yr_share"]) else f"{r['max_yr_share']:.2f}"
            sp = "none" if cf["stop"] is None else f"{cf['stop']:.1f}"
            fn = cf["filt"]
            if fn.startswith("dow"):
                fn = DOWNM[int(fn[3])]
            tag = " <== PRE (best-of-family, DEAD)" if (cf["stop"] == PRE["stop"]
                                                        and cf["filt"] == PRE["filt"]) else ""
            print(f"{sp:>4} {fn:>8} | {r['trades']:>6} {r['net_usd']:>8.0f} {r['mar']:>6.2f} "
                  f"{100*r['hit']:>5.1f} {r['maxdd_usd']:>8.0f} {r['yrs_pos']:>2}/{r['n_yrs']:<2} "
                  f"{mys:>6} {r['h1_usd']:>9.0f} {r['h2_usd']:>9.0f} "
                  f"{r['expectancy_pts']:>7.3f}{tag}")
        print("\nkill notes:")
        print(" * base ORB-ride-to-close is deeply net-negative on dev at every stop.")
        print(" * best slice mneg3 (month-end last3): fails MAR>=1 (0.52), fails yrs+ "
              "(5/13=38%<60%), fails max_yr_share (2.17>0.50; 2022 alone=+$2651 of +$1220 net).")
        print(" * half-split persistence FAIL: 2010-2016 negative at every stop "
              "(-$970..-$1583); all profit is 2017-2022 (really 2020+2022 vol regime).")
        print(" * +/-1-day definition shift FAIL: last2=-$800 (sign flip), last4=+$804.")
        print(" * DOW: best day Thu +$263 MAR 0.12, neighbors Wed -$2153 / Fri -$1532 => needle.")
        print(" * post-weekend -$1778, month-start first3 -$1003: both negative.")
        print(" * mechanism check: 'month-end rebalancing flow' predicts persistence across "
              "vol regimes; observed profit is a 2020/2022 breakout-regime artifact => falsified.")


if __name__ == "__main__":
    main()
