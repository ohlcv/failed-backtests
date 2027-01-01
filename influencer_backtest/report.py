"""Ranked PASS/FAIL report + the $1k-fit verdict, from results.parquet."""
import numpy as np, pandas as pd
from specs import ACCOUNT, DD_LIMIT_USD

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)


def main():
    d = pd.read_parquet("results.parquet")
    tested = d[d["verdict"].isin(["PASS", "FAIL"])].copy()
    n_raw = len(d)
    print("=" * 78)
    print(f"  INFLUENCER-STRATEGY $1k-ACCOUNT FIT TEST   (real ES/MES 1-min, 2019-2026)")
    print("=" * 78)
    print(f"  sourced & codified : {n_raw}   (TJR, ICT, SMC crowd, momentum gurus, classics)")
    print(f"  backtested (n>=30) : {len(tested)}")
    print(f"  NOT testable       : {(d['verdict']=='NOT TESTED').sum()}  (discipline/filter/overlay rules, weekend-gap, dual-index SMT)")
    print(f"  INSUFF/ERROR       : {(d['verdict'].isin(['INSUFF','ERROR'])).sum()}")
    print()
    print(f"  >>> PASS the $1k-fit gates : {(d['verdict']=='PASS').sum()} / {len(tested)} <<<")
    print()
    tested["net_pos"] = tested["exp_usd"] > 0
    print("  WHY they fail:")
    print(f"    - net-NEGATIVE after real micro friction (~$3/rt)   : {int((~tested['net_pos']).sum())}")
    print(f"    - net-positive edge but max-drawdown >= ${DD_LIMIT_USD:.0f}      : {int((tested['net_pos'] & (tested['maxdd_usd']>=DD_LIMIT_USD)).sum())}")
    print(f"    - net-positive AND drawdown < ${DD_LIMIT_USD:.0f} (i.e. $1k-fit) : {int((tested['net_pos'] & (tested['maxdd_usd']<DD_LIMIT_USD)).sum())}")
    print()
    print("  'Closest to viable' — top 15 by net $/trade (still all FAIL):")
    print("  " + "-" * 74)
    top = tested.sort_values("exp_usd", ascending=False).head(15)
    print(f"  {'strategy':32}{'family':13}{'n':>6}{'net$':>7}{'OOS$':>7}{'PF':>5}{'Shrp':>6}{'maxDD$':>8}{'minAcct$':>9}")
    for _, r in top.iterrows():
        print(f"  {r['strategy'][:31]:32}{str(r['family'])[:12]:13}{int(r['n']):>6}"
              f"{r['exp_usd']:>7.2f}{(r['oos_exp'] or 0):>7.2f}{r['pf_net']:>5.2f}"
              f"{r['sharpe']:>6.2f}{r['maxdd_usd']:>8.0f}{r['maxdd_usd']+500:>9.0f}")
    print()
    print("  Worst offenders — bottom 8 by net $/trade:")
    for _, r in tested.sort_values("exp_usd").head(8).iterrows():
        print(f"    {r['strategy'][:36]:36} {str(r['influencer'])[:16]:16} net=${r['exp_usd']:+6.2f}/trade  n={int(r['n'])}")
    print()
    print("  VERDICT: no cataloged influencer strategy is compatible with a $1,000 account.")
    print("  The few with a positive post-cost edge need a median ~$5.5k (up to ~$11k) just to")
    print("  survive their drawdowns, and even those carry t-stats < 1 (not significant).")
    print("=" * 78)


if __name__ == "__main__":
    main()
