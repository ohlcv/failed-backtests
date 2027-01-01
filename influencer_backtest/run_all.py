"""Run every catalog strategy on real MES data, apply the $1k-fit gates, save results."""
import sys, time, traceback
import numpy as np, pandas as pd
from catalog import specs, raw_count
from engine import evaluate
from smallacct import gate

SYM = "MES"   # primary tradable micro for a $1k account


def main():
    rows = []
    grid = specs()
    t0 = time.time()
    for k, s in enumerate(grid):
        base = dict(id=s["id"], strategy=s["src"], influencer=s["influencer"],
                    family=s["family"], note=s["note"], testable=s["testable"])
        if not s["testable"]:
            rows.append({**base, "n": 0, "verdict": "NOT TESTED", "reason": s["note"]})
            print(f"[{k+1:3}/{len(grid)}] {s['id']} {s['src'][:34]:34} -> NOT TESTED ({s['note']})")
            continue
        try:
            m, tr = evaluate(SYM, s["family"], s["params"], s["id"])
            if m.get("n", 0) < 1 or "win_rate" not in m:
                rows.append({**base, "n": m.get("n", 0), "verdict": "INSUFF",
                             "reason": f"only {m.get('n',0)} trades"})
                print(f"[{k+1:3}/{len(grid)}] {s['id']} {s['src'][:34]:34} -> INSUFF ({m.get('n',0)} trades)")
                continue
            gt = gate(m, SYM)
            rows.append({**base,
                         "n": m["n"], "win_rate": m["win_rate"], "pf_net": m["pf_net"],
                         "exp_usd": m["exp_usd"], "total_net": m["total_net"],
                         "maxdd_usd": m["maxdd_usd"], "sharpe": m["sharpe_daily"],
                         "tstat": m["tstat"], "worst_trade": m["worst_trade_usd"],
                         "avg_hold_min": m["avg_hold_min"], "gross_exp": m["gross_exp"],
                         "avg_fric": m["avg_fric"], "oos_exp": m.get("oos_exp"),
                         "is_exp": m.get("is_exp"),
                         "g1": gt["g1"], "g2": gt["g2"], "g3": gt["g3"], "g4": gt["g4"],
                         "verdict": "PASS" if gt["passes"] else ("INSUFF" if gt["insufficient"] else "FAIL"),
                         "reason": gt["reason"]})
            v = rows[-1]["verdict"]
            print(f"[{k+1:3}/{len(grid)}] {s['id']} {s['src'][:34]:34} {s['family'] or '':16} "
                  f"n={m['n']:>5} exp=${m['exp_usd']:+7.2f} PF={m['pf_net']:.2f} "
                  f"DD=${m['maxdd_usd']:>6.0f} -> {v}")
        except Exception as e:
            rows.append({**base, "n": -1, "verdict": "ERROR", "reason": str(e)[:120]})
            print(f"[{k+1:3}/{len(grid)}] {s['id']} {s['src'][:34]:34} -> ERROR {e}")
            traceback.print_exc()
    df = pd.DataFrame(rows)
    df.to_parquet("results.parquet")
    df.to_csv("results.csv", index=False)
    dt = time.time() - t0
    tested = df[df["verdict"].isin(["PASS", "FAIL"])]
    print("\n" + "=" * 70)
    print(f"sourced strategies : {raw_count()}   grid specs: {len(grid)}   ({dt:.0f}s)")
    print(f"tested (n>=30)     : {len(tested)}")
    print(f"  PASS $1k-fit     : {(df['verdict']=='PASS').sum()}")
    print(f"  FAIL             : {(df['verdict']=='FAIL').sum()}")
    print(f"  INSUFF sample    : {(df['verdict']=='INSUFF').sum()}")
    print(f"  NOT TESTED       : {(df['verdict']=='NOT TESTED').sum()}")
    print(f"  ERROR            : {(df['verdict']=='ERROR').sum()}")
    print("saved results.parquet / results.csv")
    return df


if __name__ == "__main__":
    main()
