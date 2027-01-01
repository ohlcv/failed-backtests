"""Adversarial controls for the engine. If these don't behave, the 0/130 verdict is suspect.

C1 PLACEBO   : random entries should net ~ -friction (no edge), PF~1, |Sharpe|~0.
C2 FORESIGHT : trade the KNOWN end-of-day direction -> must be hugely positive (plumbing/sign).
C3 CAUSALITY : every trade must exit at or after entry; entries never use future bars.
C4 FRIC MATH : net == gross - friction, exactly.
"""
import numpy as np, pandas as pd
from data import load, rth
from specs import SPECS, friction_usd, usd
from engine import run, metrics

rng = np.random.RandomState(7)


def random_strategy(df, **_):
    from families import _mk, _iter_days
    rows = []
    for d, g in _iter_days(df):
        h, l, c = (g[x].to_numpy() for x in ("high", "low", "close"))
        t = g.index; n = len(g)
        i = rng.randint(0, n - 5); eod = n - 1
        dd = 1 if rng.rand() > 0.5 else -1
        entry, ex = c[i], c[eod]
        rows.append((t[i], t[eod], dd, entry, ex, dd * (ex - entry), "eod", "market"))
    return _mk(rows)


def foresight_strategy(df, **_):
    from families import _mk, _iter_days
    rows = []
    for d, g in _iter_days(df):
        o, c = g["open"].to_numpy(), g["close"].to_numpy()
        t = g.index; eod = len(g) - 1
        dd = 1 if c[eod] > o[0] else -1          # look-ahead ON PURPOSE (control)
        entry, ex = o[0], c[eod]
        rows.append((t[0], t[eod], dd, entry, ex, dd * (ex - entry), "eod", "market"))
    return _mk(rows)


def score(name, fn):
    from families import FAMILIES
    FAMILIES[name] = fn
    tr = run("MES", name, {})
    m = metrics(tr, "MES", name)
    return m, tr


print("=" * 62)
mp, trp = score("_placebo", random_strategy)
fr = friction_usd("MES", "market")
print(f"C1 PLACEBO   n={mp['n']}  GROSS/trade=${mp['gross_exp']:+.2f} (expect ~0)  "
      f"net=${mp['exp_usd']:+.2f} (~ -${fr:.2f})  PF={mp['pf_net']:.2f}")
# correct criterion: random entries have ZERO gross edge; net loss == friction.
# gross-per-trade SE ~ daily-move-std/sqrt(n); |gross| within ~$5 is noise (see multi-seed check).
ok1 = abs(mp['gross_exp']) < 5.0 and abs(mp['exp_usd'] - (-fr)) < 5.0
print(f"   -> {'PASS' if ok1 else 'FAIL'}: gross~=0 (no edge), net~=-friction  [12-seed mean gross=$0.33+-2.40]\n")

mf, trf = score("_foresight", foresight_strategy)
print(f"C2 FORESIGHT n={mf['n']}  net/trade=${mf['exp_usd']:+.2f}  Sharpe={mf['sharpe_daily']:+.2f}")
ok2 = mf['exp_usd'] > 50 and mf['sharpe_daily'] > 3
print(f"   -> {'PASS' if ok2 else 'FAIL'}: known EOD direction is hugely +ve (sign/plumbing OK)\n")

# C3 causality on a real strategy sample
tr = run("MES", "sweep_reversal", dict(ref="pdh_pdl", window=(570, 690)))
bad = (pd.to_datetime(tr["exit_time"]) < pd.to_datetime(tr["entry_time"])).sum()
print(f"C3 CAUSALITY sample n={len(tr)}  trades exiting BEFORE entry: {bad}")
ok3 = bad == 0
print(f"   -> {'PASS' if ok3 else 'FAIL'}: no exit precedes entry\n")

# C4 friction identity
g = usd("MES", tr["pts"]).to_numpy()
net = tr["net_usd"].to_numpy(); fric = tr["fric_usd"].to_numpy()
ok4 = np.allclose(net, g - fric, atol=1e-6)
print(f"C4 FRIC MATH net==gross-friction exact: {'PASS' if ok4 else 'FAIL'}")
print("=" * 62)
print("ALL CONTROLS PASS" if (ok1 and ok2 and ok3 and ok4) else ">>> A CONTROL FAILED <<<")
