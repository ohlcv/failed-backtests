"""All strategy, instrument, and cost parameters in one place."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class InstrumentSpec:
    symbol: str          # traded / reference instrument label
    tick: float          # minimum price increment
    multiplier: float    # $ per index point (MES=5, MNQ=2, MYM=0.5)


@dataclass
class Config:
    # --- instruments -----------------------------------------------------
    # signal = the instrument we trade; reference = the SMT counterpart
    signal: InstrumentSpec = field(default_factory=lambda: InstrumentSpec("MES", 0.25, 5.0))
    reference: InstrumentSpec = field(default_factory=lambda: InstrumentSpec("MNQ", 0.25, 2.0))

    # --- session (all times America/New_York) ----------------------------
    window_start: str = "08:30"   # Judas hunt window open
    window_end: str = "11:00"     # no new sweeps/arming/orders after this
    flat_time: str = "15:55"      # force-flat any open position
    tz: str = "America/New_York"

    # --- 1H liquidity pools ----------------------------------------------
    pool_fractal_k: int = 2       # 1H swing needs k bars each side (confirms k hours later)
    pool_max_age_hours: int = 48  # drop pools older than this

    # --- Judas sweep + rejection -----------------------------------------
    reject_bars: int = 3          # 1m closes to get back inside the raided level

    # --- SMT divergence ---------------------------------------------------
    smt_tol_min: int = 15         # reference must NOT have swept its own pool within
                                  # this many minutes before the signal sweep (through decision time)

    # --- Market Structure Shift + FVG entry -------------------------------
    swing_k_1m: int = 2           # 1m fractal half-width for MSS reference swings
    mss_expiry_bars: int = 45     # bars after arming for MSS to print, else reset
    fvg_wait_bars: int = 5        # bars after MSS for an FVG to appear in the leg
    order_ttl_bars: int = 30      # cancel unfilled limit after this many bars

    # --- risk / exits ------------------------------------------------------
    stop_buffer_ticks: int = 2    # stop beyond the Judas extreme
    rr: float = 2.0               # target = entry +/- rr * risk
    max_setups_per_day: int = 2
    contracts: int = 1

    # --- costs (per contract) ----------------------------------------------
    commission_per_side: float = 0.62
    slip_ticks_market: int = 1    # slippage on stop / time-exit market orders

    # --- research toggles ---------------------------------------------------
    smt_mode: str = "divergence"  # "divergence" (require), "invert" (require confluence,
                                  # placebo control), "off" (no SMT filter)
