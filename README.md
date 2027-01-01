# Failed backtests

Trading ideas that were tested and did not work. Nothing in here is traded.

Each idea had to get through a set of gates. Most died on the second one: they lost money once real costs were included.

## The gates

| # | Gate | What an idea had to show |
|---|---|---|
| 1 | **No peeking** | Every decision uses only data that was available at that moment. Pass marks are fixed before looking at results |
| 2 | **Costs** | It still makes money per trade after commission and slippage |
| 3 | **Enough trades** | At least 30 trades, or 80 in the stricter intraday tests. Fewer than that can be luck |
| 4 | **Unseen data** | It also makes money on years that were not used to design it |
| 5 | **Steady over time** | In the stricter intraday tests: at least 60% of years positive, and no single year makes more than half of the profit |
| 6 | **Survivable** | The account gets through the worst drop, and one stop costs less than 25% of it. The stricter tests also need a yearly return at least as big as the worst drop |
| 7 | **Beats a control** | It does better than random picks, simply holding, or the same signal turned around |
| 8 | **Not one lucky setting** | Nearby settings work too, and the number of versions tried counts against it |

Not every script runs all eight. The gates were added over time, and each project used the ones that fit it.

## The failures

| Folder | Idea | Where it died |
|---|---|---|
| `influencer_backtest/` | 130 strategies taught by trading influencers, on a $1,000 account | **0 of 130 passed.** 108 lost money after costs. The other 22 had drops of $3,700 to $11,000 |
| `box_theory/` | Fading the edges of yesterday's range | 0 of 36 versions made money. It lost even before costs |
| `mnq_vbo/` | Breakouts from the average price (VWAP) | 0 of 432 versions were positive in both the design years and the unseen years |
| `ict_engine/`, `mes_mim/` `ict_*` | ICT / "smart money" setups with a confidence score | The best grade only about broke even after costs (profit factor 0.98) |
| `judas_sentinel/` | False move before the real one ("Judas swing") | 145 trades in 7 years for +$141. All of it came from 2019 |
| `founder_etf/` | Buying founder-led companies when they are weak | 28.2% a year, but holding all 10 stocks made 32.4%. The signal turned around did just as well |
| `alpha_lab/` | Developer activity on GitHub predicting crypto prices | Too few coins to show anything |
| `mes_mim/ocean/f09` | Trading only on certain weekdays or calendar days | No calendar group passed |
| `mes_mim/ocean/f10` | Following or fading one very large bar | All 25 versions failed |

## Notes

- No price data is included. Scripts expect it in a `data/` folder.
- This is an archive, not a working program. Some scripts need helper files that are not included (for example `omni2_lib` in `mes_mim/ocean/`), so not all of them run. `judas_sentinel/selftest.py` runs without any data.
- The influencer strategies are our own reading of publicly taught ideas. A failed test is not a statement about the people who teach them.
- Nothing in here can place an order, and nothing here is financial advice.
- These are backtests of specific rules. A failure here means that version did not work, not that every version is impossible.
