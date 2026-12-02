# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-02 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.61% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 106 (2026-07-01 to 2026-11-30), prices through 2026-12-02, 241 stocks priced
- Days the live trend gate allowed trading: 17

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 1.94% | -10.26% |
| NIFTY, same timing | 5.9% | -9.95% |
| NIFTY buy and hold | 6.93% | |
| What the gated live system did | 2.9% | |

Excess of picks over NIFTY (same timing): **-3.96%**

## Per-cohort (20-day holds)

- Matured cohorts: 86 (about 4 independent)
- Average excess vs NIFTY after costs: -1.61%
- Cohorts that beat NIFTY: 41.9%
- t-stat (overlap-adjusted): -0.72
- Top-15 minus bottom-15: 1.37% per hold, positive 64.3% of days (t=0.72)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| momentum | 0.0208 | 0.0458 | 0.54 | 84 | 61.2% |
| mean_rev | 0.0389 | 0.0395 | 0.54 | 84 | 32.7% |
| composite | 0.0297 | 0.0383 | 0.61 | 84 | — |
| delivery_pct | 0.0403 | 0.0348 | 0.68 | 84 | 62.0% |
| hi52 | 0.0067 | -0.0042 | -0.06 | 84 | 47.3% |
| sector_mom | -0.0671 | -0.1298 | -1.56 | 84 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 62.3% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| mom_riskadj | 0.0223 | — | — | 0 | 11.1% |
| pead | 0.0084 | — | — | 0 | 8.3% |
| pledge | — | — | — | 0 | 0.1% |
| quality | 0.0801 | — | — | 0 | 8.9% |
| resid_mom | -0.024 | — | — | 0 | 9.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
