# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-23 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.85% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 120 (2026-07-01 to 2026-12-22), prices through 2026-12-23, 248 stocks priced
- Days the live trend gate allowed trading: 31

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.44% | -10.26% |
| NIFTY, same timing | 5.46% | -9.95% |
| NIFTY buy and hold | 6.33% | |
| What the gated live system did | 3.28% | |

Excess of picks over NIFTY (same timing): **-3.02%**

## Per-cohort (20-day holds)

- Matured cohorts: 102 (about 5 independent)
- Average excess vs NIFTY after costs: -0.85%
- Cohorts that beat NIFTY: 49.0%
- t-stat (overlap-adjusted): -0.4
- Top-15 minus bottom-15: 1.86% per hold, positive 70.0% of days (t=1.07)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0819 | 0.1575 | — | 16 | 16.5% |
| quality | 0.0579 | 0.1244 | — | 16 | 14.6% |
| resid_mom | 0.043 | 0.0905 | — | 13 | 14.7% |
| momentum | 0.03 | 0.0534 | 0.72 | 100 | 59.5% |
| pead | 0.048 | 0.0497 | — | 16 | 12.8% |
| composite | 0.0388 | 0.0436 | 0.79 | 100 | — |
| delivery_pct | 0.0419 | 0.0369 | 0.79 | 100 | 60.2% |
| mean_rev | 0.038 | 0.0367 | 0.55 | 100 | 31.4% |
| hi52 | 0.0255 | 0.0342 | 0.48 | 100 | 46.1% |
| sector_mom | -0.0551 | -0.1195 | -1.61 | 100 | 29.2% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.5% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
