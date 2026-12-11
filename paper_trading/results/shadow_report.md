# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-11 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.39% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 112 (2026-07-01 to 2026-12-09), prices through 2026-12-10, 244 stocks priced
- Days the live trend gate allowed trading: 23

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 3.54% | -10.26% |
| NIFTY, same timing | 6.08% | -9.95% |
| NIFTY buy and hold | 7.14% | |
| What the gated live system did | 4.39% | |

Excess of picks over NIFTY (same timing): **-2.54%**

## Per-cohort (20-day holds)

- Matured cohorts: 92 (about 4 independent)
- Average excess vs NIFTY after costs: -1.39%
- Cohorts that beat NIFTY: 44.6%
- t-stat (overlap-adjusted): -0.64
- Top-15 minus bottom-15: 1.63% per hold, positive 66.7% of days (t=0.87)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0675 | 0.1791 | — | 6 | 13.6% |
| quality | 0.0836 | 0.1382 | — | 6 | 11.6% |
| resid_mom | 0.0252 | 0.0804 | — | 3 | 11.7% |
| momentum | 0.0272 | 0.048 | 0.6 | 90 | 60.5% |
| mean_rev | 0.0366 | 0.0468 | 0.67 | 90 | 32.1% |
| composite | 0.0352 | 0.0384 | 0.65 | 90 | — |
| pead | 0.0331 | 0.033 | — | 6 | 10.7% |
| delivery_pct | 0.0383 | 0.0327 | 0.66 | 90 | 61.2% |
| hi52 | 0.0123 | 0.0128 | 0.18 | 90 | 46.8% |
| sector_mom | -0.0681 | -0.1212 | -1.53 | 90 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.5% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
