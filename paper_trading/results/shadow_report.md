# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-06 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.64% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 109 (2026-07-01 to 2026-12-04), prices through 2026-12-04, 244 stocks priced
- Days the live trend gate allowed trading: 20

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.26% | -10.26% |
| NIFTY, same timing | 5.98% | -9.95% |
| NIFTY buy and hold | 7.05% | |
| What the gated live system did | 3.13% | |

Excess of picks over NIFTY (same timing): **-3.72%**

## Per-cohort (20-day holds)

- Matured cohorts: 87 (about 4 independent)
- Average excess vs NIFTY after costs: -1.64%
- Cohorts that beat NIFTY: 41.4%
- t-stat (overlap-adjusted): -0.74
- Top-15 minus bottom-15: 1.38% per hold, positive 64.7% of days (t=0.73)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0521 | 0.1126 | — | 1 | 12.3% |
| momentum | 0.027 | 0.046 | 0.55 | 85 | 60.5% |
| mean_rev | 0.0372 | 0.0402 | 0.56 | 85 | 32.2% |
| composite | 0.0348 | 0.0366 | 0.58 | 85 | — |
| quality | 0.086 | 0.0356 | — | 1 | 10.2% |
| delivery_pct | 0.0385 | 0.0348 | 0.69 | 85 | 61.2% |
| hi52 | 0.0109 | -0.0016 | -0.02 | 85 | 46.8% |
| pead | 0.022 | -0.014 | — | 1 | 9.5% |
| sector_mom | -0.0678 | -0.1292 | -1.57 | 85 | 29.0% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.5% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |
| resid_mom | 0.0193 | — | — | 0 | 10.4% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
