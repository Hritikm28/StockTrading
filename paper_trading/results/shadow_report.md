# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-15 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.32% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 115 (2026-07-01 to 2026-12-15), prices through 2026-12-15, 246 stocks priced
- Days the live trend gate allowed trading: 26

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.54% | -10.26% |
| NIFTY, same timing | 6.81% | -9.95% |
| NIFTY buy and hold | 7.89% | |
| What the gated live system did | 3.38% | |

Excess of picks over NIFTY (same timing): **-4.27%**

## Per-cohort (20-day holds)

- Matured cohorts: 95 (about 4 independent)
- Average excess vs NIFTY after costs: -1.32%
- Cohorts that beat NIFTY: 45.3%
- t-stat (overlap-adjusted): -0.62
- Top-15 minus bottom-15: 1.65% per hold, positive 67.7% of days (t=0.91)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0705 | 0.153 | — | 9 | 14.7% |
| quality | 0.0608 | 0.1188 | — | 9 | 12.8% |
| momentum | 0.0242 | 0.0457 | 0.59 | 93 | 60.0% |
| mean_rev | 0.0379 | 0.045 | 0.66 | 93 | 31.7% |
| resid_mom | 0.0189 | 0.0427 | — | 6 | 12.9% |
| delivery_pct | 0.0402 | 0.0378 | 0.76 | 93 | 60.7% |
| composite | 0.0339 | 0.0374 | 0.65 | 93 | — |
| pead | 0.0347 | 0.0275 | — | 9 | 11.6% |
| hi52 | 0.0158 | 0.0212 | 0.29 | 93 | 46.4% |
| sector_mom | -0.0619 | -0.1188 | -1.51 | 93 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.0% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
