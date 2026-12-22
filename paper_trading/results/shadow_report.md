# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-22 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.93% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 119 (2026-07-01 to 2026-12-21), prices through 2026-12-22, 247 stocks priced
- Days the live trend gate allowed trading: 30

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 1.71% | -10.26% |
| NIFTY, same timing | 5.22% | -9.95% |
| NIFTY buy and hold | 6.08% | |
| What the gated live system did | 2.55% | |

Excess of picks over NIFTY (same timing): **-3.51%**

## Per-cohort (20-day holds)

- Matured cohorts: 101 (about 5 independent)
- Average excess vs NIFTY after costs: -0.93%
- Cohorts that beat NIFTY: 48.5%
- t-stat (overlap-adjusted): -0.44
- Top-15 minus bottom-15: 1.81% per hold, positive 69.7% of days (t=1.04)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0749 | 0.148 | — | 15 | 16.2% |
| quality | 0.0567 | 0.1257 | — | 15 | 14.3% |
| resid_mom | 0.0365 | 0.0782 | — | 12 | 14.4% |
| momentum | 0.0281 | 0.0508 | 0.69 | 99 | 59.8% |
| pead | 0.0421 | 0.0442 | — | 15 | 12.7% |
| composite | 0.0374 | 0.0418 | 0.76 | 99 | — |
| mean_rev | 0.0383 | 0.0392 | 0.59 | 99 | 31.6% |
| delivery_pct | 0.0419 | 0.0379 | 0.8 | 99 | 60.4% |
| hi52 | 0.0234 | 0.0328 | 0.45 | 99 | 46.3% |
| sector_mom | -0.058 | -0.12 | -1.6 | 99 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.7% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
