# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-08 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.59% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 109 (2026-07-01 to 2026-12-04), prices through 2026-12-07, 244 stocks priced
- Days the live trend gate allowed trading: 20

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 3.15% | -10.26% |
| NIFTY, same timing | 6.85% | -9.95% |
| NIFTY buy and hold | 7.98% | |
| What the gated live system did | 4.0% | |

Excess of picks over NIFTY (same timing): **-3.7%**

## Per-cohort (20-day holds)

- Matured cohorts: 88 (about 4 independent)
- Average excess vs NIFTY after costs: -1.59%
- Cohorts that beat NIFTY: 42.0%
- t-stat (overlap-adjusted): -0.72
- Top-15 minus bottom-15: 1.48% per hold, positive 65.1% of days (t=0.77)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0584 | 0.1048 | — | 2 | 12.3% |
| quality | 0.0867 | 0.0904 | — | 2 | 10.2% |
| momentum | 0.0278 | 0.0457 | 0.55 | 86 | 60.5% |
| mean_rev | 0.0351 | 0.0409 | 0.58 | 86 | 32.2% |
| composite | 0.0352 | 0.0364 | 0.59 | 86 | — |
| delivery_pct | 0.0379 | 0.0354 | 0.7 | 86 | 61.2% |
| hi52 | 0.0123 | 0.0016 | 0.02 | 86 | 46.8% |
| pead | 0.0296 | -0.0005 | — | 2 | 9.5% |
| sector_mom | -0.0689 | -0.1289 | -1.59 | 86 | 29.0% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.5% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |
| resid_mom | 0.0242 | — | — | 0 | 10.4% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
