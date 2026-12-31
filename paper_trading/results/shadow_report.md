# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-31 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.71% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 126 (2026-07-01 to 2026-12-30), prices through 2026-12-31, 249 stocks priced
- Days the live trend gate allowed trading: 37

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | -1.59% | -10.26% |
| NIFTY, same timing | 4.69% | -9.95% |
| NIFTY buy and hold | 5.43% | |
| What the gated live system did | -0.78% | |

Excess of picks over NIFTY (same timing): **-6.28%**

## Per-cohort (20-day holds)

- Matured cohorts: 106 (about 5 independent)
- Average excess vs NIFTY after costs: -0.71%
- Cohorts that beat NIFTY: 50.0%
- t-stat (overlap-adjusted): -0.34
- Top-15 minus bottom-15: 1.88% per hold, positive 70.2% of days (t=1.11)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.095 | 0.1682 | — | 20 | 18.5% |
| resid_mom | 0.0585 | 0.1165 | — | 17 | 16.8% |
| quality | 0.0293 | 0.1024 | — | 20 | 16.8% |
| pead | 0.0489 | 0.0702 | — | 20 | 13.4% |
| momentum | 0.0323 | 0.0579 | 0.81 | 104 | 59.3% |
| composite | 0.043 | 0.0496 | 0.91 | 104 | — |
| hi52 | 0.0325 | 0.045 | 0.61 | 104 | 46.0% |
| delivery_pct | 0.0473 | 0.039 | 0.86 | 104 | 59.9% |
| mean_rev | 0.036 | 0.0263 | 0.38 | 104 | 31.3% |
| sector_mom | -0.0516 | -0.1107 | -1.49 | 104 | 28.9% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.2% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.2% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
