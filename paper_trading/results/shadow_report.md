# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-30 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.70% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 125 (2026-07-01 to 2026-12-29), prices through 2026-12-30, 249 stocks priced
- Days the live trend gate allowed trading: 36

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 0.48% | -10.26% |
| NIFTY, same timing | 3.79% | -9.95% |
| NIFTY buy and hold | 4.47% | |
| What the gated live system did | 1.31% | |

Excess of picks over NIFTY (same timing): **-3.31%**

## Per-cohort (20-day holds)

- Matured cohorts: 105 (about 5 independent)
- Average excess vs NIFTY after costs: -0.7%
- Cohorts that beat NIFTY: 50.5%
- t-stat (overlap-adjusted): -0.33
- Top-15 minus bottom-15: 1.91% per hold, positive 70.9% of days (t=1.12)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0941 | 0.1667 | — | 19 | 18.2% |
| resid_mom | 0.059 | 0.1161 | — | 16 | 16.5% |
| quality | 0.0337 | 0.1091 | — | 19 | 16.4% |
| pead | 0.0509 | 0.0686 | — | 19 | 13.4% |
| momentum | 0.0328 | 0.0578 | 0.8 | 103 | 59.3% |
| composite | 0.043 | 0.0489 | 0.89 | 103 | — |
| hi52 | 0.0316 | 0.0419 | 0.58 | 103 | 46.0% |
| delivery_pct | 0.0463 | 0.0383 | 0.84 | 103 | 59.9% |
| mean_rev | 0.0365 | 0.0268 | 0.39 | 103 | 31.2% |
| sector_mom | -0.0525 | -0.114 | -1.55 | 103 | 29.0% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.2% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.2% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
