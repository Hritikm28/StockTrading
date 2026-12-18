# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-18 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.13% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 117 (2026-07-01 to 2026-12-17), prices through 2026-12-18, 247 stocks priced
- Days the live trend gate allowed trading: 28

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 3.15% | -10.26% |
| NIFTY, same timing | 6.2% | -9.95% |
| NIFTY buy and hold | 7.18% | |
| What the gated live system did | 4.0% | |

Excess of picks over NIFTY (same timing): **-3.05%**

## Per-cohort (20-day holds)

- Matured cohorts: 98 (about 4 independent)
- Average excess vs NIFTY after costs: -1.13%
- Cohorts that beat NIFTY: 46.9%
- t-stat (overlap-adjusted): -0.54
- Top-15 minus bottom-15: 1.7% per hold, positive 68.8% of days (t=0.96)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0711 | 0.1401 | — | 12 | 15.5% |
| quality | 0.0518 | 0.1187 | — | 12 | 13.5% |
| resid_mom | 0.0298 | 0.0551 | — | 9 | 13.6% |
| momentum | 0.0264 | 0.0463 | 0.62 | 96 | 59.8% |
| mean_rev | 0.0393 | 0.044 | 0.67 | 96 | 31.6% |
| delivery_pct | 0.0411 | 0.0388 | 0.8 | 96 | 60.5% |
| composite | 0.036 | 0.0387 | 0.69 | 96 | — |
| pead | 0.0386 | 0.0287 | — | 12 | 12.2% |
| hi52 | 0.0213 | 0.028 | 0.38 | 96 | 46.3% |
| sector_mom | -0.0601 | -0.1198 | -1.57 | 96 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.7% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
