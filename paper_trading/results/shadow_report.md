# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-21 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.04% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 118 (2026-07-01 to 2026-12-18), prices through 2026-12-21, 247 stocks priced
- Days the live trend gate allowed trading: 29

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.12% | -10.26% |
| NIFTY, same timing | 5.58% | -9.95% |
| NIFTY buy and hold | 6.48% | |
| What the gated live system did | 2.96% | |

Excess of picks over NIFTY (same timing): **-3.46%**

## Per-cohort (20-day holds)

- Matured cohorts: 99 (about 4 independent)
- Average excess vs NIFTY after costs: -1.04%
- Cohorts that beat NIFTY: 47.5%
- t-stat (overlap-adjusted): -0.49
- Top-15 minus bottom-15: 1.74% per hold, positive 69.1% of days (t=0.99)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0711 | 0.1414 | — | 13 | 15.8% |
| quality | 0.0518 | 0.125 | — | 13 | 13.9% |
| resid_mom | 0.0298 | 0.0617 | — | 10 | 14.0% |
| momentum | 0.0264 | 0.0475 | 0.64 | 97 | 59.8% |
| mean_rev | 0.0393 | 0.0448 | 0.69 | 97 | 31.6% |
| composite | 0.036 | 0.0395 | 0.71 | 97 | — |
| delivery_pct | 0.0411 | 0.0377 | 0.78 | 97 | 60.4% |
| pead | 0.0386 | 0.0304 | — | 13 | 12.4% |
| hi52 | 0.0213 | 0.0289 | 0.4 | 97 | 46.3% |
| sector_mom | -0.0601 | -0.1222 | -1.6 | 97 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.7% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
