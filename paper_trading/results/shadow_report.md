# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-17 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.20% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 116 (2026-07-01 to 2026-12-16), prices through 2026-12-17, 246 stocks priced
- Days the live trend gate allowed trading: 27

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.58% | -10.26% |
| NIFTY, same timing | 5.96% | -9.95% |
| NIFTY buy and hold | 6.89% | |
| What the gated live system did | 3.42% | |

Excess of picks over NIFTY (same timing): **-3.38%**

## Per-cohort (20-day holds)

- Matured cohorts: 97 (about 4 independent)
- Average excess vs NIFTY after costs: -1.2%
- Cohorts that beat NIFTY: 46.4%
- t-stat (overlap-adjusted): -0.58
- Top-15 minus bottom-15: 1.67% per hold, positive 68.4% of days (t=0.94)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0677 | 0.1396 | — | 11 | 15.1% |
| quality | 0.0492 | 0.1158 | — | 11 | 13.2% |
| resid_mom | 0.0227 | 0.0468 | — | 8 | 13.3% |
| momentum | 0.0245 | 0.0455 | 0.6 | 95 | 60.0% |
| mean_rev | 0.0414 | 0.0446 | 0.67 | 95 | 31.8% |
| delivery_pct | 0.0413 | 0.0381 | 0.78 | 95 | 60.7% |
| composite | 0.0345 | 0.0379 | 0.67 | 95 | — |
| hi52 | 0.0193 | 0.0257 | 0.35 | 95 | 46.4% |
| pead | 0.0347 | 0.0256 | — | 11 | 11.9% |
| sector_mom | -0.0624 | -0.1189 | -1.55 | 95 | 29.4% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.0% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
