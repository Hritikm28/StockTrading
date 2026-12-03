# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-03 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.61% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 107 (2026-07-01 to 2026-12-02), prices through 2026-12-03, 241 stocks priced
- Days the live trend gate allowed trading: 18

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.63% | -10.26% |
| NIFTY, same timing | 5.79% | -9.95% |
| NIFTY buy and hold | 6.84% | |
| What the gated live system did | 3.47% | |

Excess of picks over NIFTY (same timing): **-3.16%**

## Per-cohort (20-day holds)

- Matured cohorts: 86 (about 4 independent)
- Average excess vs NIFTY after costs: -1.61%
- Cohorts that beat NIFTY: 41.9%
- t-stat (overlap-adjusted): -0.72
- Top-15 minus bottom-15: 1.37% per hold, positive 64.3% of days (t=0.72)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| momentum | 0.0244 | 0.0458 | 0.54 | 84 | 61.2% |
| mean_rev | 0.0396 | 0.0396 | 0.55 | 84 | 32.7% |
| composite | 0.0324 | 0.0382 | 0.61 | 84 | — |
| delivery_pct | 0.0393 | 0.0348 | 0.68 | 84 | 62.0% |
| hi52 | 0.0082 | -0.0042 | -0.06 | 84 | 47.4% |
| sector_mom | -0.0685 | -0.1298 | -1.56 | 84 | 29.2% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 62.3% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| mom_riskadj | 0.038 | — | — | 0 | 11.6% |
| pead | 0.0143 | — | — | 0 | 8.7% |
| pledge | — | — | — | 0 | 0.1% |
| quality | 0.0851 | — | — | 0 | 9.4% |
| resid_mom | 0.0006 | — | — | 0 | 9.6% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
