# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-01 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.45% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 105 (2026-07-01 to 2026-11-27), prices through 2026-11-30, 241 stocks priced
- Days the live trend gate allowed trading: 16

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 1.89% | -10.26% |
| NIFTY, same timing | 7.81% | -9.95% |
| NIFTY buy and hold | 8.93% | |
| What the gated live system did | 2.91% | |

Excess of picks over NIFTY (same timing): **-5.92%**

## Per-cohort (20-day holds)

- Matured cohorts: 84 (about 4 independent)
- Average excess vs NIFTY after costs: -1.45%
- Cohorts that beat NIFTY: 42.9%
- t-stat (overlap-adjusted): -0.65
- Top-15 minus bottom-15: 1.54% per hold, positive 65.9% of days (t=0.82)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| momentum | 0.015 | 0.046 | 0.53 | 82 | 61.2% |
| mean_rev | 0.0336 | 0.0397 | 0.53 | 82 | 32.7% |
| composite | 0.0269 | 0.0394 | 0.61 | 82 | — |
| delivery_pct | 0.0425 | 0.035 | 0.67 | 82 | 62.0% |
| hi52 | 0.0101 | -0.0025 | -0.03 | 82 | 47.3% |
| sector_mom | -0.0655 | -0.1222 | -1.5 | 82 | 29.2% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 62.3% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| mom_riskadj | -0.0068 | — | — | 0 | 10.6% |
| pead | -0.0003 | — | — | 0 | 7.8% |
| pledge | — | — | — | 0 | 0.1% |
| quality | 0.0467 | — | — | 0 | 8.4% |
| resid_mom | -0.0723 | — | — | 0 | 8.6% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
