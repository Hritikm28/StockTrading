# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-10 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.42% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 111 (2026-07-01 to 2026-12-08), prices through 2026-12-09, 244 stocks priced
- Days the live trend gate allowed trading: 22

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 4.06% | -10.26% |
| NIFTY, same timing | 7.02% | -9.95% |
| NIFTY buy and hold | 8.15% | |
| What the gated live system did | 4.92% | |

Excess of picks over NIFTY (same timing): **-2.96%**

## Per-cohort (20-day holds)

- Matured cohorts: 91 (about 4 independent)
- Average excess vs NIFTY after costs: -1.42%
- Cohorts that beat NIFTY: 44.0%
- t-stat (overlap-adjusted): -0.65
- Top-15 minus bottom-15: 1.62% per hold, positive 66.3% of days (t=0.85)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0655 | 0.1758 | — | 5 | 13.2% |
| quality | 0.0861 | 0.1437 | — | 5 | 11.1% |
| resid_mom | 0.0274 | 0.0917 | — | 2 | 11.3% |
| momentum | 0.0281 | 0.0478 | 0.59 | 89 | 60.5% |
| mean_rev | 0.035 | 0.0463 | 0.66 | 89 | 32.1% |
| composite | 0.0356 | 0.0382 | 0.64 | 89 | — |
| delivery_pct | 0.0377 | 0.0327 | 0.66 | 89 | 61.2% |
| pead | 0.0322 | 0.0269 | — | 5 | 10.3% |
| hi52 | 0.0126 | 0.0096 | 0.13 | 89 | 46.8% |
| sector_mom | -0.0699 | -0.123 | -1.54 | 89 | 29.2% |
| bulk_deal | — | — | — | 0 | 0.5% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.5% |
| fo_ban | — | — | — | 0 | 0.2% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
