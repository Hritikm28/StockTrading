# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-12 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.37% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 113 (2026-07-01 to 2026-12-10), prices through 2026-12-11, 245 stocks priced
- Days the live trend gate allowed trading: 24

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.97% | -10.26% |
| NIFTY, same timing | 6.9% | -9.95% |
| NIFTY buy and hold | 7.98% | |
| What the gated live system did | 3.82% | |

Excess of picks over NIFTY (same timing): **-3.93%**

## Per-cohort (20-day holds)

- Matured cohorts: 93 (about 4 independent)
- Average excess vs NIFTY after costs: -1.37%
- Cohorts that beat NIFTY: 45.2%
- t-stat (overlap-adjusted): -0.64
- Top-15 minus bottom-15: 1.65% per hold, positive 67.0% of days (t=0.89)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0671 | 0.1726 | — | 7 | 14.0% |
| quality | 0.0754 | 0.133 | — | 7 | 12.0% |
| resid_mom | 0.0211 | 0.0656 | — | 4 | 12.1% |
| mean_rev | 0.0357 | 0.0476 | 0.69 | 91 | 31.9% |
| momentum | 0.0256 | 0.0476 | 0.6 | 91 | 60.2% |
| composite | 0.0344 | 0.0382 | 0.65 | 91 | — |
| delivery_pct | 0.0397 | 0.0349 | 0.7 | 91 | 61.0% |
| pead | 0.0324 | 0.033 | — | 7 | 11.0% |
| hi52 | 0.0125 | 0.0162 | 0.22 | 91 | 46.6% |
| sector_mom | -0.0661 | -0.1218 | -1.55 | 91 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.3% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
