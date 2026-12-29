# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-28 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.73% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 123 (2026-07-01 to 2026-12-25), prices through 2026-12-28, 248 stocks priced
- Days the live trend gate allowed trading: 34

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 1.69% | -10.26% |
| NIFTY, same timing | 4.96% | -9.95% |
| NIFTY buy and hold | 5.77% | |
| What the gated live system did | 2.53% | |

Excess of picks over NIFTY (same timing): **-3.27%**

## Per-cohort (20-day holds)

- Matured cohorts: 104 (about 5 independent)
- Average excess vs NIFTY after costs: -0.73%
- Cohorts that beat NIFTY: 50.0%
- t-stat (overlap-adjusted): -0.34
- Top-15 minus bottom-15: 1.93% per hold, positive 70.6% of days (t=1.12)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0833 | 0.1648 | — | 18 | 17.6% |
| quality | 0.0488 | 0.113 | — | 18 | 15.8% |
| resid_mom | 0.0477 | 0.1114 | — | 15 | 15.8% |
| pead | 0.0507 | 0.0629 | — | 18 | 13.4% |
| momentum | 0.0307 | 0.0569 | 0.78 | 102 | 59.5% |
| composite | 0.04 | 0.0476 | 0.86 | 102 | — |
| hi52 | 0.0287 | 0.039 | 0.54 | 102 | 46.2% |
| delivery_pct | 0.0443 | 0.0373 | 0.81 | 102 | 60.2% |
| mean_rev | 0.0359 | 0.0306 | 0.45 | 102 | 31.4% |
| sector_mom | -0.052 | -0.116 | -1.57 | 102 | 29.1% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.5% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.2% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
