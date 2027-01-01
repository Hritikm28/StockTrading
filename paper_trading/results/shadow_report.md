# Shadow Grade: untraded predictions vs reality

_Generated 2027-01-01 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.72% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 127 (2026-07-01 to 2026-12-31), prices through 2027-01-01, 249 stocks priced
- Days the live trend gate allowed trading: 38

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | -1.52% | -10.26% |
| NIFTY, same timing | 4.58% | -9.95% |
| NIFTY buy and hold | 5.29% | |
| What the gated live system did | -0.71% | |

Excess of picks over NIFTY (same timing): **-6.1%**

## Per-cohort (20-day holds)

- Matured cohorts: 107 (about 5 independent)
- Average excess vs NIFTY after costs: -0.72%
- Cohorts that beat NIFTY: 49.5%
- t-stat (overlap-adjusted): -0.35
- Top-15 minus bottom-15: 1.85% per hold, positive 69.5% of days (t=1.1)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0976 | 0.1697 | — | 21 | 18.8% |
| resid_mom | 0.0557 | 0.1169 | — | 18 | 17.1% |
| quality | 0.0299 | 0.0959 | — | 21 | 17.1% |
| pead | 0.0389 | 0.0693 | — | 21 | 13.5% |
| momentum | 0.0307 | 0.058 | 0.81 | 105 | 59.3% |
| composite | 0.0426 | 0.0503 | 0.93 | 105 | — |
| hi52 | 0.0338 | 0.0479 | 0.65 | 105 | 46.0% |
| delivery_pct | 0.0473 | 0.0402 | 0.89 | 105 | 59.9% |
| mean_rev | 0.037 | 0.0262 | 0.38 | 105 | 31.2% |
| sector_mom | -0.0497 | -0.1067 | -1.41 | 105 | 28.9% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.2% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.2% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
