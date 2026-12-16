# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-16 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 1.27% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 115 (2026-07-01 to 2026-12-15), prices through 2026-12-16, 246 stocks priced
- Days the live trend gate allowed trading: 26

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 1.32% | -10.26% |
| NIFTY, same timing | 5.96% | -9.95% |
| NIFTY buy and hold | 6.92% | |
| What the gated live system did | 2.15% | |

Excess of picks over NIFTY (same timing): **-4.64%**

## Per-cohort (20-day holds)

- Matured cohorts: 96 (about 4 independent)
- Average excess vs NIFTY after costs: -1.27%
- Cohorts that beat NIFTY: 45.8%
- t-stat (overlap-adjusted): -0.61
- Top-15 minus bottom-15: 1.65% per hold, positive 68.1% of days (t=0.92)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0673 | 0.1444 | — | 10 | 14.7% |
| quality | 0.0526 | 0.1163 | — | 10 | 12.8% |
| momentum | 0.0236 | 0.0453 | 0.59 | 94 | 60.0% |
| mean_rev | 0.0395 | 0.0449 | 0.67 | 94 | 31.7% |
| resid_mom | 0.0175 | 0.04 | — | 7 | 12.9% |
| delivery_pct | 0.0412 | 0.0386 | 0.78 | 94 | 60.7% |
| composite | 0.0335 | 0.0373 | 0.65 | 94 | — |
| pead | 0.032 | 0.0239 | — | 10 | 11.6% |
| hi52 | 0.0174 | 0.0232 | 0.32 | 94 | 46.4% |
| sector_mom | -0.0629 | -0.1187 | -1.53 | 94 | 29.3% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 61.0% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.1% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
