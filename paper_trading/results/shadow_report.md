# Shadow Grade: untraded predictions vs reality

_Generated 2026-12-24 by shadow_grader.py. Grades every evening ranking since 2026-07-01, whether or not the trend gate let it trade. Entry at next-day open, 20-day holds, 0.4% round-trip costs._

## Verdict: **NO_EDGE**

Top-15 picks trailed NIFTY by 0.77% per 20-day hold after costs. The ranking is not adding value over simply holding the index.

- Signal days graded: 121 (2026-07-01 to 2026-12-23), prices through 2026-12-24, 248 stocks priced
- Days the live trend gate allowed trading: 32

## If we had traded every pick (top-15, ignoring the gate)

| | Return | Max drawdown |
|---|---|---|
| Shadow top picks (net) | 2.24% | -10.26% |
| NIFTY, same timing | 4.55% | -9.95% |
| NIFTY buy and hold | 5.31% | |
| What the gated live system did | 3.08% | |

Excess of picks over NIFTY (same timing): **-2.31%**

## Per-cohort (20-day holds)

- Matured cohorts: 103 (about 5 independent)
- Average excess vs NIFTY after costs: -0.77%
- Cohorts that beat NIFTY: 49.5%
- t-stat (overlap-adjusted): -0.36
- Top-15 minus bottom-15: 1.91% per hold, positive 70.3% of days (t=1.1)

## Which signals actually predict? (rank IC vs NIFTY-relative forward return)

| Signal | IC 5d | IC 20d | t 20d | days | coverage |
|---|---|---|---|---|---|
| mom_riskadj | 0.0835 | 0.1632 | — | 17 | 16.9% |
| quality | 0.054 | 0.119 | — | 17 | 15.0% |
| resid_mom | 0.0458 | 0.1037 | — | 14 | 15.1% |
| pead | 0.0512 | 0.0578 | — | 17 | 13.0% |
| momentum | 0.0306 | 0.0556 | 0.75 | 101 | 59.5% |
| composite | 0.0395 | 0.0459 | 0.83 | 101 | — |
| delivery_pct | 0.043 | 0.037 | 0.8 | 101 | 60.2% |
| hi52 | 0.0269 | 0.0359 | 0.5 | 101 | 46.2% |
| mean_rev | 0.037 | 0.0339 | 0.51 | 101 | 31.4% |
| sector_mom | -0.0537 | -0.1186 | -1.61 | 101 | 29.2% |
| bulk_deal | — | — | — | 0 | 0.6% |
| corp_event | — | — | — | 0 | 0.0% |
| fii_dii | — | — | — | 0 | 60.5% |
| fo_ban | — | — | — | 0 | 0.3% |
| insider | — | — | — | 0 | 0.2% |
| pledge | — | — | — | 0 | 0.1% |

_IC of 0.02-0.05 is a tradeable edge, above 0.05 is strong, negative means the signal points the wrong way. |t| below 2 means the number could easily be luck._
