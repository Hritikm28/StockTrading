# Factor Lab: ten-year test of the portfolio rules

_Generated 2026-12-01 by factor_lab.py. Period 2016-11-24 to 2026-12-01, 3286 stocks from NSE's daily bhav copies, including those that later collapsed or were delisted (no survivorship bias). Same rules as the live paper portfolio: top 15 (max 4 per industry), monthly replacement with a top-30 buffer, trend gate, 0.22% cost per side._

Price returns only, for the strategy and NIFTY alike. After-tax figures are estimates: strategy gains taxed at 20% each year, NIFTY held throughout and taxed 12.5% once at the end.

| Variant | CAGR | After tax | NIFTY | NIFTY after tax | Excess | Max fall | Sharpe | Turnover/yr | Months beating NIFTY | Chance it's skill |
|---|---|---|---|---|---|---|---|---|---|---|
| Live rule with 20 stocks instead of 15 | 14.62% | 11.85% | 12.6% | 11.58% | **+2.02%** | -39.7% | 0.81 | 180% | 54.1% | 44.9% |
| Residual momentum, skipping watch-list stocks (live from 2026-11-10) | 14.35% | 11.65% | 12.6% | 11.58% | **+1.75%** | -32.0% | 0.82 | 211% | 50.8% | 41.3% |
| Live rule, reviewed every 2 weeks instead of monthly | 12.88% | 10.47% | 12.6% | 11.58% | **+0.28%** | -31.8% | 0.74 | 246% | 52.5% | 31.5% |
| Residual momentum, watch-list stocks allowed | 12.55% | 10.2% | 12.6% | 11.58% | **-0.05%** | -32.1% | 0.74 | 214% | 49.2% | 29.0% |
| Plain momentum 12-1, skipping watch-list stocks | 12.15% | 9.86% | 12.6% | 11.58% | **-0.45%** | -39.8% | 0.63 | 196% | 52.5% | 31.0% |
| Plain momentum 12-1 without the trend gate | 11.76% | 9.56% | 12.6% | 11.58% | **-0.84%** | -42.6% | 0.58 | 169% | 54.1% | 32.6% |
| Plain momentum 12-1 (live until 2026-11-09) | 10.94% | 8.91% | 12.6% | 11.58% | **-1.66%** | -38.3% | 0.59 | 194% | 50.0% | 23.5% |
| Live rule, blended with low volatility (steadier stocks) | 9.72% | 7.86% | 12.6% | 11.58% | **-2.88%** | -31.5% | 0.65 | 194% | 47.5% | 10.3% |
| Live rule with 25 stocks instead of 15 | 9.56% | 7.63% | 12.6% | 11.58% | **-3.04%** | -35.0% | 0.59 | 167% | 43.4% | 13.7% |

**Survivorship bias, measured:** plain momentum tested the old way, on today's NIFTY 500 only (501 stocks), returned 22.65% a year (worst fall -38.8%), against 10.94% here. The old test overstated the yearly return by 11.7 points.

## Risk detail

| Variant | Sortino | Return / worst fall | Worst 12 months | Longest time below a past peak | 3-year periods that beat NIFTY | Edge, first half | Edge, second half |
|---|---|---|---|---|---|---|---|
| Live rule with 20 stocks instead of 15 | 0.92 | 0.37 | -24.3% | 29 months | 64.0% | -0.52% | 4.46% |
| Residual momentum, skipping watch-list stocks (live from 2026-11-10) | 0.97 | 0.45 | -27.4% | 29 months | 64.0% | -3.05% | 6.45% |
| Live rule, reviewed every 2 weeks instead of monthly | 0.87 | 0.41 | -22.4% | 41 months | 61.6% | -2.54% | 3.0% |
| Residual momentum, watch-list stocks allowed | 0.87 | 0.39 | -27.5% | 31 months | 52.3% | -3.7% | 3.5% |
| Plain momentum 12-1, skipping watch-list stocks | 0.73 | 0.3 | -27.8% | 40 months | 51.2% | -6.17% | 5.2% |
| Plain momentum 12-1 without the trend gate | 0.69 | 0.28 | -30.2% | 37 months | 39.5% | -3.89% | 2.11% |
| Plain momentum 12-1 (live until 2026-11-09) | 0.69 | 0.29 | -27.6% | 40 months | 43.0% | -6.27% | 2.86% |
| Live rule, blended with low volatility (steadier stocks) | 0.75 | 0.31 | -22.4% | 27 months | 23.3% | -2.28% | -3.45% |
| Live rule with 25 stocks instead of 15 | 0.67 | 0.27 | -26.1% | 33 months | 53.5% | -5.24% | -0.94% |

_An edge that shows up in only one half of the period is more likely luck or a passing market phase. 'Steadier stocks' uses low price volatility as a stand-in for quality: profit and debt history isn't free for ten years, so real quality is graded live instead._

_"Chance it's skill" is the deflated Sharpe ratio of the monthly gap to NIFTY: the probability the edge is real after charging for every variant in this table. 95%+ is convincing; under 50% means luck explains it as well as skill. It does not charge for ideas tried before this lab existed, so read it as an upper bound too._

## Year by year (strategy % / NIFTY %)

| Variant | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Residual momentum, skipping watch-list stocks (live from 2026-11-10) | -3.7 / 2.8 | 33.5 / 28.6 | -7.1 / 3.2 | -5.6 / 12.0 | 18.1 / 14.9 | 47.4 / 24.1 | -4.1 / 4.3 | 37.2 / 20.0 | 38.3 / 8.8 | -1.2 / 10.5 | 8.7 / 0.1 |
| Live rule with 20 stocks instead of 15 | -4.2 / 2.8 | 34.1 / 28.6 | -8.1 / 3.2 | -2.6 / 12.0 | 23.9 / 14.9 | 52.6 / 24.1 | 11.1 / 4.3 | 9.6 / 20.0 | 39.9 / 8.8 | -3.6 / 10.5 | 9.9 / 0.1 |
| Live rule with 25 stocks instead of 15 | -4.1 / 2.8 | 29.4 / 28.6 | -18.0 / 3.2 | -1.2 / 12.0 | 21.9 / 14.9 | 40.4 / 24.1 | 10.9 / 4.3 | 8.7 / 20.0 | 27.8 / 8.8 | -9.2 / 10.5 | 3.6 / 0.1 |
| Live rule, reviewed every 2 weeks instead of monthly | -4.3 / 2.8 | 36.3 / 28.6 | -16.3 / 3.2 | 2.7 / 12.0 | 14.7 / 14.9 | 48.3 / 24.1 | -10.9 / 4.3 | 45.2 / 20.0 | 37.9 / 8.8 | -10.0 / 10.5 | 9.9 / 0.1 |
| Live rule, blended with low volatility (steadier stocks) | -3.7 / 2.8 | 30.1 / 28.6 | -2.0 / 3.2 | 4.3 / 12.0 | 22.5 / 14.9 | 26.1 / 24.1 | -18.7 / 4.3 | 22.3 / 20.0 | 29.2 / 8.8 | -5.4 / 10.5 | 5.1 / 0.1 |
| Residual momentum, watch-list stocks allowed | -3.7 / 2.8 | 33.5 / 28.6 | -4.9 / 3.2 | -5.7 / 12.0 | 16.8 / 14.9 | 41.5 / 24.1 | -9.8 / 4.3 | 35.6 / 20.0 | 40.5 / 8.8 | -4.6 / 10.5 | 4.6 / 0.1 |
| Plain momentum 12-1, skipping watch-list stocks | -4.2 / 2.8 | 50.9 / 28.6 | -21.7 / 3.2 | -3.6 / 12.0 | 14.2 / 14.9 | 30.5 / 24.1 | 2.7 / 4.3 | 23.5 / 20.0 | 38.6 / 8.8 | -9.4 / 10.5 | 21.7 / 0.1 |
| Plain momentum 12-1 (live until 2026-11-09) | -4.2 / 2.8 | 50.9 / 28.6 | -19.8 / 3.2 | -3.6 / 12.0 | 14.9 / 14.9 | 27.1 / 24.1 | -1.3 / 4.3 | 26.5 / 20.0 | 38.4 / 8.8 | -12.3 / 10.5 | 14.3 / 0.1 |
| Plain momentum 12-1 without the trend gate | -0.6 / 2.8 | 51.3 / 28.6 | -17.9 / 3.2 | 5.9 / 12.0 | 11.2 / 14.9 | 31.9 / 24.1 | -9.2 / 4.3 | 27.3 / 20.0 | 39.5 / 8.8 | -15.6 / 10.5 | 16.6 / 0.1 |

## The trend gate on NIFTY itself (no survivorship bias)

Holding NIFTY fully while it is above its 200-day average and cutting back when it falls 2% below (0.1% cost per switch), versus simply holding it. No stock list is involved, so this isolates what the gate adds or costs.

| | Yearly return | Worst fall |
|---|---|---|
| Gate: sell everything | 7.28% | -20.5% |
| Gate: sell half | 9.48% | -27.3% |
| NIFTY held throughout | 11.37% | -38.4% |

The gate switched 2.6 times a year.
