# Factor Lab: ten-year test of the portfolio rules

_Generated 2027-01-01 by factor_lab.py. Period 2016-12-22 to 2027-01-01, 3326 stocks from NSE's daily bhav copies, including those that later collapsed or were delisted (no survivorship bias). Same rules as the live paper portfolio: top 15 (max 4 per industry), monthly replacement with a top-30 buffer, trend gate, 0.22% cost per side._

Price returns only, for the strategy and NIFTY alike. After-tax figures are estimates: strategy gains taxed at 20% each year, NIFTY held throughout and taxed 12.5% once at the end.

| Variant | CAGR | After tax | NIFTY | NIFTY after tax | Excess | Max fall | Sharpe | Turnover/yr | Months beating NIFTY | Chance it's skill |
|---|---|---|---|---|---|---|---|---|---|---|
| Live rule with 20 stocks instead of 15 | 14.76% | 11.96% | 12.19% | 11.19% | **+2.57%** | -39.7% | 0.82 | 176% | 54.9% | 48.0% |
| Residual momentum, skipping watch-list stocks (live from 2026-11-10) | 14.75% | 11.96% | 12.19% | 11.19% | **+2.56%** | -31.6% | 0.84 | 209% | 53.3% | 46.8% |
| Residual momentum, watch-list stocks allowed | 13.23% | 10.74% | 12.19% | 11.19% | **+1.04%** | -31.7% | 0.77 | 208% | 51.6% | 35.7% |
| Live rule, reviewed every 2 weeks instead of monthly | 12.27% | 9.97% | 12.19% | 11.19% | **+0.08%** | -34.0% | 0.72 | 244% | 51.6% | 29.6% |
| Plain momentum 12-1, skipping watch-list stocks | 11.97% | 9.69% | 12.19% | 11.19% | **-0.21%** | -37.7% | 0.62 | 188% | 51.6% | 32.0% |
| Plain momentum 12-1 without the trend gate | 11.19% | 9.0% | 12.19% | 11.19% | **-1.0%** | -40.0% | 0.56 | 168% | 51.6% | 31.0% |
| Plain momentum 12-1 (live until 2026-11-09) | 10.86% | 8.78% | 12.19% | 11.19% | **-1.32%** | -36.4% | 0.59 | 187% | 51.6% | 25.2% |
| Live rule with 25 stocks instead of 15 | 10.03% | 8.01% | 12.19% | 11.19% | **-2.15%** | -35.3% | 0.61 | 165% | 47.5% | 17.2% |
| Live rule, blended with low volatility (steadier stocks) | 9.57% | 7.75% | 12.19% | 11.19% | **-2.62%** | -32.6% | 0.66 | 186% | 47.5% | 10.7% |

**Survivorship bias, measured:** plain momentum tested the old way, on today's NIFTY 500 only (500 stocks), returned 21.55% a year (worst fall -35.7%), against 10.86% here. The old test overstated the yearly return by 10.7 points.

## Risk detail

| Variant | Sortino | Return / worst fall | Worst 12 months | Longest time below a past peak | 3-year periods that beat NIFTY | Edge, first half | Edge, second half |
|---|---|---|---|---|---|---|---|
| Live rule with 20 stocks instead of 15 | 0.92 | 0.37 | -24.8% | 29 months | 65.1% | 0.57% | 4.46% |
| Residual momentum, skipping watch-list stocks (live from 2026-11-10) | 0.99 | 0.47 | -26.9% | 29 months | 67.4% | -1.02% | 5.99% |
| Residual momentum, watch-list stocks allowed | 0.9 | 0.42 | -27.0% | 31 months | 51.2% | -2.01% | 3.96% |
| Live rule, reviewed every 2 weeks instead of monthly | 0.85 | 0.36 | -21.6% | 41 months | 53.5% | -3.82% | 3.83% |
| Plain momentum 12-1, skipping watch-list stocks | 0.71 | 0.32 | -24.4% | 33 months | 54.7% | -5.25% | 4.67% |
| Plain momentum 12-1 without the trend gate | 0.66 | 0.28 | -30.3% | 33 months | 38.4% | -3.12% | 1.01% |
| Plain momentum 12-1 (live until 2026-11-09) | 0.67 | 0.3 | -24.4% | 33 months | 47.7% | -6.06% | 3.26% |
| Live rule with 25 stocks instead of 15 | 0.69 | 0.28 | -25.7% | 33 months | 51.2% | -4.18% | -0.24% |
| Live rule, blended with low volatility (steadier stocks) | 0.75 | 0.29 | -22.2% | 28 months | 22.1% | -2.68% | -2.56% |

_An edge that shows up in only one half of the period is more likely luck or a passing market phase. 'Steadier stocks' uses low price volatility as a stand-in for quality: profit and debt history isn't free for ten years, so real quality is graded live instead._

_"Chance it's skill" is the deflated Sharpe ratio of the monthly gap to NIFTY: the probability the edge is real after charging for every variant in this table. 95%+ is convincing; under 50% means luck explains it as well as skill. It does not charge for ideas tried before this lab existed, so read it as an upper bound too._

## Year by year (strategy % / NIFTY %)

| Variant | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Residual momentum, skipping watch-list stocks (live from 2026-11-10) | 1.1 / 2.6 | 33.7 / 28.6 | -6.7 / 3.2 | -3.8 / 12.0 | 17.0 / 14.9 | 46.9 / 24.1 | -4.0 / 4.3 | 35.8 / 20.0 | 36.6 / 8.8 | -1.2 / 10.5 | 8.8 / -3.1 | -0.5 / -0.1 |
| Live rule with 20 stocks instead of 15 | 1.3 / 2.6 | 30.9 / 28.6 | -7.8 / 3.2 | -3.2 / 12.0 | 23.7 / 14.9 | 52.6 / 24.1 | 11.1 / 4.3 | 9.5 / 20.0 | 39.9 / 8.8 | -3.7 / 10.5 | 9.1 / -3.1 | -0.4 / -0.1 |
| Live rule with 25 stocks instead of 15 | 1.1 / 2.6 | 29.5 / 28.6 | -17.4 / 3.2 | -1.4 / 12.0 | 22.6 / 14.9 | 38.7 / 24.1 | 10.7 / 4.3 | 8.5 / 20.0 | 27.9 / 8.8 | -8.3 / 10.5 | 2.6 / -3.1 | -0.4 / -0.1 |
| Live rule, reviewed every 2 weeks instead of monthly | 1.1 / 2.6 | 31.2 / 28.6 | -18.6 / 3.2 | 4.0 / 12.0 | 13.9 / 14.9 | 44.9 / 24.1 | -12.4 / 4.3 | 42.6 / 20.0 | 38.1 / 8.8 | -9.1 / 10.5 | 10.5 / -3.1 | -0.7 / -0.1 |
| Live rule, blended with low volatility (steadier stocks) | 1.0 / 2.6 | 27.5 / 28.6 | -5.3 / 3.2 | 4.8 / 12.0 | 23.9 / 14.9 | 23.4 / 24.1 | -18.8 / 4.3 | 21.2 / 20.0 | 27.7 / 8.8 | -4.8 / 10.5 | 7.4 / -3.1 | -0.2 / -0.1 |
| Residual momentum, watch-list stocks allowed | 1.1 / 2.6 | 33.7 / 28.6 | -4.5 / 3.2 | -4.1 / 12.0 | 15.5 / 14.9 | 39.8 / 24.1 | -9.4 / 4.3 | 35.7 / 20.0 | 40.5 / 8.8 | -4.6 / 10.5 | 5.8 / -3.1 | -0.3 / -0.1 |
| Plain momentum 12-1, skipping watch-list stocks | 1.0 / 2.6 | 43.8 / 28.6 | -20.3 / 3.2 | -3.1 / 12.0 | 14.8 / 14.9 | 34.5 / 24.1 | 7.5 / 4.3 | 18.8 / 20.0 | 31.1 / 8.8 | -8.5 / 10.5 | 17.5 / -3.1 | -0.3 / -0.1 |
| Plain momentum 12-1 (live until 2026-11-09) | 1.0 / 2.6 | 43.8 / 28.6 | -18.6 / 3.2 | -3.1 / 12.0 | 14.3 / 14.9 | 27.6 / 24.1 | 3.3 / 4.3 | 20.8 / 20.0 | 38.8 / 8.8 | -12.3 / 10.5 | 11.2 / -3.1 | -0.3 / -0.1 |
| Plain momentum 12-1 without the trend gate | 2.1 / 2.6 | 42.7 / 28.6 | -16.6 / 3.2 | 7.2 / 12.0 | 11.0 / 14.9 | 32.0 / 24.1 | -9.4 / 4.3 | 27.2 / 20.0 | 39.5 / 8.8 | -15.6 / 10.5 | 12.4 / -3.1 | -0.5 / -0.1 |

## The trend gate on NIFTY itself (no survivorship bias)

Holding NIFTY fully while it is above its 200-day average and cutting back when it falls 2% below (0.1% cost per switch), versus simply holding it. No stock list is involved, so this isolates what the gate adds or costs.

| | Yearly return | Worst fall |
|---|---|---|
| Gate: sell everything | 6.71% | -20.5% |
| Gate: sell half | 8.89% | -27.3% |
| NIFTY held throughout | 10.78% | -38.4% |

The gate switched 2.6 times a year.
