# Is Trend-Following Worth Its Cost as Crash Insurance?

**Evidence from a Century of Industry Returns**

Zach Arnold · University of Missouri–St. Louis

## Pre-registration
The full analysis plan was pre-registered on OSF on September 28, 2026, before any real-data results were computed:
**https://osf.io/x3dj9**

The same plan is in this repo: [`Arnold_PreRegistration_2026-09-28.pdf`](Arnold_PreRegistration_2026-09-28.pdf)

## The question
Moving-average trend-following usually earns less than buy-and-hold but loses less in crashes. This study asks whether that protection is worth what it costs. It tests 90 pre-specified rules on the survivorship-free Kenneth French 49 U.S. industry portfolios (daily, 1926–2025), with trading costs, a utility-based primary test, and data-snooping correction.

## Status
- [x] Analysis plan written and pre-registered
- [x] Validation tests (all 6 done) and trend rules for families 1-8 (`src/rules.py`)
- [x] Backtest engine (`src/engine.py`)
- [x] Data download (raw files in `data/raw/2026-09-28/`)
- [x] Data loader and SQL data checks (`src/data.py`, `sql/data_checks.sql`)
- [x] Replication checks run (checks 1 and 2 not met, see Deviations; check 3 is covered by the SQL data checks)
- [x] Power analysis (run 2026-09-29: no cell reaches 80% power by 2.0% per year, see Power analysis results)
- [x] Portfolio layer and H1 code written and tested on made-up data (`src/portfolio.py`, `src/h1.py`); run on real data 2026-12-04
- [X] Primary test (H1) run on real data (2026-12-04, see H1 result)
- [ ] Secondary tests and robustness
- [ ] Paper

## Implementation notes
Choices made while writing the code, for places the plan does not spell out. None changes a test, a hypothesis or a parameter. Logged 2026-09-28, before any strategy result was computed.

- **Sample end.** The downloaded files (CRSP 202608 vintage) run through 2026-08-31. The loader cuts everything at 2025-12-31, as the plan's sample says.
- **Missing days inside an industry's history.** Eight industries have missing days after they first appear, all between 1927 and 1945 (Rubber has one 303-day gap in 1943-44; most others are single days). The plan says missing values are treated as missing. The loader takes that literally: an industry is inactive on a missing day, and the 273-day history count is the number of valid returns before the day, so a gap does not reset it. In the total-return index a missing day leaves the index unchanged.
- **Extreme early returns.** The raw data has daily moves over 40% in thin early-period industries (39 days between 1926 and 1949, for example Paper +150% on 1932-08-11). They are kept as they are in the source. The plan has no winsorizing step, so none is applied.

Rule code for families 1-5 (`src/rules.py`), logged 2026-09-29. No strategy result on the industry data had been computed. None of these changes a grid, a parameter or a hypothesis.

- **Ties.** Every entry test is a strict ">" and every exit test a strict "<", so a tie means not long.
- **Family 4 lookback.** "L months" is L x 21 trading days, the plan's definition of a month, measured at month-end. The T-bill return is compounded over the same days.
- **Family 2.** Averages the last N month-end index values, including the current one.
- **Start of a band or channel rule.** On its first valid day it is in cash, unless its entry condition is already true.
- **Family 5.** The data has closes only, so "prior N-day high/low" is the highest/lowest close of the N days before today.

Power-analysis code (`src/power.py`, `src/power_run.py`), logged 2026-09-29, before any real-data power run. It builds the plan's steps and adds no test, hypothesis or parameter. Only the equal-weighted industry buy-and-hold index and the T-bill rate are read from the real data; the 50/200 rule runs on synthetic paths only.

- **Months.** A month is 21 trading days (the plan's definition), so synthetic paths need no calendar. A partial last month is dropped.
- **Path length.** A synthetic path is 200 days longer than the period, because the 50/200 rule needs 200 days before its first signal. The evaluation window has exactly the period's length.
- **Calibration path.** One path 100 times the period's length (plus the 200 days), reused for all five Deltas, giving 45 calibrations. Such a path would overflow a float price index, so the signal is computed in overlapping segments, each rebased to 1.0. The rule only compares averages of the index, so rebasing changes nothing, and a test checks that segmented and whole-path signals are identical.
- **Calibration error.** The long path is finite, so the population Delta-CE the shift reaches carries sampling error. It is reported per cell as `calibration_se_pct`.
- **Test.** Two-sided, alpha = 0.05, normal critical value 1.96, Newey-West lag floor(4 (M/100)^(2/9)) with M months. The bootstrap version is a studentized stationary block bootstrap with 10,000 draws on the monthly utility differences, block length from the Politis-White rule on those differences, two-sided p = (1 + number of draws with |t*| >= |t|) / (draws + 1). The spot-check uses the first 50 paths of each cell.
- **Bootstrap code.** The stationary bootstrap is written in `src/power.py` (vectorized) because the bootstrap test needs 10,000 draws per run and the calibration path is longer than the data. `arch` supplies the block lengths, and a test checks the bootstrap against arch's `StationaryBootstrap`.
- **Seeds.** Every cell has a fixed seed derived from 20260929, so the run reproduces exactly. The run resumes if interrupted.

Portfolio and H1 code (`src/portfolio.py`, `src/h1.py`), logged 2026-09-29, before any real strategy result was computed. Tested on made-up data only. It adds no test, hypothesis or parameter; H1 stays as registered (CRRA gamma = 5, 50/200, equal-weighted industries, 10 bp, full sample).

- **First active day.** An industry's first active day is not an entry trade. The strategy holds the weight its signal gives, as the engine does with `initial_weight`. Buy-and-hold and the strategy start together.
- **After a missing day.** The industry is not traded on the missing day. The next active day's weight change is measured against its last active weight.
- **Signal.** The 50/200 signal is family 1 (no band) on each industry's total-return index, in which a missing day leaves the index unchanged.
- **Months.** H1 uses calendar months of compounded daily net returns. A month the window covers only partly is dropped (in practice June 1927, since the window starts 1927-06-30). Strategy and buy-and-hold use the same months. (The power analysis used 21-day months because its paths have no calendar; the plan's 21-day month is for the engine and the rules.)
- **Bootstrap.** Months are resampled in pairs (strategy month, buy-and-hold month) so each draw keeps them matched. Stationary bootstrap, 10,000 draws, Politis-White block length on the monthly utility differences.
- **p-value.** Two-sided, (1 + number of draws with |t*| >= |t|) / (draws + 1), where t = mean(d) / NW standard error and t* is the same statistic on a draw, centered at mean(d).
- **Confidence interval for Delta-CE.** Bootstrap-t. Each draw's Delta-CE gets a delta-method Newey-West standard error, t* = (Delta-CE* - Delta-CE) / se*, and the interval is [D - q(0.975) se, D - q(0.025) se]. The percentile interval is reported next to it as a check. The verdict uses the bootstrap-t interval.
- **Verdict bins.** Worth it, meaningful: CI lower bound > 0 and Delta-CE >= 0.5. Worth it, trivial: CI lower bound > 0 and Delta-CE < 0.5. Not worth it: CI upper bound < 0. Otherwise inconclusive.
- **Newey-West check.** Same lag rule as the power analysis, Bartlett kernel, normal p-value. Reported only as a check.
- **Seed.** 20260929. `python -m src.h1` refuses to run without `--confirm-unblind`.

Volatility-targeting rule, family 6 (src/rules.py), logged 2026-11-30. No strategy result had been computed. None of these changes a grid, a parameter or a hypothesis.

- **Volatility.** σ̂  is the sample standard deviation (n-1) of the industry's daily returns over the last V days, including today, times √252. Returns come from the industry's total-return index. 
- **Target weight.** min(σ* / σ̂, 1), and 1 when σ̂ =0. The rule starts on the first day V returns exist, at that day's target weight. 
- **Rebalancing.** At each month-end the held weight is reset to the target. On other days it is reset only if the target is more than 0.05 away from the weight currently held; otherwise the held weight stays.

Trend plus volatility rule, family 7 (src/rules.py), logged 2026-12-01. No strategy result had been computed. None of these changes a grid, a parameter or a hypothesis.

- **Weight.** The family 4 signal (1 or 0) times the family 6 weight, with the same L, V and σ* as the plan's grid.
- **Rebalancing.** The family 6 weight keeps its own rule (month-end, or a move of more than 0.05). The signal changes only at month-end, so the product follows the same rule.
- **Start.** The rule is valid only when both parts are valid. 


### Rules family 8 (industry momentum)

- **Signal:** on each month-end day t, industry i's score is level_i[t-21] / level_i[t-21*(J+1)] - 1 on the total-return index (skips the latest month; J = 12 needs 273 days)
- **Ranking:** only industries active on day t are ranked.
- **Ties:** broken by column order. 
- **Holdings:** the top K industries at weight 1/K each; if fewer than K are active, hold all active industries equally. (Never happens after the evaluation start: at least 40 industries are active.) 
- **Timing:** weights set at month-end t apply from day t+1 (one-day lag).
- **Rebalancing:** back to 1/K daily within the month; always fully invested, no cash.
- **Cost:** c x sum over i of |Δw_i|, c = 10 bp.
- **Grid:** J in {6, 12}, K in {5, 10}; flagship J = 12, K = 10.
- **Exploratory** (not registered): a 12-0 version (no skipped month) for J = 12, K = 10, reported separately as exploratory, because industry momentum is strongest at the one-month horizon (Moskowitz and Grinblatt 1999) and is not robust to skipping a month (Grundy and Martin 2001). Logged before any family 8 results. 
- **Portfolio:** 'weights_portfolio' in src/portfolio.py; net = sum of w_i x r_i minus c x sum of |Δw_i|, on the lagged weights. The first held day is not an entry trade (same convention as families 1-7).
- **Evaluation start, rechecked 2026-12-04:** 'first_day_all_rules_valid' now also checks families 6-8 (10+4 rules) on a flat calendar, with no returns used. On the real calendar the start is unchanged at 1927-06-30. On the unit test's synthetic calendar (from 2000-01-03) the slowest rule is now family 7/8 at 273 days, so that test's expected date moves from 2000-12-29 to 2001-01-31.

Crash-dependence check (plan item 11), logged 2026-12-04, after H1 and before this check was run. It adds no hypothesis and changes no verdict.

- **Market index.** Daily total-return index from French's market return (Mkt-RF + RF), 1926-07 to 2025-12.
- **Crash cycle.** Every episode where the index falls 20% or more below its prior peak. 
Peak: the last record high before the 20% drop. Trough: the lowest close before recovery.
Recovery: the first close at or above the old peak. A deeper second drop before recovery stays in the same cycle. A cycle not recovered by 2025-12-31 is open.
- **Leaving a cycle out.** Drop every calendar month with at least one day in the cycle (peak month through recovery month, or through 2025-12 if open)
- **1929-1939 run.** Drop the months 1929-01 through 1939-12.
- **Test.** The same H1 code, seed and 10,000 draws on the remaining months, joined end to end. 
- **Reporting.** Delta-CE, both 95% CIs and the bootstrap p-value for each run, next to H1. These are robustness checks; H1's verdict stays as reported.

H2 Sharpe test (Ledoit and Wolf 2008, Journal of Empirical Finance 15, 850-859), logged 2026-12-25, before any H2 code or result. The method follows the paper's Section 3.2.2 exactly; the choices below are the ones the paper leaves open. 

- **Data.** Daily strategy and buy-and-hold net returns from H1, in excess of the daily T-bill rate, 1927-06-30 to 2025-12-31. Sharpe ratios annualized by sqrt(252).
- **Standard error.** Delta method (paper eq. 4-5) with a prewhitened QS-kernel HAC
estimate and automatic bandwidth (Andrews and Monahan 1992), times T/(T-4).
- **Bootstrap.** Circular block bootstrap of return pairs with fixed block length b; l =
floor(T/b) blocks per sample; bootstrap standard error from block sums (paper p. 854). p-value by paper eq. 9; symmetric 95% CI by eq. 7. Final test: M = 9,999 draws, seed 20260929.
- **Block length (paper Algorithm 3.1).** Because the data are daily, the model fitted for calibration is the paper's daily-data suggestion, a bivariate GARCH: VAR(1) mean plus constant-correlation GARCH(1,1), with standardized residual pairs resampled. K = 5,000
simulated datasets, M = 499 draws each. Grid b in {1, 2, 5, 10, 20, 40, 80}; if b = 80
wins, the grid extends to 160 and 320. Calibration runs inside the single real-data run. 
- **Size check.** Before the real run, the test is run on 500 simulated datasets with equal Sharpe ratios. It should reject about 5% of the time at alpha = 0.05. Reported whatever it shows.
- **Size check design (logged 2026-12-25, before it was run).** Fake data only: two 
series with identical GARCH(1,1) dynamics (alpha 0.08, beta 0.90, daily volatility 1%),
correlation 0.9 between their shocks, the first scaled to 60% volatility so the Sharpe
ratios are exactly equal but the volatilities differ. T = 26,000 days, 500 datasets, M = 
499 draws, block lengths {1, 5, 20, 80}, seed 20260929. Reported as the rejection rate at alpha = 0.05 for each block length.
- **Cross-check.** On simulated data, results are compared with the R package PeerPerformance (Ardia and Boudt), an independent implementation of the same test.
- **PeerPerformance differs from the paper (logged 2026-12-25, from reading its source).**
Its HAC standard error uses a Parzen kernel without prewhitening, bandwidth 
2.6614 (alpha-hat T)^0.2, and inside its bootstrap test the standard error of the observed difference is block-based. The paper uses a prewhitened QS kernel and the HAC estimate.
This project follows the paper. The cross-check therefore expects an exact match only for Delta and the plain (non-HAC) standard error, and close agreement for the HAC standard error and the bootstrap p-value.
- **Extra check on the real data (logged 2026-12-25, before the H2 run).** The asymptotic
HAC p-value computed PeerPerformance's way (Parzen, no prewhitening) is reported next to the paper's. It is a check only; the reading uses the paper's bootstrap p-value.
- **Also reported.** The plain HAC p-value (the paper's HACPW) and the plan's secondary test 2 (Newey-West t-test on daily strategy-minus-buy-and-hold returns).
- **Reading.** p < 0.05 and |Delta Sharpe| >= 0.10: meaningful. p< 0.05 and below 0.10: 
trivial. Otherwise: not significant.
- **Run.** 'python -m src.h2_run data/raw/2026-09-28 results/h2 --confirm-unblind',
once, from a clean pushed commit. It uses every CPU core; results do not depend on the
number of cores. If the grid extends, the 160 and 320 block lengths reuse the same 5,000
simulated datasets. 
- **Known limits.** The GARCH calibration model cannot copy a strategy that is often in cash; a century of returns is not stationary. Both will be stated in the paper.

H3 factor alphas (plan secondary test 3), logged 2026-12-28, before any H3
code or result.

- **Data.** The same daily strategy and buy-and-hold excess returns as H2 (1927-06-30 to
2025-12-31). Factors from the French files in 'data/raw/2026-09-28/', in decimals.
- **Models.** FF3 + UMD (Mkt-RF, SMB, HML, Mom), full sample. FF5 + UMD (Mkt-RF, SMB, HML,
RMW, CMA from the five-factor file, plus Mom), from 1963-07-01. CAPM (Mkt-RF only), full
sample, is also reported, because the plan says alpha depends on the factor model and
several are reported.
- **Missing factor days.** Every sample day has factor data (25,853 of 25,853; 15,731 of
15,731 from 1963). The code stops if any day is missing. 
- **Test.** OLS with a constant. Newey-West (Bartlett) standard errors, lag floor
(4(T/100)^(2/9)) with T days, as in secondary test 2, no small-sample correction. Two-sided
normal p-value, alpha = 0.05, for each model separately. No multiple-testing adjustment
(the plan specifies none for H3).
- **Reported.** Alpha in percent per year (daily alpha x 252 x 100) with a 95% CI 
(alpha +/- 1.96 se), its t and p, every loading with its t, and R-squared. Buy-and-hold's alphas
are reported next to the strategy's as context; they are not tests.
- **Reading.** For each model: p < 0.05 is "significant", otherwise "not significant". If
the models disagree, both are reported and neither is preferred.
- **Run.** 'python -m src.h3 data/raw/2026-09-28 results/h3 --confirm-unblind', once, from
a clean pushed commit. It takes seconds.

H4 tail protection (plan secondary test 5), logged 2026-12-28, before any H4 
code or result. 

- **Data.** Monthly net returns of the 50/200 strategy and buy-and-hold, built
exactly as in H1 (calendar months, 1927-07 to 2025-12, 1,182 months). Total 
returns, not excess returns. 
- **CVaR.** The 5% CVaR is the average of the worst 5% of returns, reported as a 
positive loss in percent. 5% of 1,182 months is 59.1, so the Acerbi and Tasche
(2002) estimator is used: the worst 59 months plus 0.1 times the 60th, divided 
by 59.1.
- **Hypothesis.** D = CVaR(buy-and-hold) - CVaR(strategy). H0: D = 0. H1: D > 0,
the strategy's tail loss is smaller. One-sided, alpha = 0.05, as registered.
- **Test.** Paired stationary block bootstrap of months (Politis and Romano 1994),
10,000 draws. p = (1 + number of draws with D* - D >= D) / (draws + 1).
One-sided 95% lower bound: D minus the 95th percentile of D* - D.
- **Block length.** Politis-White (with the Patton-Politis-White correction) on
the absolute monthly returns of each series, the larger of the two. Absolute
returns, because tail losses cluster with volatility even when returns are not 
autocorrelated.
- **Why not studentized.** While the test was designed on made-up data 
(size check below), a studentized version, with a Newey-West standard error from the
CVaR influence function (Chen 2008), rejected 7-8% of the time under a true
null, against about 6% for the plain version. Standard errors of tail measures
are noisy, which makes studentizing them unreliable here. The plain version is
used; the normal test on D / se is reported as a check only. 
- **Also reported.** The same test with fixed mean block lengths
of 12 and 60 months (about 252 and 1,260 days, as in the power analysis),
and whether p clears the t > 3.0 hurdle of Harvey, Liu and
Zhu (2016), one-sided p < 0.00135.
- **Daily measures (reported, not tested).** On daily net returns: 5% CVaR
(with the same one-sided bootstrap p as a check), maximum drawdown, CAGR, Sortino and
Calmar, for the strategy, buy-and-hold and their difference, with 95% percentile
CIs from a paired stationary bootstrap of days (10,000 draws, block length by 
the same rule on daily absolute returns). Sortino: mean daily excess return over
the root mean square of negative excess returns, times sqrt(252). Calmar: CAGR
over the absolute maximum drawdown, full sample. CAGR uses calendar years (days
from first to last date / 365.25).
- **Crash cycles.** The 16 cycles from the crash-dependence check. For each:
strategy and buy-and-hold returns in the decline (after the peak through the 
trough), the recovery (after the trough through the recovery, or 2025-12-31 if
open) and the whole cycle. Each cycle is a single episode, so it gets no CI; the 
mean strategy-minus-buy-and-hold difference across cycles, per phase, gets a 95%
CI from resampling the cycles (10,000 draws).
- **Seeds.** Five independent streams from seed 20260929: monthly test, the two
fixed-block tests, daily measures, crash cycles.
- **Size check (made-up data only).** 1,000 datasets of 1,182 months: two series
sharing one GARCH(1, 1) volatility (alpha 0.10, beta 0.85, monthly volatility 5%),
t(5) shocks, correlation 0.77 (about the strategy's correlation with the market in H3),
so their true CVaRs are equal. 999 draws each, seed 20260929.
Trial in a second environment: 6.2% rejections (Politis-White), 5.6% (12
months), 7.4% (60 months). Rerun with 'python -m src.h4_size' and reported 
whatever it shows.
- **Reading.** p < 0.05: "significant" (the strategy's tail loss is smaller).
Otherwise "not significant".
- **Run.** 'python -m src.h4 data/raw/2026-09-28 results/h4 --confirm-unblind',
once, from a clean pushed commit. It takes under a minute. 

H5 publication decay (plan secondary test 7), logged 2026-12-31, before any 
H5 code or result.

- **Data.** The same monthly net returns as H1 (1927-07 to 2025-12, 1,182 months) and the
same daily excess returns as H2. Split at 1993-01, as registered: pre = 1927-07 to 1992-12 
(786 months), post = 1993-01 to 2025-12 (396 months).
- **Interaction regression.** d_m = a + b D_post + e, with d_m the monthly CRRA utility 
difference (gamma = 5) from H1 and D_post = 1 from 1993-01. OLS, Newey-West (Bartlett) 
standard errors, lag floora(4 (M/100)^(2/9)) = 6 with M = 1,182 months. H0: b = 0, two-sided
normal p-value.
- **Bootstrap of Delta-CE post minus pre.** D = Delta-CE(post) - Delta-CE(pre), each
computed as in H1. Each period is resampled on its own (paired stationary bootstrap,
Politis-White block length on that period's d_m), so no month moves across the split.
Studentized as in H1: t = D / se, with se = sqrt(se_pre^2 + se_post^2) from the delta-
method Newey-West standard errors; t* = (D* - D) / se*. Two-sided p = (1 + number of draws
with |t*| >= |t|) / (draws + 1); bootstrap-t 95% CI, percentile CI as a check. 10,000
draws, two independent streams from seed 20260929.
- **Subperiod Sharpe ratios.** Strategy and buy-and-hold, daily excess returns annualized
by sqrt(252), before and after 1993-01-01, with the asymptotic HAC p-value of the 
difference from H2 (prewhitened QS kernel) as a check. No bootstrap. 
- **Rolling Delta-CE (Figure 3).** Delta-CE over each trailing 120-month window, from 1937-06
on, saved for the figure.
- **Reading.** Both tests reject at 5%: "changed" (with its direction). Only one rejects:
"mixed". Neither: "no evidence of change". The power analysis puts the post-1992 MDE at 
6-8% a year, so "no evidence of change" is not evidence that nothing changed.
- **Size check (made-up data only).** 1,000 datasets of 1,182 months from one process: 
buy-and-hold with GARCH(1,1) volatility (alpha 0.10, beta 0.85, monthly volatility 5%) and t(5)
shocks; the strategy holds it when the last 10 months' return is positive, earns 0.3% a
month otherwise and pays 0.05% per switch. The true change is 0. 499 draws each, seed
20260929. Trial in a second environment: 6.4% rejections (regression), 5.2% (bootstrap).
Rerun with 'python -m src.h5_size' and reported whatever it shows.
- **Moved to H6.** The out-of-sample and rolling selection in Table 7 (best of the 90 rules
on 1926-1992, applied to 1993-2025; re-picked each January) need every rule's monthly
returns, which the H6 code builds. They are run with H6, not here, and reported in Table 7
as planned. 
- **Run.** 'python -m src.h5 data/raw/2026-09-28 results/h5 --confirm-unblind', once, from
a clean pushed commit. It takes under a minute. 


Run the power analysis with `python -m src.power_run data/raw/2026-09-28 results/power`.

Run the data checks with `python -m src.validate_data data/raw/2026-09-28`.

## Power analysis results
Run 2026-09-29 with `python -m src.power_run data/raw/2026-09-28 results/power`, from commit 62e7067, on synthetic paths resampled from the equal-weighted industry buy-and-hold index. No real strategy return was computed. Raw output: `results/power/power_cells.csv` (one row per cell), `power_mde.csv`, `power_meta.json`.

Share of 500 paths in which the Newey-West version of H1 rejects at alpha = 0.05, by true Delta (percent per year of certainty-equivalent gain):

| Period | Block length | Eval. days | 0.25 | 0.5 | 1.0 | 1.5 | 2.0 | SD of estimated Delta-CE (pts/yr) | MDE |
|---|---|---|---|---|---|---|---|---|---|
| Full | Politis-White (8.1 d) | 25,853 | 6.2% | 6.2% | 7.6% | 14.2% | 26.4% | 1.3 | > 2.0 |
| Full | 252 d | 25,853 | 7.4% | 6.8% | 7.2% | 9.2% | 17.8% | 1.8 | > 2.0 |
| Full | 1260 d | 25,853 | 3.6% | 2.8% | 2.6% | 3.2% | 8.6% | 1.6 | > 2.0 |
| Pre-1993 | Politis-White (26.9 d) | 17,546 | 6.8% | 5.4% | 6.8% | 7.2% | 19.4% | 1.9 | > 2.0 |
| Pre-1993 | 252 d | 17,546 | 9.8% | 7.8% | 5.6% | 9.4% | 11.0% | 2.3 | > 2.0 |
| Pre-1993 | 1260 d | 17,546 | 5.0% | 4.2% | 3.6% | 1.6% | 2.8% | 1.9 | > 2.0 |
| Post-1992 | Politis-White (3.6 d) | 8,307 | 5.6% | 5.0% | 5.2% | 7.8% | 12.2% | 2.0 | > 2.0 |
| Post-1992 | 252 d | 8,307 | 8.8% | 9.4% | 5.8% | 3.8% | 2.8% | 3.1 | > 2.0 |
| Post-1992 | 1260 d | 8,307 | 6.2% | 6.0% | 2.2% | 1.0% | 0.2% | 2.8 | > 2.0 |

**Result:** the minimum detectable effect (80% power) is above 2.0% per year in all nine cells. The plan's grid stops at 2.0, so the plan's answer is "MDE > 2.0%", far above the 0.5% "meaningful" threshold. Under the plan's reading rule, an inconclusive H1 with MDE above 0.5% is read as "the test is too weak to decide", not as evidence of no effect.

**Why:** the estimated Delta-CE varies by 1.3 to 3.1 points a year from one synthetic path to the next, so a 2-point effect is about one standard error. The rejection rates below 5% in the long-block rows come from the Newey-West test being conservative when a few crash months dominate the utility differences (the t statistic's spread is about 0.75, not 1). Some rows fall as Delta rises because at small Delta the few rejections come from the wrong-sign tail, caused by calibration error (`calibration_se_pct`: 0.14 to 0.35 points a year).

**Spot-check:** the full studentized bootstrap on the first 50 paths of each cell (`rej_boot`) agrees with the Newey-West rates within the noise of 50 runs.

**Exploratory, superseded:** a first look with larger effects (300 paths, unsaved) suggested 80% power arrives near 3.5-4% a year for the full sample and near 8% a year for post-1992. Those numbers are not to be cited. They are replaced by the supplementary run logged under Deviations (2026-09-29), which saves everything.

**Supplementary run (2026-11-30):** The extra run used the grid fixed in advance (effects of 0, 3, 4, 6, 8 and 12 percent a year, plus the full grid in the three flagged cells). The smallest effect the test detects with 80% power is 4% a year in the full sample with Politis-White blocks, 6% a year in most other cells, and 8% a year in post-1992 with 252-day and 1,260-day blocks. Every cell reaches 80% by 12%. With no true effect, the test rejects between 3% and 11% of the time against the nominal 5%. The dip in rejection rates at small effects held up with 2,000 paths, so it is not noise. The registered run is unchanged, and the plan's answer stays "MDE above 2.0". Results are in results/power_supp/. 

## H1 result
Run 2026-12-04 with 'python -m src.h1 data/raw/2026-09-28 results/h1 --confirm-unblind', 
from commit 1e8d795, on a clean working copy. Raw output: 'results/h1/h1_primary.json'
(commit 4503e5f, unedited). Reproduced exactly in a second environment. 

50/200 rule, equal-weighted industries, 10bp, gamma = 5, 1927-07 to 2025-12 (1,182
months):

| Measure | Value |
|---|---|
| Delta-CE (% per year) | +4.15 |
| 95% CI, bootstrap-t (verdict) | 0.65 to 8.95 |
| 95% CI, percentile (check) | 0.54 to 8.01 | 
| Bootstrap p-value (primary test on mean d_m) | 0.060 |
| Newey-West p-value (check) | 0.036 |
| Block length (months) | 3.0 |
| Verdict bin | Worth it, meaningful | 

**Reading:** the plan's verdict rule, based on the bootstrap-t CI, puts H1 in "Worth it, meaningful". The primary bootstrap test on the mean of d_m does not reject at alpha = 0.05 (p = 0.060). The two disagree at the margin because Delta-CE is a nonlinear function of the two means. Both are reported; neither is preferred. The estimate is close to the smallest effect the power analysis could detect (about 4 points a year), so the evidence is suggestive, not decisive. The plan's crash-dependence checks (H1 without 1929-1939, and leaving out each crash cycle) come next.

### Crash dependence (plan item 11)

Run 2026-12-04 with 'python -m src.crash data/raw/2026-09-28 results/crash', from commit
3af8e41. Raw output: 'results/crash/crash_cycles.csv' and
'results/crash/crash_dependence.csv' (commit f6b6dcf, unedited). Reproduced exactly in a second environment.
The full-sample row equals H1 (+4.15).

The code finds 16 crash cycles (falls of 20% or more in the market index) from 1929 to 2021. The 1929 cycle runs from the September 1929 peak to recovery in February 1945, an 84%
fall. 

| Run | Months | Delta-CE (% per year) | 95% CI, bootstrap-t | Bootstrap p |
| --- | --- | --- | --- | --- |
| Full sample (H1) | 1,182 | +4.15 | 0.65 to 8.95 | 0.060 | 
| Without 1929-1939 | 1,050 | +1.32 | -1.16 to 3.94 | 0.316 | 
| Without the 1929-1945 cycle | 996 | +1.33 | -1.09 to 4.23 | 0.331 | 
| Without any one other cycle | 1,102 to 1,176 | +3.74 to +4.48 | all exclude 0 | 0.048 to 0.087 |

**Reading:** about two-thirds of H1's gain comes from the 1929-1945 episode. Without it, Delta-CE is still positive (+1.3% per year) but its CI includes zero. Removing any one of the other 15 cycles barely changes the result. These are robustness checks; H1's verdict stays as reported. 

## H2 result

Run 2026-12-26 with 'python -m src.h2_run data/raw/2026-09-28 results/h2 --confirm-unblind', 
from commit 54fcb7a. Raw output: 'results/h2/h2_primary.json' and 
'h2_calibration.csv' (commit cb6ce51, unedited). 23.4 minutes on 20 cores. The Sharpe
ratios, the difference and the HAC p-values were reproduced exactly in a second
environment.

50/200 strategy vs buy-and-hold, daily excess returns, 1927-06-30 to 2025-12-31 (25,853 days):

| Measure | Value |
| --- | --- | 
| Sharpe ratio, strategy | 0.586 |
| Sharpe ratio, buy-and-hold | 0.521 |
| Difference (per year) | +0.065 |
| 95% CI | -0.088 to +0.218 |
| Bootstrap p (Ledoit-Wolf) | 0.397 |
| Block length (calibrated) | 320 |
| HAC p (paper's QS) / Parzen check | 0.374 / 0.379 |
| Reading | Not significant |
| Mean excess return, strategy minus buy-and-hold | -2.64 points per year (Newey-West t = -2.11, p = 0.035) |

**Reading:** the two Sharpe ratios cannot be told apart. The strategy earns about 2.6
points a year less than buy-and-hold, and that gap is significant, but its volatility is 
lower by about the same proportion. 

**Calibration:** coverage never reached the 95% target (77% at b = 1 rising to 87% at b = 
320), so the grid extended to 160 and 320 as logged and b = 320 was chosen. See Deviations
(2026-12-28).

## H3 result

Run 2026-12-28 with 'python -m src.h3 data/raw/2026-09-28 results/h3 --confirm-unblind', 
from commit c1997dc (committed before the run, pushed after it). Raw output: 'results/h3/h3_primary.json' (commit a942734, unedited).
Reproduced exactly in a second environment.

Alpha of the 50/200 strategy, daily excess returns, Newey-West errors (percent per year):

| Model | Period | Alpha | 95% CI | p | Market beta | Momentum loading (t) | R-squared | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CAPM | 1927-2025 | +2.59 | 1.05 to 4.12 | 0.001 | 0.48 | - | 0.59 | Significant | 
| FF3 + UMD | 1927-2025 | +0.14 | -1.26 to 1.53 | 0.849 | 0.51 | 0.27 (19.1) | 0.70 | Not significant | 
| FF5 + UMD | 1963-2025 | -1.57 | -3.23 to 0.08 | 0.062 | 0.56 | 0.24 (15.9) | 0.73 | Not significant | 

Buy-and-hold, for context (not tests): CAPM +1.48 (p = 0.002), FF3 + UMD +0.94 (p = 0.016),
FF5 + UMD -0.74 (p = 0.092). Its market beta is about 1 and it loads positively on SMB
(0.22 to 0.25), because equal-weighting the industries tilts it toward smaller ones.

**Reading:** The models disagree, so all three are reported and none is preferred, as logged.
Against the market alone the strategy has a significant alpha of 2.6% a year with a
beta of 0.48. Once size, value and momentum are added the alpha is indistinguishable from
zero: the strategy loads strongly on momentum (t = 19), so most of its return beyond the
market is a momentum exposure rather than new return. From 1963 the five-factor alpha is
negative, but not significant at 5%.

## H4 result

Run 2026-12-29 with 'python -m src.h4 data/raw/2026-09-28 results/h4 --confirm-unblind',
from commit f544564 (code from 286a60a). Raw output: 'results/h4/h4_primary.json' and 
'h4_crash_cycles.csv' (commit fe3faf3, unedited). Reproduced exactly in a second environment.
Size check (commit f544564): 6.2% (Politis-White), 5.6% (12 months) and 7.4%
(60 months) rejections at a nominal 5%, the same as the logged trial.

Monthly 5% CVaR, 1927-07 to 2025-12 (1,182 months), as a loss in percent: 

| Measure | Value |
| --- | --- |
| CVaR, strategy | 7.39 | 
| CVaR, buy-and-hold | 12.77 | 
| D = buy-and-hold minus strategy | +5.38 | 
| One-sided 95% lower bound | +3.36 |
| Bootstrap p, one-sided | 0.0001 (the smallest possible with 10,000 draws) | 
| Block length (months) | 51.6 |
| p with fixed 12 / 60-month blocks | 0.0001 / 0.0001 | 
| Normal check (influence-function se) | z = 5.75 | 
| Clears the t > 3.0 hurdle | Yes | 
| Reading | Significant | 

Daily measures, 1927-06-30 to 2025-12-31, with 95% bootstrap CIs (reported, not tested):

| Measure | Strategy | Buy-and-hold | Difference |
| --- | --- | --- | --- | 
| 5% CVaR (% loss per day) | 1.68 (1.46 to 1.94) | 2.60 (2.18 to 3.02) | -0.92 (-1.20 to -0.64) |
| Max drawdown (%) | -48.7 (-55.3 to -31.2) | -83.2 (-89.2 to -50.7) | +34.5 (10.6 to 48.9) | 
| CAGR (%) | 9.53 (6.87 to 12.27) | 11.54 (7.17 to 15.66) | -2.01 (-4.66 to 0.69) | 
| Sortino | 0.79 (0.48 to 1.16) | 0.73 (0.40 to 1.09) | +0.06 (-0.17 to 0.30) |
| Calmar | 0.196 (0.137 to 0.374)| 0.139 (0.085 to 0.289) | +0.057 (-0.021 to 0.175) |

Crash cycles (the 16 from the crash-dependence check; per-cycle returns in
'h4_crash_cycles.csv'):

| Phase | Mean strategy minus buy-and-hold (points) | 95% CI (resampling cycles) | Cycles where the strategy did better | 
| --- | --- | --- | --- |
|Decline | +20.2 | 13.8 to 27.4 | 16 of 16 |
| Recovery | -106.5 | -251.1 to -28.3 | 0 of 16 | 
| Whole cycle | -4.5 | -14.4 to 4.3 | 5 of 16 | 

**Reading:** H4 is significant. The strategy's worst 5% of months lose 7.4% on 
average against 12.8% for buy-and-hold, and the result holds at every block
length and clears the t > 3 hurdle. In all 16 crashes the strategy lost less on 
the way down, and in all 16 it gained less on the way back up, because the
50/200 rule re-enters late. Over whole cycles it came out ahead in 5 of 16, and 
the average difference cannot be told from zero. The recovery average is
dominated by 1932-1945 (buy-and-hold +1,315%, strategy +165%). Protection was
weakest in the fastest crashes (1987: -28.3% against -34.6%; 2020: -31.2%
against -38.4%), where a 200-day average reacts too slowly.


## Deviations from the plan
Any change after registration is logged here with a date and reason.

###  2026-12-28: H2 calibration bug (found after the H2 run)
**Found:** in the H2 run the strategy's GARCH fit stopped after 5 optimizer steps at alpha 0.20, beta 0.78, log-likelihood -17,165, while reporting success. Other starting values reach -16,023 or higher. The buy-and-hold fit was unaffected. This likely explains part of the low calibration coverage. It is a bug in the code, not a change of method. 

**Robustness already checked (exploratory):** the final test at every block length in the 
grid gives p = 0.373 (b = 1), 0.374 (2), 0.382 (5), 0.370 (10), 0.369 (20), 0.383 (40), 
0.392 (80), 0.392 (160), 0.397 (320). The reading does not depend on b. 

**Fix, logged before rerunning:** each GARCH is fitted from 25 fixed starting values (alpha
in {0.03, 0.06, 0.10, 0.15, 0.20}, beta in {0.75, 0.80, 0.85, 0.90, 0.94}, alpha + beta <
0.995, omega set from the sample variance). The fit kept is the converged one with alpha +
beta < 1 and the highest log-likelihood; if none qualifies, the run stops. The best fits
for the strategy sit at alpha + beta close to 1, which the paper will state. 

**Update, same day, before any rerun: fix dropped.** The fix was tried on the real data in a copy of the code. For the strategy, the converged fits from the starting values the rule allows sit at alpha + beta = 1 to within rounding (the best, log-likelihood -15,999, has alpha 0.153 and beta 0.847). Two more report success without moving from their starting values. The only clearly stationary fit (log-likelihood -16,023, alpha + beta = 0.99986) implies a long-run volatility of about 22% a year, against the strategy's 11%. The original fit matched it (10.7%). A GARCH(1,1) fitted by maximum likelihood is therefore not a usable calibration model for a strategy that is often in cash, and the fix would replace a mis-fitted model with a worse one. There is no rerun and no `results/h2_corrected/`. The registered H2 result stands, and the block-length table above is the robustness check. Choosing a different volatility model now would be a new method picked after seeing the data, so none is adopted. The paper will state this as a limitation.

### 2026-09-28: Replication check 1 not met
**Plan:** daily industry returns compounded over a calendar year match French's annual industry file to within 0.1% per year.

**Result** (value-weighted industries, CRSP 202608 files, 1927-2025, years where the daily data is complete): 75.1% of the 4,591 industry-years are within 0.1 percentage point. The median gap is 0.05 points, the 95th percentile is 0.37 points, and the largest is 9.95 points (Real Estate, 1932). The gap appears in every era, so it is not a problem of the early years only. Reproduce with `python -m src.replication data/raw/2026-09-28`.

**Not changed:** the tolerance, the data, and every test in the plan. This check feeds none of the hypotheses. No strategy result had been computed when this was logged.

**Why the loader is not the cause:** French's annual file equals his own monthly file compounded to within 0.06 points (all 4,611 industry-years within 0.1 point). The gap is between the daily and the monthly files: 98.5% of industry-months are within 0.1 point, and the misses are the small, volatile industries.

**Likely cause (not confirmed):** the daily portfolios are re-weighted every day, while the monthly portfolios keep their start-of-month weights. Compounded daily returns from a daily-rebalanced portfolio need not equal the monthly return.

**What the paper will do:** report the check as not met, with the table above, in Appendix B. No replacement criterion is adopted.

### 2026-09-29: Replication check 2 (Faber) not met, by 0.03 points
**Plan:** the 10-month SMA rule on the market, 1972-2005, reproduces Faber's timing-minus-buy-and-hold differences (-0.06 points of CAGR, -3.47 points of standard deviation) to within 0.5 percentage points each. Faber's numbers were checked against Exhibit 9 of the published 2007 paper (S&P 500 11.24% / 17.47%, timing 11.18% / 14.00%) before the run. They match the plan.

**Result** (French market return Mkt-RF + RF and French T-bill rate, daily data compounded to months, 408 months):

| | CAGR % | SD % |
|---|---|---|
| Buy-and-hold | 11.15 | 15.85 |
| 10-month SMA | 10.56 | 12.38 |
| Difference | -0.59 | -3.46 |
| Faber's difference | -0.06 | -3.47 |
| Gap | 0.53 | 0.01 |

The SD gap is inside the tolerance. The CAGR gap is 0.53 points against a limit of 0.5, so the criterion is not met. Reproduce with `python -m src.faber_check data/raw/2026-09-28`.

**Not changed:** the tolerance, the rule, the data, the window and the sample dates. The check was run once. It feeds none of the hypotheses.

**Possible causes (not tested):** Faber's series is the S&P 500, not the French market portfolio, and his cash rate is 90-day commercial paper, not the T-bill rate. Both would move the CAGR difference.

**What the paper will do:** report the check as not met, with the table above, in Appendix B. No replacement criterion is adopted.

### 2026-09-29: Evaluation start date moved from 1927-05-31 to 1927-06-30
**Plan:** evaluation starts on "the first day every rule in the catalog has a valid signal", and the plan says 273 trading days of history covers the longest rule.

**Found:** the two statements disagree on the real calendar. In 1926-27 markets traded six days a week, about 25 trading days a month, so 273 trading days is only about 10.5 calendar months. Family 2 with N = 12 needs 12 month-end prices, and its first valid signal is 1927-06-30 (trading day 298). The 273-day rule gives 1927-05-31. Every other rule of families 1-5 is valid by then. This was measured on a flat price series over the real trading dates, so no strategy return was computed.

**Decision (Zach, 2026-09-29):** follow the plan's literal sentence. Evaluation starts on the later of the two dates, 1927-06-30, so every rule has a valid signal on day one. `rules.evaluation_start` computes it and `python -m src.validate_data data/raw/2026-09-28` reports it. The 273-day rule still decides when each industry enters the portfolios. Families 6-8 need at most 273 trading days, so they do not change the date.

**Not changed:** the rules, the grids, the tolerances and every hypothesis. The 1929 requirement (check 3) still holds: 1927-06-30 is before 1929-09-01. No strategy result had been computed when this was logged.

### 2026-09-29: Power-analysis clarifications (not a change to the plan)
The plan's power analysis leaves four details open. They are fixed here, before any power-analysis code has been written or run. None touches a locked item (primary test, rule catalog, sample splits, costs, crash definition, verdict thresholds, alpha).

| Date | Change | Reason |
|---|---|---|
| 2026-09-29 | (1) The effect size Delta is applied as a fixed additive daily return shift, found with a numerical root-finder so the synthetic strategy's population Delta-CE equals the target. | The plan says "constant shift" without saying how. An additive shift adds return without changing volatility. CRRA CE is not linear, so the shift cannot be computed in closed form. |
| 2026-09-29 | (2) The pre-1993 and post-1992 MDEs use paths resampled only from that period's own buy-and-hold returns (1926-1992, 1993-2025) with the matching T-bill rates, each at that period's length. The full-sample MDE uses the whole sample. | Cutting one full-sample path in two would give both halves the same mix of history. Only buy-and-hold returns are used, so no real strategy return is computed. |
| 2026-09-29 | (3) The shift is calibrated separately for every block setting x period x Delta (3 x 3 x 5 = 45 calibrations), each on one path 100 times the length of that period. | Block length changes how trendy the paths are and the period changes their volatility, so both move the strategy's baseline Delta-CE. |
| 2026-09-29 | (4) Block length comes from `arch.bootstrap.optimal_block_length` (the "stationary" column, which includes the Patton-Politis-White correction), computed on the daily buy-and-hold returns. Returns and T-bill rates are resampled together so each day's pair stays matched. The fixed settings are 252 and 1,260 days. | The plan names the method (Politis-White with the 2009 correction) but not an implementation. |

The 50/200 rule needs 200 days of warm-up on each synthetic path, so the evaluation window of each path starts after the warm-up.

### 2026-09-29: Supplementary power run (addition, not a change)
**Plan:** the power analysis uses Delta = 0.25, 0.5, 1.0, 1.5, 2.0. **Registered result:** no cell reaches 80% power by 2.0, so the plan's answer is "MDE > 2.0%", see Power analysis results. That result stays as it is and remains the answer to the plan's power analysis.

**Added (Zach's decision, 2026-09-29).** The grid and the rules below are locked now, before the supplementary run, and will not be adjusted after seeing its results. The code is `src/power_supp.py`.

1. **Extra effect sizes.** Delta = 0 and Delta = 3, 4, 6, 8, 12 (percent per year) in all nine cells, 500 paths each. Delta = 0 shows how often the test rejects when there is no effect (the size check). If no Delta up to 12 reaches 80% in a cell, its MDE is reported as "> 12"; the grid is not extended.
2. **More paths where the rate dipped.** Rule, fixed now: a cell is flagged if its registered rejection rate at Delta = 2.0 was below its rate at Delta = 0.25. Applying it to `results/power/power_cells.csv` flags three cells: post-1992 with 252-day blocks, post-1992 with 1,260-day blocks, and pre-1993 with 1,260-day blocks. In those cells every Delta (0, 0.25, 0.5, 1.0, 1.5, 2.0, 3, 4, 6, 8, 12) runs with 2,000 paths. If the dip disappears at 2,000 paths, it was noise. The MDE for a flagged cell uses its 2,000-path rows; for other cells it uses the registered 500-path rows plus the supplementary rows.
3. **Calibration check with numbers.** For every target, the Delta-CE the calibrated shift gives on an independent long path (fresh draws, same length) is saved next to the target, together with the calibration standard error. On the calibration path itself the shift hits the target by construction, so an independent path is what shows the error.
4. **Extra outputs.** Rejections in each tail, and the mean and SD of the t statistic. They show whether the test is conservative (SD below 1) or the rejections come from the wrong-sign tail.
5. **The unsaved exploratory runs are replaced** by this run, so the paper never cites a number that was not saved.
6. **Seeds** are fresh, so nothing repeats the registered run's draws. Spot-checks (50 paths per cell, 10,000 bootstrap draws) run as before.

**Not changed:** H1, its metric (CRRA Delta-CE, gamma = 5), the verdict thresholds, the rule catalog, the splits, costs, alpha, and the registered power result. H1 is not replaced by a Sharpe test or a lower gamma because it looks weak; those are already secondary tests. The supplementary run finishes before H1 runs on real data.

**How it will be reported:** in Appendix A next to the registered result, labeled supplementary. Run with `python -m src.power_supp data/raw/2026-09-28 results/power results/power_supp`.

## License
Code: MIT. Analysis plan: CC-BY 4.0.
