# Phase 4 Train-Only Credible Backtesting & Validation Report (2021-07-01 to 2023-12-31)

- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Annualization:** $\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)
- **Data Scope:** Train ONLY (`2021-01-01..2023-12-31`; active trading `2021-07-01..2023-12-31`, 914 days; Test Firewall 100% LOCKED).

## 1. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)

| Config | Trial Scope | N | SR (Ann) | SR* Null (Ann) | Skew | Raw Kurt | PSR(>0) | z_DSR | **DSR** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | N=21 (Primary) | 21 | 0.586 | 0.862 | -0.69 | 22.73 | 0.8199 | -0.430 | **0.3335** |
| `Baseline_static_ols_sym_z` | N=13 (Initial Grid) | 13 | 0.586 | 0.846 | -0.69 | 22.73 | 0.8199 | -0.406 | **0.3424** |
| `C1_rolling_ols_sym_z_nostop` | N=21 (Primary) | 21 | 0.578 | 0.862 | -0.93 | 19.57 | 0.8157 | -0.442 | **0.3292** |
| `C1_rolling_ols_sym_z_nostop` | N=13 (Initial Grid) | 13 | 0.578 | 0.846 | -0.93 | 19.57 | 0.8157 | -0.418 | **0.3380** |
| `C3_rolling_ols_asym_q_nostop` | N=21 (Primary) | 21 | 0.694 | 0.862 | -0.67 | 15.98 | 0.8605 | -0.261 | **0.3971** |
| `C3_rolling_ols_asym_q_nostop` | N=13 (Initial Grid) | 13 | 0.694 | 0.846 | -0.67 | 15.98 | 0.8605 | -0.236 | **0.4065** |
| `C4_rolling_ols_asym_q_stop` | N=21 (Primary) | 21 | 0.386 | 0.862 | -1.60 | 28.38 | 0.7257 | -0.740 | **0.2297** |
| `C4_rolling_ols_asym_q_stop` | N=13 (Initial Grid) | 13 | 0.386 | 0.846 | -1.60 | 28.38 | 0.7257 | -0.716 | **0.2371** |
| `C5b_kalman_d1e6_sym_z_nostop` | N=21 (Primary) | 21 | 0.132 | 0.862 | -4.68 | 69.61 | 0.5813 | -1.136 | **0.1281** |
| `C5b_kalman_d1e6_sym_z_nostop` | N=13 (Initial Grid) | 13 | 0.132 | 0.846 | -4.68 | 69.61 | 0.5813 | -1.111 | **0.1332** |

## 2. Intentional 1-Bar Look-Ahead Bias Contrast Test

| Config | Causal Sharpe | Look-Ahead (+1 bar) Sharpe | Delta Sharpe | Causal Ann Ret | Look-Ahead Ann Ret | Causal Net PnL ($) | Look-Ahead Net PnL ($) | Inflates? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0.586 | -1.532 | -2.118 | 14.38% | -44.30% | 39,996.34 | -76,903.91 | False |
| `C3_rolling_ols_asym_q_nostop` | 0.694 | -3.872 | -4.566 | 14.98% | -69.57% | 41,850.51 | -94,917.44 | False |
| `C4_rolling_ols_asym_q_stop` | 0.386 | -3.470 | -3.855 | 5.79% | -48.97% | 15,126.05 | -81,448.80 | False |

> **Contrarian Timing Mechanics Note:** Shifting decision signals forward by 1 bar (`.shift(-1)` at bar $t$ close while filling at genuine bar $t$ prices and incurring $t \to t+1$ MTM) forces a **contrarian mean-reversion** rule to enter Long at bar $t$ right *before* the adverse drop $t \to t+1$ that drives $\text{spread}_{t+1}$ below the lower threshold, and to exit at bar $t$ before the mean-reversion rebound $t \to t+1$. A large negative $\Delta\text{Sharpe}$ therefore confirms sharp 1-bar causal timing sensitivity and zero baked-in look-ahead in the production backtester.

## 3. Cost Sensitivity Sweep (0–35 bps/leg), Break-Even Costs & Funding Stress

### 3A. Cost Sweep (8 bps Base vs 16 bps 2x Cost Highlighted)

| Config | Cost (bps/leg) | Tag | Sharpe | Ann Return | Max DD | Fees ($) | Net PnL ($) | Breaches | Forced Delev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0.0 | — | 0.625 | 15.80% | 32.25% | 0.00 | 44,376.56 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 4.0 | — | 0.606 | 15.09% | 32.89% | 2,412.07 | 42,170.20 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 8.0 | **Base (1x)** | 0.586 | 14.38% | 33.53% | 4,787.77 | 39,996.34 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 12.0 | — | 0.567 | 13.68% | 34.16% | 7,127.62 | 37,854.50 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 16.0 | **2x Cost** | 0.547 | 12.98% | 34.79% | 9,432.12 | 35,744.23 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 20.0 | — | 0.527 | 12.29% | 35.41% | 11,701.79 | 33,665.09 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 25.0 | — | 0.503 | 11.42% | 36.18% | 14,490.62 | 31,109.25 | 12 | 10 |
| `Baseline_static_ols_sym_z` | 35.0 | — | 0.459 | 9.91% | 37.69% | 19,976.51 | 26,682.48 | 13 | 11 |
| `C3_rolling_ols_asym_q_nostop` | 0.0 | — | 0.810 | 18.27% | 21.84% | 0.00 | 52,225.59 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 4.0 | — | 0.752 | 16.62% | 22.01% | 4,327.85 | 46,948.68 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 8.0 | **Base (1x)** | 0.694 | 14.98% | 22.18% | 8,494.62 | 41,850.51 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 12.0 | — | 0.637 | 13.37% | 22.34% | 12,505.86 | 36,925.18 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 16.0 | **2x Cost** | 0.579 | 11.78% | 22.51% | 16,366.96 | 32,166.95 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 20.0 | — | 0.521 | 10.21% | 22.68% | 20,083.11 | 27,570.29 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 25.0 | — | 0.449 | 8.28% | 22.88% | 24,532.13 | 22,043.53 | 4 | 4 |
| `C3_rolling_ols_asym_q_nostop` | 35.0 | — | 0.304 | 4.51% | 24.09% | 32,811.73 | 11,682.34 | 4 | 4 |
| `C4_rolling_ols_asym_q_stop` | 0.0 | — | 0.502 | 8.23% | 20.57% | 0.00 | 21,913.07 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 4.0 | — | 0.444 | 7.00% | 20.91% | 3,087.16 | 18,472.17 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 8.0 | **Base (1x)** | 0.386 | 5.79% | 21.24% | 6,084.86 | 15,126.05 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 12.0 | — | 0.327 | 4.58% | 21.91% | 8,995.57 | 11,872.15 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 16.0 | **2x Cost** | 0.269 | 3.39% | 22.61% | 11,821.69 | 8,708.00 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 20.0 | — | 0.211 | 2.21% | 23.30% | 14,565.56 | 5,631.18 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 25.0 | — | 0.138 | 0.76% | 24.15% | 17,883.20 | 1,904.39 | 1 | 0 |
| `C4_rolling_ols_asym_q_stop` | 35.0 | — | -0.008 | -2.10% | 25.83% | 24,160.68 | -5,168.53 | 1 | 0 |

### 3B. Break-Even Cost Summary (vs `Baseline_static_ols_sym_z`)

| Config | Sharpe @ 8 bps | Sharpe @ 16 bps (2x) | BE vs Baseline (Same Cost) | BE vs Baseline (Base 8 bps) | BE vs Zero Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 0.694 | 0.579 | 19.33 bps | 15.50 bps | 55.92 bps (extrapolated_beyond_35bps) |
| `C4_rolling_ols_asym_q_stop` | 0.386 | 0.269 | always_below | always_below | 34.46 bps (crossed_at_34.46_bps) |

### 3C. Funding Stress Test (0x / 1x Base / 2x Real Funding at 8 bps/leg)

| Config | Funding Scenario | Sharpe | Ann Return | Max DD | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Min Margin % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0x (No Funding) | 0.565 | 13.51% | 32.80% | 42,002.55 | 0.00 | 4,661.32 | 37,341.23 | 3.98% |
| `Baseline_static_ols_sym_z` | 1x (Base Real Funding) | 0.586 | 14.38% | 33.53% | 47,216.72 | -2,432.62 | 4,787.77 | 39,996.34 | 2.02% |
| `Baseline_static_ols_sym_z` | 2x (Double Funding Stress) | 0.580 | 14.28% | 34.12% | 49,397.42 | -4,945.12 | 4,760.28 | 39,692.02 | 0.05% |
| `C3_rolling_ols_asym_q_nostop` | 0x (No Funding) | 0.780 | 17.27% | 20.76% | 57,715.90 | 0.00 | 8,706.32 | 49,009.58 | -7.62% |
| `C3_rolling_ols_asym_q_nostop` | 1x (Base Real Funding) | 0.694 | 14.98% | 22.18% | 55,434.97 | -5,089.85 | 8,494.62 | 41,850.51 | -10.32% |
| `C3_rolling_ols_asym_q_nostop` | 2x (Double Funding Stress) | 0.612 | 12.80% | 23.50% | 53,457.57 | -9,966.48 | 8,298.01 | 35,193.07 | -13.01% |
| `C4_rolling_ols_asym_q_stop` | 0x (No Funding) | 0.429 | 6.65% | 20.67% | 23,645.14 | 0.00 | 6,157.92 | 17,487.22 | -7.62% |
| `C4_rolling_ols_asym_q_stop` | 1x (Base Real Funding) | 0.386 | 5.79% | 21.24% | 23,016.14 | -1,805.23 | 6,084.86 | 15,126.05 | -10.32% |
| `C4_rolling_ols_asym_q_stop` | 2x (Double Funding Stress) | 0.343 | 4.92% | 22.21% | 22,391.86 | -3,604.15 | 6,011.84 | 12,775.87 | -13.01% |

## 4. Sub-Period Regime Breakdown (Exact PnL Additivity Verified)

- Additivity check `|sum(sub net_pnl) - full net_pnl|`: `Baseline_static_ols_sym_z`=`0.00e+00` USD, `C3_rolling_ols_asym_q_nostop`=`0.00e+00` USD, `C4_rolling_ols_asym_q_stop`=`0.00e+00` USD

| Config | Regime | Days | Total Ret | Ann Ret | Sharpe | Max DD | Min Margin % | Breaches | Trades | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 2021-H2 (Bull / Alt Rotation) | 184 | 53.91% | 135.23% | 3.384 | 10.21% | 11.20% | 2 | 9 | 53,621.16 | 739.79 | 450.20 | 53,910.75 |
| `Baseline_static_ols_sym_z` | 2022 (Crypto Winter / LUNA-FTX) | 365 | -4.00% | -4.00% | 0.041 | 23.63% | 2.02% | 7 | 24 | -571.14 | -3,986.09 | 1,602.39 | -6,159.62 |
| `Baseline_static_ols_sym_z` | 2023 (Recovery / Low Vol) | 365 | -5.25% | -5.25% | -0.003 | 31.42% | 9.82% | 3 | 35 | -5,833.31 | 813.69 | 2,735.18 | -7,754.80 |
| `C3_rolling_ols_asym_q_nostop` | 2021-H2 (Bull / Alt Rotation) | 184 | -8.80% | -16.70% | -0.616 | 18.51% | 15.64% | 1 | 28 | -7,304.66 | -223.30 | 1,273.43 | -8,801.39 |
| `C3_rolling_ols_asym_q_nostop` | 2022 (Crypto Winter / LUNA-FTX) | 365 | 46.30% | 46.30% | 1.609 | 22.18% | -10.32% | 1 | 62 | 46,848.01 | -1,809.05 | 2,811.41 | 42,227.55 |
| `C3_rolling_ols_asym_q_nostop` | 2023 (Recovery / Low Vol) | 365 | 6.31% | 6.31% | 0.381 | 13.70% | 17.23% | 2 | 68 | 15,891.62 | -3,057.50 | 4,409.78 | 8,424.35 |
| `C4_rolling_ols_asym_q_stop` | 2021-H2 (Bull / Alt Rotation) | 184 | -11.74% | -21.95% | -1.055 | 18.58% | 25.16% | 0 | 23 | -10,328.63 | -351.11 | 1,064.46 | -11,744.21 |
| `C4_rolling_ols_asym_q_stop` | 2022 (Crypto Winter / LUNA-FTX) | 365 | 29.91% | 29.91% | 1.272 | 20.61% | -10.32% | 1 | 54 | 29,838.77 | -1,123.42 | 2,319.48 | 26,395.87 |
| `C4_rolling_ols_asym_q_stop` | 2023 (Recovery / Low Vol) | 365 | 0.41% | 0.41% | 0.102 | 11.00% | 21.50% | 0 | 52 | 3,506.00 | -330.70 | 2,700.92 | 474.39 |

## 5. Signal Circular-Shift Placebo Permutation Test (`n_perms=50`, `seed=42`)

| Config | Observed Sharpe | Placebo Mean Sharpe | Placebo Std | Placebo P95 | Placebo Max | Count >= Obs | Empirical p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 0.694 | -0.196 | 0.483 | 0.545 | 0.625 | 0/50 | **0.0196** |
| `C4_rolling_ols_asym_q_stop` | 0.386 | -0.102 | 0.535 | 0.729 | 1.137 | 6/50 | **0.1373** |

## 6. Draft Pre-Registration Risk Limit & Kill Rule Summary (For Review Before `unlock-test`)

| Candidate Config | Train Sharpe | Train Max DD | Proposed 1.5x Kill DD Limit | Train VaR 95% (Daily) | Train ES 95% (Daily) | Train Min Margin % | Train Breaches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 0.694 | 22.18% | **33.27%** | 1.90% | 3.04% | -10.32% | 4 |
| `C4_rolling_ols_asym_q_stop` | 0.386 | 21.24% | **31.86%** | 1.41% | 2.49% | -10.32% | 1 |
| `Baseline_static_ols_sym_z` | 0.586 | 33.53% | **50.00%** | 2.15% | 3.83% | 2.02% | 12 |

- **Recommended Position Sizing (Locked for OOS):** Equal-weight Top-5 non-overlapping sector-capped pairs (max 2/sector), 65% of sleeve equity deployed as 50% initial margin (35% cash reserve buffer for first-business-day monthly top-ups under Theme B 20% daily Maintenance Margin law).
- **Draft Kill Rule (`C3_rolling_ols_asym_q_nostop`):** Halt new entries and close open spreads if OOS drawdown exceeds 33.27% (1.5x Train Max DD) OR daily portfolio loss breaches 2.0x Train ES95 (6.08%).
- **Status:** Test Firewall remains **LOCKED** (`.agents/test_unlocked.json` not created). Awaiting Coordinator & user approval before `trial_ledger.py unlock-test`.
