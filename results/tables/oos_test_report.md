# Phase 5 One-Shot Out-of-Sample Test Report (2024-01-01 to 2026-11-30)

- **Locked Champion:** `C3_rolling_ols_asym_q_nostop` (pre-registered before Test unlock; `N_trials_dsr = 21` Train trials)
- **Benchmark:** `Baseline_static_ols_sym_z`
- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Annualization:** $\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)
- **OOS Span:** `2024-01-01` to `2026-11-30` (`1065` active OOS days across `12` quarterly rebalances, `56` scheduled pair-quarters; `$100,000.00` starting capital)
- **Exact Equity Conservation Residuals:** `C3` = `8.73e-11` USD, `Baseline` = `6.55e-11` USD, `C3 Kill-Stopped` = `7.28e-11` USD (all `< 1e-8` USD)

## 1. Headline Out-of-Sample Performance (Base Cost: 8 bps/leg/side, Real Funding ON)

| Strategy | Sharpe | Ann Ret | Total Ret | Max DD | Calmar | VaR 95% | ES 95% | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Final Equity ($) | Trades | Win Rate | Avg Hold (d) | Min Margin % | Breaches | Forced Delev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` (Unstopped) | **-0.535** | -13.96% | -35.52% | 42.19% | -0.331 | 1.85% | 3.23% | -25,858.16 | -3,894.32 | 5,764.43 | **-35,516.91** | 64,483.09 | 170 | 61.8% | 15.2 | 10.63% | 16 | 13 |
| `C3_rolling_ols_asym_q_nostop` (Kill-Stopped) | **-0.654** | -12.05% | -31.25% | 34.02% | — | — | — | — | — | (+18.25 liq) | **-31,253.93** | 68,746.07 | 90 | — | — | — | — | — |
| `Baseline_static_ols_sym_z` | **-1.051** | -28.57% | -62.53% | 67.36% | -0.424 | 2.05% | 3.82% | -56,562.42 | -3,790.89 | 2,178.53 | **-62,531.84** | 37,468.16 | 70 | 50.0% | 43.6 | 4.94% | 16 | 14 |

## 2. Pre-Registered Risk Limits & Kill Rule Audit

- **Pre-Registered Kill Rule (`C3`):** Halt permanently and liquidate to cash if OOS DD > `33.27%` (1.5x Train Max DD of `22.18%`).
- **Kill Rule Triggered?** `True` | **Kill Date:** `2025-06-28` | **DD at Trigger:** `34.00%` | **Liquidation Fee (8 bps):** `$18.25` | **Post-Kill Cash:** `$68,746.07`

| Strategy | OOS Days | VaR95 Breaches (>1.90%) | VaR95 Breach % | ES95 Breaches (>3.04%) | ES95 Breach % | Realized OOS VaR95 | Realized OOS ES95 | OOS Max DD | Max DD Date | Breached 33.27% Limit? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 1065 | 49 | 4.60% | 20 | 1.88% | 1.85% | 3.23% | 42.19% | 2026-09-27 | True |
| `Baseline_static_ols_sym_z` | 1065 | 65 | 6.10% | 25 | 2.35% | 2.05% | 3.82% | 67.36% | 2026-11-14 | True |

## 3. Crisis Period Deep-Dive: April 2025 US Tariff Shock (2025-04-01 to 2025-04-30)

| Strategy | Days | Start Equity ($) | End Equity ($) | Total Ret | Sharpe | Max DD | Min Margin % | Breaches | Forced Delev | Trades | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 30 | 77,331.93 | 72,201.15 | -6.63% | -3.489 | 6.63% | 18.06% | 1 | 0 | 3 | -4,567.70 | -409.88 | 153.19 | -5,130.78 |
| `C3_rolling_ols_asym_q_nostop_KILL_STOPPED` | 30 | 77,331.93 | 72,201.15 | -6.63% | -3.489 | 6.63% | 18.06% | 1 | 0 | 3 | -4,567.70 | -409.88 | 153.19 | -5,130.78 |
| `Baseline_static_ols_sym_z` | 30 | 58,622.06 | 61,301.86 | 4.57% | 1.395 | 9.01% | 20.32% | 0 | 0 | 2 | 2,673.15 | 105.45 | 98.79 | 2,679.81 |

## 4. Disjoint Annual OOS Regime Breakdown (Exact PnL Additivity Verified)

- Additivity check `|sum(annual net_pnl) - full OOS net_pnl|`: `C3` = `0.00e+00` USD, `Baseline` = `0.00e+00` USD

| Config | Regime | Days | Total Ret | Ann Ret | Sharpe | Max DD | Min Margin % | Breaches | Trades | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 2024 (OOS Year 1) | 366 | -21.42% | -21.37% | -0.845 | 32.89% | 12.16% | 10 | 66 | -19,109.39 | 229.93 | 2,541.53 | -21,420.99 |
| `C3_rolling_ols_asym_q_nostop` | 2025 (OOS Year 2) | 365 | -12.50% | -12.50% | -0.511 | 22.82% | 10.63% | 3 | 54 | -7,509.77 | -621.14 | 1,690.15 | -9,821.06 |
| `C3_rolling_ols_asym_q_nostop` | 2026 YTD (Jan-Nov 2026) | 334 | -6.22% | -6.77% | -0.192 | 22.05% | 11.93% | 3 | 50 | 761.01 | -3,503.11 | 1,532.75 | -4,274.85 |
| `Baseline_static_ols_sym_z` | 2024 (OOS Year 1) | 366 | -30.68% | -30.61% | -0.893 | 42.61% | 4.94% | 9 | 26 | -29,704.57 | 223.79 | 1,197.18 | -30,677.96 |
| `Baseline_static_ols_sym_z` | 2025 (OOS Year 2) | 365 | -27.50% | -27.50% | -1.144 | 29.93% | 7.67% | 2 | 24 | -17,935.27 | -550.08 | 579.10 | -19,064.45 |
| `Baseline_static_ols_sym_z` | 2026 YTD (Jan-Nov 2026) | 334 | -25.45% | -27.45% | -1.245 | 26.99% | 11.45% | 5 | 20 | -8,922.58 | -3,464.60 | 402.24 | -12,789.43 |

## 5. OOS Cost Sensitivity Sweep (0–25 bps/leg), 2x Cost Check & Funding Stress

### 5A. OOS Cost Sweep

| Config | Cost (bps/leg) | Tag | Sharpe | Ann Return | Max DD | Fees ($) | Net PnL ($) | Breaches | Forced Delev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0.0 | — | -1.012 | -27.75% | 66.60% | 0.00 | -61,262.72 | 16 | 14 |
| `Baseline_static_ols_sym_z` | 8.0 | **Base (1x)** | -1.051 | -28.57% | 67.36% | 2,178.53 | -62,531.84 | 16 | 14 |
| `Baseline_static_ols_sym_z` | 16.0 | **2x Cost** | -1.091 | -29.38% | 68.11% | 4,301.52 | -63,761.74 | 16 | 14 |
| `Baseline_static_ols_sym_z` | 25.0 | — | -1.135 | -30.29% | 68.93% | 6,625.30 | -65,099.93 | 16 | 14 |
| `C3_rolling_ols_asym_q_nostop` | 0.0 | — | -0.418 | -11.60% | 38.24% | 0.00 | -30,204.88 | 16 | 13 |
| `C3_rolling_ols_asym_q_nostop` | 8.0 | **Base (1x)** | -0.535 | -13.96% | 42.19% | 5,764.43 | -35,516.91 | 16 | 13 |
| `C3_rolling_ols_asym_q_nostop` | 16.0 | **2x Cost** | -0.653 | -16.27% | 46.31% | 11,109.39 | -40,431.31 | 16 | 13 |
| `C3_rolling_ols_asym_q_nostop` | 25.0 | — | -0.785 | -18.79% | 50.61% | 16,659.18 | -45,521.09 | 16 | 13 |

### 5B. OOS Break-Even Cost Summary

| Config | Sharpe @ 8 bps | Sharpe @ 16 bps (2x) | BE vs Baseline (Same Cost) | BE vs Baseline (Base 8 bps) | BE vs Zero Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | -0.535 | -0.653 | always_above_up_to_25bps | always_above_up_to_25bps | always_below |

### 5C. OOS Funding Stress (0x / 1x / 2x Real Funding at 8 bps/leg)

| Config | Funding Scenario | Sharpe | Ann Return | Max DD | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Min Margin % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0x (No Funding) | -0.971 | -26.13% | 64.19% | -56,445.32 | 0.00 | 2,222.86 | -58,668.18 | 4.82% |
| `Baseline_static_ols_sym_z` | 1x (Base Real Funding) | -1.051 | -28.57% | 67.36% | -56,562.42 | -3,790.89 | 2,178.53 | -62,531.84 | 4.94% |
| `Baseline_static_ols_sym_z` | 2x (Double Funding Stress) | -1.131 | -31.22% | 70.62% | -56,689.72 | -7,627.86 | 2,133.55 | -66,451.13 | 5.06% |
| `C3_rolling_ols_asym_q_nostop` | 0x (No Funding) | -0.450 | -11.99% | 40.99% | -25,242.37 | 0.00 | 5,868.51 | -31,110.87 | 10.62% |
| `C3_rolling_ols_asym_q_nostop` | 1x (Base Real Funding) | -0.535 | -13.96% | 42.19% | -25,858.16 | -3,894.32 | 5,764.43 | -35,516.91 | 10.63% |
| `C3_rolling_ols_asym_q_nostop` | 2x (Double Funding Stress) | -0.601 | -15.75% | 45.60% | -25,569.11 | -8,058.73 | 5,720.72 | -39,348.55 | 5.17% |

## 6. Theme B Margin Law & OOS Delisting Settlement Audit

| Strategy | Margin Breaches (<20%) | Forced Deleveragings | Monthly Top-Ups | Delisting Settlements | Min Pair Margin % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C3_rolling_ols_asym_q_nostop` | 16 | 13 | 20 | 0 | 10.63% |
| `Baseline_static_ols_sym_z` | 16 | 14 | 25 | 0 | 4.94% |

- No active-position delisting settlements occurred during OOS.

## 7. Mandatory Theme B Extra Task: OOS Cointegration Persistence & Half-Life Audit

- **Scheduled OOS Pair-Quarters:** `56` total (`56` evaluable with `>=20` bars, `0` truncated `<20` bars).
- **OOS Engle-Granger Pass Rate (`p <= 0.05`):** `3/56` (**5.4%**)
- **OOS Gregory-Hansen Model C/S Pass Rate (`ADF* <= -4.95`, allowing regime shift):** `12/56` (**21.4%**)
- **OOS Mean-Reverting Pairs (`0 < phi < 1`):** `55/56` (**98.2%**)

### 7A. Formation Half-Life vs Realized OOS Half-Life vs Actual Trade Holding Days

| Metric | Count | Mean (Days) | Median (Days) |
| :--- | :---: | :---: | :---: |
| Formation Half-Life (Scheduled Pairs) | 56 | 4.72 | 3.93 |
| Realized OOS Half-Life (Mean-Reverting Pairs) | 55 | 10.13 | 5.53 |
| `C3` Actual Holding Days (All Trades) | 170 | 15.18 | 13.00 |
| `C3` Actual Holding Days (`mean_reversion` Exits) | 137 | 15.49 | 13.00 |
| `Baseline` Actual Holding Days (All Trades) | 70 | 43.64 | 39.50 |
| `Baseline` Actual Holding Days (`mean_reversion` Exits) | 26 | 25.00 | 17.50 |

### 7B. Long-Horizon Persistence: Final Train Quarter (2023-10-01) Pairs Over Full OOS (2024-01-01 to 2026-11-30)

| Rank | Pair (Y / X) | Sector | Form EG p | Form HL (d) | OOS Bars | OOS EG p | EG Pass? | OOS GH ADF* | GH Pass? | OOS HL (d) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `IOTAUSDT` / `ICXUSDT` | Layer-1 (Enterprise & Legacy) | 0.0000 | 9.1 | 969 | 0.2557 | False | -4.25 | False | 79.9 |
| 2 | `OCEANUSDT` / `FILUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.0009 | 3.7 | 177 | 0.7626 | False | -4.87 | False | 25.1 |
| 3 | `ONTUSDT` / `VETUSDT` | Layer-1 (Enterprise & Legacy) | 0.0016 | 3.2 | 1065 | 0.1513 | False | -4.20 | False | 39.6 |
| 4 | `ZRXUSDT` / `1INCHUSDT` | DeFi (DEX, Lending & Yield) | 0.0018 | 4.1 | 1065 | 0.0030 | True | -5.40 | True | 28.4 |
| 5 | `XMRUSDT` / `BTCUSDT` | Payment, Store-of-Value & PoW | 0.0021 | 3.3 | 1065 | 0.9471 | False | -4.06 | False | 244.8 |

### 7C. Quarterly OOS Cointegration Persistence Summary

| Quarter Start | Pairs | Evaluable (>=20d) | EG Pass (5%) | GH C/S Pass (5%) | Mean-Rev | Median Form HL (d) | Median OOS HL (d) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2024-01-01` | 5 | 5 | 0 | 0 | 5 | 4.0 | 10.1 |
| `2024-04-01` | 5 | 5 | 0 | 3 | 5 | 3.6 | 6.6 |
| `2024-07-01` | 5 | 5 | 1 | 1 | 5 | 3.4 | 5.0 |
| `2024-10-01` | 5 | 5 | 0 | 4 | 5 | 3.7 | 3.7 |
| `2025-01-01` | 5 | 5 | 0 | 1 | 5 | 3.6 | 6.2 |
| `2025-04-01` | 5 | 5 | 0 | 0 | 5 | 5.5 | 10.2 |
| `2025-07-01` | 5 | 5 | 0 | 0 | 5 | 3.5 | 6.0 |
| `2025-10-01` | 5 | 5 | 0 | 0 | 5 | 4.4 | 3.8 |
| `2026-01-01` | 5 | 5 | 2 | 2 | 4 | 3.8 | 4.6 |
| `2026-04-01` | 5 | 5 | 0 | 1 | 5 | 4.1 | 9.5 |
| `2026-07-01` | 4 | 4 | 0 | 0 | 4 | 4.6 | 6.7 |
| `2026-10-01` | 2 | 2 | 0 | 0 | 2 | 5.1 | 3.6 |
