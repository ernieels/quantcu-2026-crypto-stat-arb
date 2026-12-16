# Train-Only Full 13-Configuration Comparison & 3-Axis Ablation (2021-07-01 to 2023-12-31)

- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Annualization:** $\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)
- **Frictions:** 5 bps Taker Fee + 3 bps Slippage = 8 bps/leg/side (2 legs) + Real Historical Binance Funding Rates
- **Data Scope:** Train ONLY (`2021-01-01` to `2023-12-31`; active trading `2021-07-01..2023-12-31`, 914 days).

## Complete 13-Configuration Results (`Baseline` + `C1–C12`)

| Config | Sharpe | Ann Return | Max DD | Min Margin % | Breaches | Forced Delev | Trades | Avg Hold (d) | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Stop/Break | MPC Unwinds | Max Eq Resid ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0.586 | 14.38% | 33.53% | 2.02% | 12 | 10 | 68 | 37.6 | 47,216.72 | -2,432.62 | 4,787.77 | 39,996.34 | 0 | 0 | `8.73e-11` |
| `C1_rolling_ols_sym_z_nostop` | 0.578 | 11.31% | 26.16% | -10.32% | 4 | 4 | 116 | 15.4 | 41,934.63 | -5,314.55 | 5,839.46 | 30,780.62 | 0 | 0 | `1.46e-10` |
| `C2_rolling_ols_sym_z_stop` | 0.047 | -0.86% | 26.69% | -10.32% | 1 | 0 | 94 | 13.6 | 4,240.43 | -2,319.78 | 4,064.88 | -2,144.23 | 16 | 0 | `4.37e-11` |
| `C3_rolling_ols_asym_q_nostop` | 0.694 | 14.98% | 22.18% | -10.32% | 4 | 4 | 158 | 13.8 | 55,434.97 | -5,089.85 | 8,494.62 | 41,850.51 | 0 | 0 | `8.73e-11` |
| `C4_rolling_ols_asym_q_stop` | 0.386 | 5.79% | 21.24% | -10.32% | 1 | 0 | 129 | 12.1 | 23,016.14 | -1,805.23 | 6,084.86 | 15,126.05 | 16 | 0 | `8.73e-11` |
| `C5_kalman_sym_z_nostop` | -0.223 | -5.96% | 23.80% | -15.35% | 7 | 3 | 166 | 3.3 | -4,041.58 | -3,535.03 | 6,685.01 | -14,261.62 | 0 | 0 | `2.91e-11` |
| `C6_kalman_sym_z_stop` | -0.549 | -9.17% | 28.42% | -15.35% | 2 | 0 | 115 | 3.1 | -15,610.64 | -1,320.65 | 4,469.81 | -21,401.10 | 13 | 0 | `4.37e-11` |
| `C7_kalman_asym_q_nostop` | -0.136 | -4.64% | 24.20% | -15.35% | 5 | 2 | 212 | 3.6 | -260.02 | -2,448.06 | 8,507.05 | -11,215.12 | 0 | 0 | `4.37e-11` |
| `C8_kalman_asym_q_stop` | -0.495 | -8.32% | 27.11% | -15.35% | 1 | 0 | 139 | 3.3 | -13,076.03 | -1,189.09 | 5,273.72 | -19,538.84 | 14 | 0 | `5.82e-11` |
| `C9_kalman_mpc_sym_z_nostop` | -0.447 | -9.24% | 25.53% | -15.35% | 2 | 0 | 168 | 3.2 | -12,310.02 | -2,487.98 | 6,749.17 | -21,547.18 | 0 | 12 | `8.73e-11` |
| `C10_kalman_mpc_sym_z_stop` | -0.707 | -11.33% | 30.78% | -15.35% | 2 | 0 | 115 | 2.9 | -20,215.89 | -1,352.45 | 4,424.51 | -25,992.85 | 13 | 6 | `5.82e-11` |
| `C11_kalman_mpc_asym_q_nostop` | -0.347 | -7.92% | 23.49% | -15.35% | 1 | 0 | 217 | 3.3 | -8,466.39 | -1,568.87 | 8,639.02 | -18,674.28 | 0 | 18 | `7.28e-11` |
| `C12_kalman_mpc_asym_q_stop` | -0.569 | -9.16% | 26.94% | -15.35% | 1 | 0 | 140 | 3.1 | -14,895.43 | -1,154.19 | 5,325.60 | -21,375.22 | 14 | 9 | `4.37e-11` |

## 3-Axis Marginal Factorial Ablation (`C1–C12`)

### Dimension 1: Hedge Ratio & Execution Model

| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rolling_ols` | 4 | 0.426 | 7.80% | 24.07% | -10.32% | 2.5 | 124.2 | 21,403.24 |
| `kalman_filter` | 4 | -0.351 | -7.02% | 25.88% | -15.35% | 3.8 | 158.0 | -16,604.17 |
| `kalman_filter_mpc` | 4 | -0.517 | -9.41% | 26.68% | -15.35% | 1.5 | 160.0 | -21,897.38 |

### Dimension 2: Spread Entry/Exit Threshold Rule

| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sym_z` | 6 | -0.217 | -4.21% | 26.89% | -13.67% | 3.0 | 129.0 | -9,094.39 |
| `asym_quantile` | 6 | -0.078 | -1.54% | 24.19% | -13.67% | 2.2 | 165.8 | -2,304.48 |

### Dimension 3: Position Stop-Loss / Regime-Break Control

| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `False` | 6 | 0.020 | -0.24% | 24.23% | -13.67% | 3.8 | 172.8 | 1,155.49 |
| `True` | 6 | -0.314 | -5.51% | 26.86% | -13.67% | 1.3 | 122.0 | -12,554.37 |
