# Train-Only Timescale-Matched Kalman (`delta=1e-6`) & MPC Ablation (`Baseline` + `C1–C4` + `C5b–C12b`)

- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Annualization:** $\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)
- **Timescale Matching Rationale:** `kalman_delta=1e-6, kalman_obs_var=1e-3` aligns Kalman effective memory (~60d) with `Rolling OLS (window=60)` without PnL grid search; all 13 prior trials (`delta=1e-4`) remain permanently logged (`N_trials_dsr = 21`).
- **Data Scope:** Train ONLY (`2021-01-01` to `2023-12-31`; active trading `2021-07-01..2023-12-31`, 914 days).

## Timescale-Matched 13-Configuration Comparison (`Baseline` + `C1–C4` + `C5b–C12b`)

| Config | Sharpe | $\Delta$ Sharpe vs `d=1e-4` | Ann Return | Max DD | Min Margin % | Breaches | Forced Delev | Trades | Avg Hold (d) | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | $\Delta$ Net PnL vs `d=1e-4` ($) | Stop/Break | MPC Unwinds | Max Eq Resid ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_static_ols_sym_z` | 0.586 | — | 14.38% | 33.53% | 2.02% | 12 | 10 | 68 | 37.6 | 47,216.72 | -2,432.62 | 4,787.77 | 39,996.34 | — | 0 | 0 | `8.73e-11` |
| `C1_rolling_ols_sym_z_nostop` | 0.578 | — | 11.31% | 26.16% | -10.32% | 4 | 4 | 116 | 15.4 | 41,934.63 | -5,314.55 | 5,839.46 | 30,780.62 | — | 0 | 0 | `1.46e-10` |
| `C2_rolling_ols_sym_z_stop` | 0.047 | — | -0.86% | 26.69% | -10.32% | 1 | 0 | 94 | 13.6 | 4,240.43 | -2,319.78 | 4,064.88 | -2,144.23 | — | 16 | 0 | `4.37e-11` |
| `C3_rolling_ols_asym_q_nostop` | 0.694 | — | 14.98% | 22.18% | -10.32% | 4 | 4 | 158 | 13.8 | 55,434.97 | -5,089.85 | 8,494.62 | 41,850.51 | — | 0 | 0 | `8.73e-11` |
| `C4_rolling_ols_asym_q_stop` | 0.386 | — | 5.79% | 21.24% | -10.32% | 1 | 0 | 129 | 12.1 | 23,016.14 | -1,805.23 | 6,084.86 | 15,126.05 | — | 16 | 0 | `8.73e-11` |
| `C5b_kalman_d1e6_sym_z_nostop` | 0.132 | +0.355 | 0.36% | 28.11% | -15.34% | 6 | 3 | 113 | 12.8 | 10,026.53 | -4,071.29 | 5,063.42 | 891.83 | +15,153.44 | 0 | 0 | `5.82e-11` |
| `C6b_kalman_d1e6_sym_z_stop` | -0.342 | +0.207 | -7.34% | 25.81% | -15.34% | 2 | 1 | 89 | 10.8 | -12,094.33 | -1,725.77 | 3,559.42 | -17,379.52 | +4,021.58 | 15 | 0 | `7.28e-11` |
| `C7b_kalman_d1e6_asym_q_nostop` | -0.209 | -0.073 | -7.75% | 32.35% | -19.94% | 6 | 4 | 149 | 12.5 | -7,901.50 | -4,830.46 | 5,548.32 | -18,280.28 | -7,065.16 | 0 | 0 | `2.91e-11` |
| `C8b_kalman_d1e6_asym_q_stop` | -0.482 | +0.013 | -10.53% | 30.72% | -19.94% | 2 | 1 | 119 | 10.6 | -17,370.45 | -2,768.65 | 4,186.08 | -24,325.18 | -4,786.34 | 15 | 0 | `4.37e-11` |
| `C9b_kalman_mpc_d1e6_sym_z_nostop` | -0.497 | -0.050 | -11.42% | 32.57% | -13.00% | 2 | 0 | 124 | 10.5 | -17,532.03 | -3,045.69 | 5,604.12 | -26,181.84 | -4,634.66 | 0 | 30 | `8.73e-11` |
| `C10b_kalman_mpc_d1e6_sym_z_stop` | -0.522 | +0.185 | -9.34% | 28.82% | -13.00% | 1 | 0 | 92 | 9.4 | -15,829.97 | -1,864.08 | 4,068.76 | -21,762.82 | +4,230.03 | 14 | 18 | `5.82e-11` |
| `C11b_kalman_mpc_d1e6_asym_q_nostop` | -0.682 | -0.335 | -14.87% | 34.03% | -13.00% | 1 | 0 | 155 | 9.9 | -22,976.02 | -3,900.65 | 6,299.05 | -33,175.71 | -14,501.43 | 0 | 40 | `5.82e-11` |
| `C12b_kalman_mpc_d1e6_asym_q_stop` | -0.724 | -0.155 | -12.84% | 32.44% | -13.00% | 1 | 0 | 118 | 9.5 | -21,522.06 | -2,834.67 | 4,752.00 | -29,108.73 | -7,733.50 | 14 | 21 | `4.37e-11` |

## Timescale-Matched 3-Axis Marginal Factorial Ablation (`C1–C4` vs `C5b–C8b` vs `C9b–C12b`)

### Dimension 1: Hedge Ratio & Execution Model

| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rolling_ols` | 4 | 0.426 | 7.80% | 24.07% | -10.32% | 2.5 | 124.2 | 21,403.24 |
| `kalman_filter` | 4 | -0.225 | -6.32% | 29.25% | -17.64% | 4.0 | 117.5 | -14,773.29 |
| `kalman_filter_mpc` | 4 | -0.606 | -12.11% | 31.96% | -13.00% | 1.2 | 122.2 | -27,557.28 |

### Dimension 2: Spread Entry/Exit Threshold Rule

| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sym_z` | 6 | -0.101 | -2.88% | 28.02% | -12.88% | 2.7 | 104.7 | -5,965.99 |
| `asym_quantile` | 6 | -0.169 | -4.20% | 28.82% | -14.42% | 2.5 | 138.0 | -7,985.56 |

### Dimension 3: Position Stop-Loss / Regime-Break Control

| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `False` | 6 | 0.003 | -1.23% | 29.23% | -13.65% | 3.8 | 135.8 | -685.81 |
| `True` | 6 | -0.273 | -5.85% | 27.62% | -13.65% | 1.3 | 106.8 | -13,265.74 |
