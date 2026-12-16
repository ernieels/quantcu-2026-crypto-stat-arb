# Hand-Coded Model Parity Verification (Train Only: 2021-01-01 to 2023-12-31)

- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Data Scope:** `data/processed/train_close.parquet` strictly (`2021-01-01..2023-12-31`, 1,095 daily `00:00 UTC` rows; Test data untouched).

| Pair | Method | Reference Library | Metric | Max Abs Error | Tolerance | Status | Regression Space | Hedge Ratio Unit | Sample Beta | Sample Half-Life (d) | Sample Log-Lik |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| ETHUSDT/SOLUSDT | `ols_regression` | `statsmodels.api.OLS` | `alpha` | `5.329e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `ols_regression` | `statsmodels.api.OLS` | `beta` | `3.331e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `ols_regression` | `statsmodels.api.OLS` | `residuals` | `7.105e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `ols_regression` | `statsmodels.api.OLS` | `se_beta` | `3.469e-18` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `ols_regression` | `statsmodels.api.OLS` | `t_stat_beta` | `2.132e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `ols_regression` | `statsmodels.api.OLS` | `r_squared` | `1.110e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `ols_regression` | `numpy.linalg.lstsq` | `beta` | `3.331e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3276 | — | — |
| ETHUSDT/SOLUSDT | `estimate_half_life` | `statsmodels.api.OLS` | `phi` | `5.204e-18` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | — | 50.06 | — |
| ETHUSDT/SOLUSDT | `estimate_half_life` | `statsmodels.api.OLS` | `half_life_days` | `0.000e+00` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | — | 50.06 | — |
| ETHUSDT/SOLUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `alpha` | `6.661e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.2163 | — | — |
| ETHUSDT/SOLUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `beta` | `1.554e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.2163 | — | — |
| ETHUSDT/SOLUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `r_squared` | `5.329e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.2163 | — | — |
| ETHUSDT/SOLUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `spread` | `6.040e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.2163 | — | — |
| ETHUSDT/SOLUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `beta` | `2.010e-13` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3094 | — | 1828.29 |
| ETHUSDT/SOLUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `alpha` | `1.590e-13` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3094 | — | 1828.29 |
| ETHUSDT/SOLUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `spread_pred` | `6.306e-14` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3094 | — | 1828.29 |
| ETHUSDT/SOLUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `innovation_var` | `9.159e-16` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3094 | — | 1828.29 |
| ETHUSDT/SOLUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `p_cov` | `7.994e-15` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3094 | — | 1828.29 |
| ETHUSDT/SOLUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `log_likelihood` | `1.182e-11` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.3094 | — | 1828.29 |
| UNIUSDT/AAVEUSDT | `ols_regression` | `statsmodels.api.OLS` | `alpha` | `3.997e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `ols_regression` | `statsmodels.api.OLS` | `beta` | `6.661e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `ols_regression` | `statsmodels.api.OLS` | `residuals` | `1.776e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `ols_regression` | `statsmodels.api.OLS` | `se_beta` | `8.674e-19` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `ols_regression` | `statsmodels.api.OLS` | `t_stat_beta` | `9.948e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `ols_regression` | `statsmodels.api.OLS` | `r_squared` | `0.000e+00` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `ols_regression` | `numpy.linalg.lstsq` | `beta` | `2.220e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.9377 | — | — |
| UNIUSDT/AAVEUSDT | `estimate_half_life` | `statsmodels.api.OLS` | `phi` | `1.041e-17` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | — | 28.17 | — |
| UNIUSDT/AAVEUSDT | `estimate_half_life` | `statsmodels.api.OLS` | `half_life_days` | `0.000e+00` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | — | 28.17 | — |
| UNIUSDT/AAVEUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `alpha` | `9.948e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 1.4744 | — | — |
| UNIUSDT/AAVEUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `beta` | `1.865e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 1.4744 | — | — |
| UNIUSDT/AAVEUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `r_squared` | `1.443e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 1.4744 | — | — |
| UNIUSDT/AAVEUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `spread` | `2.842e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 1.4744 | — | — |
| UNIUSDT/AAVEUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `beta` | `2.742e-14` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.7051 | — | 1815.16 |
| UNIUSDT/AAVEUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `alpha` | `1.326e-13` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.7051 | — | 1815.16 |
| UNIUSDT/AAVEUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `spread_pred` | `4.219e-15` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.7051 | — | 1815.16 |
| UNIUSDT/AAVEUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `innovation_var` | `5.169e-16` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.7051 | — | 1815.16 |
| UNIUSDT/AAVEUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `p_cov` | `2.820e-14` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.7051 | — | 1815.16 |
| UNIUSDT/AAVEUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `log_likelihood` | `9.095e-13` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.7051 | — | 1815.16 |
| LTCUSDT/BCHUSDT | `ols_regression` | `statsmodels.api.OLS` | `alpha` | `3.109e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `ols_regression` | `statsmodels.api.OLS` | `beta` | `2.220e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `ols_regression` | `statsmodels.api.OLS` | `residuals` | `2.665e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `ols_regression` | `statsmodels.api.OLS` | `se_beta` | `3.469e-18` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `ols_regression` | `statsmodels.api.OLS` | `t_stat_beta` | `4.263e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `ols_regression` | `statsmodels.api.OLS` | `r_squared` | `0.000e+00` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `ols_regression` | `numpy.linalg.lstsq` | `beta` | `1.110e-16` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6159 | — | — |
| LTCUSDT/BCHUSDT | `estimate_half_life` | `statsmodels.api.OLS` | `phi` | `1.735e-18` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | — | 76.75 | — |
| LTCUSDT/BCHUSDT | `estimate_half_life` | `statsmodels.api.OLS` | `half_life_days` | `0.000e+00` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | — | 76.75 | — |
| LTCUSDT/BCHUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `alpha` | `1.350e-13` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.4913 | — | — |
| LTCUSDT/BCHUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `beta` | `2.154e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.4913 | — | — |
| LTCUSDT/BCHUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `r_squared` | `5.773e-15` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.4913 | — | — |
| LTCUSDT/BCHUSDT | `rolling_ols(w=60)` | `statsmodels.RollingOLS` | `spread` | `7.105e-14` | `1e-12` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.4913 | — | — |
| LTCUSDT/BCHUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `beta` | `2.998e-15` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6560 | — | 1796.68 |
| LTCUSDT/BCHUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `alpha` | `1.771e-14` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6560 | — | 1796.68 |
| LTCUSDT/BCHUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `spread_pred` | `1.776e-15` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6560 | — | 1796.68 |
| LTCUSDT/BCHUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `innovation_var` | `1.142e-15` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6560 | — | 1796.68 |
| LTCUSDT/BCHUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `p_cov` | `2.331e-15` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6560 | — | 1796.68 |
| LTCUSDT/BCHUSDT | `kalman_filter_hedge_ratio` | `statsmodels.MLEModel` | `log_likelihood` | `1.137e-12` | `1e-10` | **PASS** | `log_price` | USD of X per 1 USD of Y | 0.6560 | — | 1796.68 |
