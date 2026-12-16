# Train-Only Baseline Diagnostics & 3-Way Friction Decomposition (2021-07-01 to 2023-12-31)

- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Data Scope:** Train ONLY (`data/processed/train_close.parquet`, `train_funding.parquet`, `results/tables/train_pair_schedule.csv`; zero Test reads).
- **Annualization:** $\sqrt{365}$ (24/7 Crypto Perpetual Futures).
- **Margin Law:** 50% initial collateral (`reserve_buffer_frac=0.35`), 20% daily maintenance margin, monthly first-business-day top-up, next-day forced deleveraging to 25%.

## 3-Way Friction & Funding Decomposition

| Variant | Sharpe | Ann Return | Max DD | Min Margin % | Margin Breaches | Forced Delev | Monthly Top-Ups | Trades | Avg Hold (d) | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Max Eq Resid ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-cost, No Funding | 0.605 | 14.92% | 31.50% | 3.98% | 12 | 10 | 29 | 68 | 37.6 | 41,654.33 | 0.00 | 0.00 | 41,654.33 | `1.16e-10` |
| 8 bps/leg, No Funding | 0.565 | 13.51% | 32.80% | 3.98% | 12 | 10 | 29 | 68 | 37.6 | 42,002.55 | 0.00 | 4,661.32 | 37,341.23 | `2.62e-10` |
| Base: 8 bps/leg + Real Funding | 0.586 | 14.38% | 33.53% | 2.02% | 12 | 10 | 30 | 68 | 37.6 | 47,216.72 | -2,432.62 | 4,787.77 | 39,996.34 | `8.73e-11` |

## Q4 2022 Point-in-Time Delisting Trace (`CVCUSDT/OCEANUSDT`, Delisted 2022-11-29)

- **Trades involving `CVCUSDT`:** 1
- **Margin/Delisting events involving `CVCUSDT`:** 1
  - Trade: `CVCUSDT/OCEANUSDT` dir=+1 entry=2022-10-18 exit=2022-11-30 reason=`delisting_settlement` price_pnl=$-1,252.98 funding_pnl=$-131.38 fees=$66.76 net_pnl=$-1,451.13
  - Event: 2022-11-30 `CVCUSDT/OCEANUSDT` type=`delisting_settlement` mr_before=0.5553 fee=$30.58 notes=`valid_y=False,valid_x=True`
