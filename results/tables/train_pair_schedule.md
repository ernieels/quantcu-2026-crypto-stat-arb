# Train-Only Causal Quarterly Pair Screening Schedule (2021-01-01 to 2023-12-31)

- **Regression Space:** `log_price` ($\ln P_Y = \alpha + \beta \ln P_X + \varepsilon$)
- **Hedge Ratio ($\beta$) Unit:** `USD of X per 1 USD of Y`
- **Formation Window:** `180` days (strictly causal `<= formation_end`, zero Test data accessed)
- **Selection Constraints:** `top_k=5`, `max_per_sector=2`, `allow_overlapping_symbols=False`

## Quarterly Filter Funnel Summary

| Trade Start | Formation End | Total | F1 Active | F2 Liq ($\ge$5M) | F3 Corr/$\beta$ | F4 EG ($p\le 0.05$) | F5 Half-Life (3-45d) | GH Shift Coint | Selected |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2021-07-01 | 2021-06-30 | 511 | 511 | 511 | 436 | 32 | 31 | 92 | **5** |
| 2021-10-01 | 2021-09-30 | 511 | 511 | 511 | 452 | 73 | 67 | 94 | **5** |
| 2022-01-01 | 2021-12-31 | 511 | 492 | 492 | 320 | 26 | 24 | 49 | **5** |
| 2022-04-01 | 2022-03-31 | 511 | 492 | 492 | 378 | 64 | 61 | 59 | **5** |
| 2022-07-01 | 2022-06-30 | 511 | 474 | 474 | 426 | 51 | 48 | 68 | **5** |
| 2022-10-01 | 2022-09-30 | 511 | 474 | 474 | 416 | 74 | 66 | 86 | **5** |
| 2023-01-01 | 2022-12-31 | 511 | 445 | 445 | 351 | 47 | 43 | 61 | **5** |
| 2023-04-01 | 2023-03-31 | 511 | 434 | 434 | 373 | 44 | 40 | 58 | **5** |
| 2023-07-01 | 2023-06-30 | 511 | 434 | 434 | 352 | 57 | 49 | 67 | **5** |
| 2023-10-01 | 2023-09-30 | 511 | 434 | 424 | 259 | 43 | 34 | 73 | **5** |

## Selected Top-K Pairs by Quarter

| Trade Start | Rank | Pair (Y / X) | Sector | Beta (USD/USD) | EG t-stat | EG p-val | Half-Life (d) | Corr | GH ADF* | GH Shift |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2021-07-01 | 1 | `XLMUSDT/LTCUSDT` | Payment, Store-of-Value & PoW | 0.9934 | -5.96 | 0.0000 | 3.5 | 0.70 | -6.80 | True |
| 2021-07-01 | 2 | `CRVUSDT/1INCHUSDT` | DeFi (DEX, Lending & Yield) | 0.8733 | -5.09 | 0.0001 | 3.7 | 0.68 | -5.44 | True |
| 2021-07-01 | 3 | `WAVESUSDT/ETHUSDT` | Layer-1 Smart Contracts (Major) | 1.3411 | -4.67 | 0.0006 | 3.5 | 0.67 | -5.81 | True |
| 2021-07-01 | 4 | `TOMOUSDT/ICXUSDT` | Layer-1 (Enterprise & Legacy) | 0.5989 | -4.34 | 0.0022 | 3.5 | 0.59 | -5.37 | True |
| 2021-07-01 | 5 | `EGLDUSDT/ALGOUSDT` | Layer-1 Smart Contracts (Major) | 1.4502 | -4.22 | 0.0034 | 3.5 | 0.63 | -5.40 | True |
| 2021-10-01 | 1 | `ZILUSDT/VETUSDT` | Layer-1 (Enterprise & Legacy) | 1.0027 | -5.81 | 0.0000 | 5.1 | 0.86 | -5.81 | True |
| 2021-10-01 | 2 | `XRPUSDT/BTCUSDT` | Payment, Store-of-Value & PoW | 1.3454 | -5.64 | 0.0000 | 4.2 | 0.72 | -7.14 | True |
| 2021-10-01 | 3 | `BELUSDT/RSRUSDT` | DeFi (DEX, Lending & Yield) | 0.9024 | -4.58 | 0.0009 | 5.0 | 0.77 | -5.19 | True |
| 2021-10-01 | 4 | `RLCUSDT/LINKUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.5397 | -4.45 | 0.0015 | 13.0 | 0.62 | -4.76 | False |
| 2021-10-01 | 5 | `FTMUSDT/AVAXUSDT` | Layer-1 Smart Contracts (Major) | 0.9648 | -4.42 | 0.0016 | 7.5 | 0.62 | -5.34 | True |
| 2022-01-01 | 1 | `KNCUSDT/FLMUSDT` | DeFi (DEX, Lending & Yield) | 0.6302 | -5.18 | 0.0001 | 3.8 | 0.79 | -5.38 | True |
| 2022-01-01 | 2 | `YFIUSDT/SUSHIUSDT` | DeFi (DEX, Lending & Yield) | 0.4399 | -4.65 | 0.0007 | 4.9 | 0.51 | -4.97 | True |
| 2022-01-01 | 3 | `RLCUSDT/GRTUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.9306 | -4.01 | 0.0070 | 4.3 | 0.67 | -5.14 | True |
| 2022-01-01 | 4 | `DASHUSDT/DOGEUSDT` | Payment, Store-of-Value & PoW | 0.9862 | -3.84 | 0.0120 | 5.2 | 0.64 | -4.56 | False |
| 2022-01-01 | 5 | `XTZUSDT/ATOMUSDT` | Layer-1 Smart Contracts (Major) | 0.7484 | -3.76 | 0.0151 | 6.1 | 0.66 | -4.93 | False |
| 2022-04-01 | 1 | `CTKUSDT/FILUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.3991 | -4.61 | 0.0008 | 3.6 | 0.54 | -5.24 | True |
| 2022-04-01 | 2 | `XTZUSDT/DOTUSDT` | Layer-1 Smart Contracts (Major) | 0.7167 | -4.49 | 0.0013 | 6.2 | 0.70 | -4.77 | False |
| 2022-04-01 | 3 | `BCHUSDT/BTCUSDT` | Payment, Store-of-Value & PoW | 1.5640 | -4.46 | 0.0014 | 4.6 | 0.79 | -5.57 | True |
| 2022-04-01 | 4 | `BELUSDT/COMPUSDT` | DeFi (DEX, Lending & Yield) | 0.9643 | -4.46 | 0.0014 | 3.4 | 0.68 | -5.47 | True |
| 2022-04-01 | 5 | `TRBUSDT/RLCUSDT` | Web3 Infra (Oracle, Storage, Compute) | 1.1916 | -4.44 | 0.0016 | 4.6 | 0.78 | -5.49 | True |
| 2022-07-01 | 1 | `RLCUSDT/STORJUSDT` | Web3 Infra (Oracle, Storage, Compute) | 1.1229 | -6.30 | 0.0000 | 8.2 | 0.73 | -6.54 | True |
| 2022-07-01 | 2 | `TOMOUSDT/ICXUSDT` | Layer-1 (Enterprise & Legacy) | 0.9476 | -4.70 | 0.0006 | 3.4 | 0.69 | -5.62 | True |
| 2022-07-01 | 3 | `BANDUSDT/FILUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.8239 | -4.68 | 0.0006 | 3.0 | 0.73 | -5.47 | True |
| 2022-07-01 | 4 | `BNBUSDT/NEARUSDT` | Layer-1 Smart Contracts (Major) | 0.4171 | -4.24 | 0.0032 | 4.4 | 0.72 | -5.08 | True |
| 2022-07-01 | 5 | `ZENUSDT/DASHUSDT` | Payment, Store-of-Value & PoW | 1.1859 | -4.12 | 0.0049 | 3.9 | 0.82 | -5.56 | True |
| 2022-10-01 | 1 | `BALUSDT/KNCUSDT` | DeFi (DEX, Lending & Yield) | 0.8897 | -5.02 | 0.0002 | 7.8 | 0.54 | -5.17 | True |
| 2022-10-01 | 2 | `ALPHAUSDT/ZRXUSDT` | DeFi (DEX, Lending & Yield) | 1.1003 | -4.93 | 0.0002 | 3.1 | 0.67 | -5.47 | True |
| 2022-10-01 | 3 | `ICXUSDT/KAVAUSDT` | Layer-1 (Enterprise & Legacy) | 1.0256 | -4.91 | 0.0002 | 4.5 | 0.82 | -5.60 | True |
| 2022-10-01 | 4 | `ZENUSDT/DOGEUSDT` | Payment, Store-of-Value & PoW | 1.0907 | -4.69 | 0.0006 | 3.2 | 0.71 | -5.55 | True |
| 2022-10-01 | 5 | `CVCUSDT/OCEANUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.6795 | -4.44 | 0.0015 | 3.4 | 0.75 | -5.01 | True |
| 2023-01-01 | 1 | `SXPUSDT/ENJUSDT` | Gaming, Attention & Payments | 0.8151 | -5.29 | 0.0000 | 3.2 | 0.81 | -5.77 | True |
| 2023-01-01 | 2 | `AAVEUSDT/CRVUSDT` | DeFi (DEX, Lending & Yield) | 0.6197 | -5.13 | 0.0001 | 3.4 | 0.80 | -6.17 | True |
| 2023-01-01 | 3 | `TOMOUSDT/IOSTUSDT` | Layer-1 (Enterprise & Legacy) | 1.0984 | -4.39 | 0.0018 | 3.3 | 0.80 | -5.51 | True |
| 2023-01-01 | 4 | `COMPUSDT/RSRUSDT` | DeFi (DEX, Lending & Yield) | 0.6389 | -4.39 | 0.0019 | 3.6 | 0.66 | -4.95 | False |
| 2023-01-01 | 5 | `ONTUSDT/KAVAUSDT` | Layer-1 (Enterprise & Legacy) | 0.4814 | -4.33 | 0.0023 | 3.3 | 0.81 | -5.77 | True |
| 2023-04-01 | 1 | `RSRUSDT/SUSHIUSDT` | DeFi (DEX, Lending & Yield) | 1.2265 | -5.99 | 0.0000 | 5.4 | 0.71 | -6.16 | True |
| 2023-04-01 | 2 | `CTKUSDT/LINKUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.5606 | -4.45 | 0.0015 | 3.3 | 0.69 | -4.80 | False |
| 2023-04-01 | 3 | `TRXUSDT/EOSUSDT` | Layer-1 Smart Contracts (Major) | 0.7845 | -4.24 | 0.0032 | 3.7 | 0.65 | -4.74 | False |
| 2023-04-01 | 4 | `FLMUSDT/KNCUSDT` | DeFi (DEX, Lending & Yield) | 0.6398 | -4.15 | 0.0044 | 4.9 | 0.79 | -4.77 | False |
| 2023-04-01 | 5 | `ICXUSDT/IOSTUSDT` | Layer-1 (Enterprise & Legacy) | 0.9835 | -4.06 | 0.0058 | 3.7 | 0.82 | -6.75 | True |
| 2023-07-01 | 1 | `ALGOUSDT/NEARUSDT` | Layer-1 Smart Contracts (Major) | 1.1503 | -4.80 | 0.0004 | 4.9 | 0.82 | -4.72 | False |
| 2023-07-01 | 2 | `BATUSDT/ENJUSDT` | Gaming, Attention & Payments | 0.8341 | -4.32 | 0.0024 | 3.3 | 0.82 | -4.83 | False |
| 2023-07-01 | 3 | `KNCUSDT/CRVUSDT` | DeFi (DEX, Lending & Yield) | 0.8870 | -4.24 | 0.0032 | 3.5 | 0.64 | -5.84 | True |
| 2023-07-01 | 4 | `DOTUSDT/AVAXUSDT` | Layer-1 Smart Contracts (Major) | 0.7263 | -4.12 | 0.0048 | 3.5 | 0.80 | -4.60 | False |
| 2023-07-01 | 5 | `ZENUSDT/DASHUSDT` | Payment, Store-of-Value & PoW | 0.8159 | -4.09 | 0.0053 | 3.5 | 0.78 | -4.49 | False |
| 2023-10-01 | 1 | `IOTAUSDT/ICXUSDT` | Layer-1 (Enterprise & Legacy) | 0.4880 | -5.50 | 0.0000 | 9.1 | 0.66 | -5.98 | True |
| 2023-10-01 | 2 | `OCEANUSDT/FILUSDT` | Web3 Infra (Oracle, Storage, Compute) | 0.3417 | -4.57 | 0.0009 | 3.7 | 0.67 | -5.24 | True |
| 2023-10-01 | 3 | `ONTUSDT/VETUSDT` | Layer-1 (Enterprise & Legacy) | 1.1353 | -4.42 | 0.0016 | 3.2 | 0.68 | -5.85 | True |
| 2023-10-01 | 4 | `ZRXUSDT/1INCHUSDT` | DeFi (DEX, Lending & Yield) | 0.5894 | -4.40 | 0.0018 | 4.1 | 0.70 | -5.72 | True |
| 2023-10-01 | 5 | `XMRUSDT/BTCUSDT` | Payment, Store-of-Value & PoW | 0.8908 | -4.35 | 0.0021 | 3.3 | 0.57 | -4.94 | False |
