# Experiment Trial Ledger Summary

- **Total trials (all stages):** 22
- **Stage counts:** screening=0, train=21, test=1, validation=0
- **Unique configs (all / train):** 21 / 21
- **N_trials_dsr (train strategy trials for DSR):** 21

| trial_no | stage | config | sharpe | ann_return | max_dd | min_margin_pct | margin_breaches | costs_bps | code_ref | params_hash |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | train | Baseline_static_ols_sym_z | 0.5861 | 0.1438 | 0.3353 | 2.017 | 12 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `87c5e4a28166` |
| 2 | train | C1_rolling_ols_sym_z_nostop | 0.5776 | 0.1131 | 0.2616 | -10.32 | 4 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `dc8e2a9eeac6` |
| 3 | train | C2_rolling_ols_sym_z_stop | 0.04698 | -0.008619 | 0.2669 | -10.32 | 1 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `a3e5d869599e` |
| 4 | train | C3_rolling_ols_asym_q_nostop | 0.6944 | 0.1498 | 0.2218 | -10.32 | 4 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `eeafc4c2577c` |
| 5 | train | C4_rolling_ols_asym_q_stop | 0.3858 | 0.05786 | 0.2124 | -10.32 | 1 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `38c5fc51033e` |
| 6 | train | C5_kalman_sym_z_nostop | -0.2229 | -0.0596 | 0.238 | -15.35 | 7 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `47b25acb2d45` |
| 7 | train | C6_kalman_sym_z_stop | -0.549 | -0.09169 | 0.2842 | -15.35 | 2 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `e1081da8b2bc` |
| 8 | train | C7_kalman_asym_q_nostop | -0.1359 | -0.04639 | 0.242 | -15.35 | 5 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `e9ea862364e8` |
| 9 | train | C8_kalman_asym_q_stop | -0.495 | -0.08315 | 0.2711 | -15.35 | 1 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `610d27200c9a` |
| 10 | train | C9_kalman_mpc_sym_z_nostop | -0.4474 | -0.09236 | 0.2553 | -15.35 | 2 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `11c2f1e6b7fb` |
| 11 | train | C10_kalman_mpc_sym_z_stop | -0.7068 | -0.1133 | 0.3078 | -15.35 | 2 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `d6ac0500a02d` |
| 12 | train | C11_kalman_mpc_asym_q_nostop | -0.3466 | -0.07923 | 0.2349 | -15.35 | 1 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `36ccd4971d4b` |
| 13 | train | C12_kalman_mpc_asym_q_stop | -0.5686 | -0.09157 | 0.2694 | -15.35 | 1 | 8 | `src/run_train_experiments.py@0de5f39-dirty` | `7f0bed049cb0` |
| 14 | train | C5b_kalman_d1e6_sym_z_nostop | 0.1319 | 0.003552 | 0.2811 | -15.34 | 6 | 8 | `src/run_train_experiments.py@f070207-dirty` | `ca80d1ac483e` |
| 15 | train | C6b_kalman_d1e6_sym_z_stop | -0.3424 | -0.07341 | 0.2581 | -15.34 | 2 | 8 | `src/run_train_experiments.py@f070207-dirty` | `04a837e61244` |
| 16 | train | C7b_kalman_d1e6_asym_q_nostop | -0.2088 | -0.07745 | 0.3235 | -19.94 | 6 | 8 | `src/run_train_experiments.py@f070207-dirty` | `880bb027e2ed` |
| 17 | train | C8b_kalman_d1e6_asym_q_stop | -0.4819 | -0.1053 | 0.3072 | -19.94 | 2 | 8 | `src/run_train_experiments.py@f070207-dirty` | `67fa4e79e954` |
| 18 | train | C9b_kalman_mpc_d1e6_sym_z_nostop | -0.4972 | -0.1142 | 0.3257 | -13 | 2 | 8 | `src/run_train_experiments.py@f070207-dirty` | `1fa6a238347f` |
| 19 | train | C10b_kalman_mpc_d1e6_sym_z_stop | -0.5219 | -0.09336 | 0.2882 | -13 | 1 | 8 | `src/run_train_experiments.py@f070207-dirty` | `7584f17c9c45` |
| 20 | train | C11b_kalman_mpc_d1e6_asym_q_nostop | -0.6819 | -0.1487 | 0.3403 | -13 | 1 | 8 | `src/run_train_experiments.py@f070207-dirty` | `c5196390958e` |
| 21 | train | C12b_kalman_mpc_d1e6_asym_q_stop | -0.7237 | -0.1284 | 0.3244 | -13 | 1 | 8 | `src/run_train_experiments.py@f070207-dirty` | `7bde75b84161` |
| 22 | test | C3_rolling_ols_asym_q_nostop | -0.535 | -0.1396 | 0.4219 | 10.63 | 16 | 8 | `src/run_oos_test.py@5ba2bdf-dirty` | `eeafc4c2577c` |
