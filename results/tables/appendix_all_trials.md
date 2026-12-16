# Experiment Trial Ledger Summary

- **Total trials (all stages):** 13
- **Stage counts:** screening=0, train=13, test=0, validation=0
- **Unique configs (all / train):** 13 / 13
- **N_trials_dsr (train strategy trials for DSR):** 13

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
