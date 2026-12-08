# Basketball ML — recovered source archive

Original available Python files, unchanged, grouped by experimental stage. Includes the shared collector. Earlier versions are retained for reproducibility.

## 01_data_collection
- collect_cbbd.py
## 02_preprocessing
- prepare_m1_rl_data.py
- prepare_m4_v3_data.py
- prepare_possessions.py
- prepare_possessions_v2.py
## 03_M1_corrections
- m1_residual.py
- m1_residual_restricted.py
- m1_rl.py
- m1_rl_v2.py
- m1_rl_v3.py
- m1_rl_v4.py
- m1_rl_v5.py
## 04_M4_macro_models
- m4_macro_residual.py
- m4_macro_residual_v2.py
- m4_macro_residual_v3.py
- m4_macro_residual_v4.py
## 05_M5_micro_and_ensemble
- train_possession_model.py
- train_possession_model_v2.py
- possession_monte_carlo.py
- m5_ensemble.py
- m5_team_mc.py
## 06_evaluation
- evaluate_m4.py
- evaluate_v5.py

## Running
The scripts originally lived together in project/. Some import scripts in other folders. To preserve original imports and relative paths, copy all Python files from the numbered folders into your existing project/ directory (review before overwriting), then run from there with the original virtual environment and datasets. The original repository requirements are included for reference and may not cover all later experiments.

## Scope
Only recovered source files are included; datasets, credentials, model weights, logs, and inline-only snippets are not included. Local edits and partner scripts not present in the available files cannot be verified. Syntax parsing only; no training was rerun.
