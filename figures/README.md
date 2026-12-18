# Figures

One folder per forecasting model. Figures in a model's folder come from code: either a
script in the folder (schematics) or the model's run (results).

| Folder | Model | Made by |
|---|---|---|
| `lgbm_v2/` | LightGBM v2 (original notebook) | `pipeline_schematic.py`: pipeline schematic for the manuscript |
| `lgbm_v3/` | LightGBM v3, corrected validation | `sbatch runs/sbatch_lgbm_v3.sh` |
| `lgbm_v4/` | LightGBM v4, Project 3 design, earlier brain states | `sbatch runs/sbatch_lgbm_v4.sh` |
| `lgbm_v5/` | LightGBM v5, Project 3 design, Project 1 brain-state space | `sbatch runs/sbatch_lgbm_v5.sh` |
| `lgbm_v6/` | LightGBM v6, Project 1 states, smoothed target | `sbatch runs/sbatch_lgbm_v6.sh` |
| `lgbm_v7/` | LightGBM v7, Project 1 states, target = future occupancy (Brier skill vs climatology); `results_summary.md` written by the script | `sbatch runs/sbatch_lgbm_v7.sh` |
| `states_diagnostic/` | persistence, dwell times, stimulus locking of the state series | `python3 scripts/diagnose_states.py` |

Result figures of a run (png + pdf):

| File | v3 | v4 / v5 |
|---|---|---|
| `f1_vs_horizon` | macro-F1 vs horizon, mean ± SD over split points | |
| `confusion_matrix_h<h>` | confusion matrix at one horizon | |
| `f1_vs_horizon_all_anchors` | | macro-F1 and chance level vs horizon, per validation scheme |
| `f1_vs_horizon_common_anchors` | | the same on identical test anchors at every horizon (test 1) |
| `stimulus_gain_per_film_<scheme>` | | gain from the stimulus per film × horizon (test 1) |
| `paired_bootstrap_deltas` | | Δ macro-F1 with 95 % intervals for each comparison (test 2) |

Tables and fitted results go to `outputs/forecast_lgbm_<version>/` (not tracked by git).
