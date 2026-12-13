# Annual rhythm of functional brain network integration in densely sampled individuals

Original analysis code for:

> Deshpande G, K. M. V, Chhabra V, Sreenidhe V, Kieklak AM, Majumdar J, Rangaprakash D, N. C.
> *An annual rhythm of functional brain network integration in densely sampled individuals: a late-autumn
> peak in global efficiency that is not explained by head motion.* (submitted to NeuroImage)

This repository holds the code that produced the results in the paper, as it was run. Nothing has been
rewritten or tidied.

## Contents

- `ge_annual_rhythm/` holds a stand-alone script and its outputs:
  - `ge_annual_rhythm.py` computes global efficiency for every session and runs the cosinor tests of Table 1. It runs either from the regional time series or, without them, from the supplied per-session values.
  - `ge_per_session_kirby.csv` and `ge_per_session_simon.csv` hold the per-session global efficiency and covariates.
  - `motion.csv` holds the per-session motion of Kirby.
  - `ge_annual_results.csv` is the script's output.
- `notebook_cells/` holds the analysis cells, copied verbatim from the analysis notebook in the order they were run, one file per analysis. The cells ran in one persistent Python session: later cells use variables set by earlier cells. Paths are those of the original analysis machine. Cells marked `[Bash]` were shell commands and are kept as strings.

  | File | Paper |
  |---|---|
  | `01_kirby_data_checks_and_qc.py` | checks of the preprocessed Kirby files; QC table (tSNR, grand mean, signal amplitude); non-deconvolved A424 series |
  | `02_mean_fc_check_and_time_of_year_prediction.py` | mean-connectivity check; edge-level prediction of the time of year (Supplementary S4) |
  | `03_measure_screen_and_simon.py` | screen of the other measures in Kirby and SIMON (Tables S1, S2) |
  | `04_brainlm_frozen_embeddings.py` | released BrainLM models: reconstruction and embeddings (Table S5); CC200-edge baseline for the time-of-year prediction (Supplementary S4) |
  | `05_brainlm_finetune_input.py` | BrainLM input array for fine-tuning |
  | `06_global_efficiency_annual_rhythm_and_figure1.py` | runs of `ge_annual_rhythm.py`, Figure 1 |
  | `07_brainlm_finetuned_embeddings.py` | fine-tuned BrainLM embeddings (Table S5) |
  | `08_motion_separation_gp_heldout_lowmotion.py` | low-motion subsets, partial-correlation networks, Gaussian-process decomposition (Table S3), held-out-year edge pattern, network content (Sections 3.2–3.4, Figure S1) |
  | `09_environment_prediction_and_figure2.py` | NASA POWER data, lagged environment, Table 2 rows 1–5, weather anomalies, Figure 2 |
  | `10_environment_latent_pca_pls_and_figure3.py` | PCA and PLS of the environment, Table 2 rows 6–7, Figure 3 |
  | `11_other_measures_vs_environment.py` | other brain measures against the environmental components (Supplementary S5) |
  | `12_lunar_gravity_and_moonlight.py` | lunisolar gravity and moonlight (Table S6) |
  | `13_nonlinear_prediction_models.py` | non-linear prediction models (Table S4) |
  | `14_manuscript_statistics.py` | effect sizes and bootstrap intervals for peak dates; sampling intervals |
  | `15_seasonal_regional_clustering_within_network_figure2.py` | regional clustering and within-network connectivity across the year, Figure 2 and Supplementary Figure S1 |
  | `not_in_paper_myconnectome.py` | MyConnectome analysis, not reported in the paper |

- `brainlm_finetune/` holds the self-supervised fine-tuning of BrainLM as it was run on the Auburn AI@AU GPU cluster: `finetune_brainlm.py`, `setup_env.sh`, `run_array.sbatch`, `run_all.sh` and `README.txt`. The BrainLM model code and weights (vandijklab/BrainLM, CC BY-NC-ND 4.0) are not redistributed.

- `results/` holds the result tables written by these cells. They come from the verification run described below, and the per-session global efficiency and covariates are in `ge_annual_rhythm/`.

Left out: shell commands that only listed or read files, document-building scripts, literature and DOI look-ups,
e-mail handling and the cluster launch scripts.

## Verification

The cells in `notebook_cells/` were copied from the record of the analysis session and were then re-run from
those copies. The re-run reproduced every value reported in the paper's Tables 1 and 2, Supplementary Tables S1–S4
and S6, the fine-tuned columns of Table S5 and the statistics given in the text. Not re-run: the released-model column of Table S5 and the BrainLM
reconstruction values (these need the BrainLM weights), and the comparison with the published lunar gravity series
of Rodríguez Ferrante et al. (2026).

Some inputs were placed at the paths the cells expect. The Kirby environmental spreadsheet compared against NASA
POWER was not available, so only its day-length function was used.

## Data

Both datasets are public:

- Kirby weekly: https://www.nitrc.org/projects/kirbyweekly (Choe et al., 2015, PLoS One 10, e0140134)
- SIMON: http://fcon_1000.projects.nitrc.org/indi/retro/SIMON.html (Duchesne et al., 2019, Sci Data 6, 245)
- Daily temperature and irradiance: NASA POWER, https://power.larc.nasa.gov (downloaded by the code)

The analyses start from regional time series produced by the in-house preprocessing described in Section 2.2 of
the paper (CONN 19c/SPM12, blind haemodynamic deconvolution, CC200 and Power 272 parcellations). Derived
connectivity matrices are not distributed.

## Requirements

Python 3 with numpy, pandas, scipy, scikit-learn, matplotlib and openpyxl; torch, transformers and huggingface_hub
for the BrainLM parts.
