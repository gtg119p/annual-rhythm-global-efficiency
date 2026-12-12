# Annual rhythm of functional brain network integration in densely sampled individuals

Analysis code for:

> Deshpande G, K. M. V, Chhabra V, Sreenidhe V, Kieklak AM, Majumdar J, Rangaprakash D, N. C.
> *An annual rhythm of functional brain network integration in densely sampled individuals: a late-autumn
> peak in global efficiency that is not explained by head motion.* (submitted to NeuroImage)

The code computes global efficiency of resting-state networks for every session of two densely sampled
individuals (Kirby weekly, 154 sessions, 2009–2013; SIMON, 51 scan days, 2014–2018), tests it for an annual
rhythm with a cosinor model and circular-shift nulls, and runs the robustness, held-out-year,
environmental-prediction and latent-variable analyses of the main text and the analyses of the
Supplementary Material.

## Data

Both datasets are public:

- Kirby weekly: https://www.nitrc.org/projects/kirbyweekly (Choe et al., 2015, PLoS One 10, e0140134)
- SIMON: http://fcon_1000.projects.nitrc.org/indi/retro/SIMON.html (Duchesne et al., 2019, Sci Data 6, 245)
- Daily temperature and irradiance: NASA POWER, https://power.larc.nasa.gov (downloaded by the code and cached)

The scripts start from regional time series produced by the in-house preprocessing described in Section 2.2
of the paper (CONN 19c/SPM12, blind haemodynamic deconvolution, 0.01–0.1 Hz band-pass, first eigenvariate
per region; CC200 and Power 272 parcellations). Derived connectivity matrices are not distributed. Point the
code at the time series with environment variables:

```
DATA_ROOT   folder with Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat, ts_pp272_all.mat,
            Kirby_data/_FINAL/HRF_parameters_all_pp272.mat,
            SIMON_data/_FINAL/ROI time series data/ts_cc200_all_study1.mat, SIMON_data/ts_pp272_all_study1.mat,
            SIMON_data/SIMON_pheno_final_oct2020.xlsx, SIMON_data/data/ses-*/*confounds.tsv (NIAK),
            SIMON_data/_FINAL/HRF_parameters_all_pp272.mat
QC_ROOT     folder with kirby_dwufunc_qc_table.csv (tSNR, grand mean, signal amplitude per session) and
            Kirby_A424_timeseries_gm10000_*.npz (non-deconvolved A424 series)
RESULTS     output folder (default: results/)
```

`data/kirby_motion.csv` (per-session mean FD, max FD and DVARS of Kirby; FSL MCFLIRT, Power FD with a
50 mm radius) is included. The per-session global efficiency values and all result tables written by the
audit run are in `results/`.

## Running

Python 3.10 or later; `pip install -r requirements.txt`.

```
cd code
python 01_global_efficiency_cosinor.py   # GE per session, Table 1 (Sections 3.1, 3.3 year blocks, 3.4)
python 02_robustness_kirby.py            # motion rhythm, low-motion subsets, signal quality, densities (3.2, 3.3)
python 03_heldout_edge_pattern.py        # held-out-year annual edge pattern, within/between networks (3.3)
python 04_environment_prediction.py      # lagged environment, Table 2 rows 1-5, weather anomalies (3.5)
python 05_latent_environment.py          # PCA / PLS of the environment, Table 2 rows 6-7 (3.6)
cd supplement
python S1_measure_screen.py              # Tables S1, S2
python S2_robustness_extra.py            # partial correlation, non-deconvolved A424 (S2)
python S3_gaussian_process.py            # Table S3, Fig. S1a
python S4_predict_time_of_year.py        # S4
python S5_measures_vs_environment.py     # S5 (needs S1)
python S6_nonlinear_models.py            # Table S4
python S7_brainlm_embeddings.py          # Table S5 (needs BrainLM embeddings, see brainlm/)
python S8_lunar.py                       # Table S6
cd ..
python 06_figures.py                     # Figures 1-3 and S1 (needs 01-05 and S3)
```

Run 01 first; later scripts read its per-session tables. Each script prints its results and writes CSV
files to `results/`. Circular-shift nulls are deterministic; bootstrap and model fitting use fixed seeds.

## BrainLM

`brainlm/` holds the scripts used to fine-tune BrainLM (Caro et al., 2023) on the Kirby series by
self-supervised masked reconstruction and to extract session embeddings (`finetune_brainlm.py`;
`--epochs 0` extracts embeddings from the released model). The BrainLM model code and weights are not
redistributed here (licence CC BY-NC-ND 4.0): download them from https://huggingface.co/vandijklab/brainlm
and place the `brainlm_mae/` package from the BrainLM repository next to `finetune_brainlm.py`.
`setup_env.sh` and `run_array.sbatch` set up and run the five fine-tuning jobs (all sessions, and each
year block held out) on a Slurm GPU cluster.

## Audit

`AUDIT.md` compares the values in the first draft of the paper with those produced by this code, item by item for the
main text and by table for the Supplementary Material.

## Use of AI

The analysis code was written and run with Claude (Anthropic) under the direction of the authors; see the
declaration in the paper.
