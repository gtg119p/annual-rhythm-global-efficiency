# Code audit (12 December 2026)

Every script in `code/` was run end to end on the in-house time series (Kirby: 156 sessions, 154 after the
mean-FD > 0.5 mm exclusion; SIMON: 51 scan days) with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0,
scikit-learn 1.9.1 and matplotlib 3.11. All scripts ran without error; their outputs are in `results/`.

The main cosinor script (`01_global_efficiency_cosinor.py`) is the script used for the original analysis.
The other scripts were rewritten from the Methods for this release, because the original working copies were
not retained. Where a rewritten script gives a value that differs from the first draft of the paper, the
manuscript now reports the value produced by this code. "Same" means equal at the precision reported.

## Main text

| Item | First draft | This code | |
|---|---|---|---|
| GE CC200 annual rhythm, Kirby | F(2,142) = 7.70, p = 0.0007, shift p = 0.026, peak 7 Nov, η² 9.8% | same | same |
| Bootstrap 95% interval of the peak | 10 Oct – 6 Dec | 10 Oct – 7 Dec | updated |
| GE Power 272, Kirby | F = 3.76, p = 0.026, shift p = 0.026, peak 7 Nov | same | same |
| Amplitude, peak-to-trough, trough | 0.0059 (0.46 SD), 2.6%, 8 May | same | same |
| No motion covariates; year blocks; SIMON (both models); pooled; interaction | Table 1 | same | same |
| Motion rhythm (mean FD, max FD, DVARS) | F = 11.19, shift p 0.045, 27 May; 12 May; 26 May | same | same |
| Low-motion subsets | η² 11.7% (n = 77), 9.0% (n = 82) | same | same |
| + tSNR, grand mean, signal amplitude | F(2,139) = 8.44, p = 0.0003; r(GE, tSNR) = 0.03 | F = 8.43, p = 0.0004; r = 0.02 | updated |
| + mean connectivity | F(2,138) = 7.16, p = 0.001 | same | same |
| Edge densities | peaks 4–9 Nov, p 0.0002–0.022 | same | same |
| Clustering coefficient CC200 | peak 5 May, p = 0.020 | same | same |
| Held-out-year edge pattern, CC200 | pooled 0.125, null median 0.027, p = 0.025 | mean per-session agreement 0.031, null −0.003, p = 0.025 | metric redefined (see note 1) |
| Held-out-year edge pattern, Power 272 | 0.113, null 0.041, p = 0.10 | 0.029, null 0.000, p = 0.025 | updated |
| Within-network change at the GE peak | lower, most in fronto-parietal and hand somatomotor | same | same |
| Lag profile maxima | day length 135 d r 0.28; temperature 90 d r 0.27; sunlight ~125 d r 0.28 | same | same |
| Held-out prediction (day length, temperature, sunlight) | r 0.25/0.24/0.25, p 0.05/0.025/0.025 | r 0.24/0.23/0.24, p 0.025/0.05/0.05 | updated |
| Calendar model | r 0.22, p 0.075 | r 0.24, p 0.025 | updated |
| All lagged variables (ridge) | r 0.18, p 0.075 | r 0.17, p 0.20 | updated |
| SIMON transfer | r 0.18–0.21 | r 0.18–0.20 | updated |
| Weather anomalies (temperature, sunlight, cloudiness) | p 0.99, 0.84, 0.51 | p 0.97, 0.91, 0.92 | updated (all null) |
| Environmental PCs | 42.6% (17 Aug), 32.6% (16 Nov); r(GE) 0.04, 0.26 | same | same |
| PC regression, 2 and 3 components | r 0.23 (p 0.05); r 0.23 (p 0.025) | r 0.22 (p 0.05); r 0.24 (p 0.025) | updated |
| PLS component 2, CC200 | held-out r 0.28, p 0.025; r(GE) 0.43 | r 0.27, p 0.025; r(GE) 0.42 | updated |
| PLS component 2, Power 272 | r 0.21, p 0.15 | r 0.25, p 0.075 | updated |
| PLS component 1 | r 0.11–0.13, p 0.23; pattern tracks FD r 0.48–0.54 | r 0.27 (CC200, p 0.10), 0.20 (Power, p 0.15); pattern tracks FD r 0.37–0.43 in motion-unadjusted edges | text revised (note 2) |
| SIMON latent transfer | pattern–GE r 0.79; coupling r 0.02 | r 0.60 (43 regions with full coverage); coupling r 0.08 | updated |
| FDR of the measure screen | q 0.006 (parametric), 0.099 (shift) | q 0.011, 0.10 | updated (16 tests, see S1) |

Note 1. The first draft did not define the held-out agreement statistic precisely, and its implementation was
not retained. This code computes, for each held-out session, the correlation across edges between the annual
pattern predicted from the training years and the observed (nuisance-adjusted) pattern, and averages over
sessions. Single-session patterns are noisy, so the values are small; agreement is positive in all four
held-out blocks for both parcellations and exceeds every shifted null (p = 0.025, the smallest attainable).

Note 2. With the Kirby nuisance terms (including head motion) removed from the edges, as stated in the
Methods, the first PLS component's held-out coupling is not significant but is larger than first reported; the
expression of its connectivity pattern in edges with motion left in correlates 0.37 (CC200) and 0.43 (Power
272) with mean FD. The text now states this.

## Supplementary Material

See the result files `results/S*.csv`. Values that changed: Table S1 (directed connectivity, ALFF, fALFF:
definitions now stated; regional ALFF/fALFF first components replace the earlier five regional components),
yearly time-to-peak dates, Table S2 (clustering, time to peak), SIMON mean-FD rhythm p, S2 non-deconvolved
GE p (0.19 → 0.18), S4 values, S5 counts and correlations, Table S3 (Gaussian process), Table S4 (non-linear
models), Table S5 fine-tuned and edge columns, Table S6.

Table S3 (Gaussian process): the annual phase is unchanged (Kirby CC200 peak 2 Nov, was 5 Nov; pooled 18 Oct,
was 23 Oct) but the evidence is weaker than first reported: ΔlogML 0.81 in Kirby CC200 (was 1.84) and 1.27
pooled (was 2.32), i.e. approximate Bayes factors 2 and 4 (were 6 and 10); annual share 1.9% (was 3.9%); none
significant against date shifts (shift p 0.095 to 0.86). The sentence on the motion part's peak was removed (the
motion component has no consistent seasonal course). The main-text limitation now cites these values and
Table S3 (it cited Table S4).

Table S4 (non-linear models): calendar r 0.24 (p 0.025, was 0.050); SVR r 0.08 (was 0.17); kNN 0.21 (was 0.23);
random forest 0.17 (was 0.20); gradient boosting 0.15 (was 0.19). Conclusion unchanged: no model exceeded the
calendar sinusoid, and all explained at most 6% of held-out variance.

Not re-run in this audit: (i) extraction of embeddings from the released BrainLM models (needs the BrainLM
weights; `brainlm/finetune_brainlm.py --epochs 0` produces them), so the released-model column of Table S5 is
from the original analysis; (ii) the comparison of our lunisolar gravity series with the published series of
Rodríguez Ferrante et al. (2026), whose data are not part of this repository.
