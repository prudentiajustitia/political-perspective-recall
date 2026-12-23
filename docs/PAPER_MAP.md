# Paper-to-code map

Target: the latest supplied Overleaf manuscript, **Different Models, Shared Blind
Spots: Political Perspective Recall Across Cultural Settings**. Its SHA-256 is
recorded in `paper_reproduction_status.json`. The source manuscript is omitted
from this anonymous code/data tree because it contains author information.

| Component | Entry point | Verification |
|---|---|---|
| Retained data, panels and split-credit scoring | `make analysis`, `make verify` | Raw data and 208 scores checked independently. |
| Primary mixed model and comparator sensitivity | `revision/scripts/R1_modelA.R` | Primary model, equivalence and six-pair sensitivity reproduced. |
| Baseline and random-judge robustness models | `revision/scripts/R2_modelB.R` | Baseline coefficients and judge diagnostics reproduced; its legacy profile is for the random-judge diagnostic. |
| Augmented reference model | `revision/scripts/R5_augmented.R` | Independently reconstructed from the current paper; full/reduced fits, variances, AICs and LRTs reproduced. `--profile-baseline` profiles the fixed-judge baseline separately. |
| Probability-scale variance | `make paper-probability` | Unbiased crossed moment estimates reproduce all new variance shares/SDs; missing judge counts enter the interaction-noise correction. |
| Model intervals, tier/country tables and exact loss decomposition | `make paper-tables` | Seed 42 and 10,000 shared pair draws reproduce all 29 printed interval pairs; exact sign-flip tests and Holm families checked. |
| Whole-pair pooled median and missing-data policies | `analysis/median/reproduce_median.py` | Exact enumeration of all weighted resamples; signed-rank p-values preserve ties in rational pair means. |
| Topic-conditioned judge reliability | `analysis/agreement/recompute_agreement.py` | Alpha .762 overall, .754 WEIRD, .770 Serbian. |
| 320-item audit and later-label exclusion | `make human-audit`, `make human-late-label-imputation` | Exact keys and mask-only sensitivity reproduced. New final-paper sensitivity values use a different H1 version; see the reproduction status. |
| Human re-scoring | `make human-rescoring` | Original lookup order and supplied seeds retained; headlines and original primary replicate matrix match. Method-description findings remain open. |
| Split-half and in-sample pooling | `make paper-diagnostics` | r=.87/.84 and majority pooling .597 to .913, at the manuscript's rounding. |
| Common-scale judge adjustment | `revision/paper-analyses/adj.py` | Direct predictions and panel-offset tests reproduced; small printed rounding corrections documented. |
| Paired-recall figure (Figure 3) and appendix diagnostics | `make paper-figures` | Recovered Figure 2 recipe reads saved scores and keeps supplied R1 estimate/interval constants. |
| Power simulation | `R3_power.R`, `R3b_power_models_check.R` | Code and saved outputs included; full multi-hour simulation not rerun in this audit. |

Pooling is descriptive for the retained model roster. The 5,000 model splits
used for the reported correlation remain part of the current analysis.

The paired-table, probability-variance and R5 entry points are explicitly documented reconstructions.
They do not pretend to be recovered original full-table/augmented scripts.

`make paper-check` remains nonzero for the recorded manuscript-method and small
numerical alignment findings. Software/data checks have narrower scopes. See
[RECOVERED_ANALYSES.md](RECOVERED_ANALYSES.md) for precise caveats.
