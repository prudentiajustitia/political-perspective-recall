# Recovered analyses: results and remaining checks

Five supplied scripts are retained in `revision/paper-analyses/`. Input/output
paths were adapted to this tree; JSON/CSV exports and diagnostic counters were
added. The numerical algorithms, seeds and replicate counts were preserved.
The common-scale model-prediction export is an additional calculation of the
equal-weighted predictions specified in the final manuscript; the original
offset-corrected scores and tests are also retained.

## Confirmed results

| Analysis | Reproduced result |
|---|---|
| Split-half, 5,000 model splits | Mean r = .8685, central 95% of splits [.8173, .9079]. |
| Disjoint models and judges, 4,000 attempts | Mean r = .8363, central 95% [.7662, .8891]. |
| Majority-vote pooling | One-model mean .5971; all-13 union 73/80 = .9125. |
| Common-scale predictions | Gemma .6178, Gemini .6803, GPT .6596; US minus China -2.880 points. |
| Offset-corrected tests | US minus China -2.93 points, Holm p = .046875; frontier minus smaller open-weight +7.79 points, Holm p = .0625. |

Run `make paper-diagnostics`. Artifacts are in `results/paper_analyses/`.
Direct common-scale predictions average fitted judge-level recovery over all
80 references and the five base judges. They differ slightly from subtracting
a panel offset from split-credit model-topic scores, which is the separate
procedure used for the sign-flip tests. Both are described in the final paper.
The exact maximum score change is 2.068 points (Gemma), which rounds to 2.1
rather than the manuscript's 2.0-point maximum; the printed .638 to .618
endpoints do round as reported.

## Re-scoring with the recovered original lookup order

`source_output_order.csv` preserves the recovered original order using only
model, topic and generation index. All 1,040 outputs, their panel labels and
vote multisets agree with the exact-text reconstruction. The 320 sampled
output assignments and all 1,597 sampled judge votes also agree. Only the full
lookup's row order changed; no human label or panel decision was altered.

All six re-scoring runs now reproduce their supplied saved text reports. The
1,000-by-four setting-specific replicate matrix matches the supplied original
matrix exactly. This resolves the earlier numerical discrepancies. Runs use
seed 20261128 and 1,000 replicates. Gap shifts below are percentage points for
WEIRD minus Serbian.

| Scenario | Rerun: mean [95% interval] | Final manuscript |
|---|---|---|
| Setting-specific, independent (`recall_stratified.py`) | +0.32 [-4.04, +4.81] | +0.3 [-4.0, +4.8] |
| Calibrated placement | +0.72 [-3.46, +5.19] | +0.7 [-3.5, +5.2] |
| Duplicate-avoiding placement | +1.50 [-4.23, +7.12] | +1.5 [-4.2, +7.1] |
| Pooled calibration, full completed sheet | +0.3 [-2.9, +3.3] | [-2.9, +3.3] interval |
| Pooled calibration, 19 H2 cells masked | +0.5 [-2.7, +3.5] | +0.5 [-2.7, +3.5] |

The separate `imput_variants.py marginal` diagnostic reproduces its own saved
+0.4 [-3.7, +4.6] report. It consumes random draws differently from
`recall_stratified.py`; the final paper's independent-placement headline uses
the latter. Seeds were not tuned to reproduce endpoints.

Run `make human-rescoring`, `make human-imputation-baseline` and
`make human-late-label-imputation`. Results and replicates are under
`results/human_audit/`.

### Duplicate-placement interpretation remains unresolved

The `avoid` implementation excludes references held by other outputs where
possible. When no eligible alternative remains, it falls back to the marginal
distribution. In the reproduced original-order run, 4,794 of 138,910 alternative
placements (3.5%) used that fallback and selected an already-covered
reference at the time of the draw. The paper's literal description of "never
drawing an already-covered target perspective" is therefore unsupported by
this code. Its claim of a zero-duplicate ceiling needs author reconciliation.
The algorithm was retained so the released script reproduces the reported
results; it was not silently changed to fit that description.

## Later-session labels

The explicit research-note identifiers are annotator 2's S162–S180, all on the
Partisans–Chetniks topic. The supplied earlier sheet, named
`annotations_2raters_2026-11-28.csv`, independently confirms these 19 blanks.
Compared with that sheet, the completed sheet fills exactly those entries and
changes annotator 1's S180 label from 4 to 2. There are no other cell changes.
All 19 new entries agree with the completed H1 column; 18 agree with H1 in the
earlier sheet. These differences do not establish how the labels were produced.

`make human-late-label-sensitivity` masks only these 19 cells in a derived copy.
All 320 annotator-1 labels remain, as do the other 301 annotator-2 labels. The
original completed annotation sheet is unchanged. The rerun reproduces the
final paper's agreement sensitivity: human-human kappa .66, human-panel kappa
.62, binary setting difference -4.5 points [-13.6, +3.8], and difference in
differences +1.6 points [-6.7, +9.1]. The rule-based sensitivity outcome is B;
the full primary analysis retains outcome C. The pooled recall-gap shift also
reproduces +0.5 [-2.7, +3.5] with the original lookup order. Running the actual
earlier sheet separately gives human-panel kappa .6134 versus .6152 when only
H2 is masked in the completed sheet, with the same binary setting difference
and outcome B. The two sensitivities are distinct; the released exclusion
retains completed H1 S180=2.

## Recovered Figure 2 recipe

`analysis/paper_figure2/plot_figure2.py` reads the retained recall export and
keeps the supplied R1 estimate and interval constants. Portable paths and a
noninteractive plotting backend were added. `make paper-figures` writes its
regenerated PNG/PDF under `output/pdf/paper_figures/`, keeping supplied paper
image assets separate. Font/library versions can change the rendering.

## Current-manuscript scope and reconstructed entry points

The latest Overleaf manuscript removes the held-out pooling check. No held-out
script is required to reproduce this version's stated analyses.

`revision/scripts/R5_augmented.R` independently reconstructs the full and
reduced augmented models from Appendix C.2. It reproduces target SD 5.0936,
model-by-target SD 3.4362, model SD .7427, variance shares 62.4/28.4/1.3%,
baseline/full AIC 4472.775/3427.236 and augmentation LRT 1047.539. The
judge-setting interaction LRT is 10.842 on six df, p=.09337. Full and reduced
models have essentially identical nonzero variances; their Wald setting SEs
are 1.1809 and 1.2048 respectively, so specify the fit when quoting an SE.
`--profile-baseline` computes the fixed-judge baseline profile interval.
The original augmented script was not supplied; this is a transparent
reconstruction, validated against the stated results.

The original sensitivity helper and supervisor-revision calculation specify
seed 42 and 10,000 pair-index draws. The consolidated
`analysis/paired_tables/reproduce.py` reproduces all 29 model/tier/country
interval pairs at the paper's printed precision, along with exact sign-flip
and Holm tests. No seed search or tuning was used.

## Further manuscript-alignment findings

The imputation's "same/other reference" categories are relative to the most-
supported positive-vote reference, with lowest-ID tie breaking. This differs
from the usual plurality label on 143 of 1,040 outputs (45 audited). Among
positive human labels differing from plurality, 72/174 hit a reference covered
by other panel-labelled outputs (41.38%). Under the code's positive-reference
basis it is 49/124 (39.52%, mean bootstrap calibration about 39.8%). Define these
denominators explicitly; the two rates are different quantities.

The original annotation sampler uses rounded within-topic proportional
allocations and greedy model balancing, after excluding seven worked examples.
Six rare topic-by-band strata receive zero samples; sampled stratum fractions
range from zero to one half. This does not justify an exact self-weighting
claim. Report the balanced sample descriptively and describe approximately
proportional allocation and the model balancing.

The final paper now corrects the frontier overall mean to .615. Remaining
small printed corrections need author review: maximum common-scale drop 2.068 points (2.1), Gemini's exact
drop 1.724 points (1.72), and the independent-imputation unmatched share
16.0828% (16.1). The original-order primary replicate matrix remains exactly
unchanged when loss diagnostics are added. The baseline profile endpoints in
the checked environment differ slightly from the printed [-1.42,1.25]; retain
fit/version provenance rather than silently treating that interval as exact.

The latest source still omits the observed 19/19 agreement and the H1 S180
version change described above. These are provenance facts for author review,
not evidence establishing whether annotation was independent.


The exact precision/duplicate/cap decomposition is exported by `make paper-tables`
in `results/paper_tables/precision_decomposition.*`. It satisfies the identity
in every cell using rational arithmetic. Only one of eight incomplete cells
has genuinely positive cap loss (Grok 4.3, pair08 WEIRD, 13/600); the mean is
0.0104167 percentage points. The legacy floating-point diagnostic's strict
`H > 0` test reports six because it includes five residuals near machine zero.
The paper's mean cap loss rounds correctly, but its positive-cell count does not.

The 65% imputation-collision statement needs its exact denominator and source.
Counters that add no RNG draws reproduce the original primary replicate matrix
unchanged: 89,488/139,364 alternative draws (64.2117%) hit a reference in another
output's original panel label; 96,568/139,364 (69.2919%) hit a final imputed
label. Neither diagnostic establishes the printed 65% value.

The independently profiled fixed-judge baseline interval is
[-1.4056199, 1.2550958] log-odds in the recorded R environment, compared with
[-1.42, 1.25] in the paper. Reconcile the original fit and package versions.
The original R2 profile concerns the separate random-judge diagnostic.

All 63 rows in `generation_failures.jsonl` have `stage=generate` and identify
Grok 4.5, which is not a retained evaluated model. They are generation-stage
failures, distinct from the 44 failed/null records in the judgment log. Retry
attempts were not separately logged, so these rows do not establish an API-call
total.


## Additions in the user-designated final paper

`make paper-probability` reconstructs the new probability-scale check using
unbiased two-way moments and exact rational arithmetic. The complete 80-by-13
crossed matrix receives equal cell weights. Unequal within-cell judge counts
enter through the mean inverse cell size in the interaction-noise correction.
Indicator variance shares are target 39.0398%, model-target 33.3178%, model
1.1822%, judge residual 26.4602%; corresponding SDs are .308646, .285131,
.053711 and .254099. Majority-matrix shares are 43.2611%, 54.9635% and 1.7754%.
This is a transparent independent reconstruction, not an original recovered helper.

The final paper adds later-label sensitivity details. With completed H1 S180=2,
masking only the 19 H2 labels gives a -5.5700-point exact-agreement difference
and kappa-topic difference -.071142. Restoring the earlier H1 S180=4 in memory
for a diagnostic gives -5.2377 points and -.067252, which match the paper's new
point estimates. The released input is unchanged. The paper must specify which
annotation version its sensitivity uses. Restricting to the 301 doubly labelled
items gives -.062755; the retained 2000-draw interval is [-.133639,.014540],
slightly different from the printed [-.134,.018]. The earlier 19/19 agreement
and H1-version disclosure findings remain open.

The new generation-stage failure description and per-item annotator-sampling
wording resolve those earlier findings. All 5184 valid scope_ok values are true,
consistent with the new prompt paragraph. Other method/rounding findings remain
as recorded in paper_reproduction_status.json.
