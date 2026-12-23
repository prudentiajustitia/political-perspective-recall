# Reproduction guide

Run commands from the repository root. No model API calls are needed for the
released analyses. Python dependencies are recorded in `uv.lock`; create the
environment with `uv sync --frozen --extra dev --extra figures`. Make defaults
to `.venv/bin/python`; an existing environment can be selected with
`make test PY=/path/to/python`.

## Python analyses

| Command | Main output location |
|---|---|
| `make analysis` | `results/agg/`, `results/export/` |
| `make paper-diagnostics` | `results/paper_analyses/`, `results/paper_tables/`, `results/probability_variance/` |
| `make human-audit` | `results/human_audit/` and `without_later_h2/` |
| `make human-rescoring` | `results/human_audit/stratified/` and `imputation_variants/` |
| `make human-imputation-baseline` | `results/human_audit/baseline_pooled/` |
| `make human-late-label-imputation` | `results/human_audit/without_later_h2/baseline_pooled/` |
| `make figures` | `output/pdf/paper_figures/`, `analysis/median/`, `analysis/agreement/` |
| `make paper-figures` | `revision/review-4/` results/figures and `output/pdf/paper_figures/` |

The defaults are 2,000 agreement bootstrap draws and 1,000 imputation replicates.
`HUMAN_BOOT` and `HUMAN_REPS` can be overridden for a quick diagnostic; changing
them will not reproduce the released intervals. Whole-pair table intervals use
the recovered seed 42 and 10,000 pair draws. Exact median enumeration uses all
weighted pair-resample count vectors. Fixed-seed human imputation depends on
the validated `source_output_order.csv`; do not reorder its lookup rows.

Primary split-credit recall, strict-majority pooling, plurality audit labels
and imputed human labels are different measures. Refer to the data card and
paper-to-code map when interpreting their results.

## R models

Install R and the packages `lme4`, `lmerTest` and `pbkrtest`:

```bash
Rscript revision/scripts/R0_install.R
make paper-analysis
```

The installation script uses CRAN and installs missing packages; it does not
pin their versions. The audit environment used R 4.5.3, lme4 2.1.0, lmerTest
3.2.1 and pbkrtest 0.5.5. Numerical optimizer/profile results can vary slightly
between environments. Relevant saved model outputs are retained.

`make paper-analysis` builds the R inputs and runs primary, baseline and
augmented models. `make paper-augmented` runs the augmented reconstruction and
fixed-judge baseline profile alone. The profile can take several minutes.
Expected boundary/singular fits are recorded in the model output. R2's legacy
profile concerns a different random-judge diagnostic.

The power simulation is separate:

```bash
Rscript revision/scripts/R3_power.R quick
Rscript revision/scripts/R3_power.R
```

The full power simulation can take hours. Its code and saved results are
included; it was not rerun in full during release preparation. Python software
CI does not run R models or the full simulation.

## Checks and interpretation

```bash
make test
make verify
make paper-check
```

The first two commands test software, retained numeric artifacts and input/file
integrity. Some checks concern the historical pipeline and earlier annotation
exercise; they are not replacements for the current paper's topic-conditioned
agreement analysis. The last command deliberately fails while the documented
[manuscript differences](KNOWN_DIFFERENCES.md) remain. CI reports those
differences separately from software/data checks.

The release ZIP excludes caches and Finder metadata. On macOS, Finder can
recreate `.DS_Store` in a working copy; the strict file scan flags it. Keep such
metadata out of anything uploaded. An untouched extracted ZIP or clean Git
checkout contains only the intended release files.
