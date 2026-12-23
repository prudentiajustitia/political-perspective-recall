# Different Models, Shared Blind Spots

Anonymous code and data companion for **Political Perspective Recall Across
Cultural Settings**.

The study evaluates 13 language models on 16 political controversies in eight
matched WEIRD–Serbian pairs. Each topic has five documented reference
perspectives. The release includes 208 generated responses, 5,184 valid judge
decisions and a two-annotator audit of 320 outputs.

## Quick start

Python 3.12 or later and `make` are required. From the repository root:

```bash
uv sync --frozen --extra dev --extra figures
make test
make verify
make analysis
make paper-diagnostics
```

Or install with Python and pip:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,figures]"
```

Dependency installation uses the network. The commands above use the released
data and make no model API calls. The uv lock fixes Python dependency versions;
the pip alternative uses the version ranges in `pyproject.toml`.

## Reproduce the paper

| Result | Command |
|---|---|
| Retained scoring, precision, reliability and basic statistics | `make analysis` |
| Split-half consistency, pooling, judge adjustment and paired tables | `make paper-diagnostics` |
| Probability-scale variance decomposition | `make paper-probability` |
| 320-output human agreement | `make human-audit` |
| Setting-specific human re-scoring and duplicate-placement scenarios | `make human-rescoring` |
| Sensitivity excluding only the 19 later H2 labels | `make human-late-label-sensitivity` |
| Pooled imputation with those H2 labels excluded | `make human-late-label-imputation` |
| Primary, baseline and augmented mixed models; requires R | `make paper-analysis` |
| Exact median and agreement diagnostics | `make figures` |
| Supplied Figure 3 recipe and appendix figures | `make paper-figures` |

See [REPRODUCING.md](docs/REPRODUCING.md) for environments, output locations and
the longer R and power-simulation runs. The [paper-to-code map](docs/PAPER_MAP.md)
describes the scope of each entry point. Reconstructed analyses are identified
explicitly in [provenance](docs/reconstruction_provenance.json).

**Known manuscript differences remain.** Some method descriptions, annotation-
version sensitivities and printed values differ from the released implementation.
They are listed in [KNOWN_DIFFERENCES.md](docs/KNOWN_DIFFERENCES.md). Inputs and
labels are preserved, and the code retains the original numerical algorithms.
`make paper-check` is a strict manuscript-alignment check and currently exits
nonzero for those documented differences. Passing software checks does not
certify agreement with every manuscript claim.

## Repository contents

| Path | Contents |
|---|---|
| `config/` | Evaluated model roster and family-disjoint judge panels. |
| `data/` | Topics, reference perspectives, retained generations/judgments and human annotations with exact lookup keys. |
| `bweird/`, `pipeline/` | Model clients and the offline scoring pipeline. The stored schema calls an evaluated model a `generator`. |
| `analysis/` | Exact median, agreement, paired tables, probability-scale decomposition and paper-figure recipe. |
| `revision/scripts/`, `revision/paper-analyses/` | R models, power simulation and recovered human re-scoring/consistency/pooling/adjustment scripts. |
| `revision/review-4/analyses/` | Reference heatmap, visibility and human blind-spot calculations. |
| `results/`, `revision/outputs/` | Released and regenerated numerical results. |
| `paper_figures/` | Supplied image assets with identifying metadata removed. |
| `tests/`, `verify/`, `reanalysis/` | Regression tests, integrity checks and independent corroboration. |

The [data card](docs/DATA_CARD.md) documents scoring, sampling and annotation
history. The older 200-item exercise is retained for historical pipeline checks;
it is separate from the current 320-output audit.

## Verification and release

`make verify` checks the retained pipeline artifacts, input hashes, common
identity/credential leaks and all 320 exact text joins. `CHECKSUMS.sha256` records
the release file hashes. GitHub Actions verifies software/data and publishes an
explicit manuscript-alignment report; the strict local `make paper-check`
remains available separately.

No API key is needed for offline reproduction. Generation and judging stages
1 and 2 collect new responses through OpenRouter and may incur costs; use them
only when intentionally collecting data. Local credentials belong outside the
release. See [UPLOAD.md](docs/UPLOAD.md) for anonymous publication.

Code is provided under the [MIT license](LICENSE). Author-identifying citation
metadata and manuscript sources are omitted during anonymous review.
