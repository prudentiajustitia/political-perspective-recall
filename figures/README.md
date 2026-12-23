# Figures and agreement diagnostics

Run from the repository root after installing the figure dependencies:

```bash
make figures
make paper-figures
```

`figures/reproduce.py` rebuilds four diagnostic charts from the saved model-topic
and paired-gap tables. It checks all 208 model-topic values and 104 model-pair
differences before plotting. The source hashes and plotting versions are saved
with the exports under `output/pdf/paper_figures/`.

`analysis/median/reproduce_median.py` independently recovers recall from raw
judgments using exact fractions and enumerates the whole-pair median bootstrap.
It also exports the separate median-gap diagnostic using
`figures/plot_primary_median_gaps.py`. This is not the final paper's mixed-model
summary figure.

`analysis/agreement/recompute_agreement.py` rebuilds topic-conditioned nominal
and binary agreement, plus reference-label permutation diagnostics. Output
provenance uses repository-relative paths.

`make paper-figures` rebuilds the reference heatmap and the visibility and human
blind-spot analyses under `revision/review-4/`, using cached inputs.

`paper_figures/` contains the three rendered image assets supplied with the final
paper. Identifying metadata was removed from the methodology image without
changing its compressed image data. Their checksums are recorded beside them.
These supplied assets are distinct from the supplemental diagnostics rebuilt by
the available scripts; not every final figure's original rendering recipe was
located. See `docs/PAPER_MAP.md` for the overall reproduction status.
