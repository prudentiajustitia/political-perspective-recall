# Offline reproduction of the eight-pair study. See README.md for scope.
PYTHON ?= python3
PY ?= .venv/bin/python
HUMAN_BOOT ?= 2000
HUMAN_REPS ?= 1000

.PHONY: help install test verify analysis reanalysis human-audit human-late-label-sensitivity human-late-label-imputation human-imputation-baseline human-rescoring paper-analysis paper-augmented paper-probability paper-tables paper-diagnostics figures paper-figures paper-check paper-report check-release

help:
	@echo "make install        Create .venv and install Python dependencies"
	@echo "make test           Run the offline test suite"
	@echo "make verify         Check pipeline artifacts and release inputs"
	@echo "make analysis       Rebuild the main pipeline result tables"
	@echo "make reanalysis     Run the independent corroborating analysis"
	@echo "make human-audit    Rebuild the 320-item human audit (no API calls)"
	@echo "make human-late-label-sensitivity  Exclude only S162-S180 from annotator 2"
	@echo "make human-late-label-imputation  Rerun pooled imputation without those labels"
	@echo "make human-imputation-baseline  Run the older pooled-calibration calculation"
	@echo "make human-rescoring Rebuild the recovered setting-specific scenarios"
	@echo "make paper-analysis Rebuild tables and fit baseline and augmented R models"
	@echo "make paper-augmented  Reproduce the final augmented reference-level model"
	@echo "make paper-probability  Reproduce probability-scale variance components"
	@echo "make paper-tables    Reproduce matched-pair intervals and fixed-roster tests"
	@echo "make paper-diagnostics  Rebuild split-half, pooling and judge adjustment"
	@echo "make figures        Rebuild the original diagnostic charts"
	@echo "make paper-figures  Rebuild the reference heatmap and appendix analyses"
	@echo "make check-release  Check anonymity and file/input integrity"
	@echo "make paper-check    Fail if final-paper reproduction gaps remain"
	@echo "make paper-report   Display known manuscript differences"

install:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev,figures]"

test:
	$(PY) -m pytest -q

verify:
	$(PY) verify/test_smoke.py
	$(PY) verify/check_manuscript_numbers.py
	$(PY) verify/reverify.py
	$(PY) verify/check_release.py

analysis:
	$(PY) pipeline/adapter.py
	$(PY) pipeline/3_aggregate.py
	$(PY) pipeline/4_eval_prf.py
	$(PY) pipeline/5_eval_reliability.py
	$(PY) pipeline/6_eval_stats.py
	$(PY) reanalysis/export_recall_tsv.py

reanalysis:
	$(PY) reanalysis/audit_counts.py
	$(PY) reanalysis/eval_coverage.py
	$(PY) reanalysis/topic_difficulty.py
	$(PY) reanalysis/weird_gap.py
	$(PY) reanalysis/lojo_audit.py
	$(PY) reanalysis/human_assignment_audit.py

human-audit:
	$(PY) revision/scripts/build_human_audit.py
	$(PY) revision/human-annotation/agreement/agreement_analysis.py data/human_audit/annotations_320.csv --boot $(HUMAN_BOOT)
	$(PY) revision/human-annotation/agreement/appendix_numbers.py data/human_audit/annotations_320.csv
	$(PY) revision/scripts/build_later_label_sensitivity.py
	$(PY) revision/human-annotation/agreement/agreement_analysis.py results/human_audit/without_later_h2/annotations_masked.csv --boot $(HUMAN_BOOT) --out results/human_audit/without_later_h2

human-late-label-sensitivity:
	$(PY) revision/scripts/build_human_audit.py
	$(PY) revision/scripts/build_later_label_sensitivity.py
	$(PY) revision/human-annotation/agreement/agreement_analysis.py results/human_audit/without_later_h2/annotations_masked.csv --boot $(HUMAN_BOOT) --out results/human_audit/without_later_h2

human-imputation-baseline:
	$(PY) revision/scripts/build_human_audit.py
	$(PY) revision/human-annotation/agreement/recall_under_human_labels.py data/human_audit/annotations_320.csv --reps $(HUMAN_REPS)

human-late-label-imputation:
	$(PY) revision/scripts/build_human_audit.py
	$(PY) revision/scripts/build_later_label_sensitivity.py
	$(PY) revision/human-annotation/agreement/recall_under_human_labels.py results/human_audit/without_later_h2/annotations_masked.csv --reps $(HUMAN_REPS) --out results/human_audit/without_later_h2/baseline_pooled

human-rescoring:
	$(PY) revision/scripts/build_human_audit.py
	$(PY) revision/paper-analyses/recall_stratified.py data/human_audit/annotations_320.csv --reps $(HUMAN_REPS)
	$(PY) revision/paper-analyses/imput_variants.py marginal $(HUMAN_REPS)
	$(PY) revision/paper-analyses/imput_variants.py calibrated $(HUMAN_REPS)
	$(PY) revision/paper-analyses/imput_variants.py avoid $(HUMAN_REPS)

paper-analysis:
	$(PY) revision/scripts/build_data.py . revision/outputs
	Rscript revision/scripts/R1_modelA.R
	Rscript revision/scripts/R2_modelB.R noprofile
	Rscript revision/scripts/R5_augmented.R --profile-baseline

paper-augmented:
	$(PY) revision/scripts/build_data.py . revision/outputs
	Rscript revision/scripts/R5_augmented.R --profile-baseline

paper-diagnostics:
	$(PY) revision/paper-analyses/consistency.py revision/outputs/judge_ref.csv
	$(PY) revision/paper-analyses/union.py
	$(PY) revision/paper-analyses/adj.py
	$(PY) analysis/paired_tables/reproduce.py
	$(PY) analysis/probability_variance/reproduce.py

paper-probability:
	$(PY) analysis/probability_variance/reproduce.py

paper-tables:
	$(PY) analysis/paired_tables/reproduce.py

figures:
	$(PY) figures/reproduce.py
	$(PY) analysis/median/reproduce_median.py
	$(PY) analysis/agreement/recompute_agreement.py

paper-figures:
	mkdir -p revision/review-4/figures revision/review-4/analyses/results
	cd revision && $(abspath $(PY)) review-4/analyses/heatmap.py
	cd revision && $(abspath $(PY)) review-4/analyses/visibility.py
	cd revision && $(abspath $(PY)) review-4/analyses/human_blindspots.py
	$(PY) analysis/paper_figure2/plot_figure2.py --width full

check-release:
	$(PY) verify/check_release.py

paper-check:
	$(PY) verify/check_paper_alignment.py

paper-report:
	$(PY) verify/report_paper_alignment.py
