# Independent reconstruction from the current manuscript, Appendix C.2.
# Reconstructed from the manuscript; the original augmented script was not supplied.
# Run from the repository root: Rscript revision/scripts/R5_augmented.R
# Optional positional arguments: judge_ref.csv output_directory
# Add --profile-baseline for the fixed-judge baseline setting profile interval.
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(TRUE)
profile_baseline <- "--profile-baseline" %in% args
args <- args[args != "--profile-baseline"]
input <- if (length(args) >= 1) args[1] else "revision/outputs/judge_ref.csv"
out <- if (length(args) >= 2) args[2] else "revision/outputs/augmented"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
jr <- read.csv(input)
stopifnot(nrow(jr) == 5190, all(jr$recovered %in% c(0, 1)),
          nrow(unique(jr[c("generator", "ref_id")])) == 1040,
          length(unique(jr$generator)) == 13, length(unique(jr$ref_id)) == 80,
          length(unique(jr$judge)) == 7, all(jr$setting %in% c(-0.5, 0.5)))
jr$pair <- factor(jr$pair)
jr$model <- factor(jr$generator)
jr$judge_f <- relevel(factor(jr$judge), ref = "anthropic/claude-sonnet-5")
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
report <- function(m, name) {
  cat("\n==", name, "singular:", isSingular(m), "AIC:", AIC(m), "\n")
  vc <- as.data.frame(VarCorr(m))
  print(vc, digits = 7)
  fx <- summary(m)$coefficients
  print(fx, digits = 7)
  write.csv(vc, file.path(out, paste0(name, "_variance.csv")), row.names = FALSE)
  write.csv(data.frame(term = rownames(fx), fx, row.names = NULL),
            file.path(out, paste0(name, "_fixed.csv")), row.names = FALSE)
  vi <- vc[is.na(vc$var2), ]
  shares <- data.frame(group = c(as.character(vi$grp), "logistic_residual"),
                       variance = c(vi$vcov, pi^2 / 3))
  shares$share <- shares$variance / sum(shares$variance)
  print(shares, digits = 7)
  write.csv(shares, file.path(out, paste0(name, "_shares.csv")), row.names = FALSE)
  flush.console()
}
cat("Fitting the reduced augmented model from Appendix C.2\n"); flush.console()
reduced <- glmer(recovered ~ setting + judge_f + (1 | ref_id) +
                   (1 | model:ref_id) + (1 | model),
                 family = binomial, data = jr, control = ctrl)
report(reduced, "augmented_reduced")
cat("Fitting the augmented judge-by-setting model\n"); flush.console()
interact <- update(reduced, . ~ . + setting:judge_f)
report(interact, "augmented_interaction")
interaction_test <- anova(reduced, interact)
print(interaction_test)
write.csv(as.data.frame(interaction_test), file.path(out, "interaction_lrt.csv"))
cat("Fitting full augmented and baseline specifications\n"); flush.console()
full <- glmer(recovered ~ setting + judge_f + (1 + setting || model) +
                (1 | pair) + (1 | pair:setting) + (1 | ref_id) +
                (1 | model:pair:setting) + (1 | model:ref_id),
              family = binomial, data = jr, control = ctrl)
report(full, "augmented_full")
baseline <- update(full, . ~ . - (1 | model:ref_id))
report(baseline, "baseline")
comparison <- anova(baseline, full)
print(comparison)
write.csv(as.data.frame(comparison), file.path(out, "augmentation_lrt.csv"))
if (profile_baseline) {
  cat("Profiling setting in the fixed-judge baseline\n"); flush.console()
  pr <- profile(baseline, which = "setting", signames = FALSE)
  ci <- confint(pr, level = 0.95)
  print(ci)
  write.csv(data.frame(term = rownames(ci), ci, row.names = NULL),
            file.path(out, "baseline_profile.csv"), row.names = FALSE)
}
cat("Completed independent augmented-model reconstruction\n")
