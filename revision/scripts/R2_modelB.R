# Model B: judge decisions (judge x cell x reference, 5,190 rows, binary), logistic mixed model.
# Run from the repository root:  Rscript revision/scripts/R2_modelB.R      (~5-10 min; the profile CI at the end can take 20-40 min)
# Skip the profile CI with:      Rscript revision/scripts/R2_modelB.R noprofile
# Writes revision/outputs/R2_modelB.log, R2_modelB_fixed.csv, R2_modelB_judges.csv, R2_modelB_references.csv, R2_modelB_profile.csv
suppressPackageStartupMessages(library(lme4))
OUT <- "revision/outputs"; stopifnot("Run from the repository root" = file.exists(file.path(OUT, "judge_ref.csv")))
do_profile <- !("noprofile" %in% commandArgs(TRUE))
sink(file.path(OUT, "R2_modelB.log"), split = TRUE)
jr <- read.csv(file.path(OUT, "judge_ref.csv")); jr$pair <- factor(jr$pair); jr$model <- jr$generator
refs <- read.csv(file.path(OUT, "refs.csv"))
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
t0 <- Sys.time()
# 1) As specified in the review: judge as random effect with a setting slope
fB <- recovered ~ setting + (1 + setting | model) + (1 | pair) + (1 | pair:setting) + (1 | ref_id) +
        (1 | model:pair:setting) + (1 + setting | judge)
mB <- glmer(fB, family = binomial, data = jr, control = ctrl)
cat("== Model B (review spec), singular =", isSingular(mB), "\n"); print(VarCorr(mB), comp = c("Variance", "Std.Dev."))
print(summary(mB)$coefficients, digits = 3)
vc <- as.data.frame(VarCorr(mB)); vi <- vc[is.na(vc$var2) & vc$var1 == "(Intercept)", ]
cat("\nShare of latent variance (incl. pi^2/3 residual):\n"); print(data.frame(grp = vi$grp, share = round(vi$vcov / (sum(vi$vcov) + pi^2 / 3), 3)))
mB_noslope <- update(mB, . ~ . - (1 + setting | judge) + (1 | judge))
cat("\n== Do judges treat the settings differently? LRT on the judge setting slope\n"); print(anova(mB_noslope, mB))
mB_noset <- update(mB, . ~ . - setting)
cat("\n== Setting effect, LRT\n"); print(anova(mB_noset, mB))
# 2) Judges as fixed effects with judge x setting interaction (7 judges are not a sample)
jr$judge_f <- relevel(factor(jr$judge), ref = "anthropic/claude-sonnet-5")
fF <- recovered ~ setting * judge_f + (1 + setting || model) + (1 | pair) + (1 | pair:setting) + (1 | ref_id) + (1 | model:pair:setting)
mF <- glmer(fF, family = binomial, data = jr, control = ctrl)
mF0 <- update(mF, . ~ . - setting:judge_f)
cat("\n== Fixed-judge version: judge x setting interaction, LRT\n"); print(anova(mF0, mF))
fx <- summary(mF0)$coefficients
cat("\nJudge strictness (log-odds vs Claude Sonnet 5), additive model:\n"); print(fx[grep("judge_f", rownames(fx)), ], digits = 3)
write.csv(data.frame(term = rownames(fx), fx, row.names = NULL), file.path(OUT, "R2_modelB_fixed.csv"), row.names = FALSE)
write.csv(data.frame(judge = rownames(ranef(mB)$judge), ranef(mB)$judge, row.names = NULL), file.path(OUT, "R2_modelB_judges.csv"), row.names = FALSE)
re <- ranef(mB, condVar = TRUE)$ref_id; pv <- attr(re, "postVar")
rd <- merge(data.frame(ref_id = rownames(re), difficulty_logodds = re[, 1], se = sqrt(pv[1, 1, ])), refs, by = "ref_id")
rd <- rd[order(rd$difficulty_logodds), ]
write.csv(rd, file.path(OUT, "R2_modelB_references.csv"), row.names = FALSE)
cat("\nHardest 10 references:\n"); print(rd[1:10, c("ref_id", "tier", "difficulty_logodds", "summary")], digits = 3)
cat("\nModel fitting time:", format(Sys.time() - t0), "\n")
if (do_profile) {
  cat("\n== Profile 95% CI for the setting effect (log-odds; Wald is not used with 8 pairs)\n"); t1 <- Sys.time()
  pr <- profile(mB, which = "setting", signames = FALSE)
  ci <- confint(pr, level = 0.95); print(ci)
  write.csv(data.frame(term = rownames(ci), ci, row.names = NULL), file.path(OUT, "R2_modelB_profile.csv"), row.names = FALSE)
  cat("Profile time:", format(Sys.time() - t1), "\n")
}
sink()
