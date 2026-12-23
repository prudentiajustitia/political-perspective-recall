# Model A: cell recall (208 rows), Kenward-Roger df, 95% and 90% CIs, TOST, variance components.
# Run from the repository root:  Rscript revision/scripts/R1_modelA.R      (~1 minute)
# Writes revision/outputs/R1_modelA.csv and revision/outputs/R1_modelA.log
suppressPackageStartupMessages({library(lme4); library(lmerTest)})
OUT <- "revision/outputs"; stopifnot("Run from the repository root" = file.exists(file.path(OUT, "cells.csv")))
sink(file.path(OUT, "R1_modelA.log"), split = TRUE)
cells <- read.csv(file.path(OUT, "cells.csv")); cells$pair <- factor(cells$pair)
cells$recall_pp <- cells$recall * 100; cells$model <- cells$generator
ctl <- lmerControl(check.conv.singular = "ignore")
specs <- list(
  review          = recall_pp ~ setting + (1 + setting | model) + (1 | pair) + (1 | pair:setting),
  review_families = recall_pp ~ setting + (1 + setting | family/model) + (1 | pair) + (1 | pair:setting),
  primary         = recall_pp ~ setting + (1 | family) + (1 + setting || model) + (1 | pair) + (1 | pair:setting),
  intercepts_only = recall_pp ~ setting + (1 | model) + (1 | pair) + (1 | pair:setting))
fit_one <- function(f, d, lab, data_lab) {
  m <- lmer(f, data = d, REML = TRUE, control = ctl)
  a <- contest1D(m, L = c(0, 1), ddf = "Kenward-Roger", confint = TRUE, level = 0.95)
  b <- contest1D(m, L = c(0, 1), ddf = "Kenward-Roger", confint = TRUE, level = 0.90)
  est <- a$Estimate; se <- a$`Std. Error`; df <- a$df
  tost <- function(dl) max(pt((est + dl) / se, df, lower.tail = FALSE), pt((est - dl) / se, df))
  cat(sprintf("\n== %s | %s | singular = %s\n", lab, data_lab, isSingular(m)))
  print(as.data.frame(VarCorr(m))[, c("grp", "var1", "var2", "vcov", "sdcor")], digits = 3)
  data.frame(spec = lab, data = data_lab, singular = isSingular(m), gap_pp = est, se = se, kr_df = df, p = a$`Pr(>|t|)`,
             lo95 = a$lower, hi95 = a$upper, lo90 = b$lower, hi90 = b$upper,
             tost_p_d5 = tost(5), tost_p_d8 = tost(8), tost_p_d10 = tost(10),
             smallest_equiv_bound = abs(est) + qt(0.95, df) * se, intercept_pp = unname(fixef(m)[1]))
}
res <- list()
for (nm in names(specs)) res[[nm]] <- fit_one(specs[[nm]], cells, nm, "all 8 pairs")
res$excl <- fit_one(specs$primary, subset(cells, !(pair %in% c(4, 7))), "primary", "excl. pairs 4+7 (Poland, Hungary)")
res <- do.call(rbind, res); rownames(res) <- NULL
cat("\n== Summary (percentage points)\n"); print(res, digits = 3)
write.csv(res, file.path(OUT, "R1_modelA.csv"), row.names = FALSE)
# exploratory model-level fixed effects (RQ2 / RQ3)
m2 <- lmer(update(specs$primary, . ~ . + category * setting), data = cells, control = ctl)
cat("\n== Exploratory: category x setting (KR)\n"); print(anova(m2, ddf = "Kenward-Roger"))
c3 <- subset(cells, country %in% c("USA", "China"))
m3 <- lmer(update(specs$primary, . ~ . + country * setting), data = c3, control = ctl)
cat("\n== Exploratory: country x setting, US vs China (KR)\n"); print(anova(m3, ddf = "Kenward-Roger"))
print(summary(m3, ddf = "Kenward-Roger")$coefficients, digits = 3)
sink()
