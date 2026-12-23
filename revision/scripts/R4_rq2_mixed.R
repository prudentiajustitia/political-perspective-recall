# RQ2 random-generator test (mirrors the RQ3 country model in Appendix B.7).
# Run from the repository root: Rscript revision/scripts/R4_rq2_mixed.R
suppressPackageStartupMessages({library(lme4); library(lmerTest)})
OUT <- if (file.exists("revision/outputs/cells.csv")) "revision/outputs" else "outputs"
d <- read.csv(file.path(OUT, "cells.csv"))
d$recall_pp <- 100 * d$recall; d$pair <- factor(d$pair)
d$category <- factor(d$category, levels = c("Frontier", "Larger open-weight", "Smaller open-weight"))
f0 <- recall_pp ~ setting + (1 | family) + (1 + setting || generator) + (1 | pair) + (1 | pair:setting)
m <- lmer(update(f0, . ~ . + category * setting), data = d, REML = TRUE)
cat("== Omnibus F tests (Kenward-Roger)\n"); print(anova(m, ddf = "Kenward-Roger"))
cat("\n== Fixed effects (treatment coding, Frontier = reference), KR df\n")
print(summary(m, ddf = "Kenward-Roger")$coefficients, digits = 3)
# frontier vs all open-weight
d$frontier <- ifelse(d$category == "Frontier", 0.5, -0.5)
m2 <- lmer(update(f0, . ~ . + frontier * setting), data = d, REML = TRUE)
cat("\n== Frontier vs all open-weight (+0.5/-0.5), KR df\n"); print(summary(m2, ddf = "Kenward-Roger")$coefficients, digits = 3)
# RQ3 country model, written out for Appendix B.7
us <- c("USA"); cn <- c("China"); d3 <- subset(d, country %in% c(us, cn))
d3$country_c <- ifelse(d3$country == "USA", 0.5, -0.5)
m3 <- lmer(update(f0, . ~ . + country_c * setting), data = d3, REML = TRUE)
cat("\n== RQ3 country model (US = +0.5, China = -0.5; setting WEIRD = +0.5), KR df\n")
print(summary(m3, ddf = "Kenward-Roger")$coefficients, digits = 3)
# Primary model: df with and without the boundary generator-gap slope
mp <- lmer(f0, data = d, REML = TRUE)
cat("\n== Primary model, KR\n"); print(summary(mp, ddf = "Kenward-Roger")$coefficients, digits = 4)
mp2 <- lmer(recall_pp ~ setting + (1 | family) + (1 | generator) + (1 | pair) + (1 | pair:setting), data = d, REML = TRUE)
cat("\n== Without the generator gap slope, KR\n"); print(summary(mp2, ddf = "Kenward-Roger")$coefficients, digits = 4)
print(confint(mp2, parm = "setting", method = "Wald"))
