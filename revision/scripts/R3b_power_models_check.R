# Check of the along-models power curve: fresh seeds, records KR df, SE and type I error (gap 0). Run from repo root: Rscript revision/scripts/R3b_power_models_check.R
# Diagnose along-models power: record KR df, SE, singularity per sim, for gap 5 and gap 0.
suppressPackageStartupMessages({library(lme4); library(lmerTest); library(parallel)})

# reuse setup + sim code, but return more info
OUT <- "revision/outputs"
cells <- read.csv(file.path(OUT, "cells.csv")); cells$pair <- factor(cells$pair); cells$recall_pp <- cells$recall * 100; cells$model <- cells$generator
f <- recall_pp ~ setting + (1 | family) + (1 + setting || model) + (1 | pair) + (1 | pair:setting)
ctl <- lmerControl(check.conv.singular = "ignore", calc.derivs = FALSE)
m <- lmer(f, data = cells, REML = TRUE, control = ctl)
vc <- as.data.frame(VarCorr(m)); g <- function(grp, v) vc$sdcor[vc$grp == grp & vc$var1 == v]
P <- list(topic = g("pair.setting", "(Intercept)"), pair = g("pair", "(Intercept)"), fam = g("family", "(Intercept)"),
          mod = g("model.1", "(Intercept)"), slope = g("model", "setting"), res = sigma(m), mu = unname(fixef(m)[1]))
fam_of <- tapply(cells$family, cells$model, `[`, 1)
sim_once <- function(np, nm, gap, form) {
  mods <- if (nm <= length(fam_of)) names(fam_of)[seq_len(nm)] else c(names(fam_of), paste0("new", seq_len(nm - length(fam_of))))
  fams <- ifelse(mods %in% names(fam_of), fam_of[mods], paste0("fam_", mods))
  d <- expand.grid(model = mods, pair = seq_len(np), setting = c(0.5, -0.5), stringsAsFactors = FALSE)
  d$family <- fams[match(d$model, mods)]
  uf <- setNames(rnorm(length(unique(fams)), 0, P$fam), unique(fams))
  um <- setNames(rnorm(nm, 0, P$mod), mods); us <- setNames(rnorm(nm, 0, P$slope), mods)
  up <- rnorm(np, 0, P$pair); ut <- matrix(rnorm(2 * np, 0, P$topic), np, 2)
  d$recall_pp <- P$mu + gap * d$setting + uf[d$family] + um[d$model] + us[d$model] * d$setting + up[d$pair] +
                 ut[cbind(d$pair, ifelse(d$setting > 0, 1, 2))] + rnorm(nrow(d), 0, P$res)
  d$pair <- factor(d$pair)
  fit <- suppressMessages(suppressWarnings(lmer(form, data = d, REML = TRUE, control = ctl)))
  ct <- contest1D(fit, c(0, 1), ddf = "Kenward-Roger")
  # pair-mean paired t as a reference test
  pm <- with(d, tapply(recall_pp * sign(setting), pair, sum) / nm)
  c(p = ct$`Pr(>|t|)`, df = ct$df, se = ct$`Std. Error`, est = ct$Estimate,
    topic0 = as.numeric(as.data.frame(VarCorr(fit))$vcov[as.data.frame(VarCorr(fit))$grp %in% c("pair.setting","pair:setting")][1] < 1e-6),
    p_t = t.test(pm)$p.value)
}
RNGkind("L'Ecuyer-CMRG"); NS <- as.integer(Sys.getenv("NS", 300))
out <- NULL
for (form_lab in c("primary")) for (gap in c(5, 0)) for (M in c(13, 26, 52)) {
  set.seed(77 + M + gap)
  r <- do.call(rbind, mclapply(1:NS, function(i) sim_once(8, M, gap, f), mc.cores = 4, mc.set.seed = TRUE))
  row <- data.frame(gap = gap, models = M, nsim = NS, reject_KR = mean(r[, "p"] < .05), reject_pairt = mean(r[, "p_t"] < .05),
                    med_df = median(r[, "df"]), q10_df = quantile(r[, "df"], .1), q90_df = quantile(r[, "df"], .9),
                    frac_df_gt_10 = mean(r[, "df"] > 10), mean_se = mean(r[, "se"]), sd_est = sd(r[, "est"]), frac_topic_var0 = mean(r[, "topic0"]))
  print(row); out <- rbind(out, row); write.csv(out, file.path(OUT, "R3b_power_models_check.csv"), row.names = FALSE)
}
