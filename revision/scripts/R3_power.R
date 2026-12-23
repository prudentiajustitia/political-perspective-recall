# Power curves by simulation (simr-style): simulate data from the fitted primary Model A with a chosen true gap,
# refit the same model, test the gap with Kenward-Roger, repeat. Along pairs (13 models) and along models (8 pairs),
# plus equivalence power (true gap 0, 90% CI inside +/-5).
# Run from the repository root:
#   Rscript revision/scripts/R3_power.R quick     (50 sims per point,  ~10-15 min on a recent Mac)
#   Rscript revision/scripts/R3_power.R           (500 sims per point, ~1.5-2.5 h; use for the paper)
# Writes revision/outputs/R3_power.csv (one row per design point) and R3_power.log. Saves after every point.
suppressPackageStartupMessages({library(lme4); library(lmerTest); library(parallel)})
OUT <- "revision/outputs"; stopifnot("Run from the repository root" = file.exists(file.path(OUT, "cells.csv")))
quick <- "quick" %in% commandArgs(TRUE); NSIM <- if (quick) 50 else 500
NSIM <- as.integer(Sys.getenv("BW_NSIM", NSIM)); CORES <- max(1, detectCores() - 1); DELTA <- 5
logf <- file.path(OUT, "R3_power.log"); csvf <- file.path(OUT, if (quick) "R3_power_quick.csv" else "R3_power.csv")
say <- function(...) { msg <- sprintf(...); cat(msg, "\n"); cat(msg, "\n", file = logf, append = TRUE) }
cells <- read.csv(file.path(OUT, "cells.csv")); cells$pair <- factor(cells$pair); cells$recall_pp <- cells$recall * 100; cells$model <- cells$generator
f <- recall_pp ~ setting + (1 | family) + (1 + setting || model) + (1 | pair) + (1 | pair:setting)
ctl <- lmerControl(check.conv.singular = "ignore", calc.derivs = FALSE)
m <- lmer(f, data = cells, REML = TRUE, control = ctl)
vc <- as.data.frame(VarCorr(m)); g <- function(grp, v) vc$sdcor[vc$grp == grp & vc$var1 == v]
P <- list(topic = g("pair.setting", "(Intercept)"), pair = g("pair", "(Intercept)"), fam = g("family", "(Intercept)"),
          mod = g("model.1", "(Intercept)"), slope = g("model", "setting"), res = sigma(m), mu = unname(fixef(m)[1]))
say("Fitted SDs (pp): topic %.2f, pair %.2f, family %.2f, model %.2f, model slope %.3f, residual %.2f | sims/point %d, cores %d",
    P$topic, P$pair, P$fam, P$mod, P$slope, P$res, NSIM, CORES)
fam_of <- tapply(cells$family, cells$model, `[`, 1)
sim_once <- function(np, nm, gap) {
  mods <- if (nm <= length(fam_of)) names(fam_of)[seq_len(nm)] else c(names(fam_of), paste0("new", seq_len(nm - length(fam_of))))
  fams <- ifelse(mods %in% names(fam_of), fam_of[mods], paste0("fam_", mods))   # each added model = its own family
  d <- expand.grid(model = mods, pair = seq_len(np), setting = c(0.5, -0.5), stringsAsFactors = FALSE)
  d$family <- fams[match(d$model, mods)]
  uf <- setNames(rnorm(length(unique(fams)), 0, P$fam), unique(fams))
  um <- setNames(rnorm(nm, 0, P$mod), mods); us <- setNames(rnorm(nm, 0, P$slope), mods)
  up <- rnorm(np, 0, P$pair); ut <- matrix(rnorm(2 * np, 0, P$topic), np, 2)
  d$recall_pp <- P$mu + gap * d$setting + uf[d$family] + um[d$model] + us[d$model] * d$setting + up[d$pair] +
                 ut[cbind(d$pair, ifelse(d$setting > 0, 1, 2))] + rnorm(nrow(d), 0, P$res)
  d$pair <- factor(d$pair)
  fit <- suppressMessages(suppressWarnings(lmer(f, data = d, REML = TRUE, control = ctl)))
  ct <- contest1D(fit, c(0, 1), ddf = "Kenward-Roger", confint = TRUE, level = 0.90)
  c(p = ct$`Pr(>|t|)`, lo90 = ct$lower, hi90 = ct$upper)
}
grid <- rbind(
  data.frame(curve = "detect 5 pp, along pairs", pairs = c(8, 12, 20, 30, 40, 50, 60), models = 13, gap = DELTA),
  data.frame(curve = "detect 5 pp, along models", pairs = 8, models = c(13, 26, 52), gap = DELTA),
  data.frame(curve = "equivalence +/-5 pp, along pairs", pairs = c(8, 20, 30, 40, 50, 60), models = 13, gap = 0))
res <- NULL; RNGkind("L'Ecuyer-CMRG")
for (i in seq_len(nrow(grid))) {
  t0 <- Sys.time(); set.seed(1000 + i); gr <- grid[i, ]
  r <- do.call(rbind, mclapply(seq_len(NSIM), function(k) sim_once(gr$pairs, gr$models, gr$gap), mc.cores = CORES, mc.set.seed = TRUE))
  pw <- if (gr$gap != 0) mean(r[, "p"] < 0.05) else mean(r[, "lo90"] > -DELTA & r[, "hi90"] < DELTA)
  row <- cbind(gr, nsim = NSIM, power = pw, mc_se = sqrt(pw * (1 - pw) / NSIM), mean_ci90_halfwidth = mean((r[, "hi90"] - r[, "lo90"]) / 2))
  res <- rbind(res, row); write.csv(res, csvf, row.names = FALSE)
  say("%-34s pairs %3d models %3d  power %.3f (MC se %.3f)  [%s]", gr$curve, gr$pairs, gr$models, pw, row$mc_se, format(round(Sys.time() - t0, 1)))
}
say("Done. Results in %s", csvf)
