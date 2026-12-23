# One-time setup. Run from anywhere:  Rscript revision/scripts/R0_install.R
pk <- c("lme4", "lmerTest", "pbkrtest")
need <- pk[!pk %in% rownames(installed.packages())]
if (length(need)) install.packages(need, repos = "https://cloud.r-project.org")
for (p in pk) suppressPackageStartupMessages(library(p, character.only = TRUE))
cat("OK:", paste(sapply(pk, function(p) paste(p, packageVersion(p))), collapse = ", "), "\n")
