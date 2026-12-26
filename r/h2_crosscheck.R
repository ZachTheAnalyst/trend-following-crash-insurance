# PeerPerformance side of the H2 cross-check. Run from the repo root: 
#   Rscript r/h2_crosscheck.R
library(PeerPerformance)


d <- read.csv("results/h2/crosscheck_data.csv")
x <- d$ri
y <- d$rn


plain <- sharpeTesting(x, y, control = list(type = 1, ttype = 1, hac = FALSE))
hac <- sharpeTesting(x, y, control = list(type = 1, ttype = 1, hac = TRUE))
set.seed(20260929)
boot <-sharpeTesting(x, y, control = list(type = 2, ttype = 1, nBoot = 4999, bBoot = 5))


out <- data.frame(
    quantity = c("delta", "t_plain", "t_hac", "p_boot_b5"),
    value = c(plain$dsharpe, plain$tstat, hac$tstat, boot$pval)
)
write.csv(out, "results/h2/crosscheck_r.csv", row.names = FALSE)
print(out, digits=12)
cat("PeerPerformance", as.character(packageVersion("PeerPerformance")), "\n")
