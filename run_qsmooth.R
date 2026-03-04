args <- commandArgs(trailingOnly = TRUE)

expr_path  <- args[1]
group_path <- args[2]
out_path   <- args[3]

library(qsmooth)

expr <- read.csv(expr_path, row.names = 1, check.names = FALSE)
groups <- read.csv(group_path)

expr <- as.matrix(expr)
groups <- as.factor(groups$qsmooth_group)

qs <- qsmooth(expr, group_factor = groups)
norm_expr <- qsmoothData(qs)

write.csv(norm_expr, out_path)
