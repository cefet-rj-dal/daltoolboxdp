source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)

iris <- datasets::iris
fs <- skfs_kbest("Species", k = 2L, score_func = "f_classif")
fs <- daltoolbox::fit(fs, iris)
fs$features

out <- daltoolbox::transform(fs, iris)
head(out)
