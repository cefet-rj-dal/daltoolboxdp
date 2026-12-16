source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)

iris <- datasets::iris
fs <- skfs_model("Species", max_features = 2L, estimator = "random_forest", random_state = 42L)
fs <- daltoolbox::fit(fs, iris)
fs$features

out <- daltoolbox::transform(fs, iris)
head(out)
