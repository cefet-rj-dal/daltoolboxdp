source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)

iris <- datasets::iris
x <- iris[, 1:4]
ref <- iris$Species

model <- skclu_spectral(n_clusters = 3L, affinity = "rbf", gamma = 1.0, random_state = 42L)
set_example_seed()
model <- daltoolbox::fit(model, x)
clu <- daltoolbox::cluster(model, x)
table(clu, ref)

eval <- daltoolbox::evaluate(model, clu, ref)
print(eval$metrics)
