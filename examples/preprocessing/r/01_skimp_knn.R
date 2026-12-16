source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)

iris_na <- datasets::iris
iris_na$Sepal.Length[c(2, 11, 26)] <- NA
iris_na$Petal.Width[c(6, 21)] <- NA

imp <- skimp_knn(n_neighbors = 5L, weights = "uniform")
imp <- daltoolbox::fit(imp, iris_na)
out <- daltoolbox::transform(imp, iris_na)
head(out)
sum(is.na(out))
