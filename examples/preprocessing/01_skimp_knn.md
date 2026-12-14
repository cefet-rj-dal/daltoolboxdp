## KNN Imputation - Overview

K-Nearest Neighbors imputation fills missing numeric entries using the mean (uniform or distance-weighted) of the `n_neighbors` closest training observations under the NaN-aware Euclidean metric.

This example uses `skimp_knn` (`pydaltoolboxdp::SkimpKnn` via `reticulate`) on the Iris dataset with artificial missing values.

Prerequisites
- R packages: `daltoolbox`, `daltoolboxdp`
- Python accessible via `reticulate` (`pydaltoolboxdp` and `scikit-learn` installed)


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)
```


``` r
iris_na <- datasets::iris
iris_na$Sepal.Length[c(2, 11, 26)] <- NA
iris_na$Petal.Width[c(6, 21)] <- NA

imp <- skimp_knn(n_neighbors = 5L, weights = "uniform")
imp <- daltoolbox::fit(imp, iris_na)
out <- daltoolbox::transform(imp, iris_na)
head(out)
```

```
##   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
## 1          5.1         3.5          1.4         0.2  setosa
## 2          4.6         3.0          1.4         0.2  setosa
## 3          4.7         3.2          1.3         0.2  setosa
## 4          4.6         3.1          1.5         0.2  setosa
## 5          5.0         3.6          1.4         0.2  setosa
## 6          5.4         3.9          1.7         0.2  setosa
```

``` r
sum(is.na(out))
```

```
## [1] 0
```

References
- Troyanskaya, O., et al. (2001). Missing value estimation methods for DNA microarrays. Bioinformatics, 17(6), 520–525.
