## Recursive Feature Elimination (RFE) - Overview

Recursive Feature Elimination iteratively fits a supervised estimator (Random Forest or Linear/Logistic model), ranks features by importance or coefficient magnitude, and prunes the weakest predictors until `n_features_to_select` remain.

This example uses `skfs_rfe` (`pydaltoolboxdp::SkfsRfe` via `reticulate`) on the Iris dataset.

Prerequisites
- R packages: `daltoolbox`, `daltoolboxdp`
- Python accessible via `reticulate` (`pydaltoolboxdp` and `scikit-learn` installed)


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)
```


``` r
iris <- datasets::iris
fs <- skfs_rfe("Species", n_features_to_select = 2L, estimator = "random_forest", random_state = 42L)
fs <- daltoolbox::fit(fs, iris)
fs$features
```

```
## [1] "Petal.Length" "Petal.Width"
```

``` r
out <- daltoolbox::transform(fs, iris)
head(out)
```

```
##   Petal.Length Petal.Width Species
## 1          1.4         0.2  setosa
## 2          1.4         0.2  setosa
## 3          1.3         0.2  setosa
## 4          1.5         0.2  setosa
## 5          1.4         0.2  setosa
## 6          1.7         0.4  setosa
```

References
- Guyon, I., Weston, J., Barnhill, S., and Vapnik, V. (2002). Gene Selection for Cancer Classification using Support Vector Machines. Machine Learning, 46(1–3), 389–422.
