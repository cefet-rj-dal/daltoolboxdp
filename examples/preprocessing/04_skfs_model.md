## Model-Based Feature Selection (SelectFromModel) - Overview

Model-based feature selection fits a supervised estimator (Random Forest or L1-regularized Lasso/Logistic Regression) and keeps features whose importance or coefficient magnitude meets `threshold` (up to `max_features`).

This example uses `skfs_model` (`pydaltoolboxdp::SkfsModel` via `reticulate`) on the Iris dataset.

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
fs <- skfs_model("Species", max_features = 2L, estimator = "random_forest", random_state = 42L)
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
- Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. Journal of the Royal Statistical Society: Series B, 58(1), 267–288.
- Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
