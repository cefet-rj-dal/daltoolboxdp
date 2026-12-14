## SelectKBest Feature Selection - Overview

Univariate feature selection scores each numeric predictor independently against the target attribute (using ANOVA F-test, regression F-test, or mutual information) and retains the top `k` features.

This example uses `skfs_kbest` (`pydaltoolboxdp::SkfsKbest` via `reticulate`) on the Iris dataset.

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
fs <- skfs_kbest("Species", k = 2L, score_func = "f_classif")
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
- Guyon, I., and Elisseeff, A. (2003). An Introduction to Variable and Feature Selection. Journal of Machine Learning Research, 3, 1157–1182.
