# Univariate Statistical Feature Selection (SelectKBest)

Selects the top `k` numeric predictors using scikit-learn's
`SelectKBest` delegated to `pydaltoolboxdp::SkfsKbest` through
`reticulate`.

## Usage

``` r
skfs_kbest(
  attribute,
  k = 5L,
  score_func = c("f_classif", "f_regression", "mutual_info_classif",
    "mutual_info_regression"),
  cols = NULL,
  random_state = 42L
)
```

## Arguments

- attribute:

  Target column name.

- k:

  Number of top features to keep (positive integer or `"all"`).

- score_func:

  Scoring function: `"f_classif"` (default), `"f_regression"`,
  `"mutual_info_classif"`, or `"mutual_info_regression"`.

- cols:

  Optional character vector of candidate predictor columns.

- random_state:

  Optional integer seed for mutual information estimators.

## Value

A `skfs_kbest` transform object.

## Details

SelectKBest Feature Selection

## References

Guyon, I., & Elisseeff, A. (2003). An Introduction to Variable and
Feature Selection. JMLR, 3:1157-1182.

## Examples

``` r
if (FALSE) { # \dontrun{
data(iris)
fs <- daltoolbox::fit(skfs_kbest("Species", k = 2L, score_func = "f_classif"), iris)
out <- daltoolbox::transform(fs, iris)
} # }
```
