# Recursive Feature Elimination

Selects features recursively using scikit-learn's `RFE` delegated to
`pydaltoolboxdp::SkfsRfe` through `reticulate`.

## Usage

``` r
skfs_rfe(
  attribute,
  n_features_to_select = NULL,
  step = 1L,
  estimator = c("random_forest", "linear"),
  cols = NULL,
  random_state = 42L
)
```

## Arguments

- attribute:

  Target column name.

- n_features_to_select:

  Number (or fraction) of features to retain (`NULL` = half).

- step:

  Number or fraction of features removed per iteration.

- estimator:

  Base estimator family: `"random_forest"` (default) or `"linear"`.

- cols:

  Optional character vector of candidate predictor columns.

- random_state:

  Optional integer seed for deterministic fitting.

## Value

A `skfs_rfe` transform object.

## Details

Recursive Feature Elimination (RFE)

## References

Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene Selection
for Cancer Classification using Support Vector Machines. Machine
Learning, 46(1-3):389-422.

## Examples

``` r
if (FALSE) { # \dontrun{
data(iris)
fs <- daltoolbox::fit(skfs_rfe("Species", n_features_to_select = 2L), iris)
out <- daltoolbox::transform(fs, iris)
} # }
```
