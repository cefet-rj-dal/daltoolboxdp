# Model-Based Feature Selection

Selects features by importance/coefficient threshold using
scikit-learn's `SelectFromModel` delegated to
`pydaltoolboxdp::SkfsModel` through `reticulate`.

## Usage

``` r
skfs_model(
  attribute,
  threshold = NULL,
  max_features = NULL,
  estimator = c("random_forest", "lasso"),
  cols = NULL,
  random_state = 42L
)
```

## Arguments

- attribute:

  Target column name.

- threshold:

  Optional importance threshold (`NULL`, numeric, or string such as
  `"mean"`).

- max_features:

  Optional maximum number of features to select.

- estimator:

  Base estimator family: `"random_forest"` (default) or `"lasso"`.

- cols:

  Optional character vector of candidate predictor columns.

- random_state:

  Optional integer seed for deterministic fitting.

## Value

A `skfs_model` transform object.

## Details

Model-Based Feature Selection (SelectFromModel)

## References

Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso.
JRSS-B, 58(1):267-288.

Breiman, L. (2001). Random Forests. Machine Learning, 45(1):5-32.

## Examples

``` r
if (FALSE) { # \dontrun{
data(iris)
fs <- daltoolbox::fit(skfs_model("Species", max_features = 2L), iris)
out <- daltoolbox::transform(fs, iris)
} # }
```
