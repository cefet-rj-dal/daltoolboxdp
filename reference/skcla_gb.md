# Gradient Boosting Classifier

Implements a classifier using the Gradient Boosting algorithm. Wraps
scikit-learn's `GradientBoostingClassifier` through `reticulate`.

## Usage

``` r
skcla_gb(
  attribute,
  slevels,
  n_estimators = 100,
  learning_rate = 0.1,
  max_depth = 3,
  subsample = 1,
  min_samples_split = 2,
  min_samples_leaf = 1,
  loss = c("log_loss", "exponential"),
  incremental = TRUE
)
```

## Arguments

- attribute:

  Target attribute name for model building.

- slevels:

  Possible values for the target classification.

- n_estimators:

  Number of boosting stages to perform.

- learning_rate:

  Learning rate that shrinks the contribution of each tree.

- max_depth:

  Maximum depth of the individual regression estimators.

- subsample:

  Fraction of samples used to fit each stage.

- min_samples_split:

  Minimum number of samples required to split an internal node.

- min_samples_leaf:

  Minimum number of samples required to be at a leaf node.

- loss:

  Loss function to be optimized. One of `"log_loss"` or `"exponential"`.

- incremental:

  Logical. Whether repeated calls to
  [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html) append
  `n_estimators` boosting stages via `warm_start = TRUE` (`TRUE`,
  default) or retrain from scratch (`FALSE`).

## Value

A `skcla_gb` classifier object.

## Details

Tree Boosting

## References

Friedman, J. H. (2001). Greedy Function Approximation: A Gradient
Boosting Machine. Annals of Statistics, 29(5):1189-1232.

## Examples

``` r
if (FALSE) { # \dontrun{
data(iris)
clf <- skcla_gb(
  attribute = "Species",
  slevels = levels(iris$Species),
  n_estimators = 150,
  learning_rate = 0.05
)
clf <- daltoolbox::fit(clf, iris)
pred <- predict(clf, iris)
table(pred, iris$Species)
} # }
```
