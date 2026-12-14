# K-Nearest Neighbors Imputation

Imputes missing numeric values using scikit-learn's `KNNImputer`
delegated to `pydaltoolboxdp::SkimpKnn` through `reticulate`.

## Usage

``` r
skimp_knn(n_neighbors = 5L, weights = c("uniform", "distance"), cols = NULL)
```

## Arguments

- n_neighbors:

  Number of neighboring samples to use for imputation (integer \>= 1).

- weights:

  Weight function: `"uniform"` (default) or `"distance"`.

- cols:

  Optional character vector of numeric columns to impute (default: all
  numeric columns).

## Value

A `skimp_knn` transform object.

## Details

KNN Imputation

## References

Troyanskaya, O., et al. (2001). Missing value estimation methods for DNA
microarrays. Bioinformatics, 17(6):520-525.

## Examples

``` r
if (FALSE) { # \dontrun{
data(iris)
iris_na <- iris
iris_na$Sepal.Length[c(2, 11, 26)] <- NA
imp <- daltoolbox::fit(skimp_knn(n_neighbors = 5L), iris_na)
out <- daltoolbox::transform(imp, iris_na)
} # }
```
