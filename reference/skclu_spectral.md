# Spectral Clustering

Implements Spectral Clustering using scikit-learn's `SpectralClustering`
delegated to `pydaltoolboxdp::SkcluSpectral` through `reticulate`.

## Usage

``` r
skclu_spectral(
  n_clusters = 3L,
  affinity = c("rbf", "nearest_neighbors"),
  gamma = 1,
  n_neighbors = 10L,
  assign_labels = c("kmeans", "discretize", "cluster_qr"),
  random_state = 42L
)
```

## Arguments

- n_clusters:

  Number of clusters to form (integer \>= 2).

- affinity:

  Affinity matrix construction method: `"rbf"` (default) or
  `"nearest_neighbors"`.

- gamma:

  Kernel coefficient for the RBF affinity.

- n_neighbors:

  Number of neighbors when `affinity = "nearest_neighbors"`.

- assign_labels:

  Label assignment strategy in embedding space: `"kmeans"` (default),
  `"discretize"`, or `"cluster_qr"`.

- random_state:

  Optional integer seed for deterministic execution (default: `42L`).

## Value

A `skclu_spectral` clusterer object.

## Details

Spectral Clustering

## References

Ng, A. Y., Jordan, M. I., & Weiss, Y. (2001). On Spectral Clustering:
Analysis and an Algorithm. NeurIPS 2001, 849-856.

Von Luxburg, U. (2007). A Tutorial on Spectral Clustering. Statistics
and Computing, 17(4):395-416.

## Examples

``` r
if (FALSE) { # \dontrun{
data(iris)
model <- skclu_spectral(n_clusters = 3, gamma = 1.0, random_state = 42L)
model <- daltoolbox::fit(model, iris[, 1:4])
clu <- daltoolbox::cluster(model, iris[, 1:4])
table(clu, iris$Species)
} # }
```
