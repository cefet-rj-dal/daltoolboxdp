## Spectral Clustering - Overview

Spectral clustering builds an affinity graph among observations, computes the leading eigenvectors of its normalized Laplacian, and partitions the low-dimensional spectral embedding into `n_clusters` groups.

This example uses Spectral Clustering (`pydaltoolboxdp::SkcluSpectral` via `reticulate`) on the Iris dataset.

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
x <- iris[, 1:4]
ref <- iris$Species

model <- skclu_spectral(n_clusters = 3L, affinity = "rbf", gamma = 1.0, random_state = 42L)
set_example_seed()
model <- daltoolbox::fit(model, x)
clu <- daltoolbox::cluster(model, x)
table(clu, ref)
```

```
##    ref
## clu setosa versicolor virginica
##   1      0          0        35
##   2     50          0         0
##   3      0         50        15
```

``` r
eval <- daltoolbox::evaluate(model, clu, ref)
print(eval$metrics)
```

```
##                metric        value     goal     type
## 1                wcss 3808.4968989 minimize internal
## 2             entropy    0.3377183 minimize external
## 3              purity    0.9000000 maximize external
## 4 adjusted_rand_index    0.7455039 maximize external
```

References
- Ng, A. Y., Jordan, M. I., and Weiss, Y. (2001). On Spectral Clustering: Analysis and an Algorithm. NeurIPS 2001, 849–856.
- Von Luxburg, U. (2007). A Tutorial on Spectral Clustering. Statistics and Computing, 17(4), 395–416.
