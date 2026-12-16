# Changelog

## daltoolboxdp 1.11.757

### New Features

Added five thin S3 `reticulate` adapters delegating to `pydaltoolboxdp`
(`1.11.757`), with no embedded Python backend:

- **Spectral Clustering
  ([`skclu_spectral()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skclu_spectral.md)):**
  graph Laplacian spectral clustering delegating to
  `pydaltoolboxdp::SkcluSpectral`
  (`sklearn.cluster.SpectralClustering`).
- **KNN Imputation
  ([`skimp_knn()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skimp_knn.md)):**
  NaN-aware k-nearest neighbors numeric imputation delegating to
  `pydaltoolboxdp::SkimpKnn` (`sklearn.impute.KNNImputer`).
- **Feature Selection
  ([`skfs_kbest()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skfs_kbest.md),
  [`skfs_rfe()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skfs_rfe.md),
  [`skfs_model()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skfs_model.md)):**
  - [`skfs_kbest()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skfs_kbest.md):
    univariate statistical feature selection (`SelectKBest`).
  - [`skfs_rfe()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skfs_rfe.md):
    recursive feature elimination (`RFE`).
  - [`skfs_model()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/skfs_model.md):
    model-based feature selection (`SelectFromModel`, Random Forest or
    L1 Lasso/Logistic Regression).

### Tests & Documentation

- Added `testthat` suites (`tests/testthat/test-clustering.R`,
  `tests/testthat/test-preprocessing.R`) and verified exact `reticulate`
  parity (`<= 1e-7`) against `pydaltoolboxdp`.
- Added executable examples (`notebooks/` → `examples/`) and roxygen2
  documentation (`.Rd`) with full scientific references for all five
  adapters.
