# Changelog

## daltoolboxdp 1.12.767.1

CRAN release: 2026-12-19

### Bug Fixes

- Fixed `Config/reticulate` in `DESCRIPTION` by replacing the invalid
  `version = ">=1.10.747"` specification with
  `list(package = "pydaltoolboxdp", pip = TRUE)`, restoring automatic
  Python dependency resolution for `pydaltoolboxdp`.

## daltoolboxdp 1.12.767

CRAN release: 2026-12-17

### New Features

- **Analytic PCA Autoencoder
  ([`autoenc_pca_e()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/autoenc_pca_e.md),
  [`autoenc_pca_ed()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/autoenc_pca_ed.md)):**
  added tied linear PCA autoencoders fitted analytically via SVD
  ([`stats::prcomp`](https://rdrr.io/r/stats/prcomp.html)) and
  synchronized with `pydaltoolboxdp::AutoencPcaE` / `AutoencPcaEd`,
  achieving the global minimum of squared reconstruction error without
  iterative epochs.
- Added `testthat` suite (`tests/testthat/test-autoenc-pca.R`),
  `reticulate` parity gate (`develop/parity/pca_reticulate.R`),
  executable examples (`08_autoenc_pca_e`, `18_autoenc_pca_ed`), and
  roxygen2 documentation with scientific references (Baldi & Hornik
  1989; Jolliffe 2002).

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
