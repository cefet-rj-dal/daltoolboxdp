# daltoolboxdp 1.11.747

## New Features

Added five thin S3 `reticulate` adapters delegating to `pydaltoolboxdp` (`1.11.757`), with no embedded Python backend:

- **Spectral Clustering (`skclu_spectral()`):** graph Laplacian spectral clustering delegating to `pydaltoolboxdp::SkcluSpectral` (`sklearn.cluster.SpectralClustering`).
- **KNN Imputation (`skimp_knn()`):** NaN-aware k-nearest neighbors numeric imputation delegating to `pydaltoolboxdp::SkimpKnn` (`sklearn.impute.KNNImputer`).
- **Feature Selection (`skfs_kbest()`, `skfs_rfe()`, `skfs_model()`):**
  - `skfs_kbest()`: univariate statistical feature selection (`SelectKBest`).
  - `skfs_rfe()`: recursive feature elimination (`RFE`).
  - `skfs_model()`: model-based feature selection (`SelectFromModel`, Random Forest or L1 Lasso/Logistic Regression).

## Tests & Documentation

- Added `testthat` suites (`tests/testthat/test-clustering.R`, `tests/testthat/test-preprocessing.R`) and verified exact `reticulate` parity (`<= 1e-7`) against `pydaltoolboxdp`.
- Added executable examples (`notebooks/` → `examples/`) and roxygen2 documentation (`.Rd`) with full scientific references for all five adapters.
