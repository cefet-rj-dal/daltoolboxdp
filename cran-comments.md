## Release summary (daltoolboxdp 1.11.757)

This is a minor feature release adding five thin S3 `reticulate` adapters backed by `pydaltoolboxdp 1.11.757`:

- `skclu_spectral()`: spectral clustering (`pydaltoolboxdp::SkcluSpectral`).
- `skimp_knn()`: k-nearest neighbors numeric imputation (`pydaltoolboxdp::SkimpKnn`).
- `skfs_kbest()`: univariate statistical feature selection (`pydaltoolboxdp::SkfsKbest`).
- `skfs_rfe()`: recursive feature elimination (`pydaltoolboxdp::SkfsRfe`).
- `skfs_model()`: model-based feature selection (`pydaltoolboxdp::SkfsModel`).

## Test environments

- Windows 11 x64 (local), R 4.5.0 (ucrt)

## R CMD check results

- `R CMD check --as-cran`: **0 errors | 0 warnings | 0 notes** (`Status: OK`; `.ruff_cache` removed and added to `.Rbuildignore`).
