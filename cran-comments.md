## Release summary (daltoolboxdp 1.12.767)

This is a minor feature release aligned with `pydaltoolboxdp 1.12.767` adding analytic PCA autoencoders and five thin S3 `reticulate` adapters:

- `autoenc_pca_e()` and `autoenc_pca_ed()`: analytically fitted tied linear PCA autoencoders (`pydaltoolboxdp::AutoencPcaE` / `AutoencPcaEd`).
- `skclu_spectral()`: spectral clustering (`pydaltoolboxdp::SkcluSpectral`).
- `skimp_knn()`: k-nearest neighbors numeric imputation (`pydaltoolboxdp::SkimpKnn`).
- `skfs_kbest()`: univariate statistical feature selection (`pydaltoolboxdp::SkfsKbest`).
- `skfs_rfe()`: recursive feature elimination (`pydaltoolboxdp::SkfsRfe`).
- `skfs_model()`: model-based feature selection (`pydaltoolboxdp::SkfsModel`).

## Test environments

- Windows 11 x64 (local), R 4.5.0 (ucrt)

## R CMD check results

- `R CMD check --as-cran`: **0 errors | 0 warnings | 0 notes** (`Status: OK`; `.ruff_cache` removed and added to `.Rbuildignore`).
