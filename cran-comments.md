## Release summary (daltoolboxdp 1.12.767.1)

This is an urgent bug-fix resubmission shortly after `1.12.767`. The
`Config/reticulate` entry in `DESCRIPTION` of `1.12.767` used
`version = ">=1.10.747"`, which fails `reticulate`'s dependency resolution and
prevents users from loading the companion Python package `pydaltoolboxdp` in
practice. This release only fixes `Config/reticulate` in `DESCRIPTION` to
`list(package = "pydaltoolboxdp", pip = TRUE)` so that the package works as
intended.

## Test environments

- Windows 11 x64 (local), R 4.5.0 (ucrt)

## R CMD check results

- `R CMD check --as-cran`: **0 errors | 0 warnings | 0 notes** (`Status: OK`).
