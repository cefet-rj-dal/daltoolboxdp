# PCA autoencoder parity: direct pydaltoolboxdp class vs daltoolboxdp adapter.
# Run from the daltoolboxdp repository root with RETICULATE_PYTHON pointing at the
# validated pydaltoolboxdp environment.

pkgload::load_all(".", quiet = TRUE)

dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)

idx <- seq_len(20)
data <- cbind(
  sin(idx * 0.3),
  cos(idx * 0.25),
  sin(idx * 0.3) + 0.5 * cos(idx * 0.5),
  0.4 * idx / 20 - 0.2 * sin(idx * 0.7),
  cos(idx * 0.25) - 0.3 * sin(idx * 0.4)
)

r_enc <- daltoolbox::fit(autoenc_pca_e(5L, 3L), data)
r_scores <- unname(daltoolbox::transform(r_enc, data))

r_ed <- daltoolbox::fit(autoenc_pca_ed(5L, 3L), data)
r_recon <- unname(daltoolbox::transform(r_ed, data))

py_enc <- dp$AutoencPcaE(input_size = 5L, encoding_size = 3L)
invisible(py_enc$fit(data))
py_scores <- py_enc$transform(data)

py_ed <- dp$AutoencPcaEd(input_size = 5L, encoding_size = 3L)
invisible(py_ed$fit(data))
py_recon <- py_ed$transform(data)

stopifnot(
  isTRUE(all.equal(abs(r_scores), abs(py_scores), tolerance = 1e-7)),
  isTRUE(all.equal(r_recon, py_recon, tolerance = 1e-7)),
  isTRUE(all.equal(as.numeric(r_ed$train_loss), as.numeric(py_ed$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(as.numeric(r_enc$explained_variance), as.numeric(py_enc$explained_variance_), tolerance = 1e-7)),
  isTRUE(all.equal(as.numeric(r_enc$explained_variance_ratio), as.numeric(py_enc$explained_variance_ratio_), tolerance = 1e-7))
)

ref_path <- file.path("..", "pydaltoolboxdp", "develop", "parity", "pca_ref.json")
if (dir.exists(dirname(ref_path))) {
  ref <- list(
    input_size = 5L,
    encoding_size = 3L,
    data = unname(data),
    abs_scores = abs(r_scores),
    reconstruction = r_recon,
    train_loss = as.numeric(r_ed$train_loss),
    explained_variance = as.numeric(r_enc$explained_variance),
    explained_variance_ratio = as.numeric(r_enc$explained_variance_ratio)
  )
  jsonlite::write_json(ref, ref_path, auto_unbox = TRUE, digits = 12, pretty = TRUE)
}

message("PCA reticulate parity: exact (tolerance=1e-7)")
