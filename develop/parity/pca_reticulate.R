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

# 1. Exact float64 parity (<= 1e-10)
r_enc64 <- daltoolbox::fit(autoenc_pca_e(5L, 3L, dtype = "float64", device = "cpu"), data)
r_scores64 <- unname(daltoolbox::transform(r_enc64, data))

r_ed64 <- daltoolbox::fit(autoenc_pca_ed(5L, 3L, dtype = "float64", device = "cpu"), data)
r_recon64 <- unname(daltoolbox::transform(r_ed64, data))

py_enc64 <- dp$AutoencPcaE(input_size = 5L, encoding_size = 3L, dtype = "float64", device = "cpu")
invisible(py_enc64$fit(data))
py_scores64 <- py_enc64$transform(data)

py_ed64 <- dp$AutoencPcaEd(input_size = 5L, encoding_size = 3L, dtype = "float64", device = "cpu")
invisible(py_ed64$fit(data))
py_recon64 <- py_ed64$transform(data)

stopifnot(
  isTRUE(all.equal(abs(r_scores64), abs(py_scores64), tolerance = 1e-10, scale = 1)),
  isTRUE(all.equal(r_recon64, py_recon64, tolerance = 1e-10, scale = 1)),
  isTRUE(all.equal(as.numeric(r_ed64$train_loss), as.numeric(py_ed64$train_loss_), tolerance = 1e-10, scale = 1)),
  isTRUE(all.equal(as.numeric(r_enc64$explained_variance), as.numeric(py_enc64$explained_variance_), tolerance = 1e-10, scale = 1)),
  isTRUE(all.equal(as.numeric(r_enc64$explained_variance_ratio), as.numeric(py_enc64$explained_variance_ratio_), tolerance = 1e-10, scale = 1))
)

# 2. Default float32 PyTorch forward parity (<= 1e-6 absolute)
r_enc32 <- daltoolbox::fit(autoenc_pca_e(5L, 3L, dtype = "float32", device = "cpu"), data)
r_scores32 <- unname(daltoolbox::transform(r_enc32, data))

r_ed32 <- daltoolbox::fit(autoenc_pca_ed(5L, 3L, dtype = "float32", device = "cpu"), data)
r_recon32 <- unname(daltoolbox::transform(r_ed32, data))

py_enc32 <- dp$AutoencPcaE(input_size = 5L, encoding_size = 3L, dtype = "float32", device = "cpu")
invisible(py_enc32$fit(data))
py_scores32 <- py_enc32$transform(data)

py_ed32 <- dp$AutoencPcaEd(input_size = 5L, encoding_size = 3L, dtype = "float32", device = "cpu")
invisible(py_ed32$fit(data))
py_recon32 <- py_ed32$transform(data)

stopifnot(
  isTRUE(all.equal(abs(r_scores32), abs(py_scores32), tolerance = 1e-6, scale = 1)),
  isTRUE(all.equal(r_recon32, py_recon32, tolerance = 1e-6, scale = 1)),
  isTRUE(all.equal(as.numeric(r_ed32$train_loss), as.numeric(py_ed32$train_loss_), tolerance = 1e-6, scale = 1))
)

ref_path <- file.path("..", "pydaltoolboxdp", "develop", "parity", "pca_ref.json")
if (dir.exists(dirname(ref_path))) {
  ref <- list(
    input_size = 5L,
    encoding_size = 3L,
    data = unname(data),
    abs_scores = abs(r_scores64),
    reconstruction = r_recon64,
    train_loss = as.numeric(r_ed64$train_loss),
    explained_variance = as.numeric(r_enc64$explained_variance),
    explained_variance_ratio = as.numeric(r_enc64$explained_variance_ratio)
  )
  jsonlite::write_json(ref, ref_path, auto_unbox = TRUE, digits = 12, pretty = TRUE)
}

message("PCA reticulate parity: exact (float64 <= 1e-10, float32 <= 1e-6)")
