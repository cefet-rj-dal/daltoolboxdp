# Denoising parity: direct pydaltoolboxdp class vs daltoolboxdp adapter.
# Run from the daltoolboxdp repository root with RETICULATE_PYTHON pointing at the
# validated pydaltoolboxdp environment.

pkgload::load_all(".", quiet = TRUE)

np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)

data <- matrix(seq(-1.5, 1.5, length.out = 48), nrow = 12, byrow = TRUE)

invisible(np$random$seed(31L))
invisible(torch$manual_seed(31L))
r_model <- autoenc_denoise_ed(
  input_size = 4,
  encoding_size = 2,
  encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L,
  noise_factor = 0.2,
  batch_size = 4L,
  epochs = 3L
)
r_model <- daltoolbox::fit(r_model, data)
r_reconstruction <- daltoolbox::transform(r_model, data)

invisible(np$random$seed(31L))
invisible(torch$manual_seed(31L))
py_model <- dp$AutoencDenoiseEd(
  input_size = 4L,
  encoding_size = 2L,
  encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L,
  noise_factor = 0.2,
  batch_size = 4L,
  epochs = 3L
)
invisible(py_model$fit(data))
py_reconstruction <- py_model$transform(data)

stopifnot(
  isTRUE(all.equal(r_model$train_loss, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reconstruction, py_reconstruction, tolerance = 1e-7))
)

message("denoising reticulate parity: exact (tolerance=1e-7)")
