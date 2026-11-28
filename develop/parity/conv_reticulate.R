# Conv1D parity: direct pydaltoolboxdp class vs daltoolboxdp adapter.
# Run from the daltoolboxdp repository root with RETICULATE_PYTHON pointing at the
# validated pydaltoolboxdp environment.

pkgload::load_all(".", quiet = TRUE)

np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)

data <- matrix(seq(0.05, 0.95, length.out = 48), nrow = 12, byrow = TRUE)

invisible(np$random$seed(41L))
invisible(torch$manual_seed(41L))
r_model <- autoenc_conv_ed(
  input_size = 4,
  encoding_size = 2,
  hidden_channels = 3L,
  bottleneck_channels = 4L,
  kernel_size = 3L,
  batch_size = 4L,
  epochs = 4L
)
r_model <- daltoolbox::fit(r_model, data)
r_reconstruction <- daltoolbox::transform(r_model, data)

invisible(np$random$seed(41L))
invisible(torch$manual_seed(41L))
py_model <- dp$AutoencConvEd(
  input_size = 4L,
  encoding_size = 2L,
  hidden_channels = 3L,
  bottleneck_channels = 4L,
  kernel_size = 3L,
  batch_size = 4L,
  epochs = 4L
)
invisible(py_model$fit(data))
py_reconstruction <- py_model$transform(data)

invisible(np$random$seed(43L))
invisible(torch$manual_seed(43L))
r_encoder <- autoenc_conv_e(
  input_size = 4,
  encoding_size = 2,
  hidden_channels = 3L,
  bottleneck_channels = 4L,
  kernel_size = 3L,
  batch_size = 4L,
  epochs = 4L
)
r_encoder <- daltoolbox::fit(r_encoder, data)
r_encoded <- daltoolbox::transform(r_encoder, data)

invisible(np$random$seed(43L))
invisible(torch$manual_seed(43L))
py_encoder <- dp$AutoencConvE(
  input_size = 4L,
  encoding_size = 2L,
  hidden_channels = 3L,
  bottleneck_channels = 4L,
  kernel_size = 3L,
  batch_size = 4L,
  epochs = 4L
)
invisible(py_encoder$fit(data))
py_encoded <- py_encoder$transform(data)

stopifnot(
  isTRUE(all.equal(r_model$train_loss, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reconstruction, py_reconstruction, tolerance = 1e-7)),
  isTRUE(all.equal(r_encoder$train_loss, as.numeric(py_encoder$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_encoded, py_encoded, tolerance = 1e-7))
)

message("convolutional reticulate parity: exact (tolerance=1e-7)")
