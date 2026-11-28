# Stacked parity: direct pydaltoolboxdp classes vs daltoolboxdp adapters.

pkgload::load_all(".", quiet = TRUE)
np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)
data <- matrix(seq(-1, 1, length.out = 48), nrow = 12, byrow = TRUE)

invisible(np$random$seed(73L)); invisible(torch$manual_seed(73L))
r_model <- autoenc_stacked_ed(4, 2, encoding_sizes = c(3L, 2L),
  encoder_hidden_sizes = 5L, decoder_hidden_sizes = 5L,
  batch_size = 4L, epochs = 2L)
r_model <- daltoolbox::fit(r_model, data)
r_reconstruction <- daltoolbox::transform(r_model, data)

invisible(np$random$seed(73L)); invisible(torch$manual_seed(73L))
py_model <- dp$AutoencStackedEd(4L, 2L, encoding_sizes = c(3L, 2L),
  encoder_hidden_sizes = 5L, decoder_hidden_sizes = 5L,
  batch_size = 4L, epochs = 2L)
invisible(py_model$fit(data)); py_reconstruction <- py_model$transform(data)

invisible(np$random$seed(79L)); invisible(torch$manual_seed(79L))
r_encoder <- autoenc_stacked_e(4, 2, encoding_sizes = c(3L, 2L),
  encoder_hidden_sizes = 5L, decoder_hidden_sizes = 5L,
  batch_size = 4L, epochs = 2L)
r_encoder <- daltoolbox::fit(r_encoder, data)
r_encoded <- daltoolbox::transform(r_encoder, data)

invisible(np$random$seed(79L)); invisible(torch$manual_seed(79L))
py_encoder <- dp$AutoencStackedE(4L, 2L, encoding_sizes = c(3L, 2L),
  encoder_hidden_sizes = 5L, decoder_hidden_sizes = 5L,
  batch_size = 4L, epochs = 2L)
invisible(py_encoder$fit(data)); py_encoded <- py_encoder$transform(data)

stopifnot(
  isTRUE(all.equal(r_model$train_loss, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reconstruction, py_reconstruction, tolerance = 1e-7)),
  isTRUE(all.equal(r_encoder$train_loss, as.numeric(py_encoder$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_encoded, py_encoded, tolerance = 1e-7))
)
message("stacked reticulate parity: exact (tolerance=1e-7)")
