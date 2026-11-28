# VAE parity: direct pydaltoolboxdp classes vs daltoolboxdp adapters.

pkgload::load_all(".", quiet = TRUE)
np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)
data <- matrix(seq(0.1, 0.9, length.out = 48), nrow = 12, byrow = TRUE)

invisible(np$random$seed(101L)); invisible(torch$manual_seed(101L))
r_model <- autoenc_variational_ed(4, 2, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, batch_size = 4L, epochs = 3L)
r_model <- daltoolbox::fit(r_model, data)
invisible(torch$manual_seed(109L))
r_reconstruction <- daltoolbox::transform(r_model, data)

invisible(np$random$seed(101L)); invisible(torch$manual_seed(101L))
py_model <- dp$AutoencVariationalEd(4L, 2L, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, batch_size = 4L, epochs = 3L)
invisible(py_model$fit(data)); invisible(torch$manual_seed(109L))
py_reconstruction <- py_model$transform(data)

invisible(np$random$seed(101L)); invisible(torch$manual_seed(101L))
r_encoder <- autoenc_variational_e(4, 2, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, batch_size = 4L, epochs = 3L)
r_encoder <- daltoolbox::fit(r_encoder, data)
invisible(torch$manual_seed(107L)); r_encoded <- daltoolbox::transform(r_encoder, data)

invisible(np$random$seed(101L)); invisible(torch$manual_seed(101L))
py_encoder <- dp$AutoencVariationalE(4L, 2L, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, batch_size = 4L, epochs = 3L)
invisible(py_encoder$fit(data)); invisible(torch$manual_seed(107L))
py_encoded <- py_encoder$transform(data)

stopifnot(
  isTRUE(all.equal(r_model$train_loss, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reconstruction, py_reconstruction, tolerance = 1e-7)),
  isTRUE(all.equal(r_encoder$train_loss, as.numeric(py_encoder$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_encoded, py_encoded, tolerance = 1e-7))
)
message("variational reticulate parity: exact (tolerance=1e-7)")
