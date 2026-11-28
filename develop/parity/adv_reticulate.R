# AAE parity: direct pydaltoolboxdp classes vs daltoolboxdp adapters.

pkgload::load_all(".", quiet = TRUE)
np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)
data <- matrix(seq(0.1, 0.9, length.out = 48), nrow = 12, byrow = TRUE)

invisible(np$random$seed(113L)); invisible(torch$manual_seed(113L))
r_model <- autoenc_adv_ed(4, 2, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, discriminator_hidden_sizes = 5L,
  dropout = 0.1, latent_prior_scale = 1.5, batch_size = 4L, epochs = 2L)
r_model <- daltoolbox::fit(r_model, data)
r_reconstruction <- daltoolbox::transform(r_model, data)

invisible(np$random$seed(113L)); invisible(torch$manual_seed(113L))
py_model <- dp$AutoencAdvEd(4L, 2L, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, discriminator_hidden_sizes = 5L,
  dropout = 0.1, latent_prior_scale = 1.5, batch_size = 4L, epochs = 2L)
invisible(py_model$fit(data)); py_reconstruction <- py_model$transform(data)

invisible(np$random$seed(113L)); invisible(torch$manual_seed(113L))
r_encoder <- autoenc_adv_e(4, 2, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, discriminator_hidden_sizes = 5L,
  dropout = 0.1, latent_prior_scale = 1.5, batch_size = 4L, epochs = 2L)
r_encoder <- daltoolbox::fit(r_encoder, data)
r_encoded <- daltoolbox::transform(r_encoder, data)

invisible(np$random$seed(113L)); invisible(torch$manual_seed(113L))
py_encoder <- dp$AutoencAdvE(4L, 2L, encoder_hidden_sizes = 5L,
  decoder_hidden_sizes = 5L, discriminator_hidden_sizes = 5L,
  dropout = 0.1, latent_prior_scale = 1.5, batch_size = 4L, epochs = 2L)
invisible(py_encoder$fit(data)); py_encoded <- py_encoder$transform(data)

stopifnot(
  isTRUE(all.equal(r_model$train_loss, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reconstruction, py_reconstruction, tolerance = 1e-7)),
  isTRUE(all.equal(r_encoder$train_loss, as.numeric(py_encoder$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_encoded, py_encoded, tolerance = 1e-7))
)
message("adversarial reticulate parity: exact (tolerance=1e-7)")
