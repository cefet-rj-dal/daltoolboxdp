# LSTM parity: direct pydaltoolboxdp classes vs daltoolboxdp adapters.

pkgload::load_all(".", quiet = TRUE)

np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)

data <- matrix(seq(-0.8, 0.8, length.out = 72), nrow = 12, byrow = TRUE)

invisible(np$random$seed(53L))
invisible(torch$manual_seed(53L))
r_model <- autoenc_lstm_ed(
  input_size = 6,
  encoding_size = 2,
  lstm_hidden_size = 4L,
  sequence_length = 3L,
  batch_size = 4L,
  epochs = 3L
)
r_model <- daltoolbox::fit(r_model, data)
r_reconstruction <- daltoolbox::transform(r_model, data)

invisible(np$random$seed(53L))
invisible(torch$manual_seed(53L))
py_model <- dp$AutoencLstmEd(
  input_size = 6L,
  encoding_size = 2L,
  lstm_hidden_size = 4L,
  sequence_length = 3L,
  batch_size = 4L,
  epochs = 3L
)
invisible(py_model$fit(data))
py_reconstruction <- py_model$transform(data)

invisible(np$random$seed(59L))
invisible(torch$manual_seed(59L))
r_encoder <- autoenc_lstm_e(
  input_size = 6,
  encoding_size = 2,
  lstm_hidden_size = 4L,
  sequence_length = 3L,
  batch_size = 4L,
  epochs = 3L
)
r_encoder <- daltoolbox::fit(r_encoder, data)
r_encoded <- daltoolbox::transform(r_encoder, data)

invisible(np$random$seed(59L))
invisible(torch$manual_seed(59L))
py_encoder <- dp$AutoencLstmE(
  input_size = 6L,
  encoding_size = 2L,
  lstm_hidden_size = 4L,
  sequence_length = 3L,
  batch_size = 4L,
  epochs = 3L
)
invisible(py_encoder$fit(data))
py_encoded <- py_encoder$transform(data)

stopifnot(
  isTRUE(all.equal(r_model$train_loss, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reconstruction, py_reconstruction, tolerance = 1e-7)),
  isTRUE(all.equal(r_encoder$train_loss, as.numeric(py_encoder$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_encoded, py_encoded, tolerance = 1e-7))
)

message("LSTM reticulate parity: exact (tolerance=1e-7)")
