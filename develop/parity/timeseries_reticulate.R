# Time-series parity: direct pydaltoolboxdp classes vs daltoolboxdp adapters.

pkgload::load_all(".", quiet = TRUE)

np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)

x <- data.frame(
  t4 = c(-1.0, -0.7, -0.4, -0.1, 0.2, 0.5, 0.8, 1.1),
  t3 = c(-0.7, -0.4, -0.1, 0.2, 0.5, 0.8, 1.1, 1.4),
  t2 = c(-0.4, -0.1, 0.2, 0.5, 0.8, 1.1, 1.4, 1.7),
  t1 = c(-0.1, 0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0)
)
y <- c(0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3)

check_model <- function(r_model, py_model, seed) {
  invisible(np$random$seed(as.integer(seed)))
  invisible(torch$manual_seed(as.integer(seed)))
  r_model <- daltoolbox::fit(r_model, x, y)
  r_one <- predict(r_model, x)
  r_multi <- predict(r_model, x[1, , drop = FALSE], steps_ahead = 3L)

  invisible(np$random$seed(as.integer(seed)))
  invisible(torch$manual_seed(as.integer(seed)))
  invisible(py_model$fit(x, y))
  py_one <- py_model$predict(x)
  py_multi <- py_model$predict(x[1, , drop = FALSE], steps_ahead = 3L)

  stopifnot(
    isTRUE(all.equal(r_model$train_loss_hist, as.numeric(py_model$train_loss_), tolerance = 1e-7)),
    isTRUE(all.equal(r_one, as.numeric(py_one), tolerance = 1e-7)),
    isTRUE(all.equal(r_multi, as.numeric(py_multi), tolerance = 1e-7))
  )
}

check_model(
  torch_ts_mlp(tspredit::ts_norm_none(), input_size = 4L, hidden_sizes = 4L, dropout = 0,
               epochs = 3L, lr = 0.01, batch_size = 2L),
  dp$TorchTsMlp(input_size = 4L, hidden_sizes = 4L, dropout = 0,
                epochs = 3L, lr = 0.01, batch_size = 2L),
  211L
)
check_model(
  ts_conv1d(tspredit::ts_norm_none(), input_size = 4L, conv_channels = 3L, kernel_sizes = 2L,
            strides = 1L, dense_hidden_sizes = 4L, epochs = 3L,
            lr = 0.01, batch_size = 2L),
  dp$TsConv1D(input_size = 4L, conv_channels = 3L, kernel_sizes = 2L,
              strides = 1L, dense_hidden_sizes = 4L, epochs = 3L,
              lr = 0.01, batch_size = 2L),
  223L
)
check_model(
  ts_lstm(tspredit::ts_norm_none(), input_size = 4L, hidden_size = 3L, sequence_length = 4L,
          epochs = 3L, lr = 0.01, batch_size = 2L),
  dp$TsLstm(input_size = 4L, hidden_size = 3L, sequence_length = 4L,
            epochs = 3L, lr = 0.01, batch_size = 2L),
  227L
)
check_model(
  ts_gru(tspredit::ts_norm_none(), input_size = 4L, hidden_size = 3L, sequence_length = 4L,
         epochs = 3L, lr = 0.01, batch_size = 2L),
  dp$TsGru(input_size = 4L, hidden_size = 3L, sequence_length = 4L,
           epochs = 3L, lr = 0.01, batch_size = 2L),
  229L
)
check_model(
  ts_tcn(tspredit::ts_norm_none(), input_size = 4L, num_channels = c(4L, 4L), kernel_size = 2L,
         epochs = 3L, lr = 0.01, batch_size = 2L),
  dp$TsTcn(input_size = 4L, num_channels = c(4L, 4L), kernel_size = 2L,
           epochs = 3L, lr = 0.01, batch_size = 2L),
  233L
)
check_model(
  ts_nbeats(tspredit::ts_norm_none(), input_size = 4L, stack_types = c("trend", "seasonality"),
            num_blocks = 2L, num_layers = 2L, hidden_size = 8L,
            epochs = 3L, lr = 0.01, batch_size = 2L),
  dp$TsNbeats(input_size = 4L, stack_types = list("trend", "seasonality"),
              num_blocks = 2L, num_layers = 2L, hidden_size = 8L,
              epochs = 3L, lr = 0.01, batch_size = 2L),
  239L
)
check_model(
  ts_patchtst(tspredit::ts_norm_none(), input_size = 4L, patch_len = 2L, stride = 1L,
              d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L,
              epochs = 3L, lr = 0.01, batch_size = 2L),
  dp$TsPatchTst(input_size = 4L, patch_len = 2L, stride = 1L,
                d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L,
                epochs = 3L, lr = 0.01, batch_size = 2L),
  241L
)

message("time-series reticulate parity: exact (tolerance=1e-7)")
