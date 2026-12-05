test_that("autoenc_ed supports incremental = TRUE (default) and incremental = FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  set.seed(42)
  X <- matrix(runif(120, 0.1, 0.9), nrow = 20, ncol = 6)

  ae_inc <- autoenc_ed(6L, 2L, encoder_hidden_sizes = 8L, epochs = 2L, batch_size = 8L)
  expect_true(isTRUE(ae_inc$incremental))
  ae_inc <- daltoolbox::fit(ae_inc, X)
  py_id_1 <- reticulate::py_id(ae_inc$model$model)
  ae_inc <- daltoolbox::fit(ae_inc, X)
  py_id_2 <- reticulate::py_id(ae_inc$model$model)
  expect_identical(py_id_1, py_id_2)

  ae_reset <- autoenc_ed(
    6L, 2L, encoder_hidden_sizes = 8L, epochs = 2L, batch_size = 8L, incremental = FALSE
  )
  expect_false(isTRUE(ae_reset$incremental))
  ae_reset <- daltoolbox::fit(ae_reset, X)
  py_id_r1 <- reticulate::py_id(ae_reset$model$model)
  ae_reset <- daltoolbox::fit(ae_reset, X)
  py_id_r2 <- reticulate::py_id(ae_reset$model$model)
  expect_false(identical(py_id_r1, py_id_r2))
})

test_that("torch_cla_mlp and torch_reg_mlp support incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  iris_df <- datasets::iris
  slevels <- levels(iris_df$Species)

  cla_inc <- torch_cla_mlp(
    attribute = "Species", slevels = slevels, input_size = 4L,
    hidden_sizes = 8L, dropout = 0, epochs = 2L, batch_size = 16L
  )
  expect_true(isTRUE(cla_inc$incremental))
  cla_inc <- daltoolbox::fit(cla_inc, iris_df)
  id1 <- reticulate::py_id(cla_inc$model$model)
  cla_inc <- daltoolbox::fit(cla_inc, iris_df)
  expect_identical(id1, reticulate::py_id(cla_inc$model$model))

  cla_reset <- torch_cla_mlp(
    attribute = "Species", slevels = slevels, input_size = 4L,
    hidden_sizes = 8L, dropout = 0, epochs = 2L, batch_size = 16L, incremental = FALSE
  )
  cla_reset <- daltoolbox::fit(cla_reset, iris_df)
  rid1 <- reticulate::py_id(cla_reset$model$model)
  cla_reset <- daltoolbox::fit(cla_reset, iris_df)
  expect_false(identical(rid1, reticulate::py_id(cla_reset$model$model)))

  reg_df <- data.frame(x1 = rnorm(40), x2 = rnorm(40))
  reg_df$y <- 2 * reg_df$x1 - reg_df$x2
  reg_inc <- torch_reg_mlp(
    attribute = "y", hidden_sizes = 8L, dropout = 0, epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(reg_inc$incremental))
  reg_inc <- daltoolbox::fit(reg_inc, reg_df)
  reg_id1 <- reticulate::py_id(reg_inc$model$model)
  reg_inc <- daltoolbox::fit(reg_inc, reg_df)
  expect_identical(reg_id1, reticulate::py_id(reg_inc$model$model))

  reg_reset <- torch_reg_mlp(
    attribute = "y", hidden_sizes = 8L, dropout = 0, epochs = 2L, batch_size = 8L,
    incremental = FALSE
  )
  reg_reset <- daltoolbox::fit(reg_reset, reg_df)
  reg_rid1 <- reticulate::py_id(reg_reset$model$model)
  reg_reset <- daltoolbox::fit(reg_reset, reg_df)
  expect_false(identical(reg_rid1, reticulate::py_id(reg_reset$model$model)))
})

test_that("skcla_gb supports incremental boosting via warm_start", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  iris_df <- datasets::iris
  slevels <- levels(iris_df$Species)
  iris_enc <- iris_df
  iris_enc$species_encoded <- as.integer(as.factor(iris_enc$Species))
  iris_enc <- iris_enc[, !names(iris_enc) %in% "Species"]

  gb_inc <- skcla_gb("species_encoded", slevels, n_estimators = 10L)
  expect_true(isTRUE(gb_inc$incremental))
  gb_inc <- daltoolbox::fit(gb_inc, iris_enc)
  expect_equal(nrow(gb_inc$model$model$estimators_), 10L)
  gb_inc <- daltoolbox::fit(gb_inc, iris_enc)
  expect_equal(nrow(gb_inc$model$model$estimators_), 20L)

  gb_reset <- skcla_gb("species_encoded", slevels, n_estimators = 10L, incremental = FALSE)
  gb_reset <- daltoolbox::fit(gb_reset, iris_enc)
  expect_equal(nrow(gb_reset$model$model$estimators_), 10L)
  gb_reset <- daltoolbox::fit(gb_reset, iris_enc)
  expect_equal(nrow(gb_reset$model$model$estimators_), 10L)
})

test_that("ts_lstm supports incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  y <- sin(seq(0, 4 * pi, length.out = 30))
  ts_mat <- tspredit::ts_data(y, 5)
  io <- tspredit::ts_projection(ts_mat)

  lstm_inc <- ts_lstm(
    tspredit::ts_norm_gminmax(), input_size = 4L, hidden_size = 4L,
    epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(lstm_inc$incremental))
  lstm_inc <- daltoolbox::fit(lstm_inc, x = io$input, y = io$output)
  id1 <- reticulate::py_id(lstm_inc$model$network)
  lstm_inc <- daltoolbox::fit(lstm_inc, x = io$input, y = io$output)
  expect_identical(id1, reticulate::py_id(lstm_inc$model$network))

  lstm_reset <- ts_lstm(
    tspredit::ts_norm_gminmax(), input_size = 4L, hidden_size = 4L,
    epochs = 2L, batch_size = 8L, incremental = FALSE
  )
  lstm_reset <- daltoolbox::fit(lstm_reset, x = io$input, y = io$output)
  rid1 <- reticulate::py_id(lstm_reset$model$network)
  lstm_reset <- daltoolbox::fit(lstm_reset, x = io$input, y = io$output)
  expect_false(identical(rid1, reticulate::py_id(lstm_reset$model$network)))
})

test_that("ts_gru supports incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  y <- sin(seq(0, 4 * pi, length.out = 30))
  ts_mat <- tspredit::ts_data(y, 5)
  io <- tspredit::ts_projection(ts_mat)

  gru_inc <- ts_gru(
    tspredit::ts_norm_gminmax(), input_size = 4L, hidden_size = 4L,
    epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(gru_inc$incremental))
  gru_inc <- daltoolbox::fit(gru_inc, x = io$input, y = io$output)
  id1 <- reticulate::py_id(gru_inc$model$network)
  gru_inc <- daltoolbox::fit(gru_inc, x = io$input, y = io$output)
  expect_identical(id1, reticulate::py_id(gru_inc$model$network))

  gru_reset <- ts_gru(
    tspredit::ts_norm_gminmax(), input_size = 4L, hidden_size = 4L,
    epochs = 2L, batch_size = 8L, incremental = FALSE
  )
  gru_reset <- daltoolbox::fit(gru_reset, x = io$input, y = io$output)
  rid1 <- reticulate::py_id(gru_reset$model$network)
  gru_reset <- daltoolbox::fit(gru_reset, x = io$input, y = io$output)
  expect_false(identical(rid1, reticulate::py_id(gru_reset$model$network)))
})

test_that("ts_tcn supports incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  y <- sin(seq(0, 4 * pi, length.out = 30))
  ts_mat <- tspredit::ts_data(y, 5)
  io <- tspredit::ts_projection(ts_mat)

  tcn_inc <- ts_tcn(
    tspredit::ts_norm_gminmax(), input_size = 4L, num_channels = c(4L, 4L),
    kernel_size = 2L, epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(tcn_inc$incremental))
  tcn_inc <- daltoolbox::fit(tcn_inc, x = io$input, y = io$output)
  id1 <- reticulate::py_id(tcn_inc$model$network)
  tcn_inc <- daltoolbox::fit(tcn_inc, x = io$input, y = io$output)
  expect_identical(id1, reticulate::py_id(tcn_inc$model$network))

  tcn_reset <- ts_tcn(
    tspredit::ts_norm_gminmax(), input_size = 4L, num_channels = c(4L, 4L),
    kernel_size = 2L, epochs = 2L, batch_size = 8L, incremental = FALSE
  )
  tcn_reset <- daltoolbox::fit(tcn_reset, x = io$input, y = io$output)
  rid1 <- reticulate::py_id(tcn_reset$model$network)
  tcn_reset <- daltoolbox::fit(tcn_reset, x = io$input, y = io$output)
  expect_false(identical(rid1, reticulate::py_id(tcn_reset$model$network)))
})

test_that("ts_nbeats supports incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  y <- sin(seq(0, 4 * pi, length.out = 30))
  ts_mat <- tspredit::ts_data(y, 5)
  io <- tspredit::ts_projection(ts_mat)

  nb_inc <- ts_nbeats(
    tspredit::ts_norm_gminmax(), input_size = 4L, stack_types = c("trend", "seasonality"),
    num_blocks = 2L, num_layers = 2L, hidden_size = 8L, epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(nb_inc$incremental))
  nb_inc <- daltoolbox::fit(nb_inc, x = io$input, y = io$output)
  id1 <- reticulate::py_id(nb_inc$model$network)
  nb_inc <- daltoolbox::fit(nb_inc, x = io$input, y = io$output)
  expect_identical(id1, reticulate::py_id(nb_inc$model$network))

  nb_reset <- ts_nbeats(
    tspredit::ts_norm_gminmax(), input_size = 4L, stack_types = c("trend", "seasonality"),
    num_blocks = 2L, num_layers = 2L, hidden_size = 8L, epochs = 2L, batch_size = 8L,
    incremental = FALSE
  )
  nb_reset <- daltoolbox::fit(nb_reset, x = io$input, y = io$output)
  rid1 <- reticulate::py_id(nb_reset$model$network)
  nb_reset <- daltoolbox::fit(nb_reset, x = io$input, y = io$output)
  expect_false(identical(rid1, reticulate::py_id(nb_reset$model$network)))
})

test_that("ts_patchtst supports incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  y <- sin(seq(0, 4 * pi, length.out = 30))
  ts_mat <- tspredit::ts_data(y, 5)
  io <- tspredit::ts_projection(ts_mat)

  pt_inc <- ts_patchtst(
    tspredit::ts_norm_gminmax(), input_size = 4L, patch_len = 2L, stride = 1L,
    d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L,
    epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(pt_inc$incremental))
  pt_inc <- daltoolbox::fit(pt_inc, x = io$input, y = io$output)
  id1 <- reticulate::py_id(pt_inc$model$network)
  pt_inc <- daltoolbox::fit(pt_inc, x = io$input, y = io$output)
  expect_identical(id1, reticulate::py_id(pt_inc$model$network))

  pt_reset <- ts_patchtst(
    tspredit::ts_norm_gminmax(), input_size = 4L, patch_len = 2L, stride = 1L,
    d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L,
    epochs = 2L, batch_size = 8L, incremental = FALSE
  )
  pt_reset <- daltoolbox::fit(pt_reset, x = io$input, y = io$output)
  rid1 <- reticulate::py_id(pt_reset$model$network)
  pt_reset <- daltoolbox::fit(pt_reset, x = io$input, y = io$output)
  expect_false(identical(rid1, reticulate::py_id(pt_reset$model$network)))
})

test_that("torch_tab_resnet supports incremental = TRUE and FALSE for cla and reg", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  iris_df <- datasets::iris
  slevels <- levels(iris_df$Species)
  cla_inc <- torch_tab_resnet(
    attribute = "Species", slevels = slevels, d_block = 8L, num_blocks = 2L,
    dropout = 0, epochs = 2L, batch_size = 16L
  )
  expect_true(isTRUE(cla_inc$incremental))
  cla_inc <- daltoolbox::fit(cla_inc, iris_df)
  id1 <- reticulate::py_id(cla_inc$model$model)
  cla_inc <- daltoolbox::fit(cla_inc, iris_df)
  expect_identical(id1, reticulate::py_id(cla_inc$model$model))

  cla_reset <- torch_tab_resnet(
    attribute = "Species", slevels = slevels, d_block = 8L, num_blocks = 2L,
    dropout = 0, epochs = 2L, batch_size = 16L, incremental = FALSE
  )
  cla_reset <- daltoolbox::fit(cla_reset, iris_df)
  rid1 <- reticulate::py_id(cla_reset$model$model)
  cla_reset <- daltoolbox::fit(cla_reset, iris_df)
  expect_false(identical(rid1, reticulate::py_id(cla_reset$model$model)))

  reg_df <- data.frame(x1 = rnorm(40), x2 = rnorm(40))
  reg_df$y <- 2 * reg_df$x1 - reg_df$x2
  reg_inc <- torch_tab_resnet(
    attribute = "y", d_block = 8L, num_blocks = 2L,
    dropout = 0, epochs = 2L, batch_size = 8L
  )
  reg_inc <- daltoolbox::fit(reg_inc, reg_df)
  reg_id1 <- reticulate::py_id(reg_inc$model$model)
  reg_inc <- daltoolbox::fit(reg_inc, reg_df)
  expect_identical(reg_id1, reticulate::py_id(reg_inc$model$model))
})

test_that("torch_tab_fttransformer supports incremental = TRUE and FALSE for cla and reg", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  iris_df <- datasets::iris
  iris_df$petal_band <- ifelse(iris_df$Petal.Length > 3.5, "long", "short")
  slevels <- levels(iris_df$Species)
  cla_inc <- torch_tab_fttransformer(
    attribute = "Species", slevels = slevels, d_token = 8L, nhead = 2L,
    num_layers = 1L, dim_feedforward = 16L, dropout = 0, epochs = 2L, batch_size = 16L
  )
  expect_true(isTRUE(cla_inc$incremental))
  cla_inc <- daltoolbox::fit(cla_inc, iris_df)
  id1 <- reticulate::py_id(cla_inc$model$model)
  cla_inc <- daltoolbox::fit(cla_inc, iris_df)
  expect_identical(id1, reticulate::py_id(cla_inc$model$model))

  cla_reset <- torch_tab_fttransformer(
    attribute = "Species", slevels = slevels, d_token = 8L, nhead = 2L,
    num_layers = 1L, dim_feedforward = 16L, dropout = 0, epochs = 2L, batch_size = 16L,
    incremental = FALSE
  )
  cla_reset <- daltoolbox::fit(cla_reset, iris_df)
  rid1 <- reticulate::py_id(cla_reset$model$model)
  cla_reset <- daltoolbox::fit(cla_reset, iris_df)
  expect_false(identical(rid1, reticulate::py_id(cla_reset$model$model)))

  reg_df <- data.frame(x1 = rnorm(40), x2 = rnorm(40))
  reg_df$bucket <- ifelse(reg_df$x1 > 0, "high", "low")
  reg_df$y <- 2 * reg_df$x1 - reg_df$x2
  reg_inc <- torch_tab_fttransformer(
    attribute = "y", d_token = 8L, nhead = 2L, num_layers = 1L,
    dim_feedforward = 16L, dropout = 0, epochs = 2L, batch_size = 8L
  )
  reg_inc <- daltoolbox::fit(reg_inc, reg_df)
  reg_id1 <- reticulate::py_id(reg_inc$model$model)
  reg_inc <- daltoolbox::fit(reg_inc, reg_df)
  expect_identical(reg_id1, reticulate::py_id(reg_inc$model$model))
})

test_that("han_tranad supports incremental = TRUE and FALSE", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  serie <- sin(seq(0, 4 * pi, length.out = 50))
  tr_inc <- han_tranad(
    input_size = 6L, d_model = 8L, nhead = 2L, num_layers = 1L,
    dim_feedforward = 16L, epochs = 2L, batch_size = 8L
  )
  expect_true(isTRUE(tr_inc$incremental))
  tr_inc <- daltoolbox::fit(tr_inc, serie)
  id1 <- reticulate::py_id(tr_inc$model$model)
  tr_inc <- daltoolbox::fit(tr_inc, serie)
  expect_identical(id1, reticulate::py_id(tr_inc$model$model))

  tr_reset <- han_tranad(
    input_size = 6L, d_model = 8L, nhead = 2L, num_layers = 1L,
    dim_feedforward = 16L, epochs = 2L, batch_size = 8L, incremental = FALSE
  )
  tr_reset <- daltoolbox::fit(tr_reset, serie)
  rid1 <- reticulate::py_id(tr_reset$model$model)
  tr_reset <- daltoolbox::fit(tr_reset, serie)
  expect_false(identical(rid1, reticulate::py_id(tr_reset$model$model)))
})
