# Supervised parity: direct pydaltoolboxdp classes vs daltoolboxdp adapters.
# Run from the daltoolboxdp root with RETICULATE_PYTHON selecting the validated
# pydaltoolboxdp environment.

pkgload::load_all(".", quiet = TRUE)

np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = TRUE)

classification <- data.frame(
  x1 = c(-1.2, -0.8, -0.3, 0.1, 0.4, 0.9, 1.2, 1.5),
  x2 = c(0.2, -0.1, 0.5, -0.4, 0.7, 0.3, -0.2, 0.8),
  class = c("no", "no", "no", "yes", "yes", "yes", "yes", "yes")
)
regression <- transform(
  classification[c("x1", "x2")],
  target = 1.5 * x1 - 0.4 * x2 + 0.2
)

invisible(np$random$seed(101L))
r_gb <- skcla_gb("class", c("yes", "no"), n_estimators = 7L,
                 learning_rate = 0.08, max_depth = 2L, subsample = 0.75)
r_gb <- daltoolbox::fit(r_gb, classification)
r_gb_prediction <- predict(r_gb, classification)
invisible(np$random$seed(101L))
py_gb <- dp$SkclaGb("class", c("yes", "no"), n_estimators = 7L,
                    learning_rate = 0.08, max_depth = 2L, subsample = 0.75)
invisible(py_gb$fit(classification))
py_gb_prediction <- py_gb$predict(classification)

invisible(np$random$seed(103L)); invisible(torch$manual_seed(103L))
r_cla <- torch_cla_mlp("class", c("yes", "no"), input_size = 2L,
                       hidden_sizes = 4L, dropout = 0, epochs = 4L,
                       lr = 0.01, batch_size = 4L)
r_cla <- daltoolbox::fit(r_cla, classification)
r_cla_prediction <- predict(r_cla, classification)
invisible(np$random$seed(103L)); invisible(torch$manual_seed(103L))
py_cla <- dp$TorchClaMlp("class", c("yes", "no"), 2L, 4L,
                         dropout = 0, epochs = 4L, lr = 0.01, batch_size = 4L)
invisible(py_cla$fit(classification))
py_cla_prediction <- py_cla$predict(classification)

invisible(np$random$seed(107L)); invisible(torch$manual_seed(107L))
r_reg <- torch_reg_mlp("target", input_size = 2L, hidden_sizes = 4L,
                       dropout = 0, epochs = 4L, lr = 0.01, batch_size = 4L)
r_reg <- daltoolbox::fit(r_reg, regression)
r_reg_prediction <- predict(r_reg, regression)
invisible(np$random$seed(107L)); invisible(torch$manual_seed(107L))
py_reg <- dp$TorchRegMlp("target", 4L, input_size = 2L, dropout = 0,
                         epochs = 4L, lr = 0.01, batch_size = 4L)
invisible(py_reg$fit(regression))
py_reg_prediction <- py_reg$predict(regression)

invisible(np$random$seed(109L)); invisible(torch$manual_seed(109L))
r_res_cla <- torch_tab_resnet("class", c("yes", "no"), input_size = 2L,
                              d_block = 8L, num_blocks = 2L, dropout = 0,
                              epochs = 4L, lr = 0.01, batch_size = 4L)
r_res_cla <- daltoolbox::fit(r_res_cla, classification)
r_res_cla_prediction <- predict(r_res_cla, classification)
invisible(np$random$seed(109L)); invisible(torch$manual_seed(109L))
py_res_cla <- dp$TorchTabResnet("class", c("yes", "no"), input_size = 2L,
                                d_block = 8L, num_blocks = 2L, dropout = 0,
                                epochs = 4L, lr = 0.01, batch_size = 4L)
invisible(py_res_cla$fit(classification))
py_res_cla_prediction <- py_res_cla$predict(classification)

invisible(np$random$seed(113L)); invisible(torch$manual_seed(113L))
r_res_reg <- torch_tab_resnet("target", input_size = 2L,
                              d_block = 8L, num_blocks = 2L, dropout = 0,
                              epochs = 4L, lr = 0.01, batch_size = 4L)
r_res_reg <- daltoolbox::fit(r_res_reg, regression)
r_res_reg_prediction <- predict(r_res_reg, regression)
invisible(np$random$seed(113L)); invisible(torch$manual_seed(113L))
py_res_reg <- dp$TorchTabResnet("target", input_size = 2L,
                                d_block = 8L, num_blocks = 2L, dropout = 0,
                                epochs = 4L, lr = 0.01, batch_size = 4L)
invisible(py_res_reg$fit(regression))
py_res_reg_prediction <- py_res_reg$predict(regression)

mixed_cla <- transform(classification, region = ifelse(x1 > 0, "north", "south"))
mixed_reg <- transform(regression, region = ifelse(x1 > 0, "north", "south"))

invisible(np$random$seed(127L)); invisible(torch$manual_seed(127L))
r_ft_cla <- torch_tab_fttransformer("class", c("yes", "no"), d_token = 8L,
                                    nhead = 2L, num_layers = 1L, dim_feedforward = 16L,
                                    dropout = 0, epochs = 4L, lr = 0.01, batch_size = 4L)
r_ft_cla <- daltoolbox::fit(r_ft_cla, mixed_cla)
r_ft_cla_prediction <- predict(r_ft_cla, mixed_cla)
invisible(np$random$seed(127L)); invisible(torch$manual_seed(127L))
py_ft_cla <- dp$TorchTabFtTransformer("class", c("yes", "no"), d_token = 8L,
                                      nhead = 2L, num_layers = 1L, dim_feedforward = 16L,
                                      dropout = 0, epochs = 4L, lr = 0.01, batch_size = 4L)
invisible(py_ft_cla$fit(mixed_cla))
py_ft_cla_prediction <- py_ft_cla$predict(mixed_cla)

invisible(np$random$seed(131L)); invisible(torch$manual_seed(131L))
r_ft_reg <- torch_tab_fttransformer("target", d_token = 8L, nhead = 2L,
                                    num_layers = 1L, dim_feedforward = 16L,
                                    dropout = 0, epochs = 4L, lr = 0.01, batch_size = 4L)
r_ft_reg <- daltoolbox::fit(r_ft_reg, mixed_reg)
r_ft_reg_prediction <- predict(r_ft_reg, mixed_reg)
invisible(np$random$seed(131L)); invisible(torch$manual_seed(131L))
py_ft_reg <- dp$TorchTabFtTransformer("target", d_token = 8L, nhead = 2L,
                                      num_layers = 1L, dim_feedforward = 16L,
                                      dropout = 0, epochs = 4L, lr = 0.01, batch_size = 4L)
invisible(py_ft_reg$fit(mixed_reg))
py_ft_reg_prediction <- py_ft_reg$predict(mixed_reg)

stopifnot(
  isTRUE(all.equal(r_gb_prediction, py_gb_prediction, tolerance = 1e-7)),
  isTRUE(all.equal(r_cla$train_loss_hist, as.numeric(py_cla$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_cla_prediction, py_cla_prediction, tolerance = 1e-7)),
  isTRUE(all.equal(r_reg$train_loss_hist, as.numeric(py_reg$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_reg_prediction, as.numeric(py_reg_prediction), tolerance = 1e-7)),
  isTRUE(all.equal(r_res_cla$train_loss_hist, as.numeric(py_res_cla$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_res_cla_prediction, py_res_cla_prediction, tolerance = 1e-7)),
  isTRUE(all.equal(r_res_reg$train_loss_hist, as.numeric(py_res_reg$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_res_reg_prediction, as.numeric(py_res_reg_prediction), tolerance = 1e-7)),
  isTRUE(all.equal(r_ft_cla$train_loss_hist, as.numeric(py_ft_cla$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_ft_cla_prediction, py_ft_cla_prediction, tolerance = 1e-7)),
  isTRUE(all.equal(r_ft_reg$train_loss_hist, as.numeric(py_ft_reg$train_loss_), tolerance = 1e-7)),
  isTRUE(all.equal(r_ft_reg_prediction, as.numeric(py_ft_reg_prediction), tolerance = 1e-7))
)

message("supervised reticulate parity: exact (tolerance=1e-7)")
