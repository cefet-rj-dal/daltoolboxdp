#' @title GRU
#' @description Time-series forecaster using a configurable Gated Recurrent Unit (GRU) neural
#'   network with unified training strategies and a Python/PyTorch backend.
#'
#' @details
#' The GRU forecaster offers a lighter recurrent alternative to [ts_lstm()] using update and
#' reset gates instead of separate cell and hidden states. It supports multiple recurrent layers,
#' dropout, bidirectionality, an optional dense head after the recurrent block, explicit
#' reshaping of each row into a sequence via `sequence_length`, and incremental learning
#' (`incremental = TRUE` by default). By default, `sequence_length` is inferred as `input_size`,
#' so each lagged value becomes its own time step.
#'
#' The object follows the `tspredit::ts_regsw()` contract: `fit()` receives
#' supervised lag matrices and `predict()` returns a plain numeric vector, even
#' when upstream time-series wrappers attach auxiliary metadata to forecast
#' objects.
#'
#' @references
#' Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
#' Schwenk, H., & Bengio, Y. (2014). Learning Phrase Representations using RNN
#' Encoder–Decoder for Statistical Machine Translation. Proceedings of the 2014
#' Conference on Empirical Methods in Natural Language Processing (EMNLP), pp.
#' 1724–1734. Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical
#' Evaluation of Gated Recurrent Neural Networks on Sequence Modeling. NeurIPS
#' 2014 Workshop on Deep Learning (arXiv:1412.3555). Paszke, A., et al. (2019).
#' PyTorch. NeurIPS 32.
#' @param preprocess Optional preprocessing/normalization object.
#' @param input_size Integer. Number of lagged inputs per training example.
#' @param input_map Lag-selection strategy object, typically created by
#'   `tspredit::ts_lagmap()`.
#' @param hidden_size Optional integer. Hidden size used inside the GRU. If `NULL`, defaults to `input_size`.
#' @param sequence_length Optional integer. Number of time steps represented by each row. `input_size`
#'   must be divisible by `sequence_length`. If `NULL`, it defaults to `input_size`.
#' @param num_layers Integer. Number of GRU layers.
#' @param dropout Numeric. Recurrent dropout applied between GRU layers when `num_layers > 1`. Default is `0`.
#' @param bidirectional Logical. Whether the GRU is bidirectional.
#' @param mlp_hidden_sizes Integer vector. Hidden sizes of the dense head applied after the GRU output.
#' @param activation Character. Activation function used in the dense head. One of
#'   `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.
#' @param epochs Integer. Maximum number of training epochs. Default is `100L`.
#' @param lr Numeric. Optimizer learning rate.
#' @param validation_strategy Character. One of `static` or `dynamic`.
#' @param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#' @param negative_slope Numeric. Negative slope used when `activation = "leaky_relu"`.
#' @param val_ratio Numeric. Validation fraction used when validation is enabled.
#' @param batch_size Integer. Mini-batch size.
#' @param patience Integer. Early stopping patience.
#' @param min_delta Numeric. Minimum improvement to reset early stopping.
#' @param sma_window Integer. Window size used by `sma`.
#' @param ema_alpha Numeric. Smoothing factor used by `ema`.
#' @param test_window Integer. Window size used by `h`.
#' @param p_value Numeric. Significance threshold used by `h`.
#' @param reshuffle_freq Integer. Epoch interval for resampling dynamic validation splits. Default is 1.
#' @param incremental Logical. Whether repeated calls to `fit()` continue training from existing weights (`TRUE`, default) or reinitialize the model from scratch (`FALSE`).
#' @return A `ts_gru` object.
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' model <- ts_gru(
#'   input_size = 12,
#'   input_map = tspredit::ts_lagmap("seasonal", seasonality = 4),
#'   hidden_size = 16L,
#'   sequence_length = 3L,
#'   num_layers = 2L,
#'   dropout = 0.1,
#'   mlp_hidden_sizes = c(16L, 8L),
#'   epochs = 100L
#' )
#' }
#' @importFrom tspredit ts_regsw
#' @import reticulate
#' @export
ts_gru <- function(preprocess = NA,
                   input_size = NA,
                   input_map = tspredit::ts_lagmap(),
                   hidden_size = NULL,
                   sequence_length = NULL,
                   num_layers = 1L,
                   dropout = 0,
                   bidirectional = FALSE,
                   mlp_hidden_sizes = integer(0),
                   activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
                   epochs = 100L,
                   lr = 0.001,
                   validation_strategy = c("static", "dynamic"),
                   stopping_rule = c("none", "patience", "sma", "ema", "h"),
                   negative_slope = 0.01,
                   val_ratio = 0.33,
                   batch_size = 1L,
                   patience = 3L,
                   min_delta = 0,
                   sma_window = 30L,
                   ema_alpha = 0.2,
                   test_window = 30L,
                   p_value = 0.05,
                   reshuffle_freq = 1,
                   incremental = TRUE) {
  activation <- match.arg(activation)
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)

  obj <- tspredit::ts_regsw(preprocess, input_size, input_map)
  obj$hidden_size <- if (is.null(hidden_size)) as.integer(input_size) else as.integer(hidden_size)
  obj$sequence_length <- if (is.null(sequence_length)) NULL else as.integer(sequence_length)
  obj$num_layers <- as.integer(num_layers)
  obj$dropout <- as.numeric(dropout)
  obj$bidirectional <- as.logical(bidirectional)
  obj$mlp_hidden_sizes <- as.integer(mlp_hidden_sizes)
  obj$activation <- activation
  obj$epochs <- as.integer(epochs)
  obj$lr <- as.numeric(lr)
  obj$validation_strategy <- validation_strategy
  obj$stopping_rule <- stopping_rule
  obj$negative_slope <- as.numeric(negative_slope)
  obj$val_ratio <- as.numeric(val_ratio)
  obj$batch_size <- as.integer(batch_size)
  obj$patience <- as.integer(patience)
  obj$min_delta <- as.numeric(min_delta)
  obj$sma_window <- as.integer(sma_window)
  obj$ema_alpha <- as.numeric(ema_alpha)
  obj$test_window <- as.integer(test_window)
  obj$p_value <- as.numeric(p_value)
  obj$reshuffle_freq <- as.integer(reshuffle_freq)
  obj$incremental <- as.logical(incremental)
  class(obj) <- append("ts_gru", class(obj))

  obj
}

#' @importFrom tspredit do_fit
#' @exportS3Method do_fit ts_gru
do_fit.ts_gru <- function(obj, x, y) {
  dp <- .pydaltoolboxdp_module()

  if (is.null(obj$model)) {
    obj$model <- dp$TsGru(
      hidden_size = obj$hidden_size,
      input_size = obj$input_size,
      sequence_length = obj$sequence_length,
      num_layers = obj$num_layers,
      dropout = obj$dropout,
      bidirectional = obj$bidirectional,
      mlp_hidden_sizes = obj$mlp_hidden_sizes,
      activation = obj$activation,
      validation_strategy = obj$validation_strategy,
      stopping_rule = obj$stopping_rule,
      negative_slope = obj$negative_slope,
      epochs = obj$epochs,
      lr = obj$lr,
      val_ratio = obj$val_ratio,
      batch_size = obj$batch_size,
      patience = obj$patience,
      min_delta = obj$min_delta,
      sma_window = obj$sma_window,
      ema_alpha = obj$ema_alpha,
      test_window = obj$test_window,
      p_value = obj$p_value,
      reshuffle_freq = obj$reshuffle_freq,
      incremental = isTRUE(obj$incremental)
    )
  } else {
    obj <- .sync_py_model(obj)
  }

  obj$model$fit(as.data.frame(x), as.vector(y))

  obj$train_loss_hist <- obj$model$train_loss_hist
  obj$val_loss_hist <- obj$model$val_loss_hist
  obj$epochs_done <- obj$model$epochs_done
  obj
}

#' @importFrom tspredit do_predict
#' @exportS3Method do_predict ts_gru
do_predict.ts_gru <- function(obj, x) {
  as.vector(obj$model$predict(as.data.frame(x)))
}
