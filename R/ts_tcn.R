#' @title TCN
#' @description Time-series forecaster using a configurable Temporal Convolutional Network (TCN)
#'   with causal dilated 1D convolutions, residual connections, unified training strategies, and a
#'   Python/PyTorch backend.
#'
#' @details
#' The TCN forecaster stacks causal dilated 1D residual blocks with exponentially increasing
#' dilation factors (`1, 2, 4, ...`) so the receptive field expands over long lag windows without
#' future leakage. It supports explicit channel/sequence reshaping via `in_channels` and
#' `sequence_length`, configurable channel widths per residual block (`num_channels`), dropout,
#' an optional dense head (`dense_hidden_sizes`), and incremental learning (`incremental = TRUE`
#' by default).
#'
#' The object follows the `tspredit::ts_regsw()` contract: `fit()` receives
#' supervised lag matrices and `predict()` returns a plain numeric vector, even
#' when upstream time-series wrappers attach auxiliary metadata to forecast
#' objects.
#'
#' @references
#' Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of
#' Generic Convolutional and Recurrent Networks for Sequence Modeling.
#' arXiv:1803.01271. Paszke, A., et al. (2019). PyTorch. NeurIPS 32.
#' @param preprocess Optional preprocessing/normalization object.
#' @param input_size Integer. Number of lagged inputs per training example.
#' @param input_map Lag-selection strategy object, typically created by
#'   `tspredit::ts_lagmap()`.
#' @param in_channels Integer. Number of input channels passed to the first temporal block. Default is `1L`.
#' @param sequence_length Optional integer. Sequence length represented by each row. `input_size`
#'   must equal `in_channels * sequence_length`. If `NULL`, inferred as `input_size / in_channels`.
#' @param num_channels Integer vector. Output channels for each causal dilated residual block. Default is `c(16L, 16L)`.
#' @param kernel_size Integer. Kernel size of the causal 1D convolutions. Default is `2L`.
#' @param dropout Numeric. Dropout probability applied inside each temporal residual block. Default is `0`.
#' @param dense_hidden_sizes Integer vector. Hidden sizes of the optional dense head applied after the final causal state.
#' @param activation Character. Activation function used in the temporal blocks and dense head. One of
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
#' @return A `ts_tcn` object.
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' model <- ts_tcn(
#'   input_size = 12,
#'   num_channels = c(16L, 16L),
#'   kernel_size = 3L,
#'   dropout = 0.1,
#'   epochs = 100L
#' )
#' }
#' @importFrom tspredit ts_regsw
#' @import reticulate
#' @export
ts_tcn <- function(preprocess = NA,
                   input_size = NA,
                   input_map = tspredit::ts_lagmap(),
                   in_channels = 1L,
                   sequence_length = NULL,
                   num_channels = c(16L, 16L),
                   kernel_size = 2L,
                   dropout = 0,
                   dense_hidden_sizes = integer(0),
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
  obj$in_channels <- as.integer(in_channels)
  obj$sequence_length <- if (is.null(sequence_length)) NULL else as.integer(sequence_length)
  obj$num_channels <- as.integer(num_channels)
  obj$kernel_size <- as.integer(kernel_size)
  obj$dropout <- as.numeric(dropout)
  obj$dense_hidden_sizes <- as.integer(dense_hidden_sizes)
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
  class(obj) <- append("ts_tcn", class(obj))

  obj
}

#' @importFrom tspredit do_fit
#' @exportS3Method do_fit ts_tcn
do_fit.ts_tcn <- function(obj, x, y) {
  dp <- .pydaltoolboxdp_module()

  if (is.null(obj$model)) {
    obj$model <- dp$TsTcn(
      input_size = obj$input_size,
      in_channels = obj$in_channels,
      sequence_length = obj$sequence_length,
      num_channels = obj$num_channels,
      kernel_size = obj$kernel_size,
      dropout = obj$dropout,
      dense_hidden_sizes = obj$dense_hidden_sizes,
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
#' @exportS3Method do_predict ts_tcn
do_predict.ts_tcn <- function(obj, x) {
  as.vector(obj$model$predict(as.data.frame(x)))
}
