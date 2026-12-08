#' @title N-BEATS
#' @description Time-series forecaster using Neural Basis Expansion Analysis for Time Series
#'   (N-BEATS) with doubly-residual backcast/forecast stacks, unified training strategies, and a
#'   Python/PyTorch backend.
#'
#' @details
#' The N-BEATS forecaster stacks residual backcast/forecast blocks across one or more stacks.
#' It supports both generic stacks (`stack_types = c("generic", "generic")`) and interpretable
#' trend/seasonality decompositions (`stack_types = c("trend", "seasonality")`), optional weight
#' sharing across blocks in a stack (`share_weights`), and incremental learning
#' (`incremental = TRUE` by default).
#'
#' The object follows the `tspredit::ts_regsw()` contract: `fit()` receives
#' supervised lag matrices and `predict()` returns a plain numeric vector, even
#' when upstream time-series wrappers attach auxiliary metadata to forecast
#' objects.
#'
#' @references
#' Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2020). N-BEATS:
#' Neural basis expansion analysis for interpretable time series forecasting.
#' International Conference on Learning Representations (ICLR 2020). Paszke,
#' A., et al. (2019). PyTorch. NeurIPS 32.
#' @param preprocess Optional preprocessing/normalization object.
#' @param input_size Integer. Number of lagged inputs per training example.
#' @param input_map Lag-selection strategy object, typically created by
#'   `tspredit::ts_lagmap()`.
#' @param stack_types Character vector. Sequence of stack types, each one of `"generic"`,
#'   `"trend"`, or `"seasonality"`. Default is `c("generic", "generic")`.
#' @param num_blocks Integer. Number of residual blocks per stack. Default is `2L`.
#' @param num_layers Integer. Number of fully connected layers per block. Default is `4L`.
#' @param hidden_size Integer. Width of the fully connected layers in each block. Default is `32L`.
#' @param trend_degree Integer. Polynomial degree used in `"trend"` stacks. Default is `2L`.
#' @param harmonics Optional integer. Number of Fourier harmonics used in `"seasonality"` stacks.
#'   If `NULL`, defaults to `max(1L, input_size %/% 2L)`.
#' @param share_weights Logical. Whether blocks within the same stack share weights. Default is `FALSE`.
#' @param dropout Numeric. Dropout probability applied after hidden layers inside each block. Default is `0`.
#' @param activation Character. Activation function used in the block hidden layers. One of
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
#' @return A `ts_nbeats` object.
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' model <- ts_nbeats(
#'   input_size = 12,
#'   stack_types = c("trend", "seasonality"),
#'   num_blocks = 2L,
#'   num_layers = 4L,
#'   hidden_size = 32L,
#'   epochs = 100L
#' )
#' }
#' @importFrom tspredit ts_regsw
#' @import reticulate
#' @export
ts_nbeats <- function(preprocess = NA,
                      input_size = NA,
                      input_map = tspredit::ts_lagmap(),
                      stack_types = c("generic", "generic"),
                      num_blocks = 2L,
                      num_layers = 4L,
                      hidden_size = 32L,
                      trend_degree = 2L,
                      harmonics = NULL,
                      share_weights = FALSE,
                      dropout = 0,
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
  obj$stack_types <- as.character(stack_types)
  obj$num_blocks <- as.integer(num_blocks)
  obj$num_layers <- as.integer(num_layers)
  obj$hidden_size <- as.integer(hidden_size)
  obj$trend_degree <- as.integer(trend_degree)
  obj$harmonics <- if (is.null(harmonics)) NULL else as.integer(harmonics)
  obj$share_weights <- as.logical(share_weights)
  obj$dropout <- as.numeric(dropout)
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
  class(obj) <- append("ts_nbeats", class(obj))

  obj
}

#' @importFrom tspredit do_fit
#' @exportS3Method do_fit ts_nbeats
do_fit.ts_nbeats <- function(obj, x, y) {
  dp <- .pydaltoolboxdp_module()

  if (is.null(obj$model)) {
    obj$model <- dp$TsNbeats(
      input_size = obj$input_size,
      stack_types = as.list(obj$stack_types),
      num_blocks = obj$num_blocks,
      num_layers = obj$num_layers,
      hidden_size = obj$hidden_size,
      trend_degree = obj$trend_degree,
      harmonics = obj$harmonics,
      share_weights = obj$share_weights,
      dropout = obj$dropout,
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
#' @exportS3Method do_predict ts_nbeats
do_predict.ts_nbeats <- function(obj, x) {
  as.vector(obj$model$predict(as.data.frame(x)))
}
