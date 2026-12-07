#' @title PyTorch Time-Series MLP
#' @description Time-series forecaster using a configurable feedforward PyTorch MLP with unified
#'   training strategies and a Python backend.
#'
#' @details The object follows the `tspredit::ts_regsw()` contract: `fit()`
#'   receives supervised lag matrices and `predict()` returns a plain numeric
#'   vector, even when upstream time-series wrappers attach auxiliary metadata to
#'   forecast objects.
#'
#' @param preprocess Optional preprocessing/normalization object.
#' @param input_size Integer. Number of lagged inputs per training example.
#' @param input_map Lag-selection strategy object, typically created by
#'   `tspredit::ts_lagmap()`.
#' @param hidden_sizes Integer vector with hidden layer sizes.
#' @param dropout Numeric. Dropout rate. Default is `0.5`
#' @param activation Character. Hidden activation function. One of
#'   `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.
#' @param output_activation Character. Output activation of the regression head. One of
#'   `"none"`, `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.
#' @param normalization Character. Optional normalization after each hidden linear layer.
#'   One of `"none"`, `"batch"`, or `"layer"`.
#' @param init_method Character. Weight initialization strategy. One of
#'   `"default"`, `"xavier_uniform"`, `"xavier_normal"`, `"kaiming_uniform"`, or `"kaiming_normal"`.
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
#' @return A `torch_ts_mlp` object.
#' @references
#' Zhang, G., Patuwo, B. E., & Hu, M. Y. (1998). Forecasting with artificial neural networks: The state of the art.
#' International Journal of Forecasting, 14(1), 35-62.
#' Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' model <- torch_ts_mlp(
#'   input_size = 12,
#'   input_map = tspredit::ts_lagmap("pacf"),
#'   hidden_sizes = c(32L, 16L),
#'   normalization = "batch",
#'   init_method = "kaiming_uniform",
#'   epochs = 100L
#' )
#' }
#' @importFrom tspredit ts_regsw
#' @import reticulate
#' @export
torch_ts_mlp <- function(preprocess = NA,
                         input_size = NA,
                         input_map = tspredit::ts_lagmap(),
                         hidden_sizes = c(16L, 8L),
                         dropout = 0.5,
                         activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
                         output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
                         normalization = c("none", "batch", "layer"),
                         init_method = c("default", "xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal"),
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
  output_activation <- match.arg(output_activation)
  normalization <- match.arg(normalization)
  init_method <- match.arg(init_method)
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)

  obj <- tspredit::ts_regsw(preprocess, input_size, input_map)
  obj$hidden_sizes <- as.integer(hidden_sizes)
  obj$dropout <- as.numeric(dropout)
  obj$activation <- activation
  obj$output_activation <- output_activation
  obj$normalization <- normalization
  obj$init_method <- init_method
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
  class(obj) <- append("torch_ts_mlp", class(obj))

  obj
}

#' @importFrom tspredit do_fit
#' @exportS3Method do_fit torch_ts_mlp
do_fit.torch_ts_mlp <- function(obj, x, y) {
  dp <- .pydaltoolboxdp_module()

  if (is.null(obj$model)) {
    obj$model <- dp$TorchTsMlp(
      input_size = obj$input_size,
      hidden_sizes = obj$hidden_sizes,
      dropout = obj$dropout,
      activation = obj$activation,
      output_activation = obj$output_activation,
      normalization = obj$normalization,
      init_method = obj$init_method,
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
#' @exportS3Method do_predict torch_ts_mlp
do_predict.torch_ts_mlp <- function(obj, x) {
  as.vector(obj$model$predict(as.data.frame(x)))
}
