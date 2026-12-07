#'@title Convolutional Autoencoder - Encode-Decode
#'@description Creates a deep learning convolutional autoencoder (ConvAE) to encode and decode
#' observations after reshaping each row into a one-channel temporal sequence.
#' Wraps a PyTorch implementation.
#'@param input_size Integer. Number of input features per observation.
#'@param encoding_size Integer. Size of the latent (bottleneck) representation.
#'@param hidden_channels Integer. Number of channels in the first (encoder) and last (decoder) conv layers. Default is 16.
#'@param bottleneck_channels Integer. Number of channels in the deepest conv layer. Default is 32.
#'@param kernel_size Integer. Size of the 1D conv kernel (must be odd). Default is 3.
#'@param batch_size Integer. Mini-batch size used during training. Default is 1.
#'@param epochs Integer. Maximum number of training epochs. Default is 100.
#'@param num_epochs Deprecated compatibility alias for `epochs`. If informed, it overrides `epochs`.
#'@param learning_rate Numeric. Optimizer learning rate. Default is 0.001.
#'@param validation_strategy Character. One of `static` or `dynamic`.
#'@param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#'@param negative_slope Numeric. Negative slope of the LeakyReLU activation. Default is 0.01.
#'@param val_ratio Numeric. Validation fraction used when validation is enabled. Default is 0.33.
#'@param patience Integer. Early stopping patience. Default is 3.
#'@param min_delta Numeric. Minimum improvement to reset early stopping. Default is 0.
#'@param sma_window Integer. Window size used by `sma`. Default is 30.
#'@param ema_alpha Numeric. Smoothing factor used by `ema`. Default is 0.2.
#'@param test_window Integer. Window size used by `h`. Default is 30.
#'@param p_value Numeric. Significance threshold used by `h`. Default is 0.05.
#'@param reshuffle_freq Integer. Epoch interval for resampling dynamic validation splits. Default is 1.
#'@param incremental Logical. Whether repeated calls to `fit()` continue training from existing weights (`TRUE`, default) or reinitialize the model from scratch (`FALSE`).
#'@return A `autoenc_conv_ed` object.
#'@references
#'Masci, J., Meier, U., Ciresan, D., & Schmidhuber, J. (2011). Stacked Convolutional Auto-Encoders
#'for Hierarchical Feature Extraction. ICANN 2011.
#'Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.
#'@examples
#'\dontrun{
#'X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
#'ae <- autoenc_conv_ed(input_size = 20, encoding_size = 5, epochs = 100)
#'ae <- daltoolbox::fit(ae, X)
#'X_hat <- daltoolbox::transform(ae, X)  # same dims as X
#'mean((X - X_hat)^2)
#'}
#'
#'# See:
#'# https://github.com/cefet-rj-dal/daltoolbox/blob/main/autoencoder/autoenc_conv_ed.md
#'@importFrom daltoolbox autoenc_base_ed
#'@import reticulate
#'@export
autoenc_conv_ed <- function(input_size, encoding_size, batch_size = 1, epochs = 100L, num_epochs = NULL, learning_rate = 0.001,
                            hidden_channels = 16, bottleneck_channels = 32, kernel_size = 3,
                            validation_strategy = c("static", "dynamic"),
                            stopping_rule = c("none", "patience", "sma", "ema", "h"),
                            negative_slope = 0.01, val_ratio = 0.33, patience = 3L, min_delta = 0,
                            sma_window = 30L, ema_alpha = 0.2, test_window = 30L, p_value = 0.05, reshuffle_freq = 1,
                            incremental = TRUE) {
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)
  obj <- daltoolbox::autoenc_base_ed(input_size, encoding_size)
  obj$input_size <- input_size
  obj$encoding_size <- encoding_size
  obj$hidden_channels <- hidden_channels
  obj$bottleneck_channels <- bottleneck_channels
  obj$kernel_size <- kernel_size
  obj$batch_size <- batch_size
  obj$epochs <- resolve_autoenc_epochs(epochs, num_epochs)
  obj$num_epochs <- obj$epochs
  obj$learning_rate <- learning_rate
  obj$validation_strategy <- validation_strategy
  obj$stopping_rule <- stopping_rule
  obj$negative_slope <- negative_slope
  obj$val_ratio <- val_ratio
  obj$patience <- patience
  obj$min_delta <- min_delta
  obj$sma_window <- sma_window
  obj$ema_alpha <- ema_alpha
  obj$test_window <- test_window
  obj$p_value <- p_value
  obj$reshuffle_freq <- reshuffle_freq
  obj$incremental <- as.logical(incremental)
  class(obj) <- append("autoenc_conv_ed", class(obj))

  return(obj)
}

#'@exportS3Method fit autoenc_conv_ed
fit.autoenc_conv_ed <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  if (is.null(obj$model)) {
    obj$model <- dp$AutoencConvEd(
      input_size = as.integer(obj$input_size),
      encoding_size = as.integer(obj$encoding_size),
      hidden_channels = as.integer(obj$hidden_channels),
      bottleneck_channels = as.integer(obj$bottleneck_channels),
      kernel_size = as.integer(obj$kernel_size),
      batch_size = as.integer(obj$batch_size),
      epochs = as.integer(obj$epochs),
      learning_rate = obj$learning_rate,
      validation_strategy = obj$validation_strategy,
      stopping_rule = obj$stopping_rule,
      negative_slope = obj$negative_slope,
      val_ratio = obj$val_ratio,
      patience = as.integer(obj$patience),
      min_delta = obj$min_delta,
      sma_window = as.integer(obj$sma_window),
      ema_alpha = obj$ema_alpha,
      test_window = as.integer(obj$test_window),
      p_value = obj$p_value,
      reshuffle_freq = as.integer(obj$reshuffle_freq),
      incremental = isTRUE(obj$incremental)
    )
  } else {
    obj <- .sync_py_model(obj)
  }

  obj$model$fit(data)
  obj$train_loss <- as.numeric(obj$model$train_loss_)
  obj$val_loss <- as.numeric(obj$model$val_loss_)

  return(obj)
}

#'@exportS3Method transform autoenc_conv_ed
transform.autoenc_conv_ed <- function(obj, data, ...) {
  result <- NULL
  if (!is.null(obj$model)) {
    # Reconstruct inputs using the trained convolutional autoencoder
    result <- obj$model$transform(data)
  }

  return(result)
}
