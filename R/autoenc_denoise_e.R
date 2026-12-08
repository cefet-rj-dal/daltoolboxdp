#' @title Denoising Autoencoder - Encode
#' @description Creates a denoising autoencoder that learns robust latent representations
#'   from corrupted inputs through a Python/PyTorch backend.
#'
#' @details
#' Besides the denoising factor, this constructor exposes the same encoder/decoder
#' customization available in [autoenc_e()]. This allows the user to combine
#' shallow or deep dense architectures with stochastic input corruption.
#'
#' @param input_size Integer. Number of input features per observation.
#' @param encoding_size Integer. Size of the latent (bottleneck) representation.
#' @param encoder_hidden_sizes Integer vector. Hidden sizes used by the encoder.
#' @param decoder_hidden_sizes Optional integer vector. Hidden sizes used by the decoder.
#'   If `NULL`, the decoder mirrors `encoder_hidden_sizes` in reverse order.
#' @param activation Character. Hidden activation function. One of
#'   `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, `"selu"`, or `"tanh"`.
#' @param output_activation Character. Output activation of the decoder. One of
#'   `"none"`, `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.
#' @param batch_size Integer. Mini-batch size used during training. Default is 1.
#' @param epochs Integer. Maximum number of training epochs. Default is 100.
#' @param num_epochs Deprecated compatibility alias for `epochs`. If informed, it overrides `epochs`.
#' @param learning_rate Numeric. Optimizer learning rate. Default is 0.001.
#' @param noise_factor Numeric. Standard deviation (scale) of the noise added during training.
#' @param validation_strategy Character. One of `static` or `dynamic`.
#' @param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#' @param negative_slope Numeric. Negative slope used when `activation = "leaky_relu"`.
#' @param val_ratio Numeric. Validation fraction used when validation is enabled. Default is 0.33.
#' @param patience Integer. Early stopping patience. Default is 3.
#' @param min_delta Numeric. Minimum improvement to reset early stopping. Default is 0.
#' @param sma_window Integer. Window size used by `sma`. Default is 30.
#' @param ema_alpha Numeric. Smoothing factor used by `ema`. Default is 0.2.
#' @param test_window Integer. Window size used by `h`. Default is 30.
#' @param p_value Numeric. Significance threshold used by `h`. Default is 0.05.
#' @param reshuffle_freq Integer. Epoch interval for resampling dynamic validation splits. Default is 1.
#' @param incremental Logical. Whether repeated calls to `fit()` continue training from existing weights (`TRUE`, default) or reinitialize the model from scratch (`FALSE`).
#' @return A `autoenc_denoise_e` object.
#'
#' @references
#' Vincent, P., Larochelle, H., Bengio, Y., and Manzagol, P. A. (2008).
#' Extracting and Composing Robust Features with Denoising Autoencoders.
#' Proceedings of ICML 2008, 1096-1103.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
#' ae <- autoenc_denoise_e(
#'   input_size = 20,
#'   encoding_size = 5,
#'   encoder_hidden_sizes = c(128L, 64L),
#'   noise_factor = 0.2
#' )
#' ae <- daltoolbox::fit(ae, X)
#' Z <- daltoolbox::transform(ae, X)
#' dim(Z)
#' }
#'
#' @importFrom daltoolbox autoenc_base_e
#' @import reticulate
#' @export
autoenc_denoise_e <- function(input_size, encoding_size,
                              encoder_hidden_sizes = 64L,
                              decoder_hidden_sizes = NULL,
                              activation = c("relu", "leaky_relu", "elu", "gelu", "selu", "tanh"),
                              output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
                              batch_size = 1,
                              epochs = 100L,
                              num_epochs = NULL,
                              learning_rate = 0.001,
                              noise_factor = 0.3,
                              validation_strategy = c("static", "dynamic"),
                              stopping_rule = c("none", "patience", "sma", "ema", "h"),
                              negative_slope = 0.01,
                              val_ratio = 0.33,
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
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)
  obj <- daltoolbox::autoenc_base_e(input_size, encoding_size)
  obj$input_size <- input_size
  obj$encoding_size <- encoding_size
  obj$encoder_hidden_sizes <- normalize_hidden_sizes(encoder_hidden_sizes)
  obj$decoder_hidden_sizes <- normalize_hidden_sizes(decoder_hidden_sizes)
  obj$activation <- activation
  obj$output_activation <- output_activation
  obj$negative_slope <- negative_slope
  obj$batch_size <- batch_size
  obj$epochs <- resolve_autoenc_epochs(epochs, num_epochs)
  obj$num_epochs <- obj$epochs
  obj$learning_rate <- learning_rate
  obj$noise_factor <- noise_factor
  obj$validation_strategy <- validation_strategy
  obj$stopping_rule <- stopping_rule
  obj$val_ratio <- val_ratio
  obj$patience <- patience
  obj$min_delta <- min_delta
  obj$sma_window <- sma_window
  obj$ema_alpha <- ema_alpha
  obj$test_window <- test_window
  obj$p_value <- p_value
  obj$reshuffle_freq <- reshuffle_freq
  obj$incremental <- as.logical(incremental)
  class(obj) <- append("autoenc_denoise_e", class(obj))

  obj
}

#' @exportS3Method fit autoenc_denoise_e
fit.autoenc_denoise_e <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  if (is.null(obj$model)) {
    obj$model <- dp$AutoencDenoiseE(
      input_size = as.integer(obj$input_size),
      encoding_size = as.integer(obj$encoding_size),
      noise_factor = obj$noise_factor,
      encoder_hidden_sizes = obj$encoder_hidden_sizes,
      decoder_hidden_sizes = obj$decoder_hidden_sizes,
      activation = obj$activation,
      output_activation = obj$output_activation,
      negative_slope = obj$negative_slope,
      batch_size = as.integer(obj$batch_size),
      epochs = as.integer(obj$epochs),
      learning_rate = obj$learning_rate,
      validation_strategy = obj$validation_strategy,
      stopping_rule = obj$stopping_rule,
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

  obj
}

#' @exportS3Method transform autoenc_denoise_e
transform.autoenc_denoise_e <- function(obj, data, ...) {
  result <- NULL
  if (!is.null(obj$model)) {
    result <- obj$model$transform(data)
  }
  result
}
