#' @title Stacked Autoencoder - Encode
#' @description Creates a stacked autoencoder with stage-wise configurable latent sizes
#'   and dense sub-architectures through a Python/PyTorch backend.
#'
#' @details
#' The stacked autoencoder now supports progressively different latent widths across
#' stages. Keep `k = 3` and `encoding_sizes = NULL` to repeat the original bottleneck,
#' or use `encoding_sizes = c(16L, 8L, 4L)` to progressively compress the representation.
#' `encoder_hidden_sizes` and `decoder_hidden_sizes` may be either a single integer
#' vector shared by all stages or an R list with one integer vector per stage.
#'
#' @param input_size Integer. Number of input features per observation.
#' @param encoding_size Integer. Default latent size used when `encoding_sizes = NULL`.
#' @param encoding_sizes Optional integer vector. Stage-specific latent sizes. If supplied,
#'   it defines the number of stages and overrides `k`.
#' @param encoder_hidden_sizes Integer vector shared by all stages, or a list of integer
#'   vectors with one encoder architecture per stage.
#' @param decoder_hidden_sizes Optional integer vector or list mirroring
#'   `encoder_hidden_sizes`. If `NULL`, each stage mirrors its encoder in reverse order.
#' @param activation Character. Hidden activation function. One of
#'   `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, `"selu"`, or `"tanh"`.
#' @param output_activation Character. Output activation used by stage decoders. One of
#'   `"none"`, `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.
#' @param batch_size Integer. Mini-batch size used during training. Default is 1.
#' @param epochs Integer. Maximum number of training epochs. Default is 100.
#' @param num_epochs Deprecated compatibility alias for `epochs`. If informed, it overrides `epochs`.
#' @param learning_rate Numeric. Optimizer learning rate. Default is 0.001.
#' @param k Integer. Number of stacked stages when `encoding_sizes = NULL`.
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
#' @return A `autoenc_stacked_e` object.
#'
#' @references
#' Bengio, Y., Lamblin, P., Popovici, D., and Larochelle, H. (2007). Greedy
#' Layer-Wise Training of Deep Networks. NeurIPS 19. Vincent, P., Larochelle,
#' H., Lajoie, I., Bengio, Y., and Manzagol, P.-A. (2010). Stacked Denoising
#' Autoencoders: Learning Useful Representations in a Deep Network with a Local
#' Denoising Criterion. JMLR, 11:3371-3408.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
#' ae <- autoenc_stacked_e(
#'   input_size = 20,
#'   encoding_size = 5,
#'   encoding_sizes = c(12L, 8L, 5L),
#'   encoder_hidden_sizes = list(c(64L), c(32L), c(16L))
#' )
#' ae <- daltoolbox::fit(ae, X)
#' Z <- daltoolbox::transform(ae, X)
#' }
#'
#' @importFrom daltoolbox autoenc_base_e
#' @import reticulate
#' @export
autoenc_stacked_e <- function(input_size, encoding_size,
                              encoding_sizes = NULL,
                              encoder_hidden_sizes = 64L,
                              decoder_hidden_sizes = NULL,
                              activation = c("relu", "leaky_relu", "elu", "gelu", "selu", "tanh"),
                              output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
                              batch_size = 1,
                              epochs = 100L,
                              num_epochs = NULL,
                              learning_rate = 0.001,
                              k = 3,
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
  obj$encoding_sizes <- normalize_encoding_sizes(encoding_sizes)
  obj$encoder_hidden_sizes <- normalize_stage_hidden_sizes(encoder_hidden_sizes)
  obj$decoder_hidden_sizes <- normalize_stage_hidden_sizes(decoder_hidden_sizes)
  obj$activation <- activation
  obj$output_activation <- output_activation
  obj$negative_slope <- negative_slope
  obj$batch_size <- batch_size
  obj$epochs <- resolve_autoenc_epochs(epochs, num_epochs)
  obj$num_epochs <- obj$epochs
  obj$learning_rate <- learning_rate
  obj$k <- k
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
  class(obj) <- append("autoenc_stacked_e", class(obj))

  obj
}

#' @exportS3Method fit autoenc_stacked_e
fit.autoenc_stacked_e <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  if (is.null(obj$model)) {
    obj$model <- dp$AutoencStackedE(
      input_size = as.integer(obj$input_size),
      encoding_size = as.integer(obj$encoding_size),
      k = as.integer(obj$k),
      encoding_sizes = obj$encoding_sizes,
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

#' @exportS3Method transform autoenc_stacked_e
transform.autoenc_stacked_e <- function(obj, data, ...) {
  result <- NULL
  if (!is.null(obj$model)) {
    result <- obj$model$transform(data)
  }
  result
}
