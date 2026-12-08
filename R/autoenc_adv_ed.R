#' @title Adversarial Autoencoder - Encode-Decode
#' @description Creates an adversarial autoencoder (AAE) that reconstructs observations
#'   while regularizing the latent space through a discriminator, using a Python/PyTorch backend.
#'
#' @inheritParams autoenc_adv_e
#'
#' @return A `autoenc_adv_ed` object.
#'
#' @references
#' Makhzani, A., Shlens, J., Jaitly, N., Goodfellow, I., and Frey, B. (2016).
#' Adversarial Autoencoders. ICLR Workshop.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
#' ae <- autoenc_adv_ed(
#'   input_size = 20,
#'   encoding_size = 5,
#'   encoder_hidden_sizes = c(128L, 64L),
#'   discriminator_hidden_sizes = c(64L, 32L),
#'   latent_prior_scale = 2
#' )
#' ae <- daltoolbox::fit(ae, X)
#' X_hat <- daltoolbox::transform(ae, X)
#' }
#'
#' @importFrom daltoolbox autoenc_base_ed
#' @import reticulate
#' @export
autoenc_adv_ed <- function(input_size, encoding_size,
                           encoder_hidden_sizes = c(60L, 60L),
                           decoder_hidden_sizes = c(60L, 60L),
                           discriminator_hidden_sizes = c(60L, 60L),
                           activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
                           dropout = 0.5,
                           latent_prior_scale = 5,
                           lr_encoder = NULL,
                           lr_decoder = NULL,
                           lr_generator = NULL,
                           lr_discriminator = NULL,
                           batch_size = 1,
                           epochs = 100L,
                           num_epochs = NULL,
                           learning_rate = 0.001,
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
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)
  obj <- daltoolbox::autoenc_base_ed(input_size, encoding_size)
  obj$input_size <- input_size
  obj$encoding_size <- encoding_size
  obj$encoder_hidden_sizes <- normalize_hidden_sizes(encoder_hidden_sizes)
  obj$decoder_hidden_sizes <- normalize_hidden_sizes(decoder_hidden_sizes)
  obj$discriminator_hidden_sizes <- normalize_hidden_sizes(discriminator_hidden_sizes)
  obj$activation <- activation
  obj$dropout <- dropout
  obj$latent_prior_scale <- latent_prior_scale
  obj$lr_encoder <- lr_encoder
  obj$lr_decoder <- lr_decoder
  obj$lr_generator <- lr_generator
  obj$lr_discriminator <- lr_discriminator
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
  class(obj) <- append("autoenc_adv_ed", class(obj))

  obj
}

#' @exportS3Method fit autoenc_adv_ed
fit.autoenc_adv_ed <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  if (is.null(obj$model)) {
    obj$model <- dp$AutoencAdvEd(
      input_size = as.integer(obj$input_size),
      encoding_size = as.integer(obj$encoding_size),
      encoder_hidden_sizes = obj$encoder_hidden_sizes,
      decoder_hidden_sizes = obj$decoder_hidden_sizes,
      discriminator_hidden_sizes = obj$discriminator_hidden_sizes,
      activation = obj$activation,
      dropout = obj$dropout,
      latent_prior_scale = obj$latent_prior_scale,
      lr_encoder = obj$lr_encoder,
      lr_decoder = obj$lr_decoder,
      lr_generator = obj$lr_generator,
      lr_discriminator = obj$lr_discriminator,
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

  obj
}

#' @exportS3Method transform autoenc_adv_ed
transform.autoenc_adv_ed <- function(obj, data, ...) {
  result <- NULL
  if (!is.null(obj$model)) {
    result <- obj$model$transform(data)
  }

  result
}
