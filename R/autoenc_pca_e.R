#' @title PCA Autoencoder - Encode
#' @description Creates a tied linear autoencoder whose weights are fitted
#'   analytically to the principal-component subspace.
#'
#' @details
#' The encoder computes `(x - center) W` and the tied decoder computes
#' `z W' + center`, where the columns of `W` are the leading right singular
#' vectors of the training data. This is the global minimum of squared
#' reconstruction error for a linear bottleneck of the requested size. No
#' gradient epochs are required.
#'
#' @param input_size Integer. Number of input features per observation.
#' @param encoding_size Integer. Number of retained principal components.
#' @param ... Compatibility arguments accepted and ignored, allowing this
#'   analytic encoder to be used by pipelines that also configure iterative
#'   autoencoders.
#'
#' @return An `autoenc_pca_e` object.
#' @importFrom daltoolbox autoenc_base_e
#' @import reticulate
#' @export
autoenc_pca_e <- function(input_size, encoding_size, ...) {
  obj <- daltoolbox::autoenc_base_e(input_size, encoding_size)
  obj$input_size <- as.integer(input_size)
  obj$encoding_size <- as.integer(encoding_size)
  obj$encoder_hidden_sizes <- integer(0)
  obj$decoder_hidden_sizes <- integer(0)
  obj$activation <- "linear"
  obj$output_activation <- "linear"
  obj$batch_size <- 0L
  obj$epochs <- 0L
  obj$num_epochs <- 0L
  obj$learning_rate <- 0
  obj$validation_strategy <- "analytic"
  obj$stopping_rule <- "none"
  obj$incremental <- FALSE
  class(obj) <- append("autoenc_pca_e", class(obj))
  obj
}

#' @exportS3Method fit autoenc_pca_e
fit.autoenc_pca_e <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  obj$model <- dp$AutoencPcaE(
    input_size = as.integer(obj$input_size),
    encoding_size = as.integer(obj$encoding_size)
  )
  obj$model$fit(data)
  obj$center <- as.numeric(obj$model$mean_)
  obj$components <- as.matrix(obj$model$components_)
  obj$explained_variance <- as.numeric(obj$model$explained_variance_)
  obj$explained_variance_ratio <- as.numeric(
    obj$model$explained_variance_ratio_
  )
  obj$train_loss <- as.numeric(obj$model$train_loss_)
  obj$val_loss <- numeric(0)
  obj
}

#' @exportS3Method transform autoenc_pca_e
transform.autoenc_pca_e <- function(obj, data, ...) {
  if (is.null(obj$model)) return(NULL)
  obj$model$transform(data)
}
