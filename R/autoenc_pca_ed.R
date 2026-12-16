#' @title PCA Autoencoder - Encode-Decode
#' @description Creates the reconstruction form of the analytically fitted,
#'   tied linear PCA autoencoder.
#'
#' @inheritParams autoenc_pca_e
#' @return An `autoenc_pca_ed` object.
#' @importFrom daltoolbox autoenc_base_ed
#' @import reticulate
#' @export
autoenc_pca_ed <- function(input_size, encoding_size, ...) {
  obj <- daltoolbox::autoenc_base_ed(input_size, encoding_size)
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
  class(obj) <- append("autoenc_pca_ed", class(obj))
  obj
}

#' @exportS3Method fit autoenc_pca_ed
fit.autoenc_pca_ed <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  obj$model <- dp$AutoencPcaEd(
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

#' @exportS3Method transform autoenc_pca_ed
transform.autoenc_pca_ed <- function(obj, data, ...) {
  if (is.null(obj$model)) return(NULL)
  obj$model$transform(data)
}
