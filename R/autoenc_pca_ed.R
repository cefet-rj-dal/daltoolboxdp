#' @title PCA Autoencoder - Encode-Decode
#' @description Creates the reconstruction form of the analytically fitted,
#'   tied linear PCA autoencoder.
#'
#' @inheritParams autoenc_pca_e
#' @return An `autoenc_pca_ed` object.
#' @references
#' Baldi, P., & Hornik, K. (1989). Neural networks and principal
#' component analysis: Learning from examples without local minima.
#' Neural Networks, 2(1), 53-58. doi:10.1016/0893-6080(89)90014-2.
#' Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.).
#' Springer. doi:10.1007/b98835.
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
  matrix_data <- as.matrix(data)
  obj$pca <- stats::prcomp(
    matrix_data, center = TRUE, scale. = FALSE, rank. = obj$encoding_size
  )
  obj$center <- as.numeric(obj$pca$center)
  obj$components <- as.matrix(
    obj$pca$rotation[, seq_len(obj$encoding_size), drop = FALSE]
  )
  obj$explained_variance <- obj$pca$sdev[seq_len(obj$encoding_size)]^2
  obj$explained_variance_ratio <- obj$explained_variance /
    sum(obj$pca$sdev^2)
  scores <- stats::predict(obj$pca, newdata = matrix_data)[
    , seq_len(obj$encoding_size), drop = FALSE
  ]
  reconstructed <- sweep(
    scores %*% t(obj$components), 2L, obj$center, "+"
  )
  loss <- mean((matrix_data - reconstructed)^2)
  dp <- .pydaltoolboxdp_module()
  obj$model <- dp$AutoencPcaEd(
    input_size = as.integer(obj$input_size),
    encoding_size = as.integer(obj$encoding_size)
  )
  obj$model$set_fitted_parameters(
    mean = obj$center,
    components = obj$components,
    explained_variance = obj$explained_variance,
    explained_variance_ratio = obj$explained_variance_ratio,
    train_loss = loss
  )
  obj$train_loss <- loss
  obj$val_loss <- numeric(0)
  obj
}

#' @exportS3Method transform autoenc_pca_ed
transform.autoenc_pca_ed <- function(obj, data, ...) {
  if (is.null(obj$pca)) return(NULL)
  scores <- stats::predict(obj$pca, newdata = as.matrix(data))[
    , seq_len(obj$encoding_size), drop = FALSE
  ]
  sweep(scores %*% t(obj$components), 2L, obj$center, "+")
}
