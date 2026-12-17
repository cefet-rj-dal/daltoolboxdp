#' @title PCA Autoencoder - Encode
#' @description Creates a tied linear autoencoder whose weights are fitted
#'   analytically to the principal-component subspace.
#'
#' @details
#' The encoder computes `(x - center) W` and the tied decoder computes
#' `z W' + center`, where the columns of `W` are the leading right singular
#' vectors of the centered training matrix (computed via `stats::prcomp()`).
#' The fitted weights are loaded into frozen PyTorch `nn.Linear` layers in
#' `pydaltoolboxdp::AutoencPcaE`, which execute every forward pass using the
#' configured `dtype` and `device`. This achieves the global minimum of squared
#' reconstruction error for a linear bottleneck of rank `encoding_size` with
#' zero gradient epochs.
#'
#' @param input_size Integer. Number of input features per observation.
#' @param encoding_size Integer. Number of retained principal components
#'   (`1 <= encoding_size <= input_size`).
#' @param dtype Character. PyTorch floating-point precision for forward passes,
#'   either `"float32"` (default) or `"float64"`.
#' @param device Character. PyTorch execution device, e.g. `"cpu"` (default) or
#'   `"cuda"`.
#' @param ... Compatibility arguments accepted and ignored, allowing this
#'   analytic encoder to be used by pipelines that also configure iterative
#'   autoencoders.
#'
#' @return An `autoenc_pca_e` object.
#' @references
#' Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer
#' perceptrons and singular value decomposition. Biological Cybernetics,
#' 59(4-5), 291-294. doi:10.1007/BF00332918.
#' Baldi, P., & Hornik, K. (1989). Neural networks and principal
#' component analysis: Learning from examples without local minima.
#' Neural Networks, 2(1), 53-58. doi:10.1016/0893-6080(89)90014-2.
#' Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.).
#' Springer. doi:10.1007/b98835.
#' @importFrom daltoolbox autoenc_base_e
#' @import reticulate
#' @export
autoenc_pca_e <- function(input_size, encoding_size,
                          dtype = "float32", device = "cpu", ...) {
  obj <- daltoolbox::autoenc_base_e(input_size, encoding_size)
  obj$input_size <- as.integer(input_size)
  obj$encoding_size <- as.integer(encoding_size)
  obj$dtype <- as.character(dtype)
  obj$device <- as.character(device)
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
  obj$model <- dp$AutoencPcaE(
    input_size = as.integer(obj$input_size),
    encoding_size = as.integer(obj$encoding_size),
    dtype = obj$dtype,
    device = obj$device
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

#' @exportS3Method transform autoenc_pca_e
transform.autoenc_pca_e <- function(obj, data, ...) {
  if (is.null(obj$model)) return(NULL)
  as.matrix(obj$model$transform(as.matrix(data)))
}
