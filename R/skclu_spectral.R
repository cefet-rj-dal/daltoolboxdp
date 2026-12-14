#' Spectral Clustering
#' @title Spectral Clustering
#' @description Implements Spectral Clustering using scikit-learn's
#' `SpectralClustering` delegated to `pydaltoolboxdp::SkcluSpectral` through `reticulate`.
#' @param n_clusters Number of clusters to form (integer >= 2).
#' @param affinity Affinity matrix construction method: `"rbf"` (default) or
#' `"nearest_neighbors"`.
#' @param gamma Kernel coefficient for the RBF affinity.
#' @param n_neighbors Number of neighbors when `affinity = "nearest_neighbors"`.
#' @param assign_labels Label assignment strategy in embedding space: `"kmeans"`
#' (default), `"discretize"`, or `"cluster_qr"`.
#' @param random_state Optional integer seed for deterministic execution (default: `42L`).
#' @return A `skclu_spectral` clusterer object.
#' @references
#' Ng, A. Y., Jordan, M. I., & Weiss, Y. (2001). On Spectral Clustering: Analysis
#' and an Algorithm. NeurIPS 2001, 849-856.
#'
#' Von Luxburg, U. (2007). A Tutorial on Spectral Clustering. Statistics and
#' Computing, 17(4):395-416.
#' @examples
#' \dontrun{
#' data(iris)
#' model <- skclu_spectral(n_clusters = 3, gamma = 1.0, random_state = 42L)
#' model <- daltoolbox::fit(model, iris[, 1:4])
#' clu <- daltoolbox::cluster(model, iris[, 1:4])
#' table(clu, iris$Species)
#' }
#' @import daltoolbox
#' @export
skclu_spectral <- function(n_clusters = 3L,
                           affinity = c("rbf", "nearest_neighbors"),
                           gamma = 1.0,
                           n_neighbors = 10L,
                           assign_labels = c("kmeans", "discretize", "cluster_qr"),
                           random_state = 42L) {
  affinity <- match.arg(affinity)
  assign_labels <- match.arg(assign_labels)
  if (!is.numeric(n_clusters) || length(n_clusters) != 1 || n_clusters < 2) {
    stop("skclu_spectral: n_clusters must be at least 2.", call. = FALSE)
  }

  obj <- daltoolbox::clusterer()
  utils <- obj$clu_utils
  obj$n_clusters <- as.integer(n_clusters)
  obj$affinity <- affinity
  obj$gamma <- as.numeric(gamma)
  obj$n_neighbors <- as.integer(n_neighbors)
  obj$assign_labels <- assign_labels
  obj$random_state <- if (is.null(random_state)) NULL else as.integer(random_state)
  obj$eval_external <- list(utils$metric_entropy, utils$metric_purity, utils$metric_adjusted_rand_index)

  class(obj) <- append("skclu_spectral", class(obj))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method fit skclu_spectral
fit.skclu_spectral <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  data <- daltoolbox::adjust_data.frame(data)
  obj$train_data <- data
  obj$model <- dp$SkcluSpectral(
    n_clusters = obj$n_clusters,
    affinity = obj$affinity,
    gamma = obj$gamma,
    n_neighbors = obj$n_neighbors,
    assign_labels = obj$assign_labels,
    random_state = obj$random_state
  )
  obj$model$fit(data)
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method cluster skclu_spectral
cluster.skclu_spectral <- function(obj, data, ...) {
  if (is.null(obj$model)) {
    stop("skclu_spectral: call fit() before cluster().", call. = FALSE)
  }
  data <- daltoolbox::adjust_data.frame(data)
  if (!identical(data, obj$train_data)) {
    stop("skclu_spectral does not support clustering new data after fit().", call. = FALSE)
  }
  raw_labels <- as.integer(obj$model$cluster(data))
  # Convert 0-based Python labels (0..k-1) to 1-based R labels (1..k)
  clu <- raw_labels + 1L
  clu
}
