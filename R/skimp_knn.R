#' KNN Imputation
#' @title K-Nearest Neighbors Imputation
#' @description Imputes missing numeric values using scikit-learn's `KNNImputer`
#' delegated to `pydaltoolboxdp::SkimpKnn` through `reticulate`.
#' @param n_neighbors Number of neighboring samples to use for imputation (integer >= 1).
#' @param weights Weight function: `"uniform"` (default) or `"distance"`.
#' @param cols Optional character vector of numeric columns to impute (default: all numeric columns).
#' @return A `skimp_knn` transform object.
#' @references
#' Troyanskaya, O., et al. (2001). Missing value estimation methods for DNA
#' microarrays. Bioinformatics, 17(6):520-525.
#' @examples
#' \dontrun{
#' data(iris)
#' iris_na <- iris
#' iris_na$Sepal.Length[c(2, 11, 26)] <- NA
#' imp <- daltoolbox::fit(skimp_knn(n_neighbors = 5L), iris_na)
#' out <- daltoolbox::transform(imp, iris_na)
#' }
#' @import daltoolbox
#' @export
skimp_knn <- function(n_neighbors = 5L,
                      weights = c("uniform", "distance"),
                      cols = NULL) {
  weights <- match.arg(weights)
  obj <- daltoolbox::dal_transform()
  obj$n_neighbors <- as.integer(n_neighbors)
  obj$weights <- weights
  obj$cols <- cols
  class(obj) <- append("skimp_knn", class(obj))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method fit skimp_knn
fit.skimp_knn <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  data <- daltoolbox::adjust_data.frame(data)
  cols_arg <- if (is.null(obj$cols)) NULL else as.list(as.character(obj$cols))
  obj$model <- dp$SkimpKnn(
    n_neighbors = obj$n_neighbors,
    weights = obj$weights,
    cols = cols_arg
  )
  obj$model$fit(data)
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method transform skimp_knn
transform.skimp_knn <- function(obj, data, ...) {
  if (is.null(obj$model)) {
    stop("skimp_knn: call fit() before transform().", call. = FALSE)
  }
  data <- daltoolbox::adjust_data.frame(data)
  as.data.frame(obj$model$transform(data))
}
