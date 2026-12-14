#' Recursive Feature Elimination (RFE)
#' @title Recursive Feature Elimination
#' @description Selects features recursively using scikit-learn's `RFE`
#' delegated to `pydaltoolboxdp::SkfsRfe` through `reticulate`.
#' @param attribute Target column name.
#' @param n_features_to_select Number (or fraction) of features to retain (`NULL` = half).
#' @param step Number or fraction of features removed per iteration.
#' @param estimator Base estimator family: `"random_forest"` (default) or `"linear"`.
#' @param cols Optional character vector of candidate predictor columns.
#' @param random_state Optional integer seed for deterministic fitting.
#' @return A `skfs_rfe` transform object.
#' @references
#' Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene Selection for
#' Cancer Classification using Support Vector Machines. Machine Learning, 46(1-3):389-422.
#' @examples
#' \dontrun{
#' data(iris)
#' fs <- daltoolbox::fit(skfs_rfe("Species", n_features_to_select = 2L), iris)
#' out <- daltoolbox::transform(fs, iris)
#' }
#' @import daltoolbox
#' @export
skfs_rfe <- function(attribute,
                     n_features_to_select = NULL,
                     step = 1L,
                     estimator = c("random_forest", "linear"),
                     cols = NULL,
                     random_state = 42L) {
  estimator <- match.arg(estimator)
  obj <- daltoolbox::dal_transform()
  obj$attribute <- as.character(attribute)
  obj$n_features_to_select <- if (is.null(n_features_to_select)) {
    NULL
  } else if (n_features_to_select >= 1) {
    as.integer(n_features_to_select)
  } else {
    as.numeric(n_features_to_select)
  }
  obj$step <- if (step >= 1) as.integer(step) else as.numeric(step)
  obj$estimator <- estimator
  obj$cols <- cols
  obj$random_state <- if (is.null(random_state)) NULL else as.integer(random_state)
  class(obj) <- append("skfs_rfe", class(obj))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method fit skfs_rfe
fit.skfs_rfe <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  data <- daltoolbox::adjust_data.frame(data)
  cols_arg <- if (is.null(obj$cols)) NULL else as.list(as.character(obj$cols))
  obj$model <- dp$SkfsRfe(
    attribute = obj$attribute,
    n_features_to_select = obj$n_features_to_select,
    step = obj$step,
    estimator = obj$estimator,
    cols = cols_arg,
    random_state = obj$random_state
  )
  obj$model$fit(data)
  obj$features <- as.character(unlist(obj$model$features))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method transform skfs_rfe
transform.skfs_rfe <- function(obj, data, ...) {
  if (is.null(obj$model)) {
    stop("skfs_rfe: call fit() before transform().", call. = FALSE)
  }
  data <- daltoolbox::adjust_data.frame(data)
  as.data.frame(obj$model$transform(data))
}
