#' Model-Based Feature Selection (SelectFromModel)
#' @title Model-Based Feature Selection
#' @description Selects features by importance/coefficient threshold using scikit-learn's
#' `SelectFromModel` delegated to `pydaltoolboxdp::SkfsModel` through `reticulate`.
#' @param attribute Target column name.
#' @param threshold Optional importance threshold (`NULL`, numeric, or string such as `"mean"`).
#' @param max_features Optional maximum number of features to select.
#' @param estimator Base estimator family: `"random_forest"` (default) or `"lasso"`.
#' @param cols Optional character vector of candidate predictor columns.
#' @param random_state Optional integer seed for deterministic fitting.
#' @return A `skfs_model` transform object.
#' @references
#' Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso.
#' JRSS-B, 58(1):267-288.
#'
#' Breiman, L. (2001). Random Forests. Machine Learning, 45(1):5-32.
#' @examples
#' \dontrun{
#' data(iris)
#' fs <- daltoolbox::fit(skfs_model("Species", max_features = 2L), iris)
#' out <- daltoolbox::transform(fs, iris)
#' }
#' @import daltoolbox
#' @export
skfs_model <- function(attribute,
                       threshold = NULL,
                       max_features = NULL,
                       estimator = c("random_forest", "lasso"),
                       cols = NULL,
                       random_state = 42L) {
  estimator <- match.arg(estimator)
  obj <- daltoolbox::dal_transform()
  obj$attribute <- as.character(attribute)
  obj$threshold <- threshold
  obj$max_features <- if (is.null(max_features)) NULL else as.integer(max_features)
  obj$estimator <- estimator
  obj$cols <- cols
  obj$random_state <- if (is.null(random_state)) NULL else as.integer(random_state)
  class(obj) <- append("skfs_model", class(obj))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method fit skfs_model
fit.skfs_model <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  data <- daltoolbox::adjust_data.frame(data)
  cols_arg <- if (is.null(obj$cols)) NULL else as.list(as.character(obj$cols))
  obj$model <- dp$SkfsModel(
    attribute = obj$attribute,
    threshold = obj$threshold,
    max_features = obj$max_features,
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
#' @exportS3Method transform skfs_model
transform.skfs_model <- function(obj, data, ...) {
  if (is.null(obj$model)) {
    stop("skfs_model: call fit() before transform().", call. = FALSE)
  }
  data <- daltoolbox::adjust_data.frame(data)
  as.data.frame(obj$model$transform(data))
}
