#' Tree Boosting
#' @title Gradient Boosting Classifier
#' @description Implements a classifier using the Gradient Boosting algorithm.
#' Wraps scikit-learn's `GradientBoostingClassifier` through `reticulate`.
#' @param attribute Target attribute name for model building.
#' @param slevels Possible values for the target classification.
#' @param n_estimators Number of boosting stages to perform.
#' @param learning_rate Learning rate that shrinks the contribution of each tree.
#' @param max_depth Maximum depth of the individual regression estimators.
#' @param subsample Fraction of samples used to fit each stage.
#' @param min_samples_split Minimum number of samples required to split an internal node.
#' @param min_samples_leaf Minimum number of samples required to be at a leaf node.
#' @param loss Loss function to be optimized. One of `"log_loss"` or `"exponential"`.
#' @param incremental Logical. Whether repeated calls to `fit()` append `n_estimators` boosting stages via `warm_start = TRUE` (`TRUE`, default) or retrain from scratch (`FALSE`).
#' @return A `skcla_gb` classifier object.
#'
#' @references
#' Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting
#' Machine. Annals of Statistics, 29(5):1189-1232.
#' @examples
#' \dontrun{
#' data(iris)
#' clf <- skcla_gb(
#'   attribute = "Species",
#'   slevels = levels(iris$Species),
#'   n_estimators = 150,
#'   learning_rate = 0.05
#' )
#' clf <- daltoolbox::fit(clf, iris)
#' pred <- predict(clf, iris)
#' table(pred, iris$Species)
#' }
#' @import daltoolbox
#' @export
skcla_gb <- function(attribute, slevels,
                     n_estimators = 100,
                     learning_rate = 0.1,
                     max_depth = 3,
                     subsample = 1,
                     min_samples_split = 2,
                     min_samples_leaf = 1,
                     loss = c("log_loss", "exponential"),
                     incremental = TRUE) {
  loss <- match.arg(loss)

  obj <- classification(attribute, slevels)
  cobj <- class(obj)
  objex <- list(
    n_estimators = as.integer(n_estimators),
    learning_rate = as.numeric(learning_rate),
    max_depth = as.integer(max_depth),
    subsample = as.numeric(subsample),
    min_samples_split = as.integer(min_samples_split),
    min_samples_leaf = as.integer(min_samples_leaf),
    loss = loss,
    incremental = as.logical(incremental)
  )
  obj <- c(obj, objex)
  class(obj) <- c("skcla_gb", cobj)
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method fit skcla_gb
fit.skcla_gb <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  if (is.null(obj$model)) {
    obj$model <- dp$SkclaGb(
      attribute = obj$attribute,
      slevels = obj$slevels,
      n_estimators = obj$n_estimators,
      learning_rate = obj$learning_rate,
      max_depth = obj$max_depth,
      subsample = obj$subsample,
      min_samples_split = obj$min_samples_split,
      min_samples_leaf = obj$min_samples_leaf,
      loss = obj$loss,
      incremental = isTRUE(obj$incremental)
    )
  } else {
    obj <- .sync_py_model(obj)
  }

  prepared <- prepare_skcla_fit(obj, data)
  obj <- prepared$obj
  data <- prepared$data
  obj$model$fit(data)

  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method predict skcla_gb
predict.skcla_gb  <- function(object, x, ...) {
  x <- prepare_skcla_predict_data(object, x)
  as.data.frame(object$model$predict(x))
}
