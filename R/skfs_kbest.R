#' SelectKBest Feature Selection
#' @title Univariate Statistical Feature Selection (SelectKBest)
#' @description Selects the top `k` numeric predictors using scikit-learn's
#' `SelectKBest` delegated to `pydaltoolboxdp::SkfsKbest` through `reticulate`.
#' @param attribute Target column name.
#' @param k Number of top features to keep (positive integer or `"all"`).
#' @param score_func Scoring function: `"f_classif"` (default), `"f_regression"`,
#' `"mutual_info_classif"`, or `"mutual_info_regression"`.
#' @param cols Optional character vector of candidate predictor columns.
#' @param random_state Optional integer seed for mutual information estimators.
#' @return A `skfs_kbest` transform object.
#' @references
#' Guyon, I., & Elisseeff, A. (2003). An Introduction to Variable and Feature
#' Selection. JMLR, 3:1157-1182.
#' @examples
#' \dontrun{
#' data(iris)
#' fs <- daltoolbox::fit(skfs_kbest("Species", k = 2L, score_func = "f_classif"), iris)
#' out <- daltoolbox::transform(fs, iris)
#' }
#' @import daltoolbox
#' @export
skfs_kbest <- function(attribute,
                       k = 5L,
                       score_func = c("f_classif", "f_regression",
                                      "mutual_info_classif", "mutual_info_regression"),
                       cols = NULL,
                       random_state = 42L) {
  score_func <- match.arg(score_func)
  obj <- daltoolbox::dal_transform()
  obj$attribute <- as.character(attribute)
  obj$k <- if (identical(k, "all")) "all" else as.integer(k)
  obj$score_func <- score_func
  obj$cols <- cols
  obj$random_state <- if (is.null(random_state)) NULL else as.integer(random_state)
  class(obj) <- append("skfs_kbest", class(obj))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method fit skfs_kbest
fit.skfs_kbest <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  data <- daltoolbox::adjust_data.frame(data)
  cols_arg <- if (is.null(obj$cols)) NULL else as.list(as.character(obj$cols))
  obj$model <- dp$SkfsKbest(
    attribute = obj$attribute,
    k = obj$k,
    score_func = obj$score_func,
    cols = cols_arg,
    random_state = obj$random_state
  )
  obj$model$fit(data)
  obj$features <- as.character(unlist(obj$model$features))
  obj
}

#' @import daltoolbox
#' @import reticulate
#' @exportS3Method transform skfs_kbest
transform.skfs_kbest <- function(obj, data, ...) {
  if (is.null(obj$model)) {
    stop("skfs_kbest: call fit() before transform().", call. = FALSE)
  }
  data <- daltoolbox::adjust_data.frame(data)
  as.data.frame(obj$model$transform(data))
}
