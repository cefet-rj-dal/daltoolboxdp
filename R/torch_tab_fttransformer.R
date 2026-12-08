#' @title PyTorch Tabular FT-Transformer
#' @description Feature Tokenizer + Transformer (FT-Transformer) classifier and regressor for mixed
#'   numerical and categorical tabular data, with unified training strategies and a Python/PyTorch
#'   backend.
#'
#' @details
#' Implements the FT-Transformer architecture of Gorishniy et al. (2021): numerical features are
#' tokenized via per-feature affine projections and categorical features via learnable embeddings,
#' prepended with a `[CLS]` token and encoded through pre-norm Transformer encoder layers.
#' Non-numeric predictor columns are automatically detected as categorical unless `cat_cols` is
#' specified explicitly; unseen categories at inference time map safely to index `0`.
#'
#' When `slevels` is provided, the object inherits from `daltoolbox::classification()` and
#' `predict()` returns a data frame of class probabilities in `slevels` order. When `slevels` is
#' `NULL`, the object inherits from `daltoolbox::regression()` and `predict()` returns a numeric
#' vector.
#'
#' @references
#' Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting
#' Deep Learning Models for Tabular Data. Advances in Neural Information
#' Processing Systems (NeurIPS 2021), 34. Vaswani, A., Shazeer, N., Parmar, N.,
#' Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).
#' Attention Is All You Need. Advances in Neural Information Processing Systems
#' (NeurIPS 2017), 30. Paszke, A., et al. (2019). PyTorch. NeurIPS 32.
#' @param attribute Target attribute name.
#' @param slevels Optional vector with valid class labels. When provided, creates a classification
#'   model; when `NULL`, creates a regression model.
#' @param preprocess Optional preprocessing object.
#' @param cat_cols Optional character vector naming categorical predictor columns. If `NULL`,
#'   non-numeric predictor columns are detected automatically.
#' @param d_token Integer. Token embedding dimension (`d_token` must be divisible by `nhead`).
#'   Default is `16L`.
#' @param nhead Integer. Number of multi-head self-attention heads. Default is `2L`.
#' @param num_layers Integer. Number of Transformer encoder layers. Default is `2L`.
#' @param dim_feedforward Integer. Feedforward dimension inside each Transformer encoder layer.
#'   Default is `32L`.
#' @param num_classes Optional integer. Number of classes (classification mode only). Defaults to
#'   `length(slevels)`.
#' @param dropout Numeric. Dropout rate inside the Transformer encoder. Default is `0.1`.
#' @param activation Character. Feedforward activation function in the Transformer encoder. One of
#'   `"gelu"` or `"relu"`.
#' @param output_activation Character. Output activation for regression mode. One of
#'   `"none"`, `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.
#' @param epochs Integer. Maximum number of epochs. Default is `100L`.
#' @param lr Numeric. Optimizer learning rate.
#' @param validation_strategy Character. One of `static` or `dynamic`.
#' @param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#' @param negative_slope Numeric. Negative slope used when needed by output activations.
#' @param val_ratio Numeric. Validation fraction used when validation is enabled.
#' @param batch_size Integer. Mini-batch size.
#' @param patience Integer. Early stopping patience.
#' @param min_delta Numeric. Minimum improvement to reset early stopping.
#' @param sma_window Integer. Window size used by `sma`.
#' @param ema_alpha Numeric. Smoothing factor used by `ema`.
#' @param test_window Integer. Window size used by `h`.
#' @param p_value Numeric. Significance threshold used by `h`.
#' @param weight_decay Numeric. L2 regularization.
#' @param reshuffle_freq Integer. Epoch interval for resampling dynamic validation splits. Default is 1.
#' @param incremental Logical. Whether repeated calls to `fit()` continue training from existing weights (`TRUE`, default) or reinitialize the model from scratch (`FALSE`).
#' @return A `torch_tab_fttransformer` object (inheriting from `classification` when `slevels` is
#'   supplied, or `regression` when `slevels` is `NULL`).
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' cla <- torch_tab_fttransformer(
#'   attribute = "Species",
#'   slevels = levels(iris$Species),
#'   d_token = 16L,
#'   nhead = 2L,
#'   num_layers = 2L,
#'   epochs = 50L
#' )
#' reg <- torch_tab_fttransformer(
#'   attribute = "medv",
#'   d_token = 16L,
#'   nhead = 2L,
#'   num_layers = 2L,
#'   epochs = 50L
#' )
#' }
#' @import daltoolbox
#' @import reticulate
#' @export
torch_tab_fttransformer <- function(attribute,
                                    slevels = NULL,
                                    preprocess = NA,
                                    cat_cols = NULL,
                                    d_token = 16L,
                                    nhead = 2L,
                                    num_layers = 2L,
                                    dim_feedforward = 32L,
                                    num_classes = if (is.null(slevels)) NULL else length(slevels),
                                    dropout = 0.1,
                                    activation = c("gelu", "relu"),
                                    output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
                                    epochs = 100L,
                                    lr = 1e-3,
                                    validation_strategy = c("static", "dynamic"),
                                    stopping_rule = c("none", "patience", "sma", "ema", "h"),
                                    negative_slope = 0.01,
                                    val_ratio = 0.33,
                                    batch_size = 1L,
                                    patience = 3L,
                                    min_delta = 0,
                                    sma_window = 30L,
                                    ema_alpha = 0.2,
                                    test_window = 30L,
                                    p_value = 0.05,
                                    weight_decay = 0,
                                    reshuffle_freq = 1,
                                    incremental = TRUE) {
  activation <- match.arg(activation)
  output_activation <- match.arg(output_activation)
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)

  is_classification <- !is.null(slevels)
  obj <- if (is_classification) classification(attribute, slevels) else regression(attribute)
  cobj <- class(obj)
  objex <- list(
    task = if (is_classification) "classification" else "regression",
    preprocess = preprocess,
    cat_cols = if (is.null(cat_cols)) NULL else as.character(cat_cols),
    d_token = as.integer(d_token),
    nhead = as.integer(nhead),
    num_layers = as.integer(num_layers),
    dim_feedforward = as.integer(dim_feedforward),
    num_classes = if (is.null(num_classes)) NULL else as.integer(num_classes),
    dropout = as.numeric(dropout),
    activation = activation,
    output_activation = output_activation,
    epochs = as.integer(epochs),
    lr = as.numeric(lr),
    validation_strategy = validation_strategy,
    stopping_rule = stopping_rule,
    negative_slope = as.numeric(negative_slope),
    val_ratio = as.numeric(val_ratio),
    batch_size = as.integer(batch_size),
    patience = as.integer(patience),
    min_delta = as.numeric(min_delta),
    sma_window = as.integer(sma_window),
    ema_alpha = as.numeric(ema_alpha),
    test_window = as.integer(test_window),
    p_value = as.numeric(p_value),
    weight_decay = as.numeric(weight_decay),
    reshuffle_freq = as.integer(reshuffle_freq),
    incremental = as.logical(incremental),
    model = NULL,
    classes_ = NULL,
    preprocess_model = NULL
  )
  obj <- c(obj, objex)
  class(obj) <- c("torch_tab_fttransformer", cobj)
  obj
}

#' @exportS3Method fit torch_tab_fttransformer
fit.torch_tab_fttransformer <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()
  py_cat_cols <- if (is.null(obj$cat_cols)) NULL else as.list(obj$cat_cols)

  if (identical(obj$task, "classification")) {
    df_train <- adjust_data.frame(data)
    df_train[, obj$attribute] <- adjust_factor(df_train[, obj$attribute], obj$ilevels, obj$slevels)
    obj$x <- setdiff(colnames(df_train), obj$attribute)

    if (is.null(obj$model)) {
      obj$model <- dp$TorchTabFtTransformer(
        attribute = obj$attribute,
        slevels = obj$slevels,
        cat_cols = py_cat_cols,
        d_token = obj$d_token,
        nhead = obj$nhead,
        num_layers = obj$num_layers,
        dim_feedforward = obj$dim_feedforward,
        num_classes = obj$num_classes,
        dropout = obj$dropout,
        activation = obj$activation,
        validation_strategy = obj$validation_strategy,
        stopping_rule = obj$stopping_rule,
        negative_slope = obj$negative_slope,
        epochs = obj$epochs,
        lr = obj$lr,
        batch_size = obj$batch_size,
        val_ratio = obj$val_ratio,
        patience = obj$patience,
        min_delta = obj$min_delta,
        sma_window = obj$sma_window,
        ema_alpha = obj$ema_alpha,
        test_window = obj$test_window,
        p_value = obj$p_value,
        weight_decay = obj$weight_decay,
        reshuffle_freq = obj$reshuffle_freq,
        incremental = isTRUE(obj$incremental)
      )
    } else {
      obj <- .sync_py_model(obj)
    }

    obj$model$fit(df_train)
    obj$classes_ <- obj$model$classes_
  } else {
    prepared_fit <- daltoolbox::predictor_prepare_fit(obj, data)
    obj <- prepared_fit$obj
    df_train <- prepared_fit$data
    prepared <- torch_reg_prepare_features(obj, df_train, fit_preprocess = TRUE)
    obj <- prepared$obj
    x_train <- prepared$x

    if (is.null(obj$model)) {
      obj$model <- dp$TorchTabFtTransformer(
        attribute = obj$attribute,
        slevels = NULL,
        cat_cols = py_cat_cols,
        d_token = obj$d_token,
        nhead = obj$nhead,
        num_layers = obj$num_layers,
        dim_feedforward = obj$dim_feedforward,
        dropout = obj$dropout,
        activation = obj$activation,
        output_activation = obj$output_activation,
        validation_strategy = obj$validation_strategy,
        stopping_rule = obj$stopping_rule,
        negative_slope = obj$negative_slope,
        epochs = obj$epochs,
        lr = obj$lr,
        batch_size = obj$batch_size,
        val_ratio = obj$val_ratio,
        patience = obj$patience,
        min_delta = obj$min_delta,
        sma_window = obj$sma_window,
        ema_alpha = obj$ema_alpha,
        test_window = obj$test_window,
        p_value = obj$p_value,
        weight_decay = obj$weight_decay,
        reshuffle_freq = obj$reshuffle_freq,
        incremental = isTRUE(obj$incremental)
      )
    } else {
      obj <- .sync_py_model(obj)
    }

    train_data <- cbind(x_train, df_train[, obj$attribute, drop = FALSE])
    obj$model$fit(train_data)
  }

  obj$train_loss_hist <- obj$model$train_loss_hist
  obj$val_loss_hist <- obj$model$val_loss_hist
  obj$epochs_done <- obj$model$epochs_done
  obj
}

#' @export
predict.torch_tab_fttransformer <- function(object, x, ...) {
  df_test <- adjust_data.frame(x)
  df_test <- df_test[, object$x, drop = FALSE]
  if (identical(object$task, "classification")) {
    return(as.data.frame(object$model$predict(as.data.frame(df_test))))
  }
  prepared <- torch_reg_prepare_features(object, df_test, fit_preprocess = FALSE)
  as.numeric(object$model$predict(prepared$x))
}
