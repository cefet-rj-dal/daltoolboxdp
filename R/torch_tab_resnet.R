#' @title PyTorch Tabular ResNet
#' @description Tabular ResNet classifier and regressor with pre-normalized dense residual blocks,
#'   unified training strategies, and a Python/PyTorch backend.
#'
#' @details
#' Implements the tabular ResNet architecture of Gorishniy et al. (2021): an initial linear
#' projection followed by `num_blocks` pre-normalized dense residual blocks and a prediction head.
#' When `slevels` is provided, the object inherits from `daltoolbox::classification()` and
#' `predict()` returns a data frame of class probabilities in `slevels` order. When `slevels` is
#' `NULL`, the object inherits from `daltoolbox::regression()` and `predict()` returns a numeric
#' vector.
#'
#' @references
#' Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting
#' Deep Learning Models for Tabular Data. Advances in Neural Information
#' Processing Systems (NeurIPS 2021), 34. He, K., Zhang, X., Ren, S., & Sun, J.
#' (2016). Deep Residual Learning for Image Recognition. Proceedings of the
#' IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2016),
#' pp. 770–778. Paszke, A., et al. (2019). PyTorch. NeurIPS 32.
#' @param attribute Target attribute name.
#' @param slevels Optional vector with valid class labels. When provided, creates a classification
#'   model; when `NULL`, creates a regression model.
#' @param preprocess Optional preprocessing object.
#' @param input_size Optional integer. Number of input attributes. When omitted (`NA`), inferred
#'   from the training data.
#' @param d_block Integer. Width of the residual blocks. Default is `64L`.
#' @param num_blocks Integer. Number of dense residual blocks. Default is `2L`.
#' @param d_hidden Optional integer. Inner hidden width inside each residual block. If `NULL`,
#'   defaults to `d_block`.
#' @param num_classes Optional integer. Number of classes (classification mode only). Defaults to
#'   `length(slevels)`.
#' @param dropout Numeric. Dropout rate applied after the block activation. Default is `0.2`.
#' @param residual_dropout Optional numeric. Dropout rate applied before the residual skip
#'   addition. If `NULL`, defaults to `dropout`.
#' @param activation Character. Hidden activation function. One of
#'   `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.
#' @param output_activation Character. Output activation for regression mode. One of
#'   `"none"`, `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.
#' @param normalization Character. Normalization layer inside each residual block and head. One of
#'   `"layer"`, `"batch"`, or `"none"`. Default is `"layer"`.
#' @param init_method Character. Weight initialization strategy. One of
#'   `"default"`, `"xavier_uniform"`, `"xavier_normal"`, `"kaiming_uniform"`, or `"kaiming_normal"`.
#' @param epochs Integer. Maximum number of epochs. Default is `100L`.
#' @param lr Numeric. Optimizer learning rate.
#' @param validation_strategy Character. One of `static` or `dynamic`.
#' @param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#' @param negative_slope Numeric. Negative slope used when `activation = "leaky_relu"`.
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
#' @return A `torch_tab_resnet` object (inheriting from `classification` when `slevels` is supplied,
#'   or `regression` when `slevels` is `NULL`).
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' cla <- torch_tab_resnet(
#'   attribute = "Species",
#'   slevels = levels(iris$Species),
#'   d_block = 32L,
#'   num_blocks = 2L,
#'   epochs = 50L
#' )
#' reg <- torch_tab_resnet(
#'   attribute = "medv",
#'   d_block = 32L,
#'   num_blocks = 2L,
#'   epochs = 50L
#' )
#' }
#' @import daltoolbox
#' @import reticulate
#' @export
torch_tab_resnet <- function(attribute,
                             slevels = NULL,
                             preprocess = NA,
                             input_size = NA,
                             d_block = 64L,
                             num_blocks = 2L,
                             d_hidden = NULL,
                             num_classes = if (is.null(slevels)) NULL else length(slevels),
                             dropout = 0.2,
                             residual_dropout = NULL,
                             activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
                             output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
                             normalization = c("layer", "batch", "none"),
                             init_method = c("default", "xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal"),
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
  normalization <- match.arg(normalization)
  init_method <- match.arg(init_method)
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)

  is_classification <- !is.null(slevels)
  obj <- if (is_classification) classification(attribute, slevels) else regression(attribute)
  cobj <- class(obj)
  objex <- list(
    task = if (is_classification) "classification" else "regression",
    preprocess = preprocess,
    input_size = if (length(input_size) == 1 && !is.na(input_size)) as.integer(input_size) else NA_integer_,
    d_block = as.integer(d_block),
    num_blocks = as.integer(num_blocks),
    d_hidden = if (is.null(d_hidden)) NULL else as.integer(d_hidden),
    num_classes = if (is.null(num_classes)) NULL else as.integer(num_classes),
    dropout = as.numeric(dropout),
    residual_dropout = if (is.null(residual_dropout)) NULL else as.numeric(residual_dropout),
    activation = activation,
    output_activation = output_activation,
    normalization = normalization,
    init_method = init_method,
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
  class(obj) <- c("torch_tab_resnet", cobj)
  obj
}

#' @exportS3Method fit torch_tab_resnet
fit.torch_tab_resnet <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()

  if (identical(obj$task, "classification")) {
    df_train <- adjust_data.frame(data)
    df_train[, obj$attribute] <- adjust_factor(df_train[, obj$attribute], obj$ilevels, obj$slevels)
    obj$x <- setdiff(colnames(df_train), obj$attribute)
    inferred_input_size <- length(obj$x)
    if (is.na(obj$input_size)) {
      obj$input_size <- as.integer(inferred_input_size)
    } else if (obj$input_size != inferred_input_size) {
      stop(sprintf(
        "torch_tab_resnet: input_size = %s, but the fitted predictor set has %s attributes.",
        obj$input_size,
        inferred_input_size
      ), call. = FALSE)
    }

    if (is.null(obj$model)) {
      obj$model <- dp$TorchTabResnet(
        attribute = obj$attribute,
        slevels = obj$slevels,
        input_size = obj$input_size,
        d_block = obj$d_block,
        num_blocks = obj$num_blocks,
        d_hidden = obj$d_hidden,
        num_classes = obj$num_classes,
        dropout = obj$dropout,
        residual_dropout = obj$residual_dropout,
        activation = obj$activation,
        normalization = obj$normalization,
        init_method = obj$init_method,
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
    inferred_input_size <- ncol(x_train)

    if (is.na(obj$input_size)) {
      obj$input_size <- as.integer(inferred_input_size)
    } else if (obj$input_size != inferred_input_size) {
      stop(sprintf(
        "torch_tab_resnet: input_size = %s, but the fitted predictor set has %s attributes.",
        obj$input_size,
        inferred_input_size
      ), call. = FALSE)
    }

    if (is.null(obj$model)) {
      obj$model <- dp$TorchTabResnet(
        attribute = obj$attribute,
        slevels = NULL,
        input_size = obj$input_size,
        d_block = obj$d_block,
        num_blocks = obj$num_blocks,
        d_hidden = obj$d_hidden,
        dropout = obj$dropout,
        residual_dropout = obj$residual_dropout,
        activation = obj$activation,
        output_activation = obj$output_activation,
        normalization = obj$normalization,
        init_method = obj$init_method,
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
predict.torch_tab_resnet <- function(object, x, ...) {
  df_test <- adjust_data.frame(x)
  df_test <- df_test[, object$x, drop = FALSE]
  if (identical(object$task, "classification")) {
    return(as.data.frame(object$model$predict(as.data.frame(df_test))))
  }
  prepared <- torch_reg_prepare_features(object, df_test, fit_preprocess = FALSE)
  as.numeric(object$model$predict(prepared$x))
}
