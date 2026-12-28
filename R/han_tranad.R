#' @title TranAD Anomaly Detector
#' @description Deep Transformer anomaly detector (TranAD) with focus-score conditioned
#'   two-phase reconstruction over sliding windows, following the Harbinger contract and backed
#'   by Python/PyTorch.
#'
#' @details
#' Implements the TranAD architecture of Tuli et al. (2022) via `pydaltoolboxdp::HanTranAd`.
#' Phase 1 reconstructs normalized sliding windows with zero focus score; the resulting squared
#' reconstruction error conditions Phase 2 to amplify anomalous deviations. The combined
#' two-phase reconstruction score feeds the Harbinger deviation, filtering, and selection
#' pipeline. Supports incremental learning (`incremental = TRUE` by default).
#'
#' @references
#' Tuli, S., Casale, G., & Jennings, N. R. (2022). TranAD: Deep Transformer
#' Networks for Anomaly Detection in Multivariate Time Series Data. Proceedings
#' of the VLDB Endowment, 15(6), 1201–1214. Vaswani, A., Shazeer, N., Parmar,
#' N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I.
#' (2017). Attention Is All You Need. Advances in Neural Information Processing
#' Systems (NeurIPS 2017), 30. Salles, R., et al. (2020). Harbinger: Um
#' framework para integração e análise de métodos de detecção de eventos em
#' séries temporais. SBBD.
#' @param input_size Integer. Sliding-window length. Default is `10L`.
#' @param d_model Integer. Transformer embedding dimension (`d_model` must be divisible by
#'   `nhead`). Default is `16L`.
#' @param nhead Integer. Number of multi-head attention heads. Default is `2L`.
#' @param num_layers Integer. Number of Transformer encoder layers. Default is `1L`.
#' @param dim_feedforward Integer. Feedforward dimension inside each Transformer layer. Default is `32L`.
#' @param dropout Numeric. Dropout probability in Transformer layers. Default is `0`.
#' @param activation Character. Transformer activation function. One of `"gelu"` or `"relu"`.
#' @param epochs Integer. Maximum number of training epochs. Default is `20L`.
#' @param lr Numeric. Optimizer learning rate. Default is `0.001`.
#' @param batch_size Integer. Mini-batch size. Default is `16L`.
#' @param validation_strategy Character. One of `static` or `dynamic`.
#' @param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#' @param val_ratio Numeric. Validation fraction used when validation is enabled.
#' @param patience Integer. Early stopping patience.
#' @param min_delta Numeric. Minimum improvement to reset early stopping.
#' @param sma_window Integer. Window size used by `sma`.
#' @param ema_alpha Numeric. Smoothing factor used by `ema`.
#' @param test_window Integer. Window size used by `h`.
#' @param p_value Numeric. Significance threshold used by `h`.
#' @param reshuffle_freq Integer. Epoch interval for resampling dynamic validation splits. Default is 1.
#' @param incremental Logical. Whether repeated calls to `fit()` continue training from existing weights (`TRUE`, default) or reinitialize the model from scratch (`FALSE`).
#' @return A `han_tranad` object compatible with `daltoolbox::fit()` and `harbinger::detect()`.
#' @examples
#' \dontrun{
#' library(daltoolbox)
#' library(daltoolboxdp)
#' library(harbinger)
#' data(examples_anomalies)
#' dataset <- examples_anomalies$point_anomaly
#' model <- han_tranad(input_size = 6L, epochs = 10L)
#' model <- fit(model, dataset$serie)
#' detection <- detect(model, dataset$serie)
#' }
#' @import daltoolbox
#' @import reticulate
#' @export
han_tranad <- function(input_size = 10L,
                       d_model = 16L,
                       nhead = 2L,
                       num_layers = 1L,
                       dim_feedforward = 32L,
                       dropout = 0,
                       activation = c("gelu", "relu"),
                       epochs = 20L,
                       lr = 0.001,
                       batch_size = 16L,
                       validation_strategy = c("static", "dynamic"),
                       stopping_rule = c("none", "patience", "sma", "ema", "h"),
                       val_ratio = 0.33,
                       patience = 3L,
                       min_delta = 0,
                       sma_window = 30L,
                       ema_alpha = 0.2,
                       test_window = 30L,
                       p_value = 0.05,
                       reshuffle_freq = 1L,
                       incremental = TRUE) {
  activation <- match.arg(activation)
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)

  obj <- if (requireNamespace("harbinger", quietly = TRUE)) {
    harbinger::harbinger()
  } else {
    daltoolbox::dal_base()
  }
  obj$input_size <- as.integer(input_size)
  obj$d_model <- as.integer(d_model)
  obj$nhead <- as.integer(nhead)
  obj$num_layers <- as.integer(num_layers)
  obj$dim_feedforward <- as.integer(dim_feedforward)
  obj$dropout <- as.numeric(dropout)
  obj$activation <- activation
  obj$epochs <- as.integer(epochs)
  obj$lr <- as.numeric(lr)
  obj$batch_size <- as.integer(batch_size)
  obj$validation_strategy <- validation_strategy
  obj$stopping_rule <- stopping_rule
  obj$val_ratio <- as.numeric(val_ratio)
  obj$patience <- as.integer(patience)
  obj$min_delta <- as.numeric(min_delta)
  obj$sma_window <- as.integer(sma_window)
  obj$ema_alpha <- as.numeric(ema_alpha)
  obj$test_window <- as.integer(test_window)
  obj$p_value <- as.numeric(p_value)
  obj$reshuffle_freq <- as.integer(reshuffle_freq)
  obj$incremental <- as.logical(incremental)
  obj$model <- NULL
  class(obj) <- unique(c("han_tranad", "harbinger", class(obj)))
  obj
}

#' @exportS3Method fit han_tranad
fit.han_tranad <- function(obj, data, ...) {
  dp <- .pydaltoolboxdp_module()

  if (is.null(obj$model)) {
    obj$model <- dp$HanTranAd(
      input_size = obj$input_size,
      d_model = obj$d_model,
      nhead = obj$nhead,
      num_layers = obj$num_layers,
      dim_feedforward = obj$dim_feedforward,
      dropout = obj$dropout,
      activation = obj$activation,
      epochs = obj$epochs,
      lr = obj$lr,
      batch_size = obj$batch_size,
      validation_strategy = obj$validation_strategy,
      stopping_rule = obj$stopping_rule,
      val_ratio = obj$val_ratio,
      patience = obj$patience,
      min_delta = obj$min_delta,
      sma_window = obj$sma_window,
      ema_alpha = obj$ema_alpha,
      test_window = obj$test_window,
      p_value = obj$p_value,
      reshuffle_freq = obj$reshuffle_freq,
      incremental = isTRUE(obj$incremental)
    )
  } else {
    obj <- .sync_py_model(obj)
  }

  obj$model$fit(as.numeric(data))
  obj$train_loss_hist <- as.numeric(obj$model$train_loss_hist)
  obj$val_loss_hist <- as.numeric(obj$model$val_loss_hist)
  obj$epochs_done <- as.integer(obj$model$epochs_done)
  obj
}

#' @exportS3Method harbinger::detect han_tranad
detect.han_tranad <- function(obj, serie, ...) {
  if (is.null(obj$model)) {
    stop("han_tranad must be fitted before detect()", call. = FALSE)
  }
  py_det <- obj$model$detect(as.numeric(serie))
  df <- as.data.frame(py_det)
  detection <- data.frame(
    idx = seq_len(nrow(df)),
    event = as.logical(df$event),
    type = as.character(df$type),
    stringsAsFactors = FALSE
  )
  attr(detection, "res") <- as.numeric(obj$model$last_res_)
  attr(detection, "threshold") <- as.numeric(unlist(obj$model$last_threshold_))
  detection
}
