#' @title PatchTST
#' @description Time-series forecaster using a Patch Time Series Transformer (PatchTST) with
#'   temporal patching, channel independence, unified training strategies, and a Python/PyTorch
#'   backend.
#'
#' @details
#' The PatchTST forecaster segments each input channel into overlapping or non-overlapping
#' temporal patches, projects patches into Transformer tokens with learnable positional
#' encodings, processes every channel independently through a shared Transformer encoder, and
#' forecasts through a linear head. It supports explicit channel/sequence reshaping via
#' `in_channels` and `sequence_length`, configurable `patch_len`, `stride`, `d_model`, `nhead`,
#' `num_layers`, `dim_feedforward`, and incremental learning (`incremental = TRUE` by default).
#'
#' The object follows the `tspredit::ts_regsw()` contract: `fit()` receives
#' supervised lag matrices and `predict()` returns a plain numeric vector, even
#' when upstream time-series wrappers attach auxiliary metadata to forecast
#' objects.
#'
#' @references
#' Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A Time Series
#' is Worth 64 Words: Long-term Forecasting with Transformers. International
#' Conference on Learning Representations (ICLR 2023). Vaswani, A., Shazeer,
#' N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &
#' Polosukhin, I. (2017). Attention Is All You Need. Advances in Neural
#' Information Processing Systems (NeurIPS 2017), 30. Paszke, A., et al.
#' (2019). PyTorch. NeurIPS 32.
#' @param preprocess Optional preprocessing/normalization object.
#' @param input_size Integer. Number of lagged inputs per training example.
#' @param input_map Lag-selection strategy object, typically created by
#'   `tspredit::ts_lagmap()`.
#' @param in_channels Integer. Number of input channels. Default is `1L`.
#' @param sequence_length Optional integer. Sequence length per channel. `input_size` must equal
#'   `in_channels * sequence_length`. If `NULL`, inferred as `input_size / in_channels`.
#' @param patch_len Integer. Length of each temporal patch. Default is `2L`.
#' @param stride Optional integer. Stride between consecutive patches. If `NULL`, defaults to
#'   `max(1L, patch_len %/% 2L)`.
#' @param d_model Integer. Transformer token embedding dimension. Default is `16L`.
#' @param nhead Integer. Number of multi-head self-attention heads (`d_model` must be divisible
#'   by `nhead`). Default is `2L`.
#' @param num_layers Integer. Number of Transformer encoder layers. Default is `2L`.
#' @param dim_feedforward Integer. Feedforward dimension inside each Transformer encoder layer.
#'   Default is `32L`.
#' @param dropout Numeric. Dropout probability applied in embeddings, Transformer layers, and head. Default is `0`.
#' @param activation Character. Feedforward activation function in the Transformer encoder. One of
#'   `"gelu"` or `"relu"`.
#' @param epochs Integer. Maximum number of training epochs. Default is `100L`.
#' @param lr Numeric. Optimizer learning rate.
#' @param validation_strategy Character. One of `static` or `dynamic`.
#' @param stopping_rule Character. One of `none`, `patience`, `sma`, `ema`, or `h`.
#' @param negative_slope Numeric. Unused compatibility parameter for unified training options.
#' @param val_ratio Numeric. Validation fraction used when validation is enabled.
#' @param batch_size Integer. Mini-batch size.
#' @param patience Integer. Early stopping patience.
#' @param min_delta Numeric. Minimum improvement to reset early stopping.
#' @param sma_window Integer. Window size used by `sma`.
#' @param ema_alpha Numeric. Smoothing factor used by `ema`.
#' @param test_window Integer. Window size used by `h`.
#' @param p_value Numeric. Significance threshold used by `h`.
#' @param reshuffle_freq Integer. Epoch interval for resampling dynamic validation splits. Default is 1.
#' @param incremental Logical. Whether repeated calls to `fit()` continue training from existing weights (`TRUE`, default) or reinitialize the model from scratch (`FALSE`).
#' @return A `ts_patchtst` object.
#' @examples
#' \dontrun{
#' library(daltoolboxdp)
#' model <- ts_patchtst(
#'   input_size = 12,
#'   patch_len = 4L,
#'   stride = 2L,
#'   d_model = 16L,
#'   nhead = 2L,
#'   num_layers = 2L,
#'   epochs = 100L
#' )
#' }
#' @importFrom tspredit ts_regsw
#' @import reticulate
#' @export
ts_patchtst <- function(preprocess = NA,
                        input_size = NA,
                        input_map = tspredit::ts_lagmap(),
                        in_channels = 1L,
                        sequence_length = NULL,
                        patch_len = 2L,
                        stride = NULL,
                        d_model = 16L,
                        nhead = 2L,
                        num_layers = 2L,
                        dim_feedforward = 32L,
                        dropout = 0,
                        activation = c("gelu", "relu"),
                        epochs = 100L,
                        lr = 0.001,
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
                        reshuffle_freq = 1,
                        incremental = TRUE) {
  activation <- match.arg(activation)
  validation_strategy <- match.arg(validation_strategy)
  stopping_rule <- match.arg(stopping_rule)

  obj <- tspredit::ts_regsw(preprocess, input_size, input_map)
  obj$in_channels <- as.integer(in_channels)
  obj$sequence_length <- if (is.null(sequence_length)) NULL else as.integer(sequence_length)
  obj$patch_len <- as.integer(patch_len)
  obj$stride <- if (is.null(stride)) NULL else as.integer(stride)
  obj$d_model <- as.integer(d_model)
  obj$nhead <- as.integer(nhead)
  obj$num_layers <- as.integer(num_layers)
  obj$dim_feedforward <- as.integer(dim_feedforward)
  obj$dropout <- as.numeric(dropout)
  obj$activation <- activation
  obj$epochs <- as.integer(epochs)
  obj$lr <- as.numeric(lr)
  obj$validation_strategy <- validation_strategy
  obj$stopping_rule <- stopping_rule
  obj$negative_slope <- as.numeric(negative_slope)
  obj$val_ratio <- as.numeric(val_ratio)
  obj$batch_size <- as.integer(batch_size)
  obj$patience <- as.integer(patience)
  obj$min_delta <- as.numeric(min_delta)
  obj$sma_window <- as.integer(sma_window)
  obj$ema_alpha <- as.numeric(ema_alpha)
  obj$test_window <- as.integer(test_window)
  obj$p_value <- as.numeric(p_value)
  obj$reshuffle_freq <- as.integer(reshuffle_freq)
  obj$incremental <- as.logical(incremental)
  class(obj) <- append("ts_patchtst", class(obj))

  obj
}

#' @importFrom tspredit do_fit
#' @exportS3Method do_fit ts_patchtst
do_fit.ts_patchtst <- function(obj, x, y) {
  dp <- .pydaltoolboxdp_module()

  if (is.null(obj$model)) {
    obj$model <- dp$TsPatchTst(
      input_size = obj$input_size,
      in_channels = obj$in_channels,
      sequence_length = obj$sequence_length,
      patch_len = obj$patch_len,
      stride = obj$stride,
      d_model = obj$d_model,
      nhead = obj$nhead,
      num_layers = obj$num_layers,
      dim_feedforward = obj$dim_feedforward,
      dropout = obj$dropout,
      activation = obj$activation,
      validation_strategy = obj$validation_strategy,
      stopping_rule = obj$stopping_rule,
      negative_slope = obj$negative_slope,
      epochs = obj$epochs,
      lr = obj$lr,
      val_ratio = obj$val_ratio,
      batch_size = obj$batch_size,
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

  obj$model$fit(as.data.frame(x), as.vector(y))

  obj$train_loss_hist <- obj$model$train_loss_hist
  obj$val_loss_hist <- obj$model$val_loss_hist
  obj$epochs_done <- obj$model$epochs_done
  obj
}

#' @importFrom tspredit do_predict
#' @exportS3Method do_predict ts_patchtst
do_predict.ts_patchtst <- function(obj, x) {
  as.vector(obj$model$predict(as.data.frame(x)))
}
