# PatchTST

Time-series forecaster using a Patch Time Series Transformer (PatchTST)
with temporal patching, channel independence, unified training
strategies, and a Python/PyTorch backend.

## Usage

``` r
ts_patchtst(
  preprocess = NA,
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
  incremental = TRUE
)
```

## Arguments

- preprocess:

  Optional preprocessing/normalization object.

- input_size:

  Integer. Number of lagged inputs per training example.

- input_map:

  Lag-selection strategy object, typically created by
  [`tspredit::ts_lagmap()`](https://rdrr.io/pkg/tspredit/man/ts_lagmap.html).

- in_channels:

  Integer. Number of input channels. Default is `1L`.

- sequence_length:

  Optional integer. Sequence length per channel. `input_size` must equal
  `in_channels * sequence_length`. If `NULL`, inferred as
  `input_size / in_channels`.

- patch_len:

  Integer. Length of each temporal patch. Default is `2L`.

- stride:

  Optional integer. Stride between consecutive patches. If `NULL`,
  defaults to `max(1L, patch_len %/% 2L)`.

- d_model:

  Integer. Transformer token embedding dimension. Default is `16L`.

- nhead:

  Integer. Number of multi-head self-attention heads (`d_model` must be
  divisible by `nhead`). Default is `2L`.

- num_layers:

  Integer. Number of Transformer encoder layers. Default is `2L`.

- dim_feedforward:

  Integer. Feedforward dimension inside each Transformer encoder layer.
  Default is `32L`.

- dropout:

  Numeric. Dropout probability applied in embeddings, Transformer
  layers, and head. Default is `0`.

- activation:

  Character. Feedforward activation function in the Transformer encoder.
  One of `"gelu"` or `"relu"`.

- epochs:

  Integer. Maximum number of training epochs. Default is `100L`.

- lr:

  Numeric. Optimizer learning rate.

- validation_strategy:

  Character. One of `static` or `dynamic`.

- stopping_rule:

  Character. One of `none`, `patience`, `sma`, `ema`, or `h`.

- negative_slope:

  Numeric. Unused compatibility parameter for unified training options.

- val_ratio:

  Numeric. Validation fraction used when validation is enabled.

- batch_size:

  Integer. Mini-batch size.

- patience:

  Integer. Early stopping patience.

- min_delta:

  Numeric. Minimum improvement to reset early stopping.

- sma_window:

  Integer. Window size used by `sma`.

- ema_alpha:

  Numeric. Smoothing factor used by `ema`.

- test_window:

  Integer. Window size used by `h`.

- p_value:

  Numeric. Significance threshold used by `h`.

- reshuffle_freq:

  Integer. Epoch interval for resampling dynamic validation splits.
  Default is 1.

- incremental:

  Logical. Whether repeated calls to
  [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html) continue
  training from existing weights (`TRUE`, default) or reinitialize the
  model from scratch (`FALSE`).

## Value

A `ts_patchtst` object.

## Details

The PatchTST forecaster segments each input channel into overlapping or
non-overlapping temporal patches, projects patches into Transformer
tokens with learnable positional encodings, processes every channel
independently through a shared Transformer encoder, and forecasts
through a linear head. It supports explicit channel/sequence reshaping
via `in_channels` and `sequence_length`, configurable `patch_len`,
`stride`, `d_model`, `nhead`, `num_layers`, `dim_feedforward`, and
incremental learning (`incremental = TRUE` by default).

The object follows the
[`tspredit::ts_regsw()`](https://rdrr.io/pkg/tspredit/man/ts_regsw.html)
contract: [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html)
receives supervised lag matrices and
[`predict()`](https://rdrr.io/r/stats/predict.html) returns a plain
numeric vector, even when upstream time-series wrappers attach auxiliary
metadata to forecast objects.

## References

Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A Time
Series is Worth 64 Words: Long-term Forecasting with Transformers.
International Conference on Learning Representations (ICLR 2023).
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez,
A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need.
Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- ts_patchtst(
  input_size = 12,
  patch_len = 4L,
  stride = 2L,
  d_model = 16L,
  nhead = 2L,
  num_layers = 2L,
  epochs = 100L
)
} # }
```
