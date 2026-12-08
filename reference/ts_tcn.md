# TCN

Time-series forecaster using a configurable Temporal Convolutional
Network (TCN) with causal dilated 1D convolutions, residual connections,
unified training strategies, and a Python/PyTorch backend.

## Usage

``` r
ts_tcn(
  preprocess = NA,
  input_size = NA,
  input_map = tspredit::ts_lagmap(),
  in_channels = 1L,
  sequence_length = NULL,
  num_channels = c(16L, 16L),
  kernel_size = 2L,
  dropout = 0,
  dense_hidden_sizes = integer(0),
  activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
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

  Integer. Number of input channels passed to the first temporal block.
  Default is `1L`.

- sequence_length:

  Optional integer. Sequence length represented by each row.
  `input_size` must equal `in_channels * sequence_length`. If `NULL`,
  inferred as `input_size / in_channels`.

- num_channels:

  Integer vector. Output channels for each causal dilated residual
  block. Default is `c(16L, 16L)`.

- kernel_size:

  Integer. Kernel size of the causal 1D convolutions. Default is `2L`.

- dropout:

  Numeric. Dropout probability applied inside each temporal residual
  block. Default is `0`.

- dense_hidden_sizes:

  Integer vector. Hidden sizes of the optional dense head applied after
  the final causal state.

- activation:

  Character. Activation function used in the temporal blocks and dense
  head. One of `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

- epochs:

  Integer. Maximum number of training epochs. Default is `100L`.

- lr:

  Numeric. Optimizer learning rate.

- validation_strategy:

  Character. One of `static` or `dynamic`.

- stopping_rule:

  Character. One of `none`, `patience`, `sma`, `ema`, or `h`.

- negative_slope:

  Numeric. Negative slope used when `activation = "leaky_relu"`.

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

A `ts_tcn` object.

## Details

The TCN forecaster stacks causal dilated 1D residual blocks with
exponentially increasing dilation factors (`1, 2, 4, ...`) so the
receptive field expands over long lag windows without future leakage. It
supports explicit channel/sequence reshaping via `in_channels` and
`sequence_length`, configurable channel widths per residual block
(`num_channels`), dropout, an optional dense head
(`dense_hidden_sizes`), and incremental learning (`incremental = TRUE`
by default).

The object follows the
[`tspredit::ts_regsw()`](https://rdrr.io/pkg/tspredit/man/ts_regsw.html)
contract: [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html)
receives supervised lag matrices and
[`predict()`](https://rdrr.io/r/stats/predict.html) returns a plain
numeric vector, even when upstream time-series wrappers attach auxiliary
metadata to forecast objects.

## References

Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of
Generic Convolutional and Recurrent Networks for Sequence Modeling.
arXiv:1803.01271. Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- ts_tcn(
  input_size = 12,
  num_channels = c(16L, 16L),
  kernel_size = 3L,
  dropout = 0.1,
  epochs = 100L
)
} # }
```
