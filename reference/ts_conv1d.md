# Conv1D

Time-series forecaster using a configurable 1D convolutional neural
network with unified training strategies and a Python/PyTorch backend.

## Usage

``` r
ts_conv1d(
  preprocess = NA,
  input_size = NA,
  input_map = tspredit::ts_lagmap(),
  in_channels = 1L,
  sequence_length = NULL,
  conv_channels = 64L,
  kernel_sizes = NULL,
  strides = 1L,
  pooling = c("none", "max", "avg"),
  pool_kernel_size = 2L,
  dense_hidden_sizes = 50L,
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

  Integer. Number of channels used to reshape each example before the
  convolution. `input_size` must equal `in_channels * sequence_length`.

- sequence_length:

  Optional integer. Temporal length after reshaping. If `NULL`, it is
  inferred as `input_size / in_channels`.

- conv_channels:

  Integer vector. Output channels for each convolutional block.

- kernel_sizes:

  Integer vector. Kernel sizes for each convolutional block. If `NULL`,
  defaults to `2L` for sequence lengths greater than 1 and `1L`
  otherwise.

- strides:

  Integer vector. Strides for each convolutional block.

- pooling:

  Character. Pooling strategy applied after each convolutional block.
  One of `"none"`, `"max"`, or `"avg"`.

- pool_kernel_size:

  Integer. Pooling kernel size when pooling is enabled.

- dense_hidden_sizes:

  Integer vector. Hidden sizes of the dense head after the convolutional
  stack.

- activation:

  Character. Activation function used in convolutional and dense hidden
  layers. One of `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, or
  `"tanh"`.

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

A `ts_conv1d` object.

## Details

The Conv1D forecaster now supports multiple convolutional blocks,
explicit channel/sequence reshaping, optional pooling, and a
configurable dense prediction head. Keep the defaults to preserve the
original single-channel behavior, or define architectures such as
`conv_channels = c(32L, 64L)` and `dense_hidden_sizes = c(64L, 16L)`.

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
arXiv:1803.01271. Paszke, A., et al. (2019). PyTorch: An Imperative
Style, High-Performance Deep Learning Library. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- ts_conv1d(
  input_size = 12,
  input_map = tspredit::ts_lagmap("acf"),
  in_channels = 1L,
  conv_channels = c(32L, 64L),
  dense_hidden_sizes = c(64L, 16L),
  epochs = 100L
)
} # }
```
