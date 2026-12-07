# LSTM

Time-series forecaster using a configurable LSTM neural network with
unified training strategies and a Python/PyTorch backend.

## Usage

``` r
ts_lstm(
  preprocess = NA,
  input_size = NA,
  input_map = tspredit::ts_lagmap(),
  hidden_size = NULL,
  sequence_length = NULL,
  num_layers = 1L,
  dropout = 0,
  bidirectional = FALSE,
  mlp_hidden_sizes = integer(0),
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

- hidden_size:

  Optional integer. Hidden size used inside the LSTM. If `NULL`,
  defaults to `input_size`.

- sequence_length:

  Optional integer. Number of time steps represented by each row.
  `input_size` must be divisible by `sequence_length`. If `NULL`, it
  defaults to `input_size`.

- num_layers:

  Integer. Number of LSTM layers.

- dropout:

  Numeric. Recurrent dropout applied between LSTM layers when
  `num_layers > 1`. Default is `0`

- bidirectional:

  Logical. Whether the LSTM is bidirectional.

- mlp_hidden_sizes:

  Integer vector. Hidden sizes of the dense head applied after the LSTM
  output.

- activation:

  Character. Activation function used in the dense head. One of
  `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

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

A `ts_lstm` object.

## Details

The LSTM forecaster now supports multiple recurrent layers, dropout,
bidirectionality, an optional dense head after the recurrent block, and
explicit reshaping of each row into a sequence via `sequence_length`. By
default, `sequence_length` is inferred as `input_size`, so each lagged
value becomes its own time step. Set `sequence_length = 1L` to reproduce
the previous behavior.

The object follows the
[`tspredit::ts_regsw()`](https://rdrr.io/pkg/tspredit/man/ts_regsw.html)
contract: [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html)
receives supervised lag matrices and
[`predict()`](https://rdrr.io/r/stats/predict.html) returns a plain
numeric vector, even when upstream time-series wrappers attach auxiliary
metadata to forecast objects.

## References

Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural
Computation, 9(8), 1735-1780. Paszke, A., et al. (2019). PyTorch: An
Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- ts_lstm(
  input_size = 12,
  input_map = tspredit::ts_lagmap("seasonal", seasonality = 4),
  hidden_size = 16L,
  sequence_length = 3L,
  num_layers = 2L,
  dropout = 0.1,
  mlp_hidden_sizes = c(16L, 8L),
  epochs = 100L
)
} # }
```
