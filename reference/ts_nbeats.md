# N-BEATS

Time-series forecaster using Neural Basis Expansion Analysis for Time
Series (N-BEATS) with doubly-residual backcast/forecast stacks, unified
training strategies, and a Python/PyTorch backend.

## Usage

``` r
ts_nbeats(
  preprocess = NA,
  input_size = NA,
  input_map = tspredit::ts_lagmap(),
  stack_types = c("generic", "generic"),
  num_blocks = 2L,
  num_layers = 4L,
  hidden_size = 32L,
  trend_degree = 2L,
  harmonics = NULL,
  share_weights = FALSE,
  dropout = 0,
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

- stack_types:

  Character vector. Sequence of stack types, each one of `"generic"`,
  `"trend"`, or `"seasonality"`. Default is `c("generic", "generic")`.

- num_blocks:

  Integer. Number of residual blocks per stack. Default is `2L`.

- num_layers:

  Integer. Number of fully connected layers per block. Default is `4L`.

- hidden_size:

  Integer. Width of the fully connected layers in each block. Default is
  `32L`.

- trend_degree:

  Integer. Polynomial degree used in `"trend"` stacks. Default is `2L`.

- harmonics:

  Optional integer. Number of Fourier harmonics used in `"seasonality"`
  stacks. If `NULL`, defaults to `max(1L, input_size %/% 2L)`.

- share_weights:

  Logical. Whether blocks within the same stack share weights. Default
  is `FALSE`.

- dropout:

  Numeric. Dropout probability applied after hidden layers inside each
  block. Default is `0`.

- activation:

  Character. Activation function used in the block hidden layers. One of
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

A `ts_nbeats` object.

## Details

The N-BEATS forecaster stacks residual backcast/forecast blocks across
one or more stacks. It supports both generic stacks
(`stack_types = c("generic", "generic")`) and interpretable
trend/seasonality decompositions
(`stack_types = c("trend", "seasonality")`), optional weight sharing
across blocks in a stack (`share_weights`), and incremental learning
(`incremental = TRUE` by default).

The object follows the
[`tspredit::ts_regsw()`](https://rdrr.io/pkg/tspredit/man/ts_regsw.html)
contract: [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html)
receives supervised lag matrices and
[`predict()`](https://rdrr.io/r/stats/predict.html) returns a plain
numeric vector, even when upstream time-series wrappers attach auxiliary
metadata to forecast objects.

## References

Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2020). N-BEATS:
Neural basis expansion analysis for interpretable time series
forecasting. International Conference on Learning Representations (ICLR
2020). Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- ts_nbeats(
  input_size = 12,
  stack_types = c("trend", "seasonality"),
  num_blocks = 2L,
  num_layers = 4L,
  hidden_size = 32L,
  epochs = 100L
)
} # }
```
