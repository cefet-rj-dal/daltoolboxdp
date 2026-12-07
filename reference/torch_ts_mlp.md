# PyTorch Time-Series MLP

Time-series forecaster using a configurable feedforward PyTorch MLP with
unified training strategies and a Python backend.

## Usage

``` r
torch_ts_mlp(
  preprocess = NA,
  input_size = NA,
  input_map = tspredit::ts_lagmap(),
  hidden_sizes = c(16L, 8L),
  dropout = 0.5,
  activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
  output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
  normalization = c("none", "batch", "layer"),
  init_method = c("default", "xavier_uniform", "xavier_normal", "kaiming_uniform",
    "kaiming_normal"),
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

- hidden_sizes:

  Integer vector with hidden layer sizes.

- dropout:

  Numeric. Dropout rate. Default is `0.5`

- activation:

  Character. Hidden activation function. One of `"relu"`,
  `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

- output_activation:

  Character. Output activation of the regression head. One of `"none"`,
  `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.

- normalization:

  Character. Optional normalization after each hidden linear layer. One
  of `"none"`, `"batch"`, or `"layer"`.

- init_method:

  Character. Weight initialization strategy. One of `"default"`,
  `"xavier_uniform"`, `"xavier_normal"`, `"kaiming_uniform"`, or
  `"kaiming_normal"`.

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

A `torch_ts_mlp` object.

## Details

The object follows the
[`tspredit::ts_regsw()`](https://rdrr.io/pkg/tspredit/man/ts_regsw.html)
contract: [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html)
receives supervised lag matrices and
[`predict()`](https://rdrr.io/r/stats/predict.html) returns a plain
numeric vector, even when upstream time-series wrappers attach auxiliary
metadata to forecast objects.

## References

Zhang, G., Patuwo, B. E., & Hu, M. Y. (1998). Forecasting with
artificial neural networks: The state of the art. International Journal
of Forecasting, 14(1), 35-62. Paszke, A., et al. (2019). PyTorch: An
Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- torch_ts_mlp(
  input_size = 12,
  input_map = tspredit::ts_lagmap("pacf"),
  hidden_sizes = c(32L, 16L),
  normalization = "batch",
  init_method = "kaiming_uniform",
  epochs = 100L
)
} # }
```
