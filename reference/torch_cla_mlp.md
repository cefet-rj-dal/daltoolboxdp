# PyTorch MLP Classifier

Classification model backed by a configurable PyTorch MLP with unified
training strategies.

## Usage

``` r
torch_cla_mlp(
  attribute,
  slevels,
  preprocess = NA,
  input_size,
  hidden_sizes,
  num_classes = length(slevels),
  dropout = 0.5,
  activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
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
  weight_decay = 0,
  reshuffle_freq = 1,
  incremental = TRUE,
  stratify = FALSE,
  device = "cpu"
)
```

## Arguments

- attribute:

  Target attribute name.

- slevels:

  Vector with valid class labels.

- preprocess:

  Optional preprocessing object.

- input_size:

  Integer. Number of input attributes.

- hidden_sizes:

  Integer vector with hidden layer sizes.

- num_classes:

  Integer. Number of classes. Defaults to `length(slevels)`.

- dropout:

  Numeric. Dropout rate. Default is `0.5`

- activation:

  Character. Hidden activation function. One of `"relu"`,
  `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

- normalization:

  Character. Optional normalization after each hidden linear layer. One
  of `"none"`, `"batch"`, or `"layer"`.

- init_method:

  Character. Weight initialization strategy. One of `"default"`,
  `"xavier_uniform"`, `"xavier_normal"`, `"kaiming_uniform"`, or
  `"kaiming_normal"`.

- epochs:

  Integer. Maximum number of epochs. Default is `100L`.

- lr:

  Numeric. Learning rate.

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

- weight_decay:

  Numeric. L2 regularization.

- reshuffle_freq:

  Integer. Epoch interval for resampling dynamic validation splits.
  Default is 1.

- incremental:

  Logical. Whether repeated calls to
  [`fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html) continue
  training from existing weights (`TRUE`, default) or reinitialize the
  model from scratch (`FALSE`).

- stratify:

  Logical. Whether the train/validation resampling preserves the class
  proportions (`TRUE`), so that minority classes are represented in the
  validation partition at every resampling, or draws at random (`FALSE`,
  default).

- device:

  Character. Torch device for training and prediction: `"cpu"` (default)
  or `"cuda"` for GPU acceleration when available.

## References

Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT
Press, chapter 6. Paszke, A., et al. (2019). PyTorch: An Imperative
Style, High-Performance Deep Learning Library. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
model <- torch_cla_mlp(
  attribute = "class",
  slevels = c("A", "B"),
  input_size = 10,
  hidden_sizes = c(64L, 32L),
  normalization = "batch",
  init_method = "kaiming_uniform",
  epochs = 1000L
)
} # }
```
