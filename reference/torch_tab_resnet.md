# PyTorch Tabular ResNet

Tabular ResNet classifier and regressor with pre-normalized dense
residual blocks, unified training strategies, and a Python/PyTorch
backend.

## Usage

``` r
torch_tab_resnet(
  attribute,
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
  incremental = TRUE
)
```

## Arguments

- attribute:

  Target attribute name.

- slevels:

  Optional vector with valid class labels. When provided, creates a
  classification model; when `NULL`, creates a regression model.

- preprocess:

  Optional preprocessing object.

- input_size:

  Optional integer. Number of input attributes. When omitted (`NA`),
  inferred from the training data.

- d_block:

  Integer. Width of the residual blocks. Default is `64L`.

- num_blocks:

  Integer. Number of dense residual blocks. Default is `2L`.

- d_hidden:

  Optional integer. Inner hidden width inside each residual block. If
  `NULL`, defaults to `d_block`.

- num_classes:

  Optional integer. Number of classes (classification mode only).
  Defaults to `length(slevels)`.

- dropout:

  Numeric. Dropout rate applied after the block activation. Default is
  `0.2`.

- residual_dropout:

  Optional numeric. Dropout rate applied before the residual skip
  addition. If `NULL`, defaults to `dropout`.

- activation:

  Character. Hidden activation function. One of `"relu"`,
  `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

- output_activation:

  Character. Output activation for regression mode. One of `"none"`,
  `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.

- normalization:

  Character. Normalization layer inside each residual block and head.
  One of `"layer"`, `"batch"`, or `"none"`. Default is `"layer"`.

- init_method:

  Character. Weight initialization strategy. One of `"default"`,
  `"xavier_uniform"`, `"xavier_normal"`, `"kaiming_uniform"`, or
  `"kaiming_normal"`.

- epochs:

  Integer. Maximum number of epochs. Default is `100L`.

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

## Value

A `torch_tab_resnet` object (inheriting from `classification` when
`slevels` is supplied, or `regression` when `slevels` is `NULL`).

## Details

Implements the tabular ResNet architecture of Gorishniy et al. (2021):
an initial linear projection followed by `num_blocks` pre-normalized
dense residual blocks and a prediction head. When `slevels` is provided,
the object inherits from
[`daltoolbox::classification()`](https://rdrr.io/pkg/daltoolbox/man/classification.html)
and [`predict()`](https://rdrr.io/r/stats/predict.html) returns a data
frame of class probabilities in `slevels` order. When `slevels` is
`NULL`, the object inherits from
[`daltoolbox::regression()`](https://rdrr.io/pkg/daltoolbox/man/regression.html)
and [`predict()`](https://rdrr.io/r/stats/predict.html) returns a
numeric vector.

## References

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021).
Revisiting Deep Learning Models for Tabular Data. Advances in Neural
Information Processing Systems (NeurIPS 2021), 34. He, K., Zhang, X.,
Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition.
Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR 2016), pp. 770–778. Paszke, A., et al. (2019).
PyTorch. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
cla <- torch_tab_resnet(
  attribute = "Species",
  slevels = levels(iris$Species),
  d_block = 32L,
  num_blocks = 2L,
  epochs = 50L
)
reg <- torch_tab_resnet(
  attribute = "medv",
  d_block = 32L,
  num_blocks = 2L,
  epochs = 50L
)
} # }
```
