# PyTorch Tabular FT-Transformer

Feature Tokenizer + Transformer (FT-Transformer) classifier and
regressor for mixed numerical and categorical tabular data, with unified
training strategies and a Python/PyTorch backend.

## Usage

``` r
torch_tab_fttransformer(
  attribute,
  slevels = NULL,
  preprocess = NA,
  cat_cols = NULL,
  d_token = 16L,
  nhead = 2L,
  num_layers = 2L,
  dim_feedforward = 32L,
  num_classes = if (is.null(slevels)) NULL else length(slevels),
  dropout = 0.1,
  activation = c("gelu", "relu"),
  output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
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

- cat_cols:

  Optional character vector naming categorical predictor columns. If
  `NULL`, non-numeric predictor columns are detected automatically.

- d_token:

  Integer. Token embedding dimension (`d_token` must be divisible by
  `nhead`). Default is `16L`.

- nhead:

  Integer. Number of multi-head self-attention heads. Default is `2L`.

- num_layers:

  Integer. Number of Transformer encoder layers. Default is `2L`.

- dim_feedforward:

  Integer. Feedforward dimension inside each Transformer encoder layer.
  Default is `32L`.

- num_classes:

  Optional integer. Number of classes (classification mode only).
  Defaults to `length(slevels)`.

- dropout:

  Numeric. Dropout rate inside the Transformer encoder. Default is
  `0.1`.

- activation:

  Character. Feedforward activation function in the Transformer encoder.
  One of `"gelu"` or `"relu"`.

- output_activation:

  Character. Output activation for regression mode. One of `"none"`,
  `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.

- epochs:

  Integer. Maximum number of epochs. Default is `100L`.

- lr:

  Numeric. Optimizer learning rate.

- validation_strategy:

  Character. One of `static` or `dynamic`.

- stopping_rule:

  Character. One of `none`, `patience`, `sma`, `ema`, or `h`.

- negative_slope:

  Numeric. Negative slope used when needed by output activations.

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

A `torch_tab_fttransformer` object (inheriting from `classification`
when `slevels` is supplied, or `regression` when `slevels` is `NULL`).

## Details

Implements the FT-Transformer architecture of Gorishniy et al. (2021):
numerical features are tokenized via per-feature affine projections and
categorical features via learnable embeddings, prepended with a `[CLS]`
token and encoded through pre-norm Transformer encoder layers.
Non-numeric predictor columns are automatically detected as categorical
unless `cat_cols` is specified explicitly; unseen categories at
inference time map safely to index `0`.

When `slevels` is provided, the object inherits from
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
Information Processing Systems (NeurIPS 2021), 34. Vaswani, A., Shazeer,
N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &
Polosukhin, I. (2017). Attention Is All You Need. Advances in Neural
Information Processing Systems (NeurIPS 2017), 30. Paszke, A., et al.
(2019). PyTorch. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolboxdp)
cla <- torch_tab_fttransformer(
  attribute = "Species",
  slevels = levels(iris$Species),
  d_token = 16L,
  nhead = 2L,
  num_layers = 2L,
  epochs = 50L
)
reg <- torch_tab_fttransformer(
  attribute = "medv",
  d_token = 16L,
  nhead = 2L,
  num_layers = 2L,
  epochs = 50L
)
} # }
```
