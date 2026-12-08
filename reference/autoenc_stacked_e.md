# Stacked Autoencoder - Encode

Creates a stacked autoencoder with stage-wise configurable latent sizes
and dense sub-architectures through a Python/PyTorch backend.

## Usage

``` r
autoenc_stacked_e(
  input_size,
  encoding_size,
  encoding_sizes = NULL,
  encoder_hidden_sizes = 64L,
  decoder_hidden_sizes = NULL,
  activation = c("relu", "leaky_relu", "elu", "gelu", "selu", "tanh"),
  output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
  batch_size = 1,
  epochs = 100L,
  num_epochs = NULL,
  learning_rate = 0.001,
  k = 3,
  validation_strategy = c("static", "dynamic"),
  stopping_rule = c("none", "patience", "sma", "ema", "h"),
  negative_slope = 0.01,
  val_ratio = 0.33,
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

- input_size:

  Integer. Number of input features per observation.

- encoding_size:

  Integer. Default latent size used when `encoding_sizes = NULL`.

- encoding_sizes:

  Optional integer vector. Stage-specific latent sizes. If supplied, it
  defines the number of stages and overrides `k`.

- encoder_hidden_sizes:

  Integer vector shared by all stages, or a list of integer vectors with
  one encoder architecture per stage.

- decoder_hidden_sizes:

  Optional integer vector or list mirroring `encoder_hidden_sizes`. If
  `NULL`, each stage mirrors its encoder in reverse order.

- activation:

  Character. Hidden activation function. One of `"relu"`,
  `"leaky_relu"`, `"elu"`, `"gelu"`, `"selu"`, or `"tanh"`.

- output_activation:

  Character. Output activation used by stage decoders. One of `"none"`,
  `"relu"`, `"sigmoid"`, `"tanh"`, or `"softplus"`.

- batch_size:

  Integer. Mini-batch size used during training. Default is 1.

- epochs:

  Integer. Maximum number of training epochs. Default is 100.

- num_epochs:

  Deprecated compatibility alias for `epochs`. If informed, it overrides
  `epochs`.

- learning_rate:

  Numeric. Optimizer learning rate. Default is 0.001.

- k:

  Integer. Number of stacked stages when `encoding_sizes = NULL`.

- validation_strategy:

  Character. One of `static` or `dynamic`.

- stopping_rule:

  Character. One of `none`, `patience`, `sma`, `ema`, or `h`.

- negative_slope:

  Numeric. Negative slope used when `activation = "leaky_relu"`.

- val_ratio:

  Numeric. Validation fraction used when validation is enabled. Default
  is 0.33.

- patience:

  Integer. Early stopping patience. Default is 3.

- min_delta:

  Numeric. Minimum improvement to reset early stopping. Default is 0.

- sma_window:

  Integer. Window size used by `sma`. Default is 30.

- ema_alpha:

  Numeric. Smoothing factor used by `ema`. Default is 0.2.

- test_window:

  Integer. Window size used by `h`. Default is 30.

- p_value:

  Numeric. Significance threshold used by `h`. Default is 0.05.

- reshuffle_freq:

  Integer. Epoch interval for resampling dynamic validation splits.
  Default is 1.

- incremental:

  Logical. Whether repeated calls to `fit()` continue training from
  existing weights (`TRUE`, default) or reinitialize the model from
  scratch (`FALSE`).

## Value

A `autoenc_stacked_e` object.

## Details

The stacked autoencoder now supports progressively different latent
widths across stages. Keep `k = 3` and `encoding_sizes = NULL` to repeat
the original bottleneck, or use `encoding_sizes = c(16L, 8L, 4L)` to
progressively compress the representation. `encoder_hidden_sizes` and
`decoder_hidden_sizes` may be either a single integer vector shared by
all stages or an R list with one integer vector per stage.

## References

Bengio, Y., Lamblin, P., Popovici, D., and Larochelle, H. (2007). Greedy
Layer-Wise Training of Deep Networks. NeurIPS 19. Vincent, P.,
Larochelle, H., Lajoie, I., Bengio, Y., and Manzagol, P.-A. (2010).
Stacked Denoising Autoencoders: Learning Useful Representations in a
Deep Network with a Local Denoising Criterion. JMLR, 11:3371-3408.

## Examples

``` r
if (FALSE) { # \dontrun{
X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
ae <- autoenc_stacked_e(
  input_size = 20,
  encoding_size = 5,
  encoding_sizes = c(12L, 8L, 5L),
  encoder_hidden_sizes = list(c(64L), c(32L), c(16L))
)
ae <- daltoolbox::fit(ae, X)
Z <- daltoolbox::transform(ae, X)
} # }
```
