# Denoising Autoencoder - Encode

Creates a denoising autoencoder that learns robust latent
representations from corrupted inputs through a Python/PyTorch backend.

## Usage

``` r
autoenc_denoise_e(
  input_size,
  encoding_size,
  encoder_hidden_sizes = 64L,
  decoder_hidden_sizes = NULL,
  activation = c("relu", "leaky_relu", "elu", "gelu", "selu", "tanh"),
  output_activation = c("none", "relu", "sigmoid", "tanh", "softplus"),
  batch_size = 1,
  epochs = 100L,
  num_epochs = NULL,
  learning_rate = 0.001,
  noise_factor = 0.3,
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

  Integer. Size of the latent (bottleneck) representation.

- encoder_hidden_sizes:

  Integer vector. Hidden sizes used by the encoder.

- decoder_hidden_sizes:

  Optional integer vector. Hidden sizes used by the decoder. If `NULL`,
  the decoder mirrors `encoder_hidden_sizes` in reverse order.

- activation:

  Character. Hidden activation function. One of `"relu"`,
  `"leaky_relu"`, `"elu"`, `"gelu"`, `"selu"`, or `"tanh"`.

- output_activation:

  Character. Output activation of the decoder. One of `"none"`,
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

- noise_factor:

  Numeric. Standard deviation (scale) of the noise added during
  training.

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

A `autoenc_denoise_e` object.

## Details

Besides the denoising factor, this constructor exposes the same
encoder/decoder customization available in
[`autoenc_e()`](https://cefet-rj-dal.github.io/daltoolboxdp/reference/autoenc_e.md).
This allows the user to combine shallow or deep dense architectures with
stochastic input corruption.

## References

Vincent, P., Larochelle, H., Bengio, Y., and Manzagol, P. A. (2008).
Extracting and Composing Robust Features with Denoising Autoencoders.
Proceedings of ICML 2008, 1096-1103.

## Examples

``` r
if (FALSE) { # \dontrun{
X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
ae <- autoenc_denoise_e(
  input_size = 20,
  encoding_size = 5,
  encoder_hidden_sizes = c(128L, 64L),
  noise_factor = 0.2
)
ae <- daltoolbox::fit(ae, X)
Z <- daltoolbox::transform(ae, X)
dim(Z)
} # }
```
