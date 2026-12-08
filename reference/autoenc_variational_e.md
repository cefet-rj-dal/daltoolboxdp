# Variational Autoencoder - Encode

Creates a variational autoencoder (VAE) with configurable dense
encoder/decoder blocks through a Python/PyTorch backend.

## Usage

``` r
autoenc_variational_e(
  input_size,
  encoding_size,
  encoder_hidden_sizes = c(64L, 32L),
  decoder_hidden_sizes = NULL,
  activation = c("leaky_relu", "relu", "elu", "gelu", "tanh"),
  output_activation = c("sigmoid", "none", "relu", "tanh", "softplus"),
  reconstruction_loss = c("bce", "mse"),
  batch_size = 1,
  epochs = 100L,
  num_epochs = NULL,
  learning_rate = 0.001,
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

  Integer vector used by the encoder backbone. Default is `c(64L, 32L)`,
  matching the previous implementation.

- decoder_hidden_sizes:

  Optional integer vector used by the decoder backbone. If `NULL`, the
  decoder mirrors `encoder_hidden_sizes` in reverse order.

- activation:

  Character. Hidden activation function. One of `"leaky_relu"`,
  `"relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

- output_activation:

  Character. Output activation of the decoder. One of `"sigmoid"`,
  `"none"`, `"relu"`, `"tanh"`, or `"softplus"`.

- reconstruction_loss:

  Character. Reconstruction term used in the ELBO. One of `"bce"` or
  `"mse"`.

- batch_size:

  Integer. Mini-batch size used during training. Default is 1.

- epochs:

  Integer. Maximum number of training epochs. Default is 100.

- num_epochs:

  Deprecated compatibility alias for `epochs`. If informed, it overrides
  `epochs`.

- learning_rate:

  Numeric. Optimizer learning rate. Default is 0.001.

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

A `autoenc_variational_e` object.

## Details

The VAE now exposes the hidden layout of both encoder and decoder, the
activation family, the latent reconstruction head, and the
reconstruction loss. This makes it possible to move from the original
`64 -> 32 -> latent` structure to deeper or shallower alternatives.

## References

Kingma, D. P., and Welling, M. (2014). Auto-Encoding Variational Bayes.
ICLR.

## Examples

``` r
if (FALSE) { # \dontrun{
X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
ae <- autoenc_variational_e(
  input_size = 20,
  encoding_size = 5,
  encoder_hidden_sizes = c(128L, 64L, 32L),
  reconstruction_loss = "mse"
)
ae <- daltoolbox::fit(ae, X)
Z <- daltoolbox::transform(ae, X)
dim(Z)
} # }
```
