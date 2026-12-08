# Adversarial Autoencoder - Encode

Creates an adversarial autoencoder (AAE) with configurable encoder,
decoder and discriminator topologies through a Python/PyTorch backend.

## Usage

``` r
autoenc_adv_e(
  input_size,
  encoding_size,
  encoder_hidden_sizes = c(60L, 60L),
  decoder_hidden_sizes = c(60L, 60L),
  discriminator_hidden_sizes = c(60L, 60L),
  activation = c("relu", "leaky_relu", "elu", "gelu", "tanh"),
  dropout = 0.5,
  latent_prior_scale = 5,
  lr_encoder = NULL,
  lr_decoder = NULL,
  lr_generator = NULL,
  lr_discriminator = NULL,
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

  Integer vector used by the encoder network. Default is `c(60L, 60L)`.

- decoder_hidden_sizes:

  Integer vector used by the decoder network. Default is `c(60L, 60L)`.

- discriminator_hidden_sizes:

  Integer vector used by the discriminator network. Default is
  `c(60L, 60L)`.

- activation:

  Character. Hidden activation function. One of `"relu"`,
  `"leaky_relu"`, `"elu"`, `"gelu"`, or `"tanh"`.

- dropout:

  Numeric. Dropout rate applied to adversarial hidden layers.

- latent_prior_scale:

  Numeric. Standard deviation scale used to sample the latent prior.

- lr_encoder:

  Optional numeric. Learning rate of the encoder reconstruction
  optimizer.

- lr_decoder:

  Optional numeric. Learning rate of the decoder reconstruction
  optimizer.

- lr_generator:

  Optional numeric. Learning rate of the encoder adversarial optimizer.

- lr_discriminator:

  Optional numeric. Learning rate of the discriminator optimizer.

- batch_size:

  Integer. Mini-batch size used during training. Default is 1.

- epochs:

  Integer. Maximum number of training epochs. Default is 100.

- num_epochs:

  Deprecated compatibility alias for `epochs`. If informed, it overrides
  `epochs`.

- learning_rate:

  Numeric. Base optimizer learning rate. Default is 0.001.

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

A `autoenc_adv_e` object.

## Details

The adversarial autoencoder exposes the latent prior scale, dropout,
activation family, and optimizer learning rates for each adversarial
component. If the component-specific learning rates are left as `NULL`,
the wrapper derives them from `learning_rate` using the training
defaults of the Python implementation.

## References

Makhzani, A., Shlens, J., Jaitly, N., Goodfellow, I., and Frey, B.
(2016). Adversarial Autoencoders. ICLR Workshop.

## Examples

``` r
if (FALSE) { # \dontrun{
X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
ae <- autoenc_adv_e(
  input_size = 20,
  encoding_size = 5,
  encoder_hidden_sizes = c(128L, 64L),
  discriminator_hidden_sizes = c(64L, 32L),
  latent_prior_scale = 2
)
ae <- daltoolbox::fit(ae, X)
Z <- daltoolbox::transform(ae, X)
} # }
```
