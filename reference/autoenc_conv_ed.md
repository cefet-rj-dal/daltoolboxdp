# Convolutional Autoencoder - Encode-Decode

Creates a deep learning convolutional autoencoder (ConvAE) to encode and
decode observations after reshaping each row into a one-channel temporal
sequence. Wraps a PyTorch implementation.

## Usage

``` r
autoenc_conv_ed(
  input_size,
  encoding_size,
  batch_size = 1,
  epochs = 100L,
  num_epochs = NULL,
  learning_rate = 0.001,
  hidden_channels = 16,
  bottleneck_channels = 32,
  kernel_size = 3,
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

- batch_size:

  Integer. Mini-batch size used during training. Default is 1.

- epochs:

  Integer. Maximum number of training epochs. Default is 100.

- num_epochs:

  Deprecated compatibility alias for `epochs`. If informed, it overrides
  `epochs`.

- learning_rate:

  Numeric. Optimizer learning rate. Default is 0.001.

- hidden_channels:

  Integer. Number of channels in the first (encoder) and last (decoder)
  conv layers. Default is 16.

- bottleneck_channels:

  Integer. Number of channels in the deepest conv layer. Default is 32.

- kernel_size:

  Integer. Size of the 1D conv kernel (must be odd). Default is 3.

- validation_strategy:

  Character. One of `static` or `dynamic`.

- stopping_rule:

  Character. One of `none`, `patience`, `sma`, `ema`, or `h`.

- negative_slope:

  Numeric. Negative slope of the LeakyReLU activation. Default is 0.01.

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

A `autoenc_conv_ed` object.

## References

Masci, J., Meier, U., Ciresan, D., & Schmidhuber, J. (2011). Stacked
Convolutional Auto-Encoders for Hierarchical Feature Extraction. ICANN
2011. Paszke, A., et al. (2019). PyTorch: An Imperative Style,
High-Performance Deep Learning Library. NeurIPS 32.

## Examples

``` r
if (FALSE) { # \dontrun{
X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
ae <- autoenc_conv_ed(input_size = 20, encoding_size = 5, epochs = 100)
ae <- daltoolbox::fit(ae, X)
X_hat <- daltoolbox::transform(ae, X)  # same dims as X
mean((X - X_hat)^2)
} # }

# See:
# https://github.com/cefet-rj-dal/daltoolbox/blob/main/autoencoder/autoenc_conv_ed.md
```
