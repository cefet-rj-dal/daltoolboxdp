# LSTM Autoencoder - Encode

Creates an LSTM-based autoencoder with configurable recurrent depth and
latent projection through a Python/PyTorch backend.

## Usage

``` r
autoenc_lstm_e(
  input_size,
  encoding_size,
  lstm_hidden_size = NULL,
  sequence_length = NULL,
  num_layers = 1L,
  dropout = 0,
  batch_size = 1,
  epochs = 100L,
  num_epochs = NULL,
  learning_rate = 0.001,
  validation_strategy = c("static", "dynamic"),
  stopping_rule = c("none", "patience", "sma", "ema", "h"),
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

- lstm_hidden_size:

  Optional integer. Hidden size used inside the encoder/decoder LSTMs.
  If `NULL`, it defaults to `encoding_size`.

- sequence_length:

  Optional integer. Number of time steps represented by each row.
  `input_size` must be divisible by `sequence_length`. If `NULL`, it
  defaults to `input_size`.

- num_layers:

  Integer. Number of recurrent LSTM layers.

- dropout:

  Numeric. Recurrent dropout applied between LSTM layers when
  `num_layers > 1`.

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

A `autoenc_lstm_e` object.

## Details

`encoding_size` remains the latent bottleneck exposed to the user. The
recurrent body can now use a different `lstm_hidden_size`, multiple
layers, dropout between recurrent layers, and a configurable
`sequence_length` to reshape each row into a sequence before encoding.

## References

Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory.
Neural Computation, 9(8), 1735-1780.

## Examples

``` r
if (FALSE) { # \dontrun{
X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
ae <- autoenc_lstm_e(
  input_size = 20,
  encoding_size = 5,
  lstm_hidden_size = 16,
  sequence_length = 4,
  num_layers = 2,
  dropout = 0.1
)
ae <- daltoolbox::fit(ae, X)
Z <- daltoolbox::transform(ae, X)
dim(Z)
} # }
```
