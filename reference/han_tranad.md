# TranAD Anomaly Detector

Deep Transformer anomaly detector (TranAD) with focus-score conditioned
two-phase reconstruction over sliding windows, following the Harbinger
contract and backed by Python/PyTorch.

## Usage

``` r
han_tranad(
  input_size = 10L,
  d_model = 16L,
  nhead = 2L,
  num_layers = 1L,
  dim_feedforward = 32L,
  dropout = 0,
  activation = c("gelu", "relu"),
  epochs = 20L,
  lr = 0.001,
  batch_size = 16L,
  validation_strategy = c("static", "dynamic"),
  stopping_rule = c("none", "patience", "sma", "ema", "h"),
  val_ratio = 0.33,
  patience = 3L,
  min_delta = 0,
  sma_window = 30L,
  ema_alpha = 0.2,
  test_window = 30L,
  p_value = 0.05,
  reshuffle_freq = 1L,
  incremental = TRUE
)
```

## Arguments

- input_size:

  Integer. Sliding-window length. Default is `10L`.

- d_model:

  Integer. Transformer embedding dimension (`d_model` must be divisible
  by `nhead`). Default is `16L`.

- nhead:

  Integer. Number of multi-head attention heads. Default is `2L`.

- num_layers:

  Integer. Number of Transformer encoder layers. Default is `1L`.

- dim_feedforward:

  Integer. Feedforward dimension inside each Transformer layer. Default
  is `32L`.

- dropout:

  Numeric. Dropout probability in Transformer layers. Default is `0`.

- activation:

  Character. Transformer activation function. One of `"gelu"` or
  `"relu"`.

- epochs:

  Integer. Maximum number of training epochs. Default is `20L`.

- lr:

  Numeric. Optimizer learning rate. Default is `0.001`.

- batch_size:

  Integer. Mini-batch size. Default is `16L`.

- validation_strategy:

  Character. One of `static` or `dynamic`.

- stopping_rule:

  Character. One of `none`, `patience`, `sma`, `ema`, or `h`.

- val_ratio:

  Numeric. Validation fraction used when validation is enabled.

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

A `han_tranad` object compatible with
[`daltoolbox::fit()`](https://rdrr.io/pkg/daltoolbox/man/fit.html) and
[`harbinger::detect()`](https://cefet-rj-dal.github.io/harbinger/reference/detect.html).

## Details

Implements the TranAD architecture of Tuli et al. (2022) via
`pydaltoolboxdp::HanTranAd`. Phase 1 reconstructs normalized sliding
windows with zero focus score; the resulting squared reconstruction
error conditions Phase 2 to amplify anomalous deviations. The combined
two-phase reconstruction score feeds the Harbinger deviation, filtering,
and selection pipeline. Supports incremental learning
(`incremental = TRUE` by default).

## References

Tuli, S., Casale, G., & Jennings, N. R. (2022). TranAD: Deep Transformer
Networks for Anomaly Detection in Multivariate Time Series Data.
Proceedings of the VLDB Endowment, 15(6), 1201–1214. Vaswani, A.,
Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser,
Ł., & Polosukhin, I. (2017). Attention Is All You Need. Advances in
Neural Information Processing Systems (NeurIPS 2017), 30. Salles, R., et
al. (2020). Harbinger: Um framework para integração e análise de métodos
de detecção de eventos em séries temporais. SBBD.

## Examples

``` r
if (FALSE) { # \dontrun{
library(daltoolbox)
library(daltoolboxdp)
library(harbinger)
data(examples_anomalies)
dataset <- examples_anomalies$point_anomaly
model <- han_tranad(input_size = 6L, epochs = 10L)
model <- fit(model, dataset$serie)
detection <- detect(model, dataset$serie)
} # }
```
