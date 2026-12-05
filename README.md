
<!-- README.md is generated from README.Rmd. Please edit that file -->

# <img src='https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/master/inst/logo.png' alt='Logo do pacote daltoolboxdp' align='centre' height='150' width='139'/> DAL Toolbox Deep ++

<!-- badges: start -->

![GitHub
Stars](https://img.shields.io/github/stars/cefet-rj-dal/daltoolboxdp?logo=Github)
![CRAN Downloads](https://cranlogs.r-pkg.org/badges/daltoolboxdp)
<!-- badges: end -->

daltoolboxdp provides the **Deep ++** extension layer for `daltoolbox`,
with emphasis on deep learning and advanced modeling. In the package
name, `dp` stands for **Deep ++**.

It currently focuses on:

- Deep learning models backed by `torch`
- Scikit-learn classifiers exposed through the `daltoolbox` API
- Time-series forecasting models backed by Python
- Integration of Python model objects into the `daltoolbox` architecture

These capabilities rely on the `reticulate` bridge. The algorithms are
implemented once in the companion Python package `pydaltoolboxdp`; this
R package preserves the object and workflow conventions of `daltoolbox`
while delegating training, encoding, and prediction to those public
Python classes.

The architecture is inspired by the **Experiment Lines** approach, which
promotes modularity, extensibility, and interoperability across tools.\
More information on Experiment Lines is available in [Ogasawara et
al. (2009)](https://doi.org/10.1007/978-3-642-02279-1_20).

------------------------------------------------------------------------

# Examples

The example set is organized by topic and generated from the source
files under `notebooks/`. If you are exploring the package for the first
time, start from the rendered indexes under `examples/`.

The current topics are organized around these questions:

- Which Python-backed autoencoder should I use to compress time-series
  windows?
- How do gradient boosting and PyTorch classification fit the
  `daltoolbox` architecture?
- Which Python-backed regression wrappers are available for numeric
  prediction?
- How do the time-series examples cover both representation learning and
  direct forecasting?
- How do Deep ++ predictors and autoencoders detect anomalies and regime
  changes?

Rendered examples are available in the
[examples](https://github.com/cefet-rj-dal/daltoolboxdp/tree/main/examples/)
collection, with thematic subcollections:

- Autoencoders - autoencoders for time-series windows: simple,
  convolutional, denoising, LSTM, stacked, variational, and adversarial
  variants, in both encode and encode-decode forms.
- Classification - classification wrappers backed by Python libraries,
  including scikit-learn gradient boosting and PyTorch neural models
  (MLP, tabular ResNet, and FT-Transformer).
- Regression - regression wrappers backed by Python libraries, including
  the PyTorch MLP, tabular ResNet, and FT-Transformer regressors.
- Time Series - time-series examples for encoding, reconstruction, and
  direct forecasting with PyTorch models (MLP, Conv1D, GRU, LSTM, TCN,
  N-BEATS, and PatchTST).
- Anomalies - LSTM/Conv1D residual detectors, seven autoencoder
  reconstruction variants, and the TranAD transformer detector.
- Change Points - adaptive Waypoint with dense, LSTM, and convolutional
  autoencoders.

------------------------------------------------------------------------

# Installation

You can install the latest stable version from CRAN:

``` r
install.packages("daltoolboxdp")
```

To install the development version from GitHub:

``` r
# install.packages("pak")
pak::pak("cefet-rj-dal/daltoolboxdp")
```

`daltoolboxdp` does not embed a Python backend. The environment selected
by `reticulate` must also contain a compatible `pydaltoolboxdp`
installation:

``` r
reticulate::py_install("pydaltoolboxdp", pip = TRUE)
```

Each Python release is paired with the R layer that wraps it. Install a
`pydaltoolboxdp` version at least as recent as the Python package listed
for your `daltoolboxdp` build; the rightmost column lists what each
pairing adds.

| `pydaltoolboxdp` | Paired `daltoolboxdp` | Deep ++ coverage added |
|----|----|----|
| 0.5.x | 1.3.767 | autoencoders, tabular classification/regression, and time-series forecasting |
| 0.6.x | 1.3.767 | deep anomaly (`han_autoencoder`) and Waypoint change-point (`hcp_waypoint`) detection |
| 1.0.x | 1.3.767 | incremental learning (`incremental = TRUE`, default) across every PyTorch model and `skcla_gb` |
| 1.1.707 | 1.4.707 | `ts_gru` — GRU time-series forecaster |
| 1.2.707 | 1.5.707 | `ts_tcn` — temporal convolutional network forecaster |
| 1.3.707 | 1.6.707 | `ts_nbeats` — N-BEATS forecaster |
| 1.4.707 | 1.7.707 | `ts_patchtst` — PatchTST transformer forecaster |
| 1.5.707 | 1.8.707 | `torch_tab_resnet` — tabular ResNet classifier/regressor |
| 1.6.707 | 1.9.707 | `torch_tab_fttransformer` — FT-Transformer classifier/regressor |
| 1.7.707 | 1.10.717 | `han_tranad` — TranAD transformer anomaly detector |

The current pairing is **`pydaltoolboxdp` 1.7.707 ↔ `daltoolboxdp`
1.10.717**. `pydaltoolboxdp` 1.7.707 is available from PyPI and supplies
the Python implementation used by the R adapters through `reticulate`.
All PyTorch-backed models support incremental learning via
`incremental = TRUE` (the default), preserving weights across successive
`fit()` calls.

------------------------------------------------------------------------

# Bug reports and feature requests

Please report issues or suggest new features via:

- [GitHub Issues](https://github.com/cefet-rj-dal/daltoolboxdp/issues)
