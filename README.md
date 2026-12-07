
<!-- README.md is generated from README.Rmd. Please edit that file -->

# <img src='https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/master/inst/logo.png' alt='Logo do pacote daltoolboxdp' align='centre' height='150' width='139'/> DAL Toolbox Deep ++

<!-- badges: start -->

[![CRAN status](https://www.r-pkg.org/badges/version/daltoolboxdp)](https://CRAN.R-project.org/package=daltoolboxdp)
![CRAN Downloads](https://cranlogs.r-pkg.org/badges/daltoolboxdp)
![GitHub
Stars](https://img.shields.io/github/stars/cefet-rj-dal/daltoolboxdp?logo=Github)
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

`daltoolboxdp` delegates its Python backend to
[`pydaltoolboxdp`](https://pypi.org/project/pydaltoolboxdp/) through
`reticulate`. All PyTorch-backed models support incremental learning via
`incremental = TRUE` (the default), preserving weights across successive
`fit()` calls.

------------------------------------------------------------------------

# Bug reports and feature requests

Please report issues or suggest new features via:

- [GitHub Issues](https://github.com/cefet-rj-dal/daltoolboxdp/issues)
