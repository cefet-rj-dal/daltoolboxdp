# DAL Toolbox DP Examples

This directory contains the source `Rmd` files used to generate the example pages under `examples/`. The R examples demonstrate the S3 adapters in `daltoolboxdp`; their Python counterparts use the same public implementations directly from the runtime dependency `pydaltoolboxdp`. If you are exploring the package for the first time, choose a topic below and open the generated index in `examples/`, where the rendered `.md` files live.

The topics are organized to answer different questions:

- How do I confirm that `reticulate` is using the expected Python environment and that PyTorch will run on GPU or CPU?
- Which Python-backed autoencoder should I use for representation only versus reconstruction-aware workflows?
- How do the gradient-boosting and PyTorch examples use the same class-score output contract as `daltoolbox`?
- Which PyTorch regression examples are available for base, static-validation, and dynamic-validation workflows?
- How do the time-series examples separate representation/preprocessing, direct prediction, and LSTM training regimes?
- How do Deep ++ forecasting and reconstruction models participate in Harbinger anomaly and change-point workflows?

- [gpu](gpu/README.md) — Environment checks for `reticulate`, PyTorch visibility, and GPU versus CPU execution.
- [autoencoder](autoencoder/README.md) — Autoencoder examples split between encoder-only use cases and encoder-decoder reconstruction workflows.
- [classification](classification/README.md) — Gradient boosting (`05`) and PyTorch (`07`-`08`) classification examples.
- [regression](regression/README.md) — Regression examples organized around the PyTorch MLP regressor, including base, static-validation, and dynamic-validation variants.
- [timeseries](timeseries/README.md) — Time-series examples grouped into representation/preprocessing, direct prediction, and LSTM early-stopping regimes.
- [multivariate](multivariate/README.md) — Multivariate forecasting with MLP, Conv1D, and LSTM implementations supplied by `pydaltoolboxdp`.
- [anomalies](anomalies/README.md) — Harbinger anomaly workflows with two deep forecasters and seven autoencoder families.
- [change_point](change_point/README.md) — Adaptive Waypoint workflows with dense, LSTM, and Conv1D autoencoders.
