# PCA Autoencoder - Encode

Creates a tied linear autoencoder whose weights are fitted analytically
to the principal-component subspace.

## Usage

``` r
autoenc_pca_e(
  input_size,
  encoding_size,
  dtype = "float32",
  device = "cpu",
  ...
)
```

## Arguments

- input_size:

  Integer. Number of input features per observation.

- encoding_size:

  Integer. Number of retained principal components
  (`1 <= encoding_size <= input_size`).

- dtype:

  Character. PyTorch floating-point precision for forward passes, either
  `"float32"` (default) or `"float64"`.

- device:

  Character. PyTorch execution device, e.g. `"cpu"` (default) or
  `"cuda"`.

- ...:

  Compatibility arguments accepted and ignored, allowing this analytic
  encoder to be used by pipelines that also configure iterative
  autoencoders.

## Value

An `autoenc_pca_e` object.

## Details

The encoder computes `(x - center) W` and the tied decoder computes
`z W' + center`, where the columns of `W` are the leading right singular
vectors of the centered training matrix (computed via
[`stats::prcomp()`](https://rdrr.io/r/stats/prcomp.html)). The fitted
weights are loaded into frozen PyTorch `nn.Linear` layers in
`pydaltoolboxdp::AutoencPcaE`, which execute every forward pass using
the configured `dtype` and `device`. This achieves the global minimum of
squared reconstruction error for a linear bottleneck of rank
`encoding_size` with zero gradient epochs.

## References

Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer
perceptrons and singular value decomposition. Biological Cybernetics,
59(4-5), 291-294. doi:10.1007/BF00332918. Baldi, P., & Hornik, K.
(1989). Neural networks and principal component analysis: Learning from
examples without local minima. Neural Networks, 2(1), 53-58.
doi:10.1016/0893-6080(89)90014-2. Jolliffe, I. T. (2002). Principal
Component Analysis (2nd ed.). Springer. doi:10.1007/b98835.
