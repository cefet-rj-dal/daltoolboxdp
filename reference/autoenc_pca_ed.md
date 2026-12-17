# PCA Autoencoder - Encode-Decode

Creates the reconstruction form of the analytically fitted, tied linear
PCA autoencoder.

## Usage

``` r
autoenc_pca_ed(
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

An `autoenc_pca_ed` object.

## Details

Fits the leading `encoding_size` principal components via
[`stats::prcomp()`](https://rdrr.io/r/stats/prcomp.html) and loads the
tied weights into frozen PyTorch `nn.Linear` layers inside
`pydaltoolboxdp::AutoencPcaEd`. Calling
[`transform()`](https://rdrr.io/r/base/transform.html) projects inputs
onto the principal subspace and decodes them back to `input_size`
dimensions, achieving the global minimum of squared reconstruction error
for a linear bottleneck of rank `encoding_size`.

## References

Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer
perceptrons and singular value decomposition. Biological Cybernetics,
59(4-5), 291-294. doi:10.1007/BF00332918. Baldi, P., & Hornik, K.
(1989). Neural networks and principal component analysis: Learning from
examples without local minima. Neural Networks, 2(1), 53-58.
doi:10.1016/0893-6080(89)90014-2. Jolliffe, I. T. (2002). Principal
Component Analysis (2nd ed.). Springer. doi:10.1007/b98835.
