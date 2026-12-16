# PCA Autoencoder - Encode-Decode

Creates the reconstruction form of the analytically fitted, tied linear
PCA autoencoder.

## Usage

``` r
autoenc_pca_ed(input_size, encoding_size, ...)
```

## Arguments

- input_size:

  Integer. Number of input features per observation.

- encoding_size:

  Integer. Number of retained principal components.

- ...:

  Compatibility arguments accepted and ignored, allowing this analytic
  encoder to be used by pipelines that also configure iterative
  autoencoders.

## Value

An `autoenc_pca_ed` object.

## References

Baldi, P., & Hornik, K. (1989). Neural networks and principal component
analysis: Learning from examples without local minima. Neural Networks,
2(1), 53-58. doi:10.1016/0893-6080(89)90014-2. Jolliffe, I. T. (2002).
Principal Component Analysis (2nd ed.). Springer. doi:10.1007/b98835.
