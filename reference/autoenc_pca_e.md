# PCA Autoencoder - Encode

Creates a tied linear autoencoder whose weights are fitted analytically
to the principal-component subspace.

## Usage

``` r
autoenc_pca_e(input_size, encoding_size, ...)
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

An `autoenc_pca_e` object.

## Details

The encoder computes `(x - center) W` and the tied decoder computes
`z W' + center`, where the columns of `W` are the leading right singular
vectors of the training data. This is the global minimum of squared
reconstruction error for a linear bottleneck of the requested size. No
gradient epochs are required.

## References

Baldi, P., & Hornik, K. (1989). Neural networks and principal component
analysis: Learning from examples without local minima. Neural Networks,
2(1), 53-58. doi:10.1016/0893-6080(89)90014-2. Jolliffe, I. T. (2002).
Principal Component Analysis (2nd ed.). Springer. doi:10.1007/b98835.
