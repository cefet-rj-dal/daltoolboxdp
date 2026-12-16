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
