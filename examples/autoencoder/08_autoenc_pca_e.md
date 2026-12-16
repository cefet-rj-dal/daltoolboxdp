## PCA Autoencoder (Encode) - Overview

A tied linear autoencoder trained under squared reconstruction error spans the principal-component subspace. `autoenc_pca_e()` fits this bottleneck analytically via SVD without iterative gradient epochs, returning orthogonal latent scores of dimension `encoding_size`.

Prerequisites
- Reticulate configured and Python with `pydaltoolboxdp` installed
- R packages: daltoolbox, tspredit, daltoolboxdp

Steps
1) Prepare the dataset (series windows)
2) Normalize data (min-max by group)
3) Split into train and test
4) Fit the analytic PCA encoder (reduce from 5 to 3 dimensions)
5) Inspect explained variance and transform test windows into latent scores


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# PCA autoencoder transformation (encode)
```


``` r
# Loading required packages
library(daltoolbox)
```

```
## 
## Anexando pacote: 'daltoolbox'
```

```
## O seguinte objeto é mascarado por 'package:base':
## 
##     transform
```

``` r
library(tspredit)
```

```
## Warning: pacote 'tspredit' foi compilado no R versão 4.5.3
```

``` r
library(daltoolboxdp)
```


``` r
# Example dataset (time series and windows)
data(tsd)

sw_size <- 5
ts <- ts_data(tsd$y, sw_size)

ts_head(ts)
```

```
##             t4        t3        t2        t1        t0
## [1,] 0.0000000 0.2474040 0.4794255 0.6816388 0.8414710
## [2,] 0.2474040 0.4794255 0.6816388 0.8414710 0.9489846
## [3,] 0.4794255 0.6816388 0.8414710 0.9489846 0.9974950
## [4,] 0.6816388 0.8414710 0.9489846 0.9974950 0.9839859
## [5,] 0.8414710 0.9489846 0.9974950 0.9839859 0.9092974
## [6,] 0.9489846 0.9974950 0.9839859 0.9092974 0.7780732
```


``` r
# Normalization (min-max by group)
preproc <- ts_norm_gminmax()
set_example_seed()
preproc <- fit(preproc, ts)
ts <- transform(preproc, ts)

ts_head(ts)
```

```
##             t4        t3        t2        t1        t0
## [1,] 0.5004502 0.6243512 0.7405486 0.8418178 0.9218625
## [2,] 0.6243512 0.7405486 0.8418178 0.9218625 0.9757058
## [3,] 0.7405486 0.8418178 0.9218625 0.9757058 1.0000000
## [4,] 0.8418178 0.9218625 0.9757058 1.0000000 0.9932346
## [5,] 0.9218625 0.9757058 1.0000000 0.9932346 0.9558303
## [6,] 0.9757058 1.0000000 0.9932346 0.9558303 0.8901126
```


``` r
# Train / test split
samp <- ts_sample(ts, test_size = 10)
train <- as.data.frame(samp$train)
test <- as.data.frame(samp$test)
```


``` r
# Creating and fitting the analytic PCA encoder (reduce from 5 to 3 dimensions)
auto <- autoenc_pca_e(5, 3)
auto <- fit(auto, train)
print(data.frame(
  explained_variance = auto$explained_variance,
  explained_variance_ratio = auto$explained_variance_ratio
))
```

```
##   explained_variance explained_variance_ratio
## 1       5.604231e-01             8.795004e-01
## 2       7.678312e-02             1.204996e-01
## 3       7.241084e-33             1.136380e-32
```


``` r
# Testing the encoder: projecting test windows onto the 3 principal components
print(head(test))
```

```
##          t4        t3        t2        t1        t0
## 1 0.7258342 0.8294719 0.9126527 0.9702046 0.9985496
## 2 0.8294719 0.9126527 0.9702046 0.9985496 0.9959251
## 3 0.9126527 0.9702046 0.9985496 0.9959251 0.9624944
## 4 0.9702046 0.9985496 0.9959251 0.9624944 0.9003360
## 5 0.9985496 0.9959251 0.9624944 0.9003360 0.8133146
## 6 0.9959251 0.9624944 0.9003360 0.8133146 0.7068409
```

``` r
result <- transform(auto, test)
print(head(result))
```

```
##            PC1          PC2           PC3
## [1,] 0.8297554  0.174452289  1.387779e-17
## [2,] 0.9485373  0.086855297 -1.309716e-16
## [3,] 1.0057403 -0.007415695 -1.734723e-18
## [4,] 0.9978078 -0.102499374  5.377643e-17
## [5,] 0.9252330 -0.192483896 -8.370041e-17
## [6,] 0.7925282 -0.271774460  1.431147e-17
```

References
- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. Neural Networks, 2(1), 53-58. https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.). Springer. https://doi.org/10.1007/b98835
