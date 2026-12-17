## PCA Autoencoder (Encode) - Overview

A tied linear autoencoder trained under squared reconstruction error has no suboptimal local minima and spans the leading principal-component subspace (Bourlard & Kamp, 1988; Baldi & Hornik, 1989). `autoenc_pca_e()` fits the bottleneck analytically via SVD (`stats::prcomp()`) with zero gradient epochs and loads the tied weights into frozen PyTorch `nn.Linear` layers in `pydaltoolboxdp::AutoencPcaE`, which execute every forward pass on the configured `dtype` (`"float32"` or `"float64"`) and `device` (`"cpu"` or `"cuda"`).

Prerequisites
- Reticulate configured and Python with `pydaltoolboxdp` and PyTorch installed
- R packages: `daltoolbox`, `tspredit`, `daltoolboxdp`

Steps
1) Build sliding windows from a time series (`tsd`)
2) Normalize data (min-max by group)
3) Split into train and test
4) Fit the analytic PCA encoder (reduce from 5 to 3 dimensions)
5) Inspect explained variance, weight orthonormality, and encoded test scores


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
# Optional parameters: dtype = "float32" (or "float64"), device = "cpu" (or "cuda")
auto <- autoenc_pca_e(5, 3, dtype = "float32", device = "cpu")
auto <- fit(auto, train)

print(data.frame(
  component = paste0("PC", seq_len(auto$encoding_size)),
  explained_variance = auto$explained_variance,
  explained_variance_ratio = auto$explained_variance_ratio
))
```

```
##   component explained_variance explained_variance_ratio
## 1       PC1       5.604231e-01             8.795004e-01
## 2       PC2       7.678312e-02             1.204996e-01
## 3       PC3       7.241084e-33             1.136380e-32
```


``` r
# Verifying orthonormality of the principal-component encoder weights (W'W = I)
print(round(crossprod(auto$components), 6))
```

```
##     PC1 PC2 PC3
## PC1   1   0   0
## PC2   0   1   0
## PC3   0   0   1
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
##           [,1]         [,2]          [,3]
## [1,] 0.8297554  0.174452305 -7.078052e-08
## [2,] 0.9485373  0.086855300 -7.450581e-09
## [3,] 1.0057402 -0.007415673  3.352761e-08
## [4,] 0.9978077 -0.102499433 -1.862645e-08
## [5,] 0.9252329 -0.192483887  7.450581e-09
## [6,] 0.7925282 -0.271774441  2.980232e-08
```

``` r
print(dim(result))
```

```
## [1] 10  3
```

What to observe
- `fit()` is analytic (`auto$epochs == 0L`) and deterministic, requiring no learning-rate tuning.
- `transform()` executes the frozen PyTorch linear layer using `dtype` and `device`, returning an `n x encoding_size` matrix.
- `autoenc_pca_e()` shares the `autoenc_base_e` contract, so it can be swapped directly with iterative encoders such as `autoenc_e()`.

References
- Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular value decomposition. Biological Cybernetics, 59(4-5), 291-294. https://doi.org/10.1007/BF00332918
- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. Neural Networks, 2(1), 53-58. https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.). Springer. https://doi.org/10.1007/b98835
