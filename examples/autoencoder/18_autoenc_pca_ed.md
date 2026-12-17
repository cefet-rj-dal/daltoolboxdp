## PCA Autoencoder (Encode-Decode) - Overview

`autoenc_pca_ed()` fits a tied linear autoencoder analytically via SVD (`stats::prcomp()`) and loads the weights into frozen PyTorch `nn.Linear` encoder and decoder layers in `pydaltoolboxdp::AutoencPcaEd`. It maps observations through a rank-`k` bottleneck (`p -> k -> p`), achieving the global minimum of squared reconstruction error among all linear autoencoders of that bottleneck dimension (Bourlard & Kamp, 1988; Baldi & Hornik, 1989).

Prerequisites
- Reticulate configured and Python with `pydaltoolboxdp` and PyTorch installed
- R packages: `daltoolbox`, `tspredit`, `daltoolboxdp`

Steps
1) Build sliding windows from a time series (`tsd`)
2) Normalize data (min-max by group)
3) Split into train and test
4) Fit the analytic PCA autoencoder (5 -> 3 -> 5)
5) Reconstruct test windows and compute per-attribute quality metrics (R2, MAPE)


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# PCA autoencoder transformation (encode-decode)
```


``` r
# Loading packages
library(daltoolbox)
library(tspredit)
library(daltoolboxdp)
```


``` r
# Example dataset (series -> windows)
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
# Fitting the analytic PCA autoencoder (5 -> 3 -> 5)
# Optional parameters: dtype = "float32" (or "float64"), device = "cpu" (or "cuda")
auto <- autoenc_pca_ed(5, 3, dtype = "float32", device = "cpu")
auto <- fit(auto, train)

print(data.frame(
  train_mse = auto$train_loss,
  cumulative_var_ratio = sum(auto$explained_variance_ratio),
  epochs = auto$epochs
))
```

```
##      train_mse cumulative_var_ratio epochs
## 1 3.084031e-32                    1      0
```


``` r
# Testing: reconstruction of the test set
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
##           [,1]      [,2]      [,3]      [,4]      [,5]
## [1,] 0.7258341 0.8294719 0.9126527 0.9702046 0.9985496
## [2,] 0.8294719 0.9126527 0.9702047 0.9985496 0.9959251
## [3,] 0.9126526 0.9702046 0.9985495 0.9959251 0.9624944
## [4,] 0.9702047 0.9985496 0.9959251 0.9624944 0.9003360
## [5,] 0.9985496 0.9959251 0.9624944 0.9003359 0.8133146
## [6,] 0.9959251 0.9624943 0.9003359 0.8133146 0.7068409
```


``` r
# Evaluating reconstruction quality: R2 and MAPE per attribute
result <- as.data.frame(result)
names(result) <- names(test)
r2 <- c()
mape <- c()
for (col in names(test)) {
  r2_col <- cor(test[col], result[col])^2
  r2 <- append(r2, r2_col)
  mape_col <- mean((abs((result[col] - test[col])) / test[col])[[col]])
  mape <- append(mape, mape_col)
  print(paste(col, "R2 test:", r2_col, "MAPE:", mape_col))
}
```

```
## [1] "t4 R2 test: 0.999999999999767 MAPE: 5.34432409654964e-08"
## [1] "t3 R2 test: 0.999999999999917 MAPE: 3.77502983706538e-08"
## [1] "t2 R2 test: 0.999999999999968 MAPE: 2.94054525390629e-08"
## [1] "t1 R2 test: 0.999999999999973 MAPE: 4.30337560719442e-08"
## [1] "t0 R2 test: 0.999999999999995 MAPE: 3.12921672633607e-08"
```

``` r
print(paste("Means R2 test:", mean(r2), "MAPE:", mean(mape)))
```

```
## [1] "Means R2 test: 0.999999999999924 MAPE: 3.89849830421036e-08"
```

What to observe
- `autoenc_pca_ed()` achieves the optimal linear reconstruction MSE for bottleneck size `k` in zero gradient epochs.
- Use `dtype = "float64"` for double-precision PyTorch forward passes or `device = "cuda"` when running on GPU.
- Because it implements `autoenc_base_ed`, it works as a deterministic linear baseline inside reconstruction-based anomaly and change-point detectors.

References
- Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular value decomposition. Biological Cybernetics, 59(4-5), 291-294. https://doi.org/10.1007/BF00332918
- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. Neural Networks, 2(1), 53-58. https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.). Springer. https://doi.org/10.1007/b98835
