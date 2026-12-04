## 23. Autoencoder (Encode-Decode) — Incremental Learning

By default (`incremental = TRUE`), repeated calls to `fit()` on `autoenc_ed()` preserve the learned network weights and continue optimization from the current state. Setting `incremental = FALSE` reinitializes the network from scratch on every `fit()`. This mirrors `pydaltoolboxdp` example `23-autoenc-ed-incremental.md`.

Prerequisites
- Reticulate configured with `pydaltoolboxdp >= 1.0.737`
- R packages: daltoolbox, tspredit, daltoolboxdp, ggplot2


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Installing packages
#install.packages("tspredit")
#install.packages("daltoolboxdp")
```


``` r
# Loading packages
library(daltoolbox)
```

```
## 
## Attaching package: 'daltoolbox'
```

```
## The following object is masked from 'package:base':
## 
##     transform
```

``` r
library(tspredit)
library(daltoolboxdp)
library(ggplot2)
```

```
## Warning: package 'ggplot2' was built under R version 4.5.3
```


``` r
# Example dataset (series -> normalized windows -> sequential batches)
data(tsd)

sw_size <- 5
ts <- ts_data(tsd$y, sw_size)

preproc <- ts_norm_gminmax()
set_example_seed()
preproc <- fit(preproc, ts)
ts <- transform(preproc, ts)

samp <- ts_sample(ts, test_size = 10)
train <- as.data.frame(samp$train)
test <- as.data.frame(samp$test)

mid <- floor(nrow(train) / 2)
train_batch_1 <- train[seq_len(mid), , drop = FALSE]
train_batch_2 <- train[(mid + 1):nrow(train), , drop = FALSE]
```


``` r
# Incremental training (incremental = TRUE, default)
auto_inc <- autoenc_ed(
  5, 3,
  epochs = 20L,
  batch_size = 8L,
  learning_rate = 0.01,
  incremental = TRUE
)
set_example_seed()
auto_inc <- fit(auto_inc, train_batch_1)
loss_stage_1 <- auto_inc$train_loss
mse_after_batch_1 <- mean((as.matrix(test) - as.matrix(transform(auto_inc, test)))^2)

auto_inc <- fit(auto_inc, train_batch_2)
loss_stage_2 <- auto_inc$train_loss
mse_after_batch_2 <- mean((as.matrix(test) - as.matrix(transform(auto_inc, test)))^2)

print(c(mse_after_batch_1 = mse_after_batch_1, mse_after_batch_2 = mse_after_batch_2))
```

```
## mse_after_batch_1 mse_after_batch_2 
##       0.005519704       0.026414473
```


``` r
# Cumulative training loss across both sequential batches
cum_loss <- data.frame(
  x = seq_len(length(loss_stage_1) + length(loss_stage_2)),
  train_loss = c(loss_stage_1, loss_stage_2)
)
grf <- plot_series(cum_loss, colors = c("Blue"))
plot(grf)
```

![plot of chunk unnamed-chunk-5](fig/23_autoenc_ed_incremental/unnamed-chunk-5-1.png)


``` r
# Training from scratch on each fit() (incremental = FALSE)
auto_reset <- autoenc_ed(
  5, 3,
  epochs = 20L,
  batch_size = 8L,
  learning_rate = 0.01,
  incremental = FALSE
)
set_example_seed()
auto_reset <- fit(auto_reset, train_batch_1)
auto_reset <- fit(auto_reset, train_batch_2)
mse_reset <- mean((as.matrix(test) - as.matrix(transform(auto_reset, test)))^2)

print(c(
  incremental_mse = mse_after_batch_2,
  reset_mse = mse_reset,
  stage2_first_loss_inc = loss_stage_2[1],
  stage2_first_loss_reset = auto_reset$train_loss[1]
))
```

```
##         incremental_mse               reset_mse   stage2_first_loss_inc 
##              0.02641447              0.06543768              0.08087092 
## stage2_first_loss_reset 
##              0.15247648
```

References
- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the Dimensionality of Data with Neural Networks. Science, 313(5786), 504-507.
- Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.
