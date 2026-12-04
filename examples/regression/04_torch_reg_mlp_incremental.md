## PyTorch MLP Regressor — Incremental Learning

With `incremental = TRUE` (default), calling `fit()` again on a fitted `torch_reg_mlp()` continues training from the existing weights. Setting `incremental = FALSE` reinitializes the network parameters from scratch on every `fit()`. This mirrors `pydaltoolboxdp` example `04-torch-reg-mlp-incremental.md`.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
#install.packages("daltoolboxdp")
library(daltoolbox)
library(daltoolboxdp)
library(MASS)
```

```
## Warning: package 'MASS' was built under R version 4.5.3
```


``` r
# Dataset and sequential training batches
data(Boston)
Boston <- as.matrix(Boston)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, Boston)
boston_train <- sr$train
boston_test <- sr$test

mid <- floor(nrow(boston_train) / 2)
batch_1 <- boston_train[seq_len(mid), , drop = FALSE]
batch_2 <- boston_train[(mid + 1):nrow(boston_train), , drop = FALSE]
```


``` r
# Incremental training (incremental = TRUE, default)
model_inc <- torch_reg_mlp(
  attribute = "medv",
  hidden_sizes = c(16L, 8L),
  dropout = 0,
  normalization = "layer",
  epochs = 30L,
  batch_size = 32L,
  lr = 0.05,
  incremental = TRUE
)
set_example_seed()
model_inc <- fit(model_inc, batch_1)
eval_1 <- evaluate(model_inc, boston_test[, "medv"], predict(model_inc, boston_test))

model_inc <- fit(model_inc, batch_2)
eval_2 <- evaluate(model_inc, boston_test[, "medv"], predict(model_inc, boston_test))
stage2_first_loss_inc <- model_inc$train_loss_hist[1]
```


``` r
# Retraining from scratch (incremental = FALSE)
model_reset <- torch_reg_mlp(
  attribute = "medv",
  hidden_sizes = c(16L, 8L),
  dropout = 0,
  normalization = "layer",
  epochs = 30L,
  batch_size = 32L,
  lr = 0.05,
  incremental = FALSE
)
set_example_seed()
model_reset <- fit(model_reset, batch_1)
model_reset <- fit(model_reset, batch_2)
eval_reset <- evaluate(model_reset, boston_test[, "medv"], predict(model_reset, boston_test))

print(c(
  mse_after_batch_1 = eval_1$metrics$mse,
  mse_after_batch_2_inc = eval_2$metrics$mse,
  mse_after_batch_2_reset = eval_reset$metrics$mse,
  stage2_first_loss_inc = stage2_first_loss_inc,
  stage2_first_loss_reset = model_reset$train_loss_hist[1]
))
```

```
##       mse_after_batch_1   mse_after_batch_2_inc mse_after_batch_2_reset 
##                18.95208                23.97093                38.84373 
##   stage2_first_loss_inc stage2_first_loss_reset 
##                49.55616               565.96948
```

References
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
- Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.
