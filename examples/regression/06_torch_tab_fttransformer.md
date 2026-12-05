## PyTorch Tabular FT-Transformer Regressor

About the method
- `torch_tab_fttransformer()` without `slevels` specializes `daltoolbox::regression()`, tokenizing mixed numerical and categorical features for Transformer-based regression (Gorishniy et al., 2021).


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)
```


``` r
# Dataset for mixed tabular regression analysis
library(MASS)
```

```
## Warning: package 'MASS' was built under R version 4.5.3
```

``` r
data(Boston)
boston_df <- as.data.frame(Boston)
boston_df$chas_band <- ifelse(boston_df$chas > 0, "river", "inland")

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, boston_df)
boston_train <- sr$train
boston_test <- sr$test
```


``` r
# Training
model <- torch_tab_fttransformer(
  attribute = "medv",
  d_token = 16L,
  nhead = 2L,
  num_layers = 2L,
  dim_feedforward = 32L,
  dropout = 0.1,
  epochs = 40L,
  batch_size = 32L,
  lr = 0.01
)
set_example_seed()
model <- fit(model, boston_train)
```


``` r
# Model adjustment
train_prediction <- predict(model, boston_train)
train_eval <- evaluate(model, boston_train[, "medv"], train_prediction)
print(train_eval$metrics)
```

```
##        mse     smape        R2
## 1 29.63523 0.1928907 0.6707498
```


``` r
# Test evaluation
test_prediction <- predict(model, boston_test)
test_eval <- evaluate(model, boston_test[, "medv"], test_prediction)
print(test_eval$metrics)
```

```
##        mse     smape        R2
## 1 30.24048 0.2112637 0.4974612
```


``` r
# Training curve
plot(
  seq_along(model$train_loss_hist),
  model$train_loss_hist,
  type = "l",
  col = "blue",
  lwd = 2,
  xlab = "Epoch",
  ylab = "Training Loss",
  main = "FT-Transformer Training Loss"
)
```

![plot of chunk unnamed-chunk-6](fig/06_torch_tab_fttransformer/unnamed-chunk-6-1.png)

References
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021, 34.
- Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS 2017, 30.
