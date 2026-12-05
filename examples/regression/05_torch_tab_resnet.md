## PyTorch Tabular ResNet Regressor

About the method
- `torch_tab_resnet()` without `slevels` specializes `daltoolbox::regression()`, applying pre-normalized dense residual blocks (Gorishniy et al., 2021) for numeric prediction.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Regression Tabular ResNet with PyTorch

library(daltoolbox)
library(daltoolboxdp)
```


``` r
# Dataset for regression analysis
library(MASS)
```

```
## Warning: package 'MASS' was built under R version 4.5.3
```

``` r
data(Boston)
Boston <- as.matrix(Boston)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, Boston)
boston_train <- sr$train
boston_test <- sr$test
```


``` r
# Training
model <- torch_tab_resnet(
  attribute = "medv",
  d_block = 32L,
  num_blocks = 2L,
  dropout = 0.1,
  normalization = "layer",
  epochs = 60L,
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
## 1 14.71343 0.1280287 0.8365324
```


``` r
# Test evaluation
test_prediction <- predict(model, boston_test)
test_eval <- evaluate(model, boston_test[, "medv"], test_prediction)
print(test_eval$metrics)
```

```
##        mse     smape        R2
## 1 25.03783 0.1555709 0.5839194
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
  main = "Tabular ResNet Training Loss"
)
```

![plot of chunk unnamed-chunk-6](fig/05_torch_tab_resnet/unnamed-chunk-6-1.png)

References
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021, 34.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR 2016, pp. 770-778.
