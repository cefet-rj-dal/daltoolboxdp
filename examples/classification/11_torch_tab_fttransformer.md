## PyTorch Tabular FT-Transformer Classifier

This example uses `torch_tab_fttransformer()` (Gorishniy et al., 2021) to classify mixed numerical and categorical features derived from the Iris dataset under the `daltoolbox` classification workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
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
library(daltoolboxdp)
```


``` r
# Loading Iris dataset with an added categorical predictor
iris <- datasets::iris
iris$petal_band <- ifelse(iris$Petal.Length > 3.5, "long", "short")
slevels <- levels(iris$Species)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, iris)
iris_train <- sr$train
iris_test <- sr$test
```


``` r
# Training and evaluation with FT-Transformer
model <- torch_tab_fttransformer(
  attribute = "Species",
  slevels = slevels,
  d_token = 16L,
  nhead = 2L,
  num_layers = 2L,
  dim_feedforward = 32L,
  dropout = 0.1,
  epochs = 40L,
  batch_size = 16L,
  lr = 0.01
)

set_example_seed()
model <- fit(model, iris_train)
train_prediction <- predict(model, iris_train)
head(train_prediction)
```

```
##         setosa versicolor   virginica
## 1 0.0017984220 0.97401911 0.024182487
## 2 0.0005782938 0.01186010 0.987561584
## 3 0.9588975906 0.03823188 0.002870496
## 4 0.9588635564 0.03826409 0.002872374
## 5 0.0012960695 0.92110205 0.077601917
## 6 0.0010898024 0.81261939 0.186290771
```

``` r
train_eval <- evaluate(model, iris_train[, "Species"], train_prediction)
print(train_eval$metrics)
```

```
##    accuracy TP TN FP FN precision recall sensitivity specificity       f1
## 1 0.9333333 39 78  3  0 0.9285714      1           1    0.962963 0.962963
```


``` r
# Test prediction and evaluation
test_prediction <- predict(model, iris_test)
test_eval <- evaluate(model, iris_test[, "Species"], test_prediction)
print(test_eval$metrics)
```

```
##    accuracy TP TN FP FN precision recall sensitivity specificity        f1
## 1 0.9333333 11 17  2  0 0.8461538      1           1   0.8947368 0.9166667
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

![plot of chunk unnamed-chunk-5](fig/11_torch_tab_fttransformer/unnamed-chunk-5-1.png)

References
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021, 34.
- Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS 2017, 30.
