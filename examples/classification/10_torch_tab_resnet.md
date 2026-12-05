## PyTorch Tabular ResNet Classifier

This example uses `torch_tab_resnet()` (Gorishniy et al., 2021) to classify the Iris dataset under the `daltoolbox` classification workflow.

Prerequisites
- R packages: daltoolbox, daltoolboxdp
- Python with PyTorch accessible via reticulate


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Installation (if needed)
#install.packages("daltoolboxdp")
```


``` r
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
# Loading Iris dataset
iris <- datasets::iris
```


``` r
# Training and evaluation with Tabular ResNet
slevels <- levels(iris$Species)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, iris)
iris_train <- sr$train
iris_test <- sr$test

model <- torch_tab_resnet(
  attribute = "Species",
  slevels = slevels,
  d_block = 16L,
  num_blocks = 2L,
  dropout = 0.1,
  normalization = "layer",
  epochs = 60L,
  batch_size = 16L,
  lr = 0.01
)

set_example_seed()
model <- fit(model, iris_train)
train_prediction <- predict(model, iris_train)
head(train_prediction)
```

```
##         setosa   versicolor    virginica
## 1 4.187560e-04 9.965588e-01 3.022358e-03
## 2 8.082881e-06 4.371791e-03 9.956201e-01
## 3 9.999965e-01 2.047190e-06 1.397272e-06
## 4 9.999968e-01 1.966501e-06 1.368181e-06
## 5 3.251709e-04 9.942325e-01 5.442273e-03
## 6 4.784206e-04 7.747924e-01 2.247292e-01
```

``` r
train_eval <- evaluate(model, iris_train[, "Species"], train_prediction)
print(train_eval$metrics)
```

```
##    accuracy TP TN FP FN precision recall sensitivity specificity f1
## 1 0.9666667 39 81  0  0         1      1           1           1  1
```


``` r
# Test prediction and evaluation
test_prediction <- predict(model, iris_test)

test_eval <- evaluate(model, iris_test[, "Species"], test_prediction)
print(test_eval$metrics)
```

```
##    accuracy TP TN FP FN precision recall sensitivity specificity f1
## 1 0.9666667 11 19  0  0         1      1           1           1  1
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

![plot of chunk unnamed-chunk-6](fig/10_torch_tab_resnet/unnamed-chunk-6-1.png)

References
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021, 34.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR 2016, pp. 770-778.
