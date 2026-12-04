## PyTorch MLP Classifier — Incremental Learning

By default (`incremental = TRUE`), `torch_cla_mlp()` preserves its learned weights across repeated calls to `fit()`. Setting `incremental = FALSE` reinitializes the neural network from scratch on every `fit()`. This mirrors `pydaltoolboxdp` example `04-torch-cla-mlp-incremental.md`.

Prerequisites
- R packages: daltoolbox, daltoolboxdp
- Python accessible via reticulate with `pydaltoolboxdp >= 1.0.737`


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
#install.packages("daltoolboxdp")
```


``` r
library(daltoolbox)
library(daltoolboxdp)
```


``` r
# Loading Iris dataset and splitting into two sequential training batches + test
iris <- datasets::iris
slevels <- levels(iris$Species)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, iris)
iris_train <- sr$train
iris_test <- sr$test

set.seed(2)
sr2 <- sample_random()
sr2 <- train_test(sr2, iris_train, perc = 0.5)
batch_1 <- sr2$train
batch_2 <- sr2$test
```


``` r
# Incremental training (incremental = TRUE, default)
model_inc <- torch_cla_mlp(
  attribute = "Species",
  slevels = slevels,
  input_size = 4L,
  hidden_sizes = c(16L, 8L),
  dropout = 0,
  normalization = "layer",
  epochs = 25L,
  batch_size = 16L,
  lr = 0.01,
  incremental = TRUE
)
set_example_seed()
model_inc <- fit(model_inc, batch_1)
eval_1 <- evaluate(model_inc, iris_test[, "Species"], predict(model_inc, iris_test))
loss_1_last <- tail(model_inc$train_loss_hist, 1)

model_inc <- fit(model_inc, batch_2)
eval_2 <- evaluate(model_inc, iris_test[, "Species"], predict(model_inc, iris_test))
stage2_first_loss_inc <- model_inc$train_loss_hist[1]
```


``` r
# Retraining from scratch (incremental = FALSE)
model_reset <- torch_cla_mlp(
  attribute = "Species",
  slevels = slevels,
  input_size = 4L,
  hidden_sizes = c(16L, 8L),
  dropout = 0,
  normalization = "layer",
  epochs = 25L,
  batch_size = 16L,
  lr = 0.01,
  incremental = FALSE
)
set_example_seed()
model_reset <- fit(model_reset, batch_1)
model_reset <- fit(model_reset, batch_2)
eval_reset <- evaluate(model_reset, iris_test[, "Species"], predict(model_reset, iris_test))

print(c(
  accuracy_after_batch_1 = eval_1$metrics$accuracy,
  accuracy_after_batch_2_inc = eval_2$metrics$accuracy,
  accuracy_after_batch_2_reset = eval_reset$metrics$accuracy,
  stage1_final_loss = loss_1_last,
  stage2_first_loss_inc = stage2_first_loss_inc,
  stage2_first_loss_reset = model_reset$train_loss_hist[1]
))
```

```
##       accuracy_after_batch_1   accuracy_after_batch_2_inc 
##                    0.9666667                    0.9666667 
## accuracy_after_batch_2_reset            stage1_final_loss 
##                    0.9333333                    0.1508582 
##        stage2_first_loss_inc      stage2_first_loss_reset 
##                    0.3046464                    1.1043777
```

References
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
- Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.
