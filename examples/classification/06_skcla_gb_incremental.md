## Gradient Boosting Classifier — Incremental Learning

`skcla_gb()` wraps scikit-learn's `GradientBoostingClassifier` with `warm_start = TRUE` when `incremental = TRUE` (default). Each subsequent call to `fit()` appends `n_estimators` new boosting stages onto the existing ensemble. Setting `incremental = FALSE` retrains the ensemble from scratch. This mirrors `pydaltoolboxdp` example `05-skcla-gb-incremental.md`.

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

prep <- function(df) {
  df$species_encoded <- as.integer(as.factor(df$Species))
  df[, !names(df) %in% "Species"]
}
batch_1_enc <- prep(batch_1)
batch_2_enc <- prep(batch_2)
test_enc <- prep(iris_test)
```


``` r
# Incremental boosting (incremental = TRUE, default)
model_inc <- skcla_gb(
  "species_encoded", slevels,
  n_estimators = 40L,
  learning_rate = 0.05,
  max_depth = 2L,
  incremental = TRUE
)
set_example_seed()
model_inc <- fit(model_inc, batch_1_enc)
trees_1 <- length(model_inc$model$model$estimators_)
eval_1 <- evaluate(model_inc, iris_test[, "Species"], predict(model_inc, test_enc))

model_inc <- fit(model_inc, batch_2_enc)
trees_2 <- length(model_inc$model$model$estimators_)
eval_2 <- evaluate(model_inc, iris_test[, "Species"], predict(model_inc, test_enc))
```


``` r
# Retraining from scratch (incremental = FALSE)
model_reset <- skcla_gb(
  "species_encoded", slevels,
  n_estimators = 40L,
  learning_rate = 0.05,
  max_depth = 2L,
  incremental = FALSE
)
set_example_seed()
model_reset <- fit(model_reset, batch_1_enc)
model_reset <- fit(model_reset, batch_2_enc)
trees_reset <- length(model_reset$model$model$estimators_)
eval_reset <- evaluate(model_reset, iris_test[, "Species"], predict(model_reset, test_enc))

print(c(
  trees_after_batch_1 = trees_1,
  trees_after_batch_2_inc = trees_2,
  trees_after_batch_2_reset = trees_reset,
  accuracy_after_batch_1 = eval_1$metrics$accuracy,
  accuracy_after_batch_2_inc = eval_2$metrics$accuracy,
  accuracy_after_batch_2_reset = eval_reset$metrics$accuracy
))
```

```
##          trees_after_batch_1      trees_after_batch_2_inc 
##                  120.0000000                  240.0000000 
##    trees_after_batch_2_reset       accuracy_after_batch_1 
##                  120.0000000                    0.9000000 
##   accuracy_after_batch_2_inc accuracy_after_batch_2_reset 
##                    0.9666667                    0.9666667
```

References
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.
