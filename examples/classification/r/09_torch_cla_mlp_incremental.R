source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
#install.packages("daltoolboxdp")

library(daltoolbox)
library(daltoolboxdp)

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
