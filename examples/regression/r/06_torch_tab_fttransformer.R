source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)

# Dataset for mixed tabular regression analysis
library(MASS)
data(Boston)
boston_df <- as.data.frame(Boston)
boston_df$chas_band <- ifelse(boston_df$chas > 0, "river", "inland")

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, boston_df)
boston_train <- sr$train
boston_test <- sr$test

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

# Model adjustment
train_prediction <- predict(model, boston_train)
train_eval <- evaluate(model, boston_train[, "medv"], train_prediction)
print(train_eval$metrics)

# Test evaluation
test_prediction <- predict(model, boston_test)
test_eval <- evaluate(model, boston_test[, "medv"], test_prediction)
print(test_eval$metrics)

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
