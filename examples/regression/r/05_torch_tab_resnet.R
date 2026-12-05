source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Regression Tabular ResNet with PyTorch

library(daltoolbox)
library(daltoolboxdp)

# Dataset for regression analysis
library(MASS)
data(Boston)
Boston <- as.matrix(Boston)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, Boston)
boston_train <- sr$train
boston_test <- sr$test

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
  main = "Tabular ResNet Training Loss"
)
