source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)

# Loading Iris dataset with an added categorical predictor
iris <- datasets::iris
iris$petal_band <- ifelse(iris$Petal.Length > 3.5, "long", "short")
slevels <- levels(iris$Species)

set.seed(1)
sr <- sample_random()
sr <- train_test(sr, iris)
iris_train <- sr$train
iris_test <- sr$test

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

train_eval <- evaluate(model, iris_train[, "Species"], train_prediction)
print(train_eval$metrics)

# Test prediction and evaluation
test_prediction <- predict(model, iris_test)
test_eval <- evaluate(model, iris_test[, "Species"], test_prediction)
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
