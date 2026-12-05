source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Installation (if needed)
#install.packages("daltoolboxdp")

library(daltoolbox)
library(daltoolboxdp)

# Loading Iris dataset
iris <- datasets::iris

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
  main = "Tabular ResNet Training Loss"
)
