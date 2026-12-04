source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Installing packages
#install.packages("tspredit")
#install.packages("daltoolboxdp")

# Loading packages
library(daltoolbox)
library(tspredit)
library(daltoolboxdp)
library(ggplot2)

# Example dataset (series -> normalized windows -> sequential batches)
data(tsd)

sw_size <- 5
ts <- ts_data(tsd$y, sw_size)

preproc <- ts_norm_gminmax()
set_example_seed()
preproc <- fit(preproc, ts)
ts <- transform(preproc, ts)

samp <- ts_sample(ts, test_size = 10)
train <- as.data.frame(samp$train)
test <- as.data.frame(samp$test)

mid <- floor(nrow(train) / 2)
train_batch_1 <- train[seq_len(mid), , drop = FALSE]
train_batch_2 <- train[(mid + 1):nrow(train), , drop = FALSE]

# Incremental training (incremental = TRUE, default)
auto_inc <- autoenc_ed(
  5, 3,
  epochs = 20L,
  batch_size = 8L,
  learning_rate = 0.01,
  incremental = TRUE
)
set_example_seed()
auto_inc <- fit(auto_inc, train_batch_1)
loss_stage_1 <- auto_inc$train_loss
mse_after_batch_1 <- mean((as.matrix(test) - as.matrix(transform(auto_inc, test)))^2)

auto_inc <- fit(auto_inc, train_batch_2)
loss_stage_2 <- auto_inc$train_loss
mse_after_batch_2 <- mean((as.matrix(test) - as.matrix(transform(auto_inc, test)))^2)

print(c(mse_after_batch_1 = mse_after_batch_1, mse_after_batch_2 = mse_after_batch_2))

# Cumulative training loss across both sequential batches
cum_loss <- data.frame(
  x = seq_len(length(loss_stage_1) + length(loss_stage_2)),
  train_loss = c(loss_stage_1, loss_stage_2)
)
grf <- plot_series(cum_loss, colors = c("Blue"))
plot(grf)

# Training from scratch on each fit() (incremental = FALSE)
auto_reset <- autoenc_ed(
  5, 3,
  epochs = 20L,
  batch_size = 8L,
  learning_rate = 0.01,
  incremental = FALSE
)
set_example_seed()
auto_reset <- fit(auto_reset, train_batch_1)
auto_reset <- fit(auto_reset, train_batch_2)
mse_reset <- mean((as.matrix(test) - as.matrix(transform(auto_reset, test)))^2)

print(c(
  incremental_mse = mse_after_batch_2,
  reset_mse = mse_reset,
  stage2_first_loss_inc = loss_stage_2[1],
  stage2_first_loss_reset = auto_reset$train_loss[1]
))
