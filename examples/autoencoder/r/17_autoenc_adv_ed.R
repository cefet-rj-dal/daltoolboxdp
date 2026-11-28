source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Installing example dependencies (if needed)
#install.packages("tspredit")
#install.packages("daltoolboxdp")

# Loading required packages
library(daltoolbox)
library(tspredit)
library(daltoolboxdp)
library(ggplot2)

# Example dataset (series -> windows)
data(tsd)

sw_size <- 5                      # sliding window size (p)
ts <- ts_data(tsd$y, sw_size)     # convert series into windows with p columns

ts_head(ts)

# Normalization (min-max by group)
preproc <- ts_norm_gminmax()
set_example_seed()
preproc <- fit(preproc, ts)
ts <- transform(preproc, ts)

ts_head(ts)

# Train/test split
samp <- ts_sample(ts, test_size = 10)
train <- as.data.frame(samp$train)
test  <- as.data.frame(samp$test)

# Creating the adversarial autoencoder (encode-decode): 5 -> 3 -> 5 dimensions
auto <- autoenc_adv_ed(
  5, 3,
  encoder_hidden_sizes = 8L,
  decoder_hidden_sizes = 8L,
  discriminator_hidden_sizes = 8L,
  dropout = 0.1,
  latent_prior_scale = 1.5,
  epochs = 15L,
  batch_size = 8L
)

# Training the model
set_example_seed(42L)
auto <- fit(auto, train)

# Learning curves
fit_loss <- data.frame(
  x = seq_along(auto$train_loss),
  train_loss = auto$train_loss
)
if (!is.null(auto$val_loss) && length(auto$val_loss) > 0) {
  fit_loss$val_loss <- auto$val_loss
}
colors <- if ("val_loss" %in% names(fit_loss)) c("Blue", "Orange") else c("Blue")
grf <- plot_series(fit_loss, colors = colors)
plot(grf)

# Testing the autoencoder (reconstruction)
# Show samples from the test set and the generated reconstruction (p columns)
print(head(test))
result <- transform(auto, test)
print(head(result))

# Reconstruction metrics per column: MSE and R2
result <- as.data.frame(result)
names(result) <- names(test)
metrics <- data.frame(
  mse = vapply(names(test), function(col) mean((test[[col]] - result[[col]])^2), numeric(1)),
  R2 = vapply(names(test), function(col) cor(test[[col]], result[[col]])^2, numeric(1))
)
print(metrics)
