source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Convolutional Autoencoder transformation (encode-decode)

# Considering a dataset with $p$ numerical attributes. 

# The goal of the autoencoder is to reduce the dimension of $p$ to $k$, such that these $k$ attributes are enough to recompose the original $p$ attributes. However, from the $k$ dimensions the data is returned back to $p$ dimensions. The higher the autoencoder quality, the more similar the output is to the input. 

# Installing packages
#install.packages("tspredit")
#install.packages("daltoolboxdp")

# Loading packages
library(daltoolbox)
library(tspredit)
library(daltoolboxdp)
library(ggplot2)

# Example dataset (series -> windows) 
data(tsd)

sw_size <- 5
ts <- ts_data(tsd$y, sw_size)

ts_head(ts)

# Normalization (min-max by group)
preproc <- ts_norm_gminmax()
set_example_seed(42L)
preproc <- fit(preproc, ts)
ts <- transform(preproc, ts)

ts_head(ts)

# Train/test split
samp <- ts_sample(ts, test_size = 10)
train <- as.data.frame(samp$train)
test <- as.data.frame(samp$test)

# Training autoencoder (reduce 5 -> 3)
auto <- autoenc_conv_ed(
  5, 3,
  hidden_channels = 8L,
  bottleneck_channels = 12L,
  kernel_size = 3L,
  epochs = 15L,
  batch_size = 8L
)
set_example_seed(42L)
auto <- fit(auto, train)

fit_loss <- data.frame(x = seq_along(auto$train_loss), train_loss = auto$train_loss)
if (!is.null(auto$val_loss) && length(auto$val_loss) > 0) {
  fit_loss$val_loss <- auto$val_loss
}

colors <- if ("val_loss" %in% names(fit_loss)) c("Blue", "Orange") else c("Blue")
grf <- plot_series(fit_loss, colors = colors)
plot(grf)

# Testing the autoencoder
# Show test samples and display reconstruction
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
