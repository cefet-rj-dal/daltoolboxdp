source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# PCA autoencoder transformation (encode)

# Loading required packages
library(daltoolbox)
library(tspredit)
library(daltoolboxdp)

# Example dataset (time series and windows)
data(tsd)

sw_size <- 5
ts <- ts_data(tsd$y, sw_size)

ts_head(ts)

# Normalization (min-max by group)
preproc <- ts_norm_gminmax()
set_example_seed()
preproc <- fit(preproc, ts)
ts <- transform(preproc, ts)

ts_head(ts)

# Train / test split
samp <- ts_sample(ts, test_size = 10)
train <- as.data.frame(samp$train)
test <- as.data.frame(samp$test)

# Creating and fitting the analytic PCA encoder (reduce from 5 to 3 dimensions)
auto <- autoenc_pca_e(5, 3)
auto <- fit(auto, train)
print(data.frame(
  explained_variance = auto$explained_variance,
  explained_variance_ratio = auto$explained_variance_ratio
))

# Testing the encoder: projecting test windows onto the 3 principal components
print(head(test))
result <- transform(auto, test)
print(head(result))
