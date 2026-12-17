source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# PCA autoencoder transformation (encode-decode)

# Loading packages
library(daltoolbox)
library(tspredit)
library(daltoolboxdp)

# Example dataset (series -> windows)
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

# Fitting the analytic PCA autoencoder (5 -> 3 -> 5)
# Optional parameters: dtype = "float32" (or "float64"), device = "cpu" (or "cuda")
auto <- autoenc_pca_ed(5, 3, dtype = "float32", device = "cpu")
auto <- fit(auto, train)

print(data.frame(
  train_mse = auto$train_loss,
  cumulative_var_ratio = sum(auto$explained_variance_ratio),
  epochs = auto$epochs
))

# Testing: reconstruction of the test set
print(head(test))
result <- transform(auto, test)
print(head(result))

# Evaluating reconstruction quality: R2 and MAPE per attribute
result <- as.data.frame(result)
names(result) <- names(test)
r2 <- c()
mape <- c()
for (col in names(test)) {
  r2_col <- cor(test[col], result[col])^2
  r2 <- append(r2, r2_col)
  mape_col <- mean((abs((result[col] - test[col])) / test[col])[[col]])
  mape <- append(mape, mape_col)
  print(paste(col, "R2 test:", r2_col, "MAPE:", mape_col))
}
print(paste("Means R2 test:", mean(r2), "MAPE:", mean(mape)))
