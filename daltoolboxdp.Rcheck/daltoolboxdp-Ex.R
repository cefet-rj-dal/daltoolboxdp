pkgname <- "daltoolboxdp"
source(file.path(R.home("share"), "R", "examples-header.R"))
options(warn = 1)
options(pager = "console")
library('daltoolboxdp')

base::assign(".oldSearch", base::search(), pos = 'CheckExEnv')
base::assign(".old_wd", base::getwd(), pos = 'CheckExEnv')
cleanEx()
nameEx("autoenc_adv_e")
### * autoenc_adv_e

flush(stderr()); flush(stdout())

### Name: autoenc_adv_e
### Title: Adversarial Autoencoder - Encode
### Aliases: autoenc_adv_e

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_adv_e(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L),
##D   discriminator_hidden_sizes = c(64L, 32L),
##D   latent_prior_scale = 2
##D )
##D ae <- daltoolbox::fit(ae, X)
##D Z <- daltoolbox::transform(ae, X)
## End(Not run)




cleanEx()
nameEx("autoenc_adv_ed")
### * autoenc_adv_ed

flush(stderr()); flush(stdout())

### Name: autoenc_adv_ed
### Title: Adversarial Autoencoder - Encode-Decode
### Aliases: autoenc_adv_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_adv_ed(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L),
##D   discriminator_hidden_sizes = c(64L, 32L),
##D   latent_prior_scale = 2
##D )
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)
## End(Not run)




cleanEx()
nameEx("autoenc_conv_e")
### * autoenc_conv_e

flush(stderr()); flush(stdout())

### Name: autoenc_conv_e
### Title: Convolutional Autoencoder - Encode
### Aliases: autoenc_conv_e

### ** Examples

## Not run: 
##D # Conv1D-based encoder expects data reshaped internally to (n, 1, input_size)
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_conv_e(input_size = 20, encoding_size = 5, epochs = 100)
##D ae <- daltoolbox::fit(ae, X)
##D Z  <- daltoolbox::transform(ae, X)   # 50 x 5 encodings
## End(Not run)

# See:
# https://github.com/cefet-rj-dal/daltoolbox/blob/main/autoencoder/autoenc_conv_e.md



cleanEx()
nameEx("autoenc_conv_ed")
### * autoenc_conv_ed

flush(stderr()); flush(stdout())

### Name: autoenc_conv_ed
### Title: Convolutional Autoencoder - Encode-Decode
### Aliases: autoenc_conv_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_conv_ed(input_size = 20, encoding_size = 5, epochs = 100)
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)  # same dims as X
##D mean((X - X_hat)^2)
## End(Not run)

# See:
# https://github.com/cefet-rj-dal/daltoolbox/blob/main/autoencoder/autoenc_conv_ed.md



cleanEx()
nameEx("autoenc_denoise_e")
### * autoenc_denoise_e

flush(stderr()); flush(stdout())

### Name: autoenc_denoise_e
### Title: Denoising Autoencoder - Encode
### Aliases: autoenc_denoise_e

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_denoise_e(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L),
##D   noise_factor = 0.2
##D )
##D ae <- daltoolbox::fit(ae, X)
##D Z <- daltoolbox::transform(ae, X)
##D dim(Z)
## End(Not run)




cleanEx()
nameEx("autoenc_denoise_ed")
### * autoenc_denoise_ed

flush(stderr()); flush(stdout())

### Name: autoenc_denoise_ed
### Title: Denoising Autoencoder - Encode-Decode
### Aliases: autoenc_denoise_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_denoise_ed(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L),
##D   noise_factor = 0.2
##D )
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)
##D mean((X - X_hat)^2)
## End(Not run)




cleanEx()
nameEx("autoenc_e")
### * autoenc_e

flush(stderr()); flush(stdout())

### Name: autoenc_e
### Title: Autoencoder - Encode
### Aliases: autoenc_e

### ** Examples

## Not run: 
##D X <- matrix(rnorm(2000), nrow = 100, ncol = 20)
##D 
##D ae <- autoenc_e(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L),
##D   activation = "relu"
##D )
##D ae <- daltoolbox::fit(ae, X)
##D Z <- daltoolbox::transform(ae, X)
##D dim(Z)
## End(Not run)




cleanEx()
nameEx("autoenc_ed")
### * autoenc_ed

flush(stderr()); flush(stdout())

### Name: autoenc_ed
### Title: Autoencoder - Encode-Decode
### Aliases: autoenc_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_ed(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L),
##D   decoder_hidden_sizes = c(64L, 128L)
##D )
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)
##D mean((X - X_hat)^2)
## End(Not run)




cleanEx()
nameEx("autoenc_lstm_e")
### * autoenc_lstm_e

flush(stderr()); flush(stdout())

### Name: autoenc_lstm_e
### Title: LSTM Autoencoder - Encode
### Aliases: autoenc_lstm_e

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_lstm_e(
##D   input_size = 20,
##D   encoding_size = 5,
##D   lstm_hidden_size = 16,
##D   sequence_length = 4,
##D   num_layers = 2,
##D   dropout = 0.1
##D )
##D ae <- daltoolbox::fit(ae, X)
##D Z <- daltoolbox::transform(ae, X)
##D dim(Z)
## End(Not run)




cleanEx()
nameEx("autoenc_lstm_ed")
### * autoenc_lstm_ed

flush(stderr()); flush(stdout())

### Name: autoenc_lstm_ed
### Title: LSTM Autoencoder - Encode-Decode
### Aliases: autoenc_lstm_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_lstm_ed(
##D   input_size = 20,
##D   encoding_size = 5,
##D   lstm_hidden_size = 16,
##D   sequence_length = 4,
##D   num_layers = 2,
##D   dropout = 0.1
##D )
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)
## End(Not run)




cleanEx()
nameEx("autoenc_stacked_e")
### * autoenc_stacked_e

flush(stderr()); flush(stdout())

### Name: autoenc_stacked_e
### Title: Stacked Autoencoder - Encode
### Aliases: autoenc_stacked_e

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_stacked_e(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoding_sizes = c(12L, 8L, 5L),
##D   encoder_hidden_sizes = list(c(64L), c(32L), c(16L))
##D )
##D ae <- daltoolbox::fit(ae, X)
##D Z <- daltoolbox::transform(ae, X)
## End(Not run)




cleanEx()
nameEx("autoenc_stacked_ed")
### * autoenc_stacked_ed

flush(stderr()); flush(stdout())

### Name: autoenc_stacked_ed
### Title: Stacked Autoencoder - Encode-Decode
### Aliases: autoenc_stacked_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_stacked_ed(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoding_sizes = c(12L, 8L, 5L),
##D   encoder_hidden_sizes = list(c(64L), c(32L), c(16L))
##D )
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)
## End(Not run)




cleanEx()
nameEx("autoenc_variational_e")
### * autoenc_variational_e

flush(stderr()); flush(stdout())

### Name: autoenc_variational_e
### Title: Variational Autoencoder - Encode
### Aliases: autoenc_variational_e

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_variational_e(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L, 32L),
##D   reconstruction_loss = "mse"
##D )
##D ae <- daltoolbox::fit(ae, X)
##D Z <- daltoolbox::transform(ae, X)
##D dim(Z)
## End(Not run)




cleanEx()
nameEx("autoenc_variational_ed")
### * autoenc_variational_ed

flush(stderr()); flush(stdout())

### Name: autoenc_variational_ed
### Title: Variational Autoencoder - Encode-Decode
### Aliases: autoenc_variational_ed

### ** Examples

## Not run: 
##D X <- matrix(rnorm(1000), nrow = 50, ncol = 20)
##D ae <- autoenc_variational_ed(
##D   input_size = 20,
##D   encoding_size = 5,
##D   encoder_hidden_sizes = c(128L, 64L, 32L),
##D   reconstruction_loss = "mse"
##D )
##D ae <- daltoolbox::fit(ae, X)
##D X_hat <- daltoolbox::transform(ae, X)
## End(Not run)




cleanEx()
nameEx("skcla_gb")
### * skcla_gb

flush(stderr()); flush(stdout())

### Name: skcla_gb
### Title: Gradient Boosting Classifier
### Aliases: skcla_gb

### ** Examples

## Not run: 
##D data(iris)
##D clf <- skcla_gb(
##D   attribute = "Species",
##D   slevels = levels(iris$Species),
##D   n_estimators = 150,
##D   learning_rate = 0.05
##D )
##D clf <- daltoolbox::fit(clf, iris)
##D pred <- predict(clf, iris)
##D table(pred, iris$Species)
## End(Not run)



cleanEx()
nameEx("torch_cla_mlp")
### * torch_cla_mlp

flush(stderr()); flush(stdout())

### Name: torch_cla_mlp
### Title: PyTorch MLP Classifier
### Aliases: torch_cla_mlp

### ** Examples

## Not run: 
##D library(daltoolboxdp)
##D model <- torch_cla_mlp(
##D   attribute = "class",
##D   slevels = c("A", "B"),
##D   input_size = 10,
##D   hidden_sizes = c(64L, 32L),
##D   normalization = "batch",
##D   init_method = "kaiming_uniform",
##D   epochs = 1000L
##D )
## End(Not run)



cleanEx()
nameEx("torch_reg_mlp")
### * torch_reg_mlp

flush(stderr()); flush(stdout())

### Name: torch_reg_mlp
### Title: PyTorch MLP Regressor
### Aliases: torch_reg_mlp

### ** Examples

## Not run: 
##D library(daltoolboxdp)
##D model <- torch_reg_mlp(
##D   attribute = "target",
##D   hidden_sizes = c(64L, 32L),
##D   normalization = "layer",
##D   output_activation = "none",
##D   epochs = 1000L
##D )
## End(Not run)



cleanEx()
nameEx("torch_ts_mlp")
### * torch_ts_mlp

flush(stderr()); flush(stdout())

### Name: torch_ts_mlp
### Title: PyTorch Time-Series MLP
### Aliases: torch_ts_mlp

### ** Examples

## Not run: 
##D library(daltoolboxdp)
##D model <- torch_ts_mlp(
##D   input_size = 12,
##D   input_map = tspredit::ts_lagmap("pacf"),
##D   hidden_sizes = c(32L, 16L),
##D   normalization = "batch",
##D   init_method = "kaiming_uniform",
##D   epochs = 100L
##D )
## End(Not run)



cleanEx()
nameEx("ts_conv1d")
### * ts_conv1d

flush(stderr()); flush(stdout())

### Name: ts_conv1d
### Title: Conv1D
### Aliases: ts_conv1d

### ** Examples

## Not run: 
##D library(daltoolboxdp)
##D model <- ts_conv1d(
##D   input_size = 12,
##D   input_map = tspredit::ts_lagmap("acf"),
##D   in_channels = 1L,
##D   conv_channels = c(32L, 64L),
##D   dense_hidden_sizes = c(64L, 16L),
##D   epochs = 100L
##D )
## End(Not run)



cleanEx()
nameEx("ts_lstm")
### * ts_lstm

flush(stderr()); flush(stdout())

### Name: ts_lstm
### Title: LSTM
### Aliases: ts_lstm

### ** Examples

## Not run: 
##D library(daltoolboxdp)
##D model <- ts_lstm(
##D   input_size = 12,
##D   input_map = tspredit::ts_lagmap("seasonal", seasonality = 4),
##D   hidden_size = 16L,
##D   sequence_length = 3L,
##D   num_layers = 2L,
##D   dropout = 0.1,
##D   mlp_hidden_sizes = c(16L, 8L),
##D   epochs = 100L
##D )
## End(Not run)



### * <FOOTER>
###
cleanEx()
options(digits = 7L)
base::cat("Time elapsed: ", proc.time() - base::get("ptime", pos = 'CheckExEnv'),"\n")
grDevices::dev.off()
###
### Local variables: ***
### mode: outline-minor ***
### outline-regexp: "\\(> \\)?### [*]+" ***
### End: ***
quit('no')
