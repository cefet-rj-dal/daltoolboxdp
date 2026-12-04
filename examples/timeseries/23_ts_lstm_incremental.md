## LSTM Time-Series Forecasting — Incremental Learning

With `incremental = TRUE` (default), `ts_lstm()` preserves its recurrent and dense weights across consecutive `fit()` calls so new time-series windows refine the existing model. Setting `incremental = FALSE` rebuilds the network from scratch on each `fit()`. This mirrors `pydaltoolboxdp` example `08-ts-lstm-incremental.md`.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
#install.packages("daltoolboxdp")
library(daltoolbox)
library(daltoolboxdp)
library(tspredit)
library(ggplot2)
```


``` r
# Sliding windows split into two sequential training batches and test
data(tsd)
ts <- ts_data(tsd$y, 6)
samp <- ts_sample(ts, test_size = 5)
io_train <- ts_projection(samp$train)
io_test <- ts_projection(samp$test)

mid <- floor(nrow(io_train$input) / 2)
x_1 <- io_train$input[seq_len(mid), , drop = FALSE]
y_1 <- io_train$output[seq_len(mid)]
x_2 <- io_train$input[(mid + 1):nrow(io_train$input), , drop = FALSE]
y_2 <- io_train$output[(mid + 1):length(io_train$output)]
```


``` r
# Incremental updates (incremental = TRUE, default)
model_inc <- ts_lstm(
  ts_norm_gminmax(),
  input_size = 5L,
  hidden_size = 5L,
  sequence_length = 5L,
  epochs = 8L,
  batch_size = 8L,
  lr = 0.01,
  incremental = TRUE
)
set_example_seed()
model_inc <- fit(model_inc, x = x_1, y = y_1)
model_inc <- fit(model_inc, x = x_2, y = y_2)

pred_inc <- as.vector(predict(model_inc, x = io_test$input[1, , drop = FALSE], steps_ahead = 5))
ev_inc <- evaluate(model_inc, as.vector(io_test$output), pred_inc)
stage2_first_loss_inc <- model_inc$train_loss_hist[1]
```


``` r
# Retraining from scratch (incremental = FALSE)
model_reset <- ts_lstm(
  ts_norm_gminmax(),
  input_size = 5L,
  hidden_size = 5L,
  sequence_length = 5L,
  epochs = 8L,
  batch_size = 8L,
  lr = 0.01,
  incremental = FALSE
)
set_example_seed()
model_reset <- fit(model_reset, x = x_1, y = y_1)
model_reset <- fit(model_reset, x = x_2, y = y_2)

pred_reset <- as.vector(predict(model_reset, x = io_test$input[1, , drop = FALSE], steps_ahead = 5))
ev_reset <- evaluate(model_reset, as.vector(io_test$output), pred_reset)

print(c(
  mse_inc = ev_inc$metrics$mse,
  mse_reset = ev_reset$metrics$mse,
  stage2_first_loss_inc = stage2_first_loss_inc,
  stage2_first_loss_reset = model_reset$train_loss_hist[1]
))
```

```
##                 mse_inc               mse_reset   stage2_first_loss_inc 
##               1.1368082               0.1835094               0.1357596 
## stage2_first_loss_reset 
##               0.6974331
```


``` r
# Forecast visualization for the incrementally updated LSTM
adjust <- as.vector(predict(model_inc, io_train$input))
yvalues <- c(as.vector(io_train$output), as.vector(io_test$output))
plot_ts_pred(y = yvalues, yadj = adjust, ypre = pred_inc) + theme(text = element_text(size = 16))
```

![plot of chunk unnamed-chunk-5](fig/23_ts_lstm_incremental/unnamed-chunk-5-1.png)

References
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.
- Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.
