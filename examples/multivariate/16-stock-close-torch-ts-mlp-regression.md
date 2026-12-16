## Stock Closing-Price Forecasting with PyTorch MLP as Target Learner

About the method
- This example keeps the same stock-closing-price scenario, but now the target `close` is forecast with `torch_ts_mlp()`.

Didactic goal: inspect how a PyTorch-based feedforward MLP behaves as the target learner inside the target-centered multivariate workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Stock closing-price forecasting with PyTorch MLP as target learner

# Installing packages (if needed)
# install.packages("tspredit")
```


``` r
library(daltoolbox)
library(daltoolboxdp)
library(tspredit)
```


``` r
data(stocks)

if (!is.null(attr(stocks, "url"))) {
  stocks <- loadfulldata(stocks)
}

ticker_name <- if ("VALE3" %in% names(stocks)) "VALE3" else names(stocks)[1]
ticker <- stocks[[ticker_name]]
ticker <- ticker[, c("date", "open", "high", "low", "close", "volume")]
ticker <- stats::na.omit(ticker)
ticker <- subset(ticker, open > 0 & high > 0 & low > 0 & volume > 0)
cutoff_date <- max(ticker$date) - 365
ticker <- ticker[ticker$date > cutoff_date, ]

mv <- ts_data_mv(
  ticker[, c("open", "high", "low", "close", "volume")],
  y = "close",
  x = c("open", "high", "low", "volume")
)

samp <- ts_sample(mv, test_size = 5)
output <- tail(samp$test$close, 5)
```


``` r
model <- ts_regsw_mv(
  model_y = ts_mv_spec(
    torch_ts_mlp(
      ts_norm_gminmax(),
      input_size = 4L,
      hidden_sizes = c(8L, 4L),
      epochs = 10L,
      batch_size = 16L
    ),
    variables = c("close", "open", "high", "low")
  ),
  models_x = list(
    open = ts_mv_spec(
      torch_ts_mlp(
        ts_norm_gminmax(),
        input_size = 3L,
        hidden_sizes = c(8L, 4L),
        epochs = 10L,
        batch_size = 16L
      ),
      variables = c("open", "close", "high")
    ),
    high = ts_mv_spec(
      torch_ts_mlp(
        ts_norm_gminmax(),
        input_size = 3L,
        hidden_sizes = c(8L, 4L),
        epochs = 10L,
        batch_size = 16L
      ),
      variables = c("high", "close", "open")
    ),
    low = ts_mv_spec(
      torch_ts_mlp(
        ts_norm_gminmax(),
        input_size = 3L,
        hidden_sizes = c(8L, 4L),
        epochs = 10L,
        batch_size = 16L
      ),
      variables = c("low", "close", "open")
    ),
    volume = ts_mv_spec(
      torch_ts_mlp(
        ts_norm_gminmax(),
        input_size = 3L,
        hidden_sizes = c(8L, 4L),
        epochs = 10L,
        batch_size = 16L
      ),
      variables = c("volume", "close", "open")
    )
  ),
  window_size = 5
)
```


``` r
set_example_seed()
model <- fit(model, samp$train)
pred_1 <- predict(model, steps_ahead = 1)
pred_1
```

```
## [1] 58.30467
## attr(,"y_name")
## [1] "close"
## attr(,"x_names")
## [1] "open"   "high"   "low"    "volume"
## attr(,"variables")
## [1] "close"  "open"   "high"   "low"    "volume"
## attr(,"steps_ahead")
## [1] 1
## attr(,"prediction_x")
## attr(,"prediction_x")$open
## [1] 64.85309
## 
## attr(,"prediction_x")$high
## [1] 65.15943
## 
## attr(,"prediction_x")$low
## [1] 60.69888
## 
## attr(,"prediction_x")$volume
## [1] 14965380
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 58.30467 64.85309 65.15943 60.69888 14965380
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
pred_5 <- predict(model, steps_ahead = 5)
pred_5
```

```
## [1] 58.30467 55.48064 54.84539 52.78414 51.65137
## attr(,"y_name")
## [1] "close"
## attr(,"x_names")
## [1] "open"   "high"   "low"    "volume"
## attr(,"variables")
## [1] "close"  "open"   "high"   "low"    "volume"
## attr(,"steps_ahead")
## [1] 5
## attr(,"prediction_x")
## attr(,"prediction_x")$open
## [1] 64.85309 64.51955 62.61875 59.04196 59.15737
## 
## attr(,"prediction_x")$high
## [1] 65.15943 63.84009 59.38117 58.62451 58.07489
## 
## attr(,"prediction_x")$low
## [1] 60.69888 60.11022 59.56538 59.30127 58.86342
## 
## attr(,"prediction_x")$volume
## [1] 14965380 13270841 11399303  9747213  8921232
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 58.30467 64.85309 65.15943 60.69888 14965380
## 2 55.48064 64.51955 63.84009 60.11022 13270841
## 3 54.84539 62.61875 59.38117 59.56538 11399303
## 4 52.78414 59.04196 58.62451 59.30127  9747213
## 5 51.65137 59.15737 58.07489 58.86342  8921232
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
attr(pred_5, "system")
```

```
##      close     open     high      low   volume
## 1 58.30467 64.85309 65.15943 60.69888 14965380
## 2 55.48064 64.51955 63.84009 60.11022 13270841
## 3 54.84539 62.61875 59.38117 59.56538 11399303
## 4 52.78414 59.04196 58.62451 59.30127  9747213
## 5 51.65137 59.15737 58.07489 58.86342  8921232
```


``` r
ev_test <- evaluate(model, output, pred_5)
ev_test$metrics
```

```
##        mse     smape        R2
## 1 1088.678 0.4640765 -514.4092
```


``` r
plot_ts_pred_mv(samp$train, samp$test, pred_5, variable = "close")
```

![plot of chunk unnamed-chunk-9](fig/16-stock-close-torch-ts-mlp-regression/unnamed-chunk-9-1.png)

What this example shows
- `torch_ts_mlp()` can be reused directly as the target learner inside `ts_regsw_mv()`.
- The same PyTorch learner family can be reused for the target and for all endogenous auxiliaries when the goal is a cleaner didactic comparison.

