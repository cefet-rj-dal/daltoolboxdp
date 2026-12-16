## Stock Closing-Price Forecasting with PatchTST as Target Learner

About the method
- This example keeps the same stock-closing-price scenario, but now the target `close` is forecast with `ts_patchtst()`.

Didactic goal: inspect how PatchTST behaves as the target learner inside the target-centered multivariate workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Stock closing-price forecasting with PatchTST as target learner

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
    ts_patchtst(ts_norm_gminmax(), input_size = 4L, patch_len = 2L, stride = 1L, d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L, epochs = 10),
    variables = c("close", "open", "high", "low")
  ),
  models_x = list(
    open = ts_mv_spec(
      ts_patchtst(ts_norm_gminmax(), input_size = 3L, patch_len = 2L, stride = 1L, d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L, epochs = 10),
      variables = c("open", "close", "high")
    ),
    high = ts_mv_spec(
      ts_patchtst(ts_norm_gminmax(), input_size = 3L, patch_len = 2L, stride = 1L, d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L, epochs = 10),
      variables = c("high", "close", "open")
    ),
    low = ts_mv_spec(
      ts_patchtst(ts_norm_gminmax(), input_size = 3L, patch_len = 2L, stride = 1L, d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L, epochs = 10),
      variables = c("low", "close", "open")
    ),
    volume = ts_mv_spec(
      ts_patchtst(ts_norm_gminmax(), input_size = 3L, patch_len = 2L, stride = 1L, d_model = 8L, nhead = 2L, num_layers = 1L, dim_feedforward = 16L, epochs = 10),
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
## [1] 85.86431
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
## [1] 87.20116
## 
## attr(,"prediction_x")$high
## [1] 88.93911
## 
## attr(,"prediction_x")$low
## [1] 84.99122
## 
## attr(,"prediction_x")$volume
## [1] 35904591
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 85.86431 87.20116 88.93911 84.99122 35904591
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
pred_5 <- predict(model, steps_ahead = 5)
pred_5
```

```
## [1] 85.86431 85.88833 85.62206 85.80685 85.91661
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
## [1] 87.20116 86.94943 86.85859 87.31947 87.23253
## 
## attr(,"prediction_x")$high
## [1] 88.93911 89.04351 87.68626 88.78467 89.36698
## 
## attr(,"prediction_x")$low
## [1] 84.99122 86.36117 86.51045 86.07553 85.46576
## 
## attr(,"prediction_x")$volume
## [1] 35904591 38136438 38865038 38278596 38407213
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 85.86431 87.20116 88.93911 84.99122 35904591
## 2 85.88833 86.94943 89.04351 86.36117 38136438
## 3 85.62206 86.85859 87.68626 86.51045 38865038
## 4 85.80685 87.31947 88.78467 86.07553 38278596
## 5 85.91661 87.23253 89.36698 85.46576 38407213
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
attr(pred_5, "system")
```

```
##      close     open     high      low   volume
## 1 85.86431 87.20116 88.93911 84.99122 35904591
## 2 85.88833 86.94943 89.04351 86.36117 38136438
## 3 85.62206 86.85859 87.68626 86.51045 38865038
## 4 85.80685 87.31947 88.78467 86.07553 38278596
## 5 85.91661 87.23253 89.36698 85.46576 38407213
```


``` r
ev_test <- evaluate(model, output, pred_5)
ev_test$metrics
```

```
##        mse      smape        R2
## 1 4.994328 0.02078569 -1.364449
```


``` r
plot_ts_pred_mv(samp$train, samp$test, pred_5, variable = "close")
```

![plot of chunk unnamed-chunk-9](fig/22-stock-close-patchtst-regression/unnamed-chunk-9-1.png)

What this example shows
- `ts_patchtst()` can be reused directly as the target learner inside `ts_regsw_mv()`.
- The same learner family can be reused for the target and for all endogenous auxiliaries when the goal is a cleaner didactic comparison.
