## Stock Closing-Price Forecasting with N-BEATS as Target Learner

About the method
- This example keeps the same stock-closing-price scenario, but now the target `close` is forecast with `ts_nbeats()`.

Didactic goal: inspect how N-BEATS behaves as the target learner inside the target-centered multivariate workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Stock closing-price forecasting with N-BEATS as target learner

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
    ts_nbeats(ts_norm_gminmax(), input_size = 4L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
    variables = c("close", "open", "high", "low")
  ),
  models_x = list(
    open = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
      variables = c("open", "close", "high")
    ),
    high = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
      variables = c("high", "close", "open")
    ),
    low = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
      variables = c("low", "close", "open")
    ),
    volume = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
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
## [1] 85.82467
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
## [1] 86.68525
## 
## attr(,"prediction_x")$high
## [1] 88.97515
## 
## attr(,"prediction_x")$low
## [1] 86.17682
## 
## attr(,"prediction_x")$volume
## [1] 30227503
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 85.82467 86.68525 88.97515 86.17682 30227503
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
pred_5 <- predict(model, steps_ahead = 5)
pred_5
```

```
## [1] 85.82467 86.14435 86.50658 86.47269 86.58843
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
## [1] 86.68525 87.28456 87.46790 87.48907 87.63010
## 
## attr(,"prediction_x")$high
## [1] 88.97515 89.50522 89.27509 89.17169 89.50143
## 
## attr(,"prediction_x")$low
## [1] 86.17682 86.45311 86.73146 86.76138 86.93669
## 
## attr(,"prediction_x")$volume
## [1] 30227503 31704323 35073202 32827428 31243490
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 85.82467 86.68525 88.97515 86.17682 30227503
## 2 86.14435 87.28456 89.50522 86.45311 31704323
## 3 86.50658 87.46790 89.27509 86.73146 35073202
## 4 86.47269 87.48907 89.17169 86.76138 32827428
## 5 86.58843 87.63010 89.50143 86.93669 31243490
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
attr(pred_5, "system")
```

```
##      close     open     high      low   volume
## 1 85.82467 86.68525 88.97515 86.17682 30227503
## 2 86.14435 87.28456 89.50522 86.45311 31704323
## 3 86.50658 87.46790 89.27509 86.73146 35073202
## 4 86.47269 87.48907 89.17169 86.76138 32827428
## 5 86.58843 87.63010 89.50143 86.93669 31243490
```


``` r
ev_test <- evaluate(model, output, pred_5)
ev_test$metrics
```

```
##        mse      smape        R2
## 1 4.409753 0.01847737 -1.087696
```


``` r
plot_ts_pred_mv(samp$train, samp$test, pred_5, variable = "close")
```

![plot of chunk unnamed-chunk-9](fig/21-stock-close-nbeats-regression/unnamed-chunk-9-1.png)

What this example shows
- `ts_nbeats()` can be reused directly as the target learner inside `ts_regsw_mv()`.
- The same learner family can be reused for the target and for all endogenous auxiliaries when the goal is a cleaner didactic comparison.
