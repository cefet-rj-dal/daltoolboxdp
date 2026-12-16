## Stock Closing-Price Forecasting with TCN as Target Learner

About the method
- This example keeps the same stock-closing-price scenario, but now the target `close` is forecast with `ts_tcn()`.

Didactic goal: inspect how a Temporal Convolutional Network (TCN) behaves as the target learner inside the target-centered multivariate workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Stock closing-price forecasting with TCN as target learner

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
    ts_tcn(ts_norm_gminmax(), input_size = 4L, num_channels = c(8L, 8L), kernel_size = 2L, epochs = 10),
    variables = c("close", "open", "high", "low")
  ),
  models_x = list(
    open = ts_mv_spec(
      ts_tcn(ts_norm_gminmax(), input_size = 3L, num_channels = c(8L, 8L), kernel_size = 2L, epochs = 10),
      variables = c("open", "close", "high")
    ),
    high = ts_mv_spec(
      ts_tcn(ts_norm_gminmax(), input_size = 3L, num_channels = c(8L, 8L), kernel_size = 2L, epochs = 10),
      variables = c("high", "close", "open")
    ),
    low = ts_mv_spec(
      ts_tcn(ts_norm_gminmax(), input_size = 3L, num_channels = c(8L, 8L), kernel_size = 2L, epochs = 10),
      variables = c("low", "close", "open")
    ),
    volume = ts_mv_spec(
      ts_tcn(ts_norm_gminmax(), input_size = 3L, num_channels = c(8L, 8L), kernel_size = 2L, epochs = 10),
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
## [1] 86.87275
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
## [1] 85.74859
## 
## attr(,"prediction_x")$high
## [1] 88.96961
## 
## attr(,"prediction_x")$low
## [1] 86.52836
## 
## attr(,"prediction_x")$volume
## [1] 29560006
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 86.87275 85.74859 88.96961 86.52836 29560006
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
pred_5 <- predict(model, steps_ahead = 5)
pred_5
```

```
## [1] 86.87275 87.80040 87.96826 88.42956 88.68374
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
## [1] 85.74859 88.01184 87.74577 89.15618 89.70322
## 
## attr(,"prediction_x")$high
## [1] 88.96961 88.95562 90.25849 90.94375 91.72682
## 
## attr(,"prediction_x")$low
## [1] 86.52836 86.65643 87.00730 87.38085 87.92956
## 
## attr(,"prediction_x")$volume
## [1] 29560006 29560006 29560006 29560006 29560009
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 86.87275 85.74859 88.96961 86.52836 29560006
## 2 87.80040 88.01184 88.95562 86.65643 29560006
## 3 87.96826 87.74577 90.25849 87.00730 29560006
## 4 88.42956 89.15618 90.94375 87.38085 29560006
## 5 88.68374 89.70322 91.72682 87.92956 29560009
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
attr(pred_5, "system")
```

```
##      close     open     high      low   volume
## 1 86.87275 85.74859 88.96961 86.52836 29560006
## 2 87.80040 88.01184 88.95562 86.65643 29560006
## 3 87.96826 87.74577 90.25849 87.00730 29560006
## 4 88.42956 89.15618 90.94375 87.38085 29560006
## 5 88.68374 89.70322 91.72682 87.92956 29560009
```


``` r
ev_test <- evaluate(model, output, pred_5)
ev_test$metrics
```

```
##        mse      smape         R2
## 1 3.833635 0.02153133 -0.8149458
```


``` r
plot_ts_pred_mv(samp$train, samp$test, pred_5, variable = "close")
```

![plot of chunk unnamed-chunk-9](fig/20-stock-close-tcn-regression/unnamed-chunk-9-1.png)

What this example shows
- `ts_tcn()` can be reused directly as the target learner inside `ts_regsw_mv()`.
- The same learner family can be reused for the target and for all endogenous auxiliaries when the goal is a cleaner didactic comparison.
