## Objective

This Rmd demonstrates deep Transformer anomaly detection via TranAD (`han_tranad()`). TranAD performs two-phase focus-conditioned reconstruction over sliding windows; high combined reconstruction error indicates anomalies under the Harbinger contract.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
```

```
## 
## Attaching package: 'daltoolbox'
```

```
## The following object is masked from 'package:base':
## 
##     transform
```

``` r
library(daltoolboxdp)
library(harbinger)
```


``` r
# Load example datasets bundled with harbinger
data(examples_anomalies)
dataset <- examples_anomalies$simple
head(dataset)
```

```
##       serie event
## 1 1.0000000 FALSE
## 2 0.9689124 FALSE
## 3 0.8775826 FALSE
## 4 0.7316889 FALSE
## 5 0.5403023 FALSE
## 6 0.3153224 FALSE
```


``` r
# Plot the time series
har_plot(harbinger(), dataset$serie)
```

![plot of chunk unnamed-chunk-3](fig/87-transformer-han_tranad/unnamed-chunk-3-1.png)


``` r
# Define and fit TranAD detector
model <- han_tranad(
  input_size = 6L,
  d_model = 16L,
  nhead = 2L,
  num_layers = 1L,
  dim_feedforward = 32L,
  epochs = 10L,
  batch_size = 8L,
  lr = 0.01
)
set_example_seed()
model <- fit(model, dataset$serie)
```


``` r
# Detect anomalies
detection <- detect(model, dataset$serie)
print(detection |> dplyr::filter(event == TRUE))
```

```
##   idx event    type
## 1  50  TRUE anomaly
```


``` r
# Evaluate detections against ground-truth labels
evaluation <- evaluate(model, detection$event, dataset$event)
print(evaluation$confMatrix)
```

```
##           event      
## detection TRUE  FALSE
## TRUE      1     0    
## FALSE     0     100
```


``` r
# Plot detections over the series
har_plot(model, dataset$serie, detection, dataset$event)
```

![plot of chunk unnamed-chunk-7](fig/87-transformer-han_tranad/unnamed-chunk-7-1.png)


``` r
# Plot residual scores and threshold
har_plot(model, attr(detection, "res"), detection, dataset$event, yline = attr(detection, "threshold"))
```

```
## Warning: Using `size` aesthetic for lines was deprecated in ggplot2 3.4.0.
## ℹ Please use `linewidth` instead.
## ℹ The deprecated feature was likely used in the harbinger package.
##   Please report the issue at
##   <https://github.com/cefet-rj-dal/harbinger/issues>.
## This warning is displayed once per session.
## Call `lifecycle::last_lifecycle_warnings()` to see where this warning was
## generated.
```

![plot of chunk unnamed-chunk-8](fig/87-transformer-han_tranad/unnamed-chunk-8-1.png)

## References

- Tuli, S., Casale, G., & Jennings, N. R. (2022). TranAD: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data. PVLDB, 15(6), 1201-1214.
- Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS 2017, 30.
