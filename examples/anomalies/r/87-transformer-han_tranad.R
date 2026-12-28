source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
library(daltoolbox)
library(daltoolboxdp)
library(harbinger)

# Load example datasets bundled with harbinger
data(examples_anomalies)
dataset <- examples_anomalies$point_anomaly
head(dataset)

# Plot the time series
har_plot(harbinger(), dataset$serie)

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

# Detect anomalies
detection <- detect(model, dataset$serie)
print(detection |> dplyr::filter(event == TRUE))

# Evaluate detections against ground-truth labels
evaluation <- evaluate(model, detection$event, dataset$event)
print(evaluation$confMatrix)

# Plot detections over the series
har_plot(model, dataset$serie, detection, dataset$event)

# Plot residual scores and threshold
har_plot(model, attr(detection, "res"), detection, dataset$event, yline = attr(detection, "threshold"))
