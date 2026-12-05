# TranAD parity: direct pydaltoolboxdp::HanTranAd vs daltoolboxdp::han_tranad.

pkgload::load_all(".", quiet = TRUE)

np <- reticulate::import("numpy", convert = FALSE)
torch <- reticulate::import("torch", convert = FALSE)
dp <- reticulate::import("pydaltoolboxdp", convert = FALSE)

serie <- sin(seq(0, 5 * pi, length.out = 96))
serie[71] <- serie[71] + 4.0

invisible(np$random$seed(317L)); invisible(torch$manual_seed(317L))
r_det <- han_tranad(
  input_size = 6L, d_model = 8L, nhead = 2L, num_layers = 1L,
  dim_feedforward = 16L, epochs = 4L, lr = 0.01, batch_size = 8L
)
r_det <- daltoolbox::fit(r_det, serie)
r_out <- harbinger::detect(r_det, serie)

invisible(np$random$seed(317L)); invisible(torch$manual_seed(317L))
py_det <- dp$HanTranAd(
  input_size = 6L, d_model = 8L, nhead = 2L, num_layers = 1L,
  dim_feedforward = 16L, epochs = 4L, lr = 0.01, batch_size = 8L
)
invisible(py_det$fit(serie))
py_out <- py_det$detect(serie)
py_res <- as.numeric(reticulate::py_to_r(py_out$attrs$get("res")))
py_thr <- as.numeric(unlist(reticulate::py_to_r(py_out$attrs$get("threshold"))))
py_evt <- as.logical(reticulate::py_to_r(py_out$get("event")$to_numpy()))
py_loss <- as.numeric(reticulate::py_to_r(py_det$train_loss_hist))

stopifnot(
  isTRUE(all.equal(r_det$train_loss_hist, py_loss, tolerance = 1e-7)),
  isTRUE(all.equal(attr(r_out, "res"), py_res, tolerance = 1e-7)),
  isTRUE(all.equal(attr(r_out, "threshold"), py_thr, tolerance = 1e-7)),
  identical(as.logical(r_out$event), py_evt)
)

message("TranAD reticulate parity: exact (tolerance=1e-7)")
