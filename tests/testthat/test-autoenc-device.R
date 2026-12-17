test_that("dense autoencoders forward the configured PyTorch device", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))
  set.seed(42)
  x <- matrix(rnorm(120), nrow = 30, ncol = 4)

  encoder <- daltoolbox::fit(
    autoenc_e(4L, 2L, epochs = 1L, batch_size = 10L, device = "cpu"),
    x
  )
  decoder <- daltoolbox::fit(
    autoenc_ed(4L, 2L, epochs = 1L, batch_size = 10L, device = "cpu"),
    x
  )

  expect_identical(encoder$device, "cpu")
  expect_identical(decoder$device, "cpu")
  expect_identical(as.character(encoder$model$device), "cpu")
  expect_identical(as.character(decoder$model$device), "cpu")
})
