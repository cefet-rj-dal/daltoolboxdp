test_that("PCA autoencoder exposes analytic latent scores and reconstruction", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))
  set.seed(42)
  x <- matrix(rnorm(240), nrow = 40, ncol = 6)

  encoder <- daltoolbox::fit(autoenc_pca_e(6L, 3L), x)
  decoder <- daltoolbox::fit(autoenc_pca_ed(6L, 3L), x)
  pca <- stats::prcomp(x, center = TRUE, scale. = FALSE, rank. = 3L)
  expected <- sweep(
    pca$x[, 1:3, drop = FALSE] %*%
      t(pca$rotation[, 1:3, drop = FALSE]),
    2L, pca$center, "+"
  )

  expect_equal(dim(daltoolbox::transform(encoder, x)), c(40L, 3L))
  expect_equal(daltoolbox::transform(decoder, x), expected, tolerance = 2e-6)
  expect_equal(
    unname(crossprod(encoder$components)), diag(3), tolerance = 1e-10
  )
  expect_identical(encoder$epochs, 0L)
  expect_length(encoder$train_loss, 1L)
  expect_identical(encoder$dtype, "float32")
  expect_identical(encoder$device, "cpu")
  expect_true(reticulate::py_to_r(encoder$model$torch_num_threads_) >= 1L)
})
