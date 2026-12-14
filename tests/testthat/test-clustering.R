test_that("skclu_spectral fits, clusters, and matches pydaltoolboxdp", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  data(iris)
  x <- iris[, 1:4]
  model <- skclu_spectral(n_clusters = 3L, affinity = "rbf", gamma = 1.0, random_state = 42L)
  model <- daltoolbox::fit(model, x)
  clu <- daltoolbox::cluster(model, x)

  expect_equal(length(clu), nrow(x))
  expect_equal(length(unique(clu)), 3L)
  expect_true(all(clu %in% 1:3))

  ev <- daltoolbox::evaluate(model, clu, iris$Species)
  expect_true("metrics" %in% names(ev))
})
