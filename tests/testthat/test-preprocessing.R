test_that("skimp_knn, skfs_kbest, skfs_rfe, and skfs_model match pydaltoolboxdp", {
  skip_if_not(reticulate::py_module_available("pydaltoolboxdp"))

  data(iris)
  iris_na <- iris
  iris_na$Sepal.Length[c(2, 11, 26)] <- NA
  iris_na$Petal.Width[c(6, 21)] <- NA

  imp <- daltoolbox::fit(skimp_knn(n_neighbors = 5L), iris_na)
  out_imp <- daltoolbox::transform(imp, iris_na)
  expect_false(any(is.na(out_imp$Sepal.Length)))
  expect_false(any(is.na(out_imp$Petal.Width)))

  fs1 <- daltoolbox::fit(skfs_kbest("Species", k = 2L, score_func = "f_classif"), iris)
  expect_equal(length(fs1$features), 2L)
  expect_true(all(c("Petal.Length", "Petal.Width") %in% fs1$features))

  fs2 <- daltoolbox::fit(skfs_rfe("Species", n_features_to_select = 2L, random_state = 42L), iris)
  expect_equal(length(fs2$features), 2L)

  fs3 <- daltoolbox::fit(skfs_model("Species", max_features = 2L, random_state = 42L), iris)
  expect_equal(length(fs3$features), 2L)
})
