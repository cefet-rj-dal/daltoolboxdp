.pydaltoolboxdp_state <- new.env(parent = emptyenv())

# Import the single Python implementation used by all Deep ++ R adapters.
.pydaltoolboxdp_module <- function() {
  if (is.null(.pydaltoolboxdp_state$module)) {
    if (!reticulate::py_module_available("pydaltoolboxdp")) {
      stop(
        paste0(
          "The Python package 'pydaltoolboxdp' is required. ",
          "Install it in the Python environment selected by reticulate."
        ),
        call. = FALSE
      )
    }
    .pydaltoolboxdp_state$module <- reticulate::import(
      "pydaltoolboxdp",
      convert = TRUE
    )
  }
  .pydaltoolboxdp_state$module
}

.sync_py_model_skip <- c(
  "model",
  "preprocess",
  "preprocess_model",
  "x",
  "attribute",
  "slevels",
  "ilevels",
  "task",
  "classes_",
  "train_loss",
  "val_loss",
  "train_loss_hist",
  "val_loss_hist",
  "epochs_done"
)

.sync_py_coerce <- function(r_val, py_val, builtins) {
  if (is.null(r_val) || reticulate::py_is_null_xptr(py_val)) {
    return(r_val)
  }
  if (isTRUE(reticulate::py_to_r(builtins$isinstance(py_val, builtins$bool)))) {
    return(isTRUE(r_val))
  }
  if (isTRUE(reticulate::py_to_r(builtins$isinstance(py_val, builtins$int)))) {
    return(as.integer(r_val))
  }
  if (isTRUE(reticulate::py_to_r(builtins$isinstance(py_val, builtins$float)))) {
    return(as.numeric(r_val))
  }
  if (isTRUE(reticulate::py_to_r(builtins$isinstance(py_val, builtins$str)))) {
    return(as.character(r_val))
  }
  r_val
}

.sync_py_equal <- function(r_val, py_val_r) {
  if (is.null(r_val) && is.null(py_val_r)) {
    return(TRUE)
  }
  if (is.null(r_val) || is.null(py_val_r)) {
    return(FALSE)
  }
  if (is.list(r_val) && !is.data.frame(r_val) && !is.list(py_val_r)) {
    py_val_r <- as.list(py_val_r)
  } else if (!is.list(r_val) && is.list(py_val_r) && !is.data.frame(py_val_r)) {
    r_val <- as.list(r_val)
  }
  if (is.logical(r_val) && is.logical(py_val_r)) {
    return(identical(r_val, py_val_r))
  }
  if (is.numeric(r_val) && is.numeric(py_val_r)) {
    return(length(r_val) == length(py_val_r) && isTRUE(all(r_val == py_val_r)))
  }
  if (is.character(r_val) && is.character(py_val_r)) {
    return(identical(r_val, py_val_r))
  }
  isTRUE(all.equal(r_val, py_val_r, check.attributes = FALSE))
}

.sync_py_model <- function(obj) {
  py_model <- obj$model
  if (is.null(py_model)) {
    return(obj)
  }

  builtins <- reticulate::import_builtins(convert = FALSE)
  py_cls <- builtins$type(py_model)
  py_none <- reticulate::py_none()

  candidates <- setdiff(names(obj), .sync_py_model_skip)
  syncable <- character(0)
  changed <- list()

  # Step 1: snapshot diff before mutating any attribute on py_model
  for (name in candidates) {
    if (!reticulate::py_has_attr(py_model, name)) {
      next
    }
    py_val <- reticulate::py_get_attr(py_model, name, silent = TRUE)
    if (is.null(py_val) || isTRUE(reticulate::py_to_r(builtins$callable(py_val)))) {
      next
    }
    desc <- builtins$getattr(py_cls, name, py_none)
    if (isTRUE(reticulate::py_to_r(builtins$isinstance(desc, builtins$property)))) {
      if (is.null(reticulate::py_to_r(reticulate::py_get_attr(desc, "fset")))) {
        next
      }
    }

    r_val <- obj[[name]]
    if (is.environment(r_val) || inherits(r_val, "dal_base")) {
      next
    }
    py_val_r <- reticulate::py_to_r(py_val)
    if (is.environment(py_val_r) || inherits(py_val_r, "python.builtin.object")) {
      next
    }
    if (is.atomic(r_val) && length(r_val) == 1L && is.na(r_val) && is.null(py_val_r)) {
      next
    }

    syncable <- c(syncable, name)
    coerced <- .sync_py_coerce(r_val, py_val, builtins)
    if (!.sync_py_equal(coerced, py_val_r)) {
      changed[[name]] <- coerced
    }
  }

  # Step 2: apply only changed attributes
  for (name in names(changed)) {
    reticulate::py_set_attr(py_model, name, changed[[name]])
    obj[[name]] <- changed[[name]]
  }

  # Step 3: read back any side-effect updates (e.g., property aliases) into obj
  if (length(changed) > 0L) {
    for (name in setdiff(syncable, names(changed))) {
      py_val_r <- reticulate::py_to_r(reticulate::py_get_attr(py_model, name, silent = TRUE))
      if (!.sync_py_equal(obj[[name]], py_val_r)) {
        obj[[name]] <- py_val_r
      }
    }
  }

  obj
}
