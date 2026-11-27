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
