ref_path <- function(...) test_path("ref", ...)
read_ref <- function(f) unname(as.matrix(utils::read.csv(ref_path(f), header = FALSE)))
