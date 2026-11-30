#' U.S. age-specific fertility rates, 1933--2023
#'
#' Annual age-specific fertility rates of U.S. women (births per woman, not
#' per 1,000 women) for single ages 13--54 and calendar years 1933--2023,
#' used in Section 3.1 of the paper. Each row is one yearly curve.
#'
#' @format A numeric matrix with 91 rows (years 1933--2023, row names) and
#'   42 columns (ages 13--54, column names).
#' @source File \code{USAfertility.csv} of the DHAE repository
#'   (\url{https://github.com/mmadoliat/DHAE}). The values correspond to the
#'   age-specific fertility rates for the U.S.A. distributed by the Human
#'   Fertility Database (Max Planck Institute for Demographic Research and
#'   Vienna Institute of Demography, \url{https://www.humanfertility.org});
#'   users should cite the HFD and observe its terms of use.
#' @examples
#' dim(us_fertility)
#' matplot(as.integer(colnames(us_fertility)), t(us_fertility), type = "l",
#'         lty = 1, col = hcl.colors(91), xlab = "Age", ylab = "Rate")
"us_fertility"
