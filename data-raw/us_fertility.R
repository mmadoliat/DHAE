# Creates data/us_fertility.rda from USAfertility.csv (rows = ages, columns = years).
raw <- read.csv("data-raw/USAfertility.csv", check.names = FALSE)
years <- as.integer(setdiff(names(raw), "Age"))
ord <- order(years)
us_fertility <- t(as.matrix(raw[, -1L]))[ord, ]
dimnames(us_fertility) <- list(year = as.character(years[ord]), age = as.character(raw$Age))
save(us_fertility, file = "data/us_fertility.rda", compress = "xz")
