# UCI Metro Interstate Traffic Volume: daily hybrid observations ---------------

# Mode of a character vector ignoring NA; ties broken by the smallest value
# in C-locale (code-point) order, as pandas' Series.mode().iloc[0].
.mode_chr <- function(x) {
  x <- x[!is.na(x)]
  if (!length(x)) return(NA_character_)
  u <- unique(x)
  if (length(u) == 1L) return(u)
  cnt <- tabulate(match(x, u), length(u))
  cand <- u[cnt == max(cnt)]
  if (length(cand) > 1L) cand <- sort(cand, method = "radix")[1L]
  cand
}

#' Metro Interstate Traffic Volume data as daily hybrid observations
#'
#' Reads the UCI Metro Interstate Traffic Volume data (hourly traffic volume
#' on westbound I-94, Minneapolis--St Paul, 2012--2018, with weather and
#' holiday information; CC BY 4.0) shipped with the package and builds the
#' daily hybrid data of Section 3.2 of the paper, following the paper's
#' notebook step by step:
#' \enumerate{
#'   \item duplicated time stamps are collapsed (mean of numeric columns,
#'     mode of categorical columns);
#'   \item days with traffic volumes at all 24 hours are retained (1,214
#'     days); each gives a curve \eqn{x_t = (X_t(0), \dots, X_t(23))};
#'   \item 49 nonfunctional variables per day (Table 1 of the paper):
#'     9 calendar variables (holiday and weekend indicators, year index, sine
#'     and cosine of month, weekday and day of year), 16 daily summaries
#'     (mean, minimum, maximum, SD) of temperature, rainfall, snowfall and
#'     cloud cover, rain and snow occurrence indicators, temperature and
#'     cloud-cover ranges, 9 indicators of the modal weather condition and 11
#'     indicators of the named holiday.
#' }
#' The curves are transformed by \eqn{\log(1 + x)}. The last \code{horizon}
#' days (by default 7: September 24--30, 2018) form the test block; when
#' \code{standardize = TRUE} the log curves (per hour) and the nonfunctional
#' variables (per column) are standardised with means and population SDs of
#' the pre-forecast days only.
#'
#' @param path Path to the zip (or csv / csv.gz) file; defaults to the copy
#'   in \code{system.file("extdata", package = "DHAE")}.
#' @param horizon Number of final days held out for forecasting.
#' @param standardize Logical; add standardised versions (see Details).
#' @return A list with \code{dates} (\code{Date}), \code{hour} (0:23),
#'   \code{counts} (days x 24 traffic volumes), \code{x_log}
#'   (\eqn{\log(1 + counts)}), \code{y_raw} (days x 49, with column names),
#'   \code{test} (logical, held-out days), and with
#'   \code{standardize = TRUE} also \code{x} and \code{y} (standardised) and
#'   the scaling constants \code{x_center}, \code{x_scale}, \code{y_center},
#'   \code{y_scale}.
#' @source Hogue, J. (2019). Metro Interstate Traffic Volume. UCI Machine
#'   Learning Repository, \doi{10.24432/C5X60B}. License CC BY 4.0.
#' @examples
#' \donttest{
#' m <- metro_traffic()
#' dim(m$counts); dim(m$y_raw)
#' range(m$dates[m$test])
#' }
#' @export
metro_traffic <- function(path = NULL, horizon = 7, standardize = TRUE) {
  if (is.null(path)) {
    path <- system.file("extdata", "metro_interstate_traffic_volume.zip", package = "DHAE")
  }
  if (!nzchar(path) || !file.exists(path)) stop("Metro data file not found.", call. = FALSE)
  if (grepl("\\.zip$", path, ignore.case = TRUE)) {
    td <- tempfile("metro")
    dir.create(td)
    on.exit(unlink(td, recursive = TRUE), add = TRUE)
    files <- utils::unzip(path, exdir = td)
    csv <- files[grepl("\\.csv(\\.gz)?$", files, ignore.case = TRUE)][1L]
  } else {
    csv <- path
  }
  con <- if (grepl("\\.gz$", csv)) gzfile(csv) else file(csv)
  raw <- utils::read.csv(con, stringsAsFactors = FALSE, na.strings = c("", "NA"))
  need <- c("holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main",
            "weather_description", "date_time", "traffic_volume")
  miss <- setdiff(need, names(raw))
  if (length(miss)) stop("Missing columns: ", paste(miss, collapse = ", "), call. = FALSE)
  # pandas (used by the paper's code) reads the string "None" as missing, so
  # non-holiday hours carry no holiday label; mirror that here.
  raw$holiday[!is.na(raw$holiday) & raw$holiday == "None"] <- NA
  raw$date <- substr(raw$date_time, 1L, 10L)
  raw$hr <- as.integer(substr(raw$date_time, 12L, 13L))
  raw <- raw[order(raw$date_time), ]

  # 1. Collapse duplicated (date, hour) rows.
  key <- paste(raw$date, sprintf("%02d", raw$hr))
  ukey <- sort(unique(key), method = "radix")
  gi <- match(key, ukey)
  ng <- tabulate(gi, length(ukey))
  num_mean <- function(v) as.numeric(rowsum(as.numeric(v), gi, reorder = TRUE)) / ng
  hourly <- data.frame(date = substr(ukey, 1L, 10L), hr = as.integer(substr(ukey, 12L, 13L)),
                       traffic_volume = num_mean(raw$traffic_volume), temp = num_mean(raw$temp),
                       rain_1h = num_mean(raw$rain_1h), snow_1h = num_mean(raw$snow_1h),
                       clouds_all = num_mean(raw$clouds_all), stringsAsFactors = FALSE)
  dup <- duplicated(key) | duplicated(key, fromLast = TRUE)
  mode_by_key <- function(v) {
    out <- v[match(ukey, key)]
    if (any(dup)) {
      kd <- unique(key[dup])
      out[match(kd, ukey)] <- vapply(split(v[dup], factor(key[dup], levels = kd)), .mode_chr, "")
    }
    out
  }
  hourly$holiday <- mode_by_key(raw$holiday)
  hourly$weather_main <- mode_by_key(raw$weather_main)

  # 2. Complete days.
  cnt <- table(hourly$date)
  days <- sort(names(cnt)[cnt == 24L], method = "radix")
  hourly <- hourly[hourly$date %in% days, ]
  hourly <- hourly[order(hourly$date, hourly$hr), ]
  counts <- matrix(hourly$traffic_volume, ncol = 24L, byrow = TRUE,
                   dimnames = list(days, sprintf("h%02d", 0:23)))
  dates <- as.Date(days)
  g <- factor(hourly$date, levels = days)
  agg <- function(v, fun) as.numeric(tapply(v, g, fun))
  sdf <- function(v) if (length(v) > 1L) stats::sd(v) else 0

  # 3. Nonfunctional variables.
  lt <- as.POSIXlt(dates)
  dow <- (lt$wday + 6L) %% 7L                 # Monday = 0, as pandas
  hol_mode <- vapply(split(hourly$holiday, g), .mode_chr, "")
  hol_mode[is.na(hol_mode)] <- "None"
  cal <- cbind(is_holiday = as.numeric(hol_mode != "None"),
               is_weekend = as.numeric(dow >= 5L),
               year_index = lt$year + 1900 - min(lt$year + 1900),
               month_sin = sin(2 * pi * (lt$mon + 1) / 12), month_cos = cos(2 * pi * (lt$mon + 1) / 12),
               weekday_sin = sin(2 * pi * dow / 7), weekday_cos = cos(2 * pi * dow / 7),
               doy_sin = sin(2 * pi * (lt$yday + 1) / 365.25), doy_cos = cos(2 * pi * (lt$yday + 1) / 365.25))
  cont <- NULL
  for (v in c("temp", "rain_1h", "snow_1h", "clouds_all")) {
    x <- hourly[[v]]
    blk <- cbind(agg(x, mean), agg(x, min), agg(x, max), agg(x, sdf))
    colnames(blk) <- paste0(v, c("_mean", "_min", "_max", "_std"))
    cont <- cbind(cont, blk)
  }
  cont <- cbind(cont, rain_any = as.numeric(cont[, "rain_1h_max"] > 0),
                snow_any = as.numeric(cont[, "snow_1h_max"] > 0),
                temp_range = cont[, "temp_max"] - cont[, "temp_min"],
                clouds_range = cont[, "clouds_all_max"] - cont[, "clouds_all_min"])
  wmode <- vapply(split(hourly$weather_main, g), .mode_chr, "")
  wcats <- c("Clear", "Clouds", "Rain", "Mist", "Snow", "Drizzle", "Haze", "Fog", "Thunderstorm")
  wx <- vapply(wcats, function(cc) as.numeric(!is.na(wmode) & wmode == cc), numeric(length(days)))
  colnames(wx) <- paste0("weather_", wcats)
  hcats <- utils::head(sort(setdiff(unique(hol_mode), "None"), method = "radix"), 12L)
  y_raw <- cbind(cal, cont, wx)
  if (length(hcats)) {
    hx <- vapply(hcats, function(cc) as.numeric(hol_mode == cc), numeric(length(days)))
    if (!is.matrix(hx)) hx <- matrix(hx, nrow = length(days))
    colnames(hx) <- paste0("holiday_", hcats)
    y_raw <- cbind(y_raw, hx)
  }
  rownames(y_raw) <- days
  ok <- stats::complete.cases(y_raw)
  counts <- counts[ok, , drop = FALSE]
  y_raw <- y_raw[ok, , drop = FALSE]
  dates <- dates[ok]

  n <- nrow(counts)
  test <- seq_len(n) > n - horizon
  out <- list(dates = dates, hour = 0:23, counts = counts, x_log = log1p(counts),
              y_raw = y_raw, test = test)
  if (standardize) {
    tr <- !test
    out$x_center <- colMeans(out$x_log[tr, ])
    out$x_scale <- .col_sd_pop(out$x_log[tr, ], out$x_center)
    out$y_center <- colMeans(y_raw[tr, ])
    out$y_scale <- .col_sd_pop(y_raw[tr, ], out$y_center)
    out$x <- sweep(sweep(out$x_log, 2L, out$x_center), 2L, out$x_scale, "/")
    out$y <- sweep(sweep(y_raw, 2L, out$y_center), 2L, out$y_scale, "/")
  }
  out
}
