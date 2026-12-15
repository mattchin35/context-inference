# Compute paired inference on an already matched vector of mouse differences.

# Args: differences finite numeric vector of paired differences, and
# zero_tolerance finite nonnegative numeric scalar in the same physical units.
# Returns one data.frame row. Mean, median, SD and pointwise 95% t limits retain
# the input units. Paired d_z and the test statistics, counts and p-values are
# unitless. Only the sign and signed-rank tests omit values within tolerance.
summarize_paired_inference <- function(differences, zero_tolerance) {
  if (!is.numeric(differences) || !is.null(dim(differences)) || any(!is.finite(differences))) {
    stop("Paired differences must be a finite numeric vector.", call. = FALSE)
  }
  if (!is.numeric(zero_tolerance) || length(zero_tolerance) != 1L ||
      !is.finite(zero_tolerance) || zero_tolerance < 0) {
    stop("zero_tolerance must be a finite nonnegative scalar.", call. = FALSE)
  }
  n_paired <- length(differences)
  location <- if (n_paired) mean(differences) else NA_real_
  spread <- if (n_paired >= 2L) stats::sd(differences) else NA_real_
  has_spread <- is.finite(spread) && spread > 0
  ranked <- differences[abs(differences) > zero_tolerance]
  n_ranked <- length(ranked)
  positive <- sum(ranked > 0)
  negative <- sum(ranked < 0)
  p_sign <- if (n_ranked) stats::binom.test(positive, n_ranked, p = 0.5, alternative = "two.sided")$p.value else NA_real_

  t_reason <- if (!n_paired) "no_paired_mice" else if (n_paired == 1L) "one_paired_mouse" else if (!has_spread) {
    if (is.finite(spread)) "zero_sample_sd" else "nonfinite_sample_sd"
  } else ""
  t_value <- p_t <- lower <- upper <- NA_real_
  if (has_spread) {
    fit <- tryCatch(stats::t.test(differences, mu = 0, alternative = "two.sided"), error = identity)
    if (inherits(fit, "error")) {
      message <- conditionMessage(fit)
      essentially_constant <- gettext("data are essentially constant", domain = "R-stats")
      t_reason <- if (identical(message, essentially_constant)) "essentially_constant" else paste("t_test_failed", message)
    } else {
      t_value <- unname(fit$statistic)
      p_t <- fit$p.value
      lower <- fit$conf.int[1L]
      upper <- fit$conf.int[2L]
    }
  }

  signed_rank <- summarize_exact_signed_ranks(ranked)
  data.frame(mean_difference = location, median_difference = if (n_paired) stats::median(differences) else NA_real_,
             sd_difference = spread, ci_lower = lower, ci_upper = upper, d_z = if (has_spread) location / spread else NA_real_,
             n_paired = n_paired, n_positive = positive, n_negative = negative, n_ties = n_paired - n_ranked,
             n_effective = n_ranked, p_sign_raw = p_sign, t_statistic = t_value,
             t_df = if (n_paired >= 2L) n_paired - 1L else NA_integer_, wilcoxon_v = signed_rank$V,
             n_ranked = n_ranked, p_t_raw = p_t, p_wilcoxon_raw = signed_rank$p, t_reason = t_reason,
             wilcoxon_reason = signed_rank$reason)
}

# Args: ranked finite nonzero numeric differences in their original units.
# Returns a list with positive midrank sum V, exact two-sided p and reason.
# Preserve the descriptive rank sum if the installed R cannot test it exactly.
summarize_exact_signed_ranks <- function(ranked) {
  if (!length(ranked)) return(list(V = NA_real_, p = NA_real_, reason = "no_nonzero_ranks"))
  V <- sum(rank(abs(ranked), ties.method = "average")[ranked > 0])
  warnings <- character()
  fit <- tryCatch(withCallingHandlers(
    stats::wilcox.test(ranked, mu = 0, alternative = "two.sided", exact = TRUE),
    warning = function(condition) {
      warnings <<- c(warnings, conditionMessage(condition))
      invokeRestart("muffleWarning")
    }
  ), error = identity)
  if (inherits(fit, "error")) {
    return(list(V = V, p = NA_real_, reason = paste("exact_signed_rank_unavailable", conditionMessage(fit))))
  }
  if (length(warnings) || !grepl("\\bexact\\b", fit$method, ignore.case = TRUE) ||
      !isTRUE(fit$statistic == V) || !is.finite(fit$p.value)) {
    return(list(V = V, p = NA_real_, reason = paste(c("exact_signed_rank_unavailable", unique(warnings)), collapse = " ")))
  }
  list(V = V, p = fit$p.value, reason = "")
}
