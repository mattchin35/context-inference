# Equal-session group estimates and paired-mouse comparisons of choice outcomes.

choice_labels <- c("criterion-met", "criterion-unmet")
choice_outcomes <- c("switch_persistence", "post_first_correct_accuracy")

# Input: collector count table with one row per mouse/session/outcome/stratum/
# position. Returns that table with a measure, a proportion and its support.
choice_session_estimates <- function(counts) {
  counts$measure <- "choice_probability"
  counts$value <- NA_real_
  has_blocks <- !is.na(counts$blocks) & counts$blocks > 0
  counts$value[has_blocks] <- counts$successes[has_blocks] / counts$blocks[has_blocks]
  counts$starting_blocks <- counts$remaining_blocks <- NA_integer_

  retention <- counts[counts$outcome == "switch_persistence", , drop = FALSE]
  starts <- retention[retention$position == 1L, ]
  key <- c("mouse", "session", "stratum")
  # Keep recorded zero remaining blocks. A missing or zero start is undefined.
  retain <- merge(retention, starts[c(key, "blocks")], by = key, all.x = TRUE,
                  sort = FALSE, suffixes = c("", ".start"))
  retain$measure <- rep("retention", nrow(retain))
  retain$value <- rep(NA_real_, nrow(retain))
  retain$remaining_blocks <- retain$blocks
  retain$starting_blocks <- retain$blocks.start
  supported <- !is.na(retain$starting_blocks) & retain$starting_blocks > 0 & !is.na(retain$remaining_blocks)
  retain$value[supported] <- retain$remaining_blocks[supported] / retain$starting_blocks[supported]
  retain$blocks <- rep(NA_integer_, nrow(retain))
  rbind(counts, retain[names(counts)])
}

# Input: nonempty list of row indices and a value per row (proportions). Returns
# a table of group keys, means, sample SDs and number of finite observations.
choice_group_moments <- function(data, keys, value) {
  groups <- do.call(interaction, c(unname(as.list(data[keys])), list(drop = TRUE, lex.order = TRUE)))
  indices <- split(seq_len(nrow(data)), groups, drop = TRUE)
  do.call(rbind, lapply(indices, function(rows) {
    entry <- data[rows[1L], keys, drop = FALSE]
    observed <- rows[is.finite(value[rows])]
    entry$mean <- if (length(observed)) mean(value[observed]) else NA_real_
    entry$sd <- if (length(observed) >= 2L) stats::sd(value[observed]) else NA_real_
    entry$n <- length(observed)
    # Support is summed only over observations included in the displayed mean.
    for (field in intersect(c("n_sessions", "blocks", "starting_blocks", "remaining_blocks"), names(data))) {
      entry[[field]] <- sum(data[[field]][observed], na.rm = TRUE)
    }
    entry$mice <- if ("mouse" %in% names(data)) paste(sort(unique(data$mouse[observed])), collapse = ";") else ""
    entry
  }))
}

# Input: keyed mouse estimates with two label rows per position/measure, means
# in proportions. Returns those cells with a finite-both-label support flag.
pair_choice_mouse_estimates <- function(mouse_estimates) {
  keys <- c("mouse", "rule_id", "rule_version", "outcome", "stratum", "position", "measure")
  met <- mouse_estimates[mouse_estimates$label == choice_labels[1L], ]
  unmet <- mouse_estimates[mouse_estimates$label == choice_labels[2L], ]
  result <- merge(met[c(keys, "mean")], unmet[c(keys, "mean")], by = keys,
                  suffixes = c("_met", "_unmet"))
  result$paired <- is.finite(result$mean_met) & is.finite(result$mean_unmet)
  result$difference_pp <- 100 * (result$mean_met - result$mean_unmet)
  result
}

# Inputs: collector counts, label table and nonempty mouse/session roster data
# frames. IDs are character, choice positions/counts are integer, probabilities
# and sample SDs are proportions. Returns keyed session, mouse, paired mouse and
# cohort tables. Missing support has NA for means and zero contributing units.
summarize_context_switch_choices <- function(counts, labels, roster,
                                             rule_id = "fitted_primary", rule_version = "1") {
  session_key <- c("mouse", "session")
  roster <- roster[session_key]
  if (!nrow(roster) || anyNA(roster) || anyDuplicated(roster)) stop("Invalid choice summary roster.")
  eligible_labels <- labels[which(labels$rule_id == rule_id & labels$rule_version == rule_version), ]
  selected <- merge(roster, eligible_labels[c(session_key, "label")], by = session_key, all.x = TRUE)
  if (nrow(selected) != nrow(roster) || anyNA(selected$label) ||
      any(!selected$label %in% c(choice_labels, "unavailable"))) {
    stop("Exactly one valid label is required for each scoped session.")
  }
  counts <- merge(counts, selected, by = session_key)
  cells <- c("outcome", "stratum", "position", "measure")
  if (!nrow(counts) || anyDuplicated(counts[c(session_key, cells[1:3])]) ||
      nrow(unique(counts[session_key])) != nrow(roster)) stop("Invalid scoped choice counts.")
  sessions <- choice_session_estimates(counts)
  mouse_cells <- merge(data.frame(mouse = unique(roster$mouse)), unique(sessions[cells]), by = NULL)
  mouse_cells <- merge(mouse_cells, data.frame(label = choice_labels), by = NULL)
  keys <- c("mouse", "label", cells)
  mouse <- merge(mouse_cells, choice_group_moments(sessions, keys, sessions$value), by = keys, all.x = TRUE)
  mouse$n_sessions <- ifelse(is.na(mouse$n), 0L, mouse$n)
  mouse$n <- mouse$mice <- NULL
  for (field in c("blocks", "starting_blocks", "remaining_blocks")) mouse[[field]][is.na(mouse[[field]])] <- 0
  mouse$rule_id <- sessions$rule_id <- rule_id
  mouse$rule_version <- sessions$rule_version <- rule_version

  paired <- pair_choice_mouse_estimates(mouse)
  cohort_source <- merge(mouse, paired[setdiff(names(paired), c("mean_met", "mean_unmet", "difference_pp"))],
                         by = c("mouse", "rule_id", "rule_version", cells))
  cohort_source$mean[!cohort_source$paired] <- NA_real_
  cohort <- choice_group_moments(cohort_source, c("label", "rule_id", "rule_version", cells), cohort_source$mean)
  names(cohort)[names(cohort) == "n"] <- "n_mice"
  rownames(cohort) <- NULL
  list(session_estimates = sessions, mouse_estimates = mouse, cohort_estimates = cohort,
       paired_mouse_estimates = paired[paired$paired, , drop = FALSE])
}

# Inputs: a mouse-estimate data frame and destination RDS file path. Returns
# NULL invisibly. Full-precision proportions are saved without CSV rounding.
save_choice_mouse_estimates <- function(mouse_estimates, path) {
  saveRDS(mouse_estimates, path)
}

# Input: finite paired differences in percentage points. Returns one row of
# effects, pointwise 95% t limits, sign counts, and a two-sided exact p-value.
summarize_choice_difference <- function(differences) {
  n <- length(differences)
  positive <- sum(differences > 1e-12)
  negative <- sum(differences < -1e-12)
  effective <- positive + negative
  location <- if (n) mean(differences) else NA_real_
  spread <- if (n >= 2L) stats::sd(differences) else NA_real_
  has_spread <- is.finite(spread) && spread > 0
  margin <- if (has_spread) stats::qt(0.975, n - 1L) * spread / sqrt(n) else NA_real_
  reason <- if (!n) "no_paired_mice" else if (n == 1L) "one_paired_mouse" else if (!has_spread) "zero_sample_sd" else ""
  if (n && !effective) reason <- paste(c(reason[nzchar(reason)], "no_non_tied_mice"), collapse = ";")
  data.frame(mean_pp = location, median_pp = if (n) stats::median(differences) else NA_real_,
             sd_pp = spread, n_paired = n, n_positive = positive, n_negative = negative,
             n_ties = n - effective, n_effective = effective,
             d_z = if (has_spread) location / spread else NA_real_,
             ci_lower_pp = location - margin, ci_upper_pp = location + margin,
             p_raw = if (effective) stats::binom.test(positive, effective, p = .5)$p.value else NA_real_,
             reason = reason)
}

# Input: one outcome's numeric p-values (NA for untestable rows). Returns
# adjusted p-values in matching order for a prespecified family of five.
adjust_choice_pvalues <- function(p) stats::p.adjust(p, method = "holm", n = 5L)

# Inputs: canonical mouse estimates RDS path and primary rule ID/version.
# Returns ten inference rows and the contributing per-mouse differences in
# percentage points. An average requires paired support at every choice 1-4.
infer_context_switch_choices <- function(path, rule_id = "fitted_primary", rule_version = "1") {
  mouse <- readRDS(path)
  mouse <- mouse[mouse$rule_id == rule_id & mouse$rule_version == rule_version &
                   mouse$stratum == "combined" & mouse$measure == "choice_probability" &
                   mouse$position %in% 1:4, ]
  if (anyDuplicated(mouse[c("mouse", "label", "outcome", "position")])) stop("Duplicate mouse estimate keys.")
  paired <- pair_choice_mouse_estimates(mouse)
  paired <- paired[paired$paired, c("mouse", "outcome", "position", "difference_pp")]
  paired$contrast <- paste0(rep("choice_", nrow(paired)), paired$position, recycle0 = TRUE)
  complete <- split(paired, interaction(paired$mouse, paired$outcome, drop = TRUE))
  for (entries in complete) {
    if (all(1:4 %in% entries$position)) {
      paired <- rbind(paired, transform(entries[1L, ], position = NA_integer_, contrast = "average",
                                      difference_pp = mean(entries$difference_pp)))
    }
  }
  paired$rule_id <- rep(rule_id, nrow(paired))
  paired$rule_version <- rep(rule_version, nrow(paired))
  results <- lapply(choice_outcomes, function(outcome_name) {
    rows <- lapply(c(paste0("choice_", 1:4), "average"), function(comparison) {
      differences <- paired$difference_pp[paired$outcome == outcome_name & paired$contrast == comparison]
      cbind(data.frame(rule_id = rule_id, rule_version = rule_version,
                       outcome = outcome_name, contrast = comparison), summarize_choice_difference(differences))
    })
    result <- do.call(rbind, rows)
    result$p_holm <- adjust_choice_pvalues(result$p_raw)
    result
  })
  list(inference = do.call(rbind, results), mouse_differences = paired)
}
