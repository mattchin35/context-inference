# Descriptive robustness checks using saved results and their contributor keys.

# Inputs: comparison/outcome/contrast/units and one numeric difference per
# mouse. Returns omission rows and a summary per comparison in the same units.
summarize_robustness_influence <- function(differences) {
  keys <- c("comparison", "outcome", "contrast", "units")
  validate_tts_cv_columns(differences, c(keys, "mouse", "difference"), "mouse influence")
  if (!is.numeric(differences$difference) || anyDuplicated(differences[c(keys, "mouse")])) {
    stop("Influence estimates require one numeric difference per mouse and contrast.", call. = FALSE)
  }
  groups <- split(seq_len(nrow(differences)), heldout_summary_keys(differences, keys))
  results <- lapply(groups, function(rows) {
    evidence <- differences[rows, ]
    selected <- evidence[is.finite(evidence$difference), ]
    selected <- selected[order(selected$mouse), ]
    n <- nrow(selected)
    full <- mean_robustness_values(selected$difference)
    summary <- data.frame(evidence[1L, keys], n_paired = n, full_mean = full,
                          minimum_omitted_mean = NA_real_, maximum_omitted_mean = NA_real_,
                          largest_absolute_change = NA_real_, largest_change_mouse = NA_character_,
                          any_shift_to_or_across_zero = NA, reason = "fewer_than_two_paired_mice")
    omissions <- data.frame(selected[FALSE, keys], n_paired = integer(), omitted_mouse = character(),
                            full_mean = numeric(), omitted_mean = numeric(), change = numeric(),
                            shift_to_or_across_zero = logical())
    if (n >= 2L) {
      reduced <- vapply(seq_len(n), function(index) mean(selected$difference[-index]), numeric(1))
      change <- reduced - full
      zero_shift <- full != 0 & (reduced == 0 | sign(reduced) != sign(full))
      omissions <- data.frame(selected[keys], n_paired = n, omitted_mouse = selected$mouse, full_mean = full,
                              omitted_mean = reduced, change = change, shift_to_or_across_zero = zero_shift)
      largest <- which.max(abs(change))
      summary$minimum_omitted_mean <- min(reduced)
      summary$maximum_omitted_mean <- max(reduced)
      summary$largest_absolute_change <- abs(change[largest])
      summary$largest_change_mouse <- selected$mouse[largest]
      summary$any_shift_to_or_across_zero <- any(zero_shift)
      summary$reason <- ""
    }
    list(summary = summary, omissions = omissions)
  })
  summary <- do.call(rbind, lapply(results, "[[", "summary"))
  omissions <- do.call(rbind, lapply(results, "[[", "omissions"))
  rownames(summary) <- rownames(omissions) <- NULL
  list(summary = summary, omissions = omissions)
}

# Inputs: reference whole-session mouse differences, held-out mouse differences
# and their saved per-fold pairs. Returns original and, when support differs,
# matched means and contributor IDs for each probability contrast (effects pp).
compare_robustness_membership <- function(reference_mouse_differences, mouse_differences, fold_differences) {
  minimum <- c(five_fold = 3L, ten_fold = 5L, chronological = 1L)
  heldout <- paste0(names(minimum), "_heldout")
  comparisons <- rbind(
    data.frame(left = "whole_session", right = heldout, design = NA_character_),
    data.frame(left = paste0(names(minimum), "_shared"), right = heldout, design = names(minimum)),
    data.frame(left = utils::combn(heldout, 2L)[1L, ], right = utils::combn(heldout, 2L)[2L, ],
               design = NA_character_))
  source <- robustness_contrasts(reference_mouse_differences, mouse_differences)
  folds <- fold_differences[fold_differences$stratum == "combined" &
                              fold_differences$measure == "choice_probability" & fold_differences$paired, ]
  outcomes <- expand.grid(outcome = choice_outcomes, contrast = c(paste0("choice_", 1:4), "average"),
                          stringsAsFactors = FALSE)
  results <- lapply(seq_len(nrow(comparisons)), function(index) {
    comparison <- comparisons[index, ]
    lapply(seq_len(nrow(outcomes)), function(row) {
      cell <- outcomes[row, ]
      selected <- source[source$outcome == cell$outcome & source$contrast == cell$contrast &
                           is.finite(source$difference_pp), ]
      left <- selected[selected$comparison == comparison$left, ]
      right <- selected[selected$comparison == comparison$right, ]
      matched <- match_robustness_groups(left, right, comparison$design, cell, folds, minimum)
      cbind(data.frame(left_comparison = comparison$left, right_comparison = comparison$right), cell, matched)
    })
  })
  result <- do.call(rbind, unlist(results, recursive = FALSE))
  rownames(result) <- NULL
  result
}

# Inputs: finite original estimates for two comparison arms, shared design
# name or NA, one outcome/contrast row, paired folds, and per-design integer
# minima. Returns one row of effects (pp), IDs and a matching decision.
match_robustness_groups <- function(left, right, design, cell, folds, minimum) {
  shared_design <- !is.na(design)
  common <- sort(intersect(left$mouse, right$mouse))
  same_mice <- setequal(left$mouse, right$mouse)
  same_folds <- TRUE
  if (shared_design && length(common)) {
    left_ids <- left$fold_ids[match(common, left$mouse)]
    right_ids <- right$fold_ids[match(common, right$mouse)]
    same_folds <- all(left_ids == right_ids)
  }
  result <- data.frame(n_left = nrow(left), n_right = nrow(right),
    left_mouse_ids = combine_choice_session_ids(left$mouse), right_mouse_ids = combine_choice_session_ids(right$mouse),
    original_left_mean_pp = mean_robustness_values(left$difference_pp),
    original_right_mean_pp = mean_robustness_values(right$difference_pp),
    matched_left_mean_pp = NA_real_, matched_right_mean_pp = NA_real_,
    n_matched = 0L, matched_mouse_ids = "", matched_folds = "", lost_left_mouse_ids = "", lost_right_mouse_ids = "",
    match_status = "unavailable", reason = "no_common_paired_mice")
  if (length(common) && same_mice && same_folds) {
    result$match_status <- "identical"
    result$n_matched <- NA_integer_
    result$reason <- "same_paired_support"
    return(result)
  }
  effects <- data.frame(mouse = common, left = left$difference_pp[match(common, left$mouse)],
                        right = right$difference_pp[match(common, right$mouse)], fold_ids = rep("", length(common)))
  if (shared_design && length(common)) {
    effect_rows <- lapply(common, function(mouse) {
      selected <- folds[folds$design == design & folds$mouse == mouse &
                          folds$outcome == cell$outcome & folds$contrast == cell$contrast, ]
      first <- selected[selected$portion == "shared", ]
      second <- selected[selected$portion == "heldout", ]
      overlap <- intersect_context_switch_folds(first, second, minimum[[design]])
      if (!overlap$supported) return(NULL)
      data.frame(mouse = mouse, left = overlap$first, right = overlap$second,
                 fold_ids = paste(overlap$fold_ids, collapse = ";"))
    })
    effects <- do.call(rbind, c(list(effects[FALSE, ]), effect_rows))
    result$reason <- "insufficient_overlapping_folds"
  }
  result$lost_left_mouse_ids <- combine_choice_session_ids(setdiff(left$mouse, effects$mouse))
  result$lost_right_mouse_ids <- combine_choice_session_ids(setdiff(right$mouse, effects$mouse))
  if (nrow(effects)) {
    result$match_status <- "matched"
    result$reason <- ""
    result$n_matched <- nrow(effects)
    result$matched_mouse_ids <- combine_choice_session_ids(effects$mouse)
    result$matched_left_mean_pp <- mean(effects$left)
    result$matched_right_mean_pp <- mean(effects$right)
    if (shared_design) result$matched_folds <- paste(paste0(effects$mouse, "=", effects$fold_ids), collapse = " | ")
  }
  result
}

# Inputs: two distinct sets of finite per-fold mouse effects in percentage
# points, with unique integer fold IDs and the positive design minimum.
# Returns the common IDs and both mouse means when the overlap is sufficient.
intersect_context_switch_folds <- function(first, second, minimum) {
  if (anyDuplicated(first$fold) || anyDuplicated(second$fold)) stop("Duplicate paired mouse and fold.")
  common <- sort(intersect(first$fold, second$fold))
  supported <- length(common) >= minimum
  list(fold_ids = common, supported = supported,
       first = if (supported) mean(first$difference_pp[match(common, first$fold)]) else NA_real_,
       second = if (supported) mean(second$difference_pp[match(common, second$fold)]) else NA_real_)
}

# Inputs: whole-session and held-out mouse differences. Returns normalized
# primary choice rows, including unsupported held-out mice, keyed by comparison.
robustness_contrasts <- function(reference, split) {
  keys <- c("mouse", "outcome", "contrast", "difference_pp")
  validate_tts_cv_columns(reference, keys, "whole-session mouse contrasts")
  validate_tts_cv_columns(split, c(keys, "design", "portion", "measure", "stratum", "fold_ids"),
                         "split mouse contrasts")
  keep <- split$stratum == "combined" & split$measure == "choice_probability" &
    split$contrast %in% c(paste0("choice_", 1:4), "average")
  heldout <- split[keep, c(keys, "fold_ids")]
  heldout$comparison <- paste0(split$design[keep], "_", split$portion[keep], recycle0 = TRUE)
  whole <- reference[keys]
  whole$fold_ids <- rep("", nrow(whole))
  whole$comparison <- rep("whole_session", nrow(whole))
  result <- rbind(whole, heldout)
  if (anyDuplicated(result[c("comparison", "mouse", "outcome", "contrast")])) {
    stop("Duplicate mouse contrast support keys.", call. = FALSE)
  }
  result
}

# Input: numeric vector of values sharing units. Returns the finite mean or NA.
mean_robustness_values <- function(values) {
  values <- values[is.finite(values)]
  if (length(values)) mean(values) else NA_real_
}

# Input: mouse group means per fold/cell, or equivalent whole-session rows
# with design whole_session and no fold ID. Returns contributing session and
# fold totals, block appearances and sparse support flags per mouse and group.
summarize_robustness_support <- function(mouse_fold_means) {
  keys <- c("design", "portion", "mouse", "label", "outcome", "stratum", "position", "measure")
  evidence <- c("fold", "mean", "session_ids", "n_sessions", "blocks", "starting_blocks", "remaining_blocks",
                "single_session", "single_block")
  validate_tts_cv_columns(mouse_fold_means, c(keys, evidence), "robustness support")
  groups <- split(seq_len(nrow(mouse_fold_means)), heldout_summary_keys(mouse_fold_means, keys))
  result <- do.call(rbind, lapply(groups, function(indices) {
    rows <- mouse_fold_means[indices, ]
    supported <- rows[is.finite(rows$mean), ]
    session_ids <- combine_choice_session_ids(supported$session_ids)
    unavailable_ids <- if (is.null(rows$unavailable_session_ids)) "" else
      combine_choice_session_ids(rows$unavailable_session_ids)
    sessions <- length(strsplit(session_ids, ";", fixed = TRUE)[[1L]])
    folds <- sort(unique(supported$fold[!is.na(supported$fold)]))
    total <- data.frame(n_sessions = sessions, session_ids = session_ids,
                        unavailable_session_ids = unavailable_ids,
                        n_unavailable_sessions = length(strsplit(unavailable_ids, ";", fixed = TRUE)[[1L]]),
                        n_session_fold_appearances = sum(supported$n_sessions[!is.na(supported$fold)]),
                        n_supported_folds = length(folds), fold_ids = paste(folds, collapse = ";"),
                        blocks = sum(supported$blocks, na.rm = TRUE),
                        starting_blocks = sum(supported$starting_blocks, na.rm = TRUE),
                        remaining_blocks = sum(supported$remaining_blocks, na.rm = TRUE),
                        any_single_session = any(supported$single_session), any_single_block = any(supported$single_block))
    cbind(rows[1L, keys], total)
  }))
  rownames(result) <- NULL
  result
}

# Inputs: saved block evidence (one keyed row per block, including exclusions)
# and assigned whole-session labels. Returns one row per excluded block/reason
# and aggregate counts/denominators by mouse/group and optional choice position.
audit_robustness_blocks <- function(block_evidence, whole_labels) {
  if (is.null(block_evidence)) return(list(
    block_reasons = data.frame(mouse = character(), session = character(), block_ix = numeric(), row_id = character(),
      label = character(), is_first_block = logical(), is_last_block = logical(), outcome = character(),
      reason = character(), position = integer()),
    summary = data.frame(mouse = character(), label = character(), outcome = character(), reason = character(),
      position = integer(), n_blocks = integer(), n_total = integer(), n_unverified_blocks = integer(),
      n_final_blocks = integer(), n_nonfinal_blocks = integer())))
  id <- c("mouse", "session", "block_ix", "row_id")
  boundary <- c("is_first_block", "is_last_block")
  fields <- c(id, boundary, "in_frozen_audit", "exclusion_reason", "context_changed", "persistence_included",
              "persistence_exclusion_reason", "accuracy_included", "accuracy_exclusion_reason", "accuracy_last_position")
  validate_tts_cv_columns(block_evidence, fields, "saved block evidence")
  validate_tts_cv_columns(whole_labels, c("mouse", "session", "label"), "whole-session labels")
  blocks <- unique(block_evidence[block_evidence$in_frozen_audit, fields])
  owners <- match(heldout_summary_keys(blocks, id[1:2]), heldout_summary_keys(whole_labels, id[1:2]))
  if (anyNA(owners) || anyDuplicated(whole_labels[id[1:2]]) || anyDuplicated(blocks[id[1:3]]) ||
      anyNA(blocks[boundary])) {
    stop("Saved block evidence has conflicting keys, owners or outcome flags.", call. = FALSE)
  }
  blocks$label <- whole_labels$label[owners]
  block_keys <- c(id, "label", boundary)
  source <- blocks[!blocks$is_first_block & nzchar(blocks$exclusion_reason), ]
  tokens <- lapply(strsplit(source$exclusion_reason, ";", fixed = TRUE), unique)
  tts <- data.frame(source[rep(seq_len(nrow(source)), lengths(tokens)), block_keys],
                    outcome = rep("tts", sum(lengths(tokens))), reason = as.character(unlist(tokens)),
                    position = rep(NA_integer_, sum(lengths(tokens))))
  opening <- make_robustness_block_reason(blocks[blocks$is_first_block, block_keys], "tts", "first_block")
  persistence <- blocks[blocks$context_changed & !is.na(blocks$persistence_included) & !blocks$persistence_included, ]
  p <- make_robustness_block_reason(persistence[block_keys], "switch_persistence", persistence$persistence_exclusion_reason)
  unanchored <- blocks[which(!blocks$accuracy_included), ]
  a <- make_robustness_block_reason(unanchored[block_keys], "post_first_correct_accuracy",
                                     unanchored$accuracy_exclusion_reason)
  followup <- lapply(1:4, function(position) {
    rows <- blocks$accuracy_included & blocks$accuracy_last_position < position
    make_robustness_block_reason(blocks[which(rows), block_keys], "post_first_correct_accuracy",
                                  "ended_before_choice", position)
  })
  events <- unique(do.call(rbind, c(list(opening, tts, p, a), followup)))
  if (anyNA(events$reason) || any(!nzchar(events$reason))) {
    stop("Excluded blocks must have a recorded reason.", call. = FALSE)
  }
  summary <- summarize_robustness_block_reasons(blocks, events)
  rownames(events) <- rownames(summary) <- NULL
  list(block_reasons = events, summary = summary)
}

# Inputs: selected keyed block rows, outcome string, one reason or one per
# block, and optional integer choice index. Returns annotated exclusion rows.
make_robustness_block_reason <- function(blocks, outcome, reason, position = NA_integer_) {
  n <- nrow(blocks)
  data.frame(blocks, outcome = rep(outcome, n), reason = rep_len(reason, n), position = rep(position, n))
}

# Inputs: frozen blocks and their reason rows. Returns dimensionless block
# counts, separate final/nonfinal counts and denominators per mouse/label.
summarize_robustness_block_reasons <- function(blocks, events) {
  key <- c("mouse", "label")
  strata <- unique(blocks[key])
  plans <- unique(events[c("outcome", "reason", "position")])
  rows <- lapply(seq_len(nrow(strata)), function(index) {
    group <- strata[index, ]
    relevant <- blocks[blocks$mouse == group$mouse & blocks$label == group$label, ]
    cases <- events[events$mouse == group$mouse & events$label == group$label, ]
    lapply(seq_len(nrow(plans)), function(position) {
      cell <- plans[position, ]
      matching <- cases$outcome == cell$outcome & cases$reason == cell$reason
      matching <- matching & if (is.na(cell$position)) is.na(cases$position) else cases$position %in% cell$position
      unknown <- if (cell$outcome == "switch_persistence") {
        is.na(relevant$context_changed) | (relevant$context_changed & is.na(relevant$persistence_included))
      } else if (cell$outcome == "post_first_correct_accuracy") is.na(relevant$accuracy_included)
      else rep(FALSE, nrow(relevant))
      denominator <- if (cell$outcome == "switch_persistence") sum(relevant$context_changed[!unknown]) else if (
        cell$reason == "ended_before_choice"
      ) sum(relevant$accuracy_included[!unknown]) else sum(!unknown)
      data.frame(group, cell, n_blocks = sum(matching), n_total = denominator,
                 n_unverified_blocks = sum(unknown),
                 n_final_blocks = sum(matching & cases$is_last_block),
                 n_nonfinal_blocks = sum(matching & !cases$is_last_block))
    })
  })
  do.call(rbind, unlist(rows, recursive = FALSE))
}

# Inputs: saved split and whole-session label tables with logical component
# flags and optional rule definition. Returns session/mouse stability, changed
# conditions and chronological rows.
summarize_robustness_label_stability <- function(split_labels, whole_labels, rule = NULL) {
  keys <- c("mouse", "session")
  flags <- c("slope_pass", "intercept_pass", "iqr_pass")
  fields <- c(keys, "label", flags)
  validate_tts_cv_columns(whole_labels, fields, "reference labels for stability")
  validate_tts_cv_columns(split_labels, c(fields, "design", "fold"), "split labels for stability")
  owners <- match(heldout_summary_keys(split_labels, keys), heldout_summary_keys(whole_labels, keys))
  if (anyNA(owners) || anyDuplicated(whole_labels[keys]) || anyDuplicated(split_labels[c(keys, "design", "fold")]) ||
      !all(split_labels$label %in% c(choice_labels, "unavailable")) ||
      !all(whole_labels$label %in% c(choice_labels, "unavailable"))) {
    stop("Stability labels contain unexpected keys, owners or classes.", call. = FALSE)
  }
  fits <- split_labels
  whole_fields <- c("label", flags)
  fits[paste0("whole_", whole_fields)] <- whole_labels[owners, whole_fields]
  repeated <- fits[fits$design %in% c("five_fold", "ten_fold"), ]
  grouping <- c(keys, "design")
  groups <- split(seq_len(nrow(repeated)), heldout_summary_keys(repeated, grouping))
  sessions <- do.call(rbind, lapply(groups, function(indices) {
    rows <- repeated[indices, ]
    n_met <- sum(rows$label == "criterion-met")
    n_unmet <- sum(rows$label == "criterion-unmet")
    n_valid <- n_met + n_unmet
    whole <- rows$whole_label[1L]
    agree <- if (whole %in% choice_labels) sum(rows$label == whole) else NA_integer_
    data.frame(rows[1L, c(grouping, "whole_label")], n_met = n_met, n_unmet = n_unmet, n_valid = n_valid,
               n_unavailable = nrow(rows) - n_valid, fraction_met = if (n_valid) n_met / n_valid else NA_real_,
               n_agree = agree, fraction_agree = if (n_valid) agree / n_valid else NA_real_,
               has_both_labels = n_met > 0L && n_unmet > 0L)
  }))
  mouse_keys <- c("mouse", "design")
  by_mouse <- stats::aggregate(list(n_sessions_with_both = as.integer(sessions$has_both_labels),
                                    n_sessions_with_valid_fits = as.integer(sessions$n_valid > 0L),
                                    n_sessions = rep(1L, nrow(sessions))), sessions[mouse_keys], sum)
  changed <- fits[fits$label %in% choice_labels & fits$whole_label %in% choice_labels & fits$label != fits$whole_label, ]
  for (flag in flags) {
    changed[[sub("_pass$", "_changed", flag)]] <- changed[[flag]] != changed[[paste0("whole_", flag)]]
  }
  if (!is.null(rule)) {
    changed$location_field <- rep(rule$location_field, nrow(changed))
    changed$spread_field <- rep(rule$spread_field, nrow(changed))
    changed$changed_features <- vapply(seq_len(nrow(changed)), function(index) {
      fields <- c("B", rule$location_field, rule$spread_field)
      paste(fields[which(c(changed$slope_changed[index], changed$intercept_changed[index],
                           changed$iqr_changed[index]))], collapse = ";")
    }, character(1))
  }
  chronology <- fits[fits$design == "chronological", ]
  rownames(sessions) <- rownames(by_mouse) <- rownames(changed) <- rownames(chronology) <- NULL
  list(sessions = sessions, by_mouse = by_mouse, changed_conditions = changed, chronological = chronology)
}

# Inputs: canonical held-out tables.rds list, full session IDs to omit and rule.
# Returns whole-session and five-fold effects (pp) before and after omission
# with paired mice, fold and session support. Uses counts and existing labels.
summarize_robustness_omissions <- function(tables, omit_sessions, rule = tts_expanded_session_rules()[1L, ]) {
  roster <- tables$reference$labels[c("mouse", "session")]
  validate_tts_cv_roster(roster)
  if (anyDuplicated(omit_sessions) || !all(omit_sessions %in% roster$session)) {
    stop("Omissions must specify unique full session IDs in the saved roster.", call. = FALSE)
  }
  kept <- roster[!roster$session %in% omit_sessions, ]
  reference <- tables$reference
  original <- robustness_omission_cells(reference$mouse_differences, reference$session_estimates,
                                       tables$split$mouse_differences)
  if (!length(omit_sessions)) {
    original <- original[FALSE, ]
    omit_sessions <- character()
  }
  split <- tables$split$mouse_differences
  if (length(omit_sessions) && nrow(kept)) {
    whole <- summarize_context_switch_choices(reference$counts[reference$counts$session %in% kept$session, ],
      reference$labels[reference$labels$session %in% kept$session, ], kept, rule$rule_id, rule$rule_version)
    whole_effects <- descriptive_whole_choice_contrasts(whole$paired_mouse_estimates)
    count_rows <- tables$choice_counts$design == "five_fold" & tables$choice_counts$session %in% kept$session
    fit_rows <- tables$split_labels$design == "five_fold" & tables$split_labels$session %in% kept$session
    split <- summarize_heldout_choices(tables$choice_counts[count_rows, ], tables$split_labels[fit_rows, ],
                                      kept, infer = FALSE, designs = "five_fold", rule = rule)$mouse_differences
    omitted <- robustness_omission_cells(whole_effects, whole$session_estimates, split)
  } else {
    omitted <- robustness_omission_cells(reference$mouse_differences[FALSE, ], reference$session_estimates[FALSE, ],
                                         split[FALSE, ])
  }
  if (!length(omit_sessions)) omitted <- omitted[FALSE, ]
  keys <- c("comparison", "outcome", "contrast")
  result <- merge(original, omitted, by = keys, suffixes = c("_original", "_omitted"), sort = FALSE)
  names(result)[match(c("mean_pp_original", "mean_pp_omitted"), names(result))] <- c("original_mean_pp", "omitted_mean_pp")
  result$change_pp <- result$omitted_mean_pp - result$original_mean_pp
  result$lost_mice <- vapply(seq_len(nrow(result)), function(index) {
    old <- strsplit(result$mice_original[index], ";", fixed = TRUE)[[1L]]
    new <- strsplit(result$mice_omitted[index], ";", fixed = TRUE)[[1L]]
    combine_choice_session_ids(setdiff(old, new))
  }, character(1))
  result
}

# Input: whole-session paired estimates across measures/strata. Returns
# combined choice 1-4 differences and supported complete averages in pp.
descriptive_whole_choice_contrasts <- function(pairs) {
  keep <- pairs$stratum == "combined" & pairs$measure == "choice_probability" & pairs$position %in% 1:4
  paired <- pairs[keep, c("mouse", "outcome", "position", "difference_pp")]
  paired$contrast <- paste0("choice_", paired$position, recycle0 = TRUE)
  averages <- complete_choice_averages(paired, c("mouse", "outcome"), "difference_pp")
  rbind(paired, averages[names(paired)])
}

# Inputs: finite or unavailable whole/split differences and whole-session
# estimates. Returns the 30 planned descriptive cells and contributor support.
robustness_omission_cells <- function(reference, sessions, split) {
  split <- split[split$design == "five_fold" & split$measure == "choice_probability" & split$stratum == "combined", ]
  contrasts <- robustness_contrasts(reference, split)
  template <- expand.grid(comparison = c("whole_session", "five_fold_shared", "five_fold_heldout"),
                          outcome = choice_outcomes, contrast = c(paste0("choice_", 1:4), "average"),
                          stringsAsFactors = FALSE)
  cells <- lapply(seq_len(nrow(template)), function(index) {
    cell <- template[index, ]
    rows <- contrasts[contrasts$comparison == cell$comparison & contrasts$outcome == cell$outcome &
                        contrasts$contrast == cell$contrast & is.finite(contrasts$difference_pp), ]
    if (cell$comparison == "whole_session") {
      positions <- if (cell$contrast == "average") 1:4 else as.integer(sub("choice_", "", cell$contrast, fixed = TRUE))
      observed <- sessions[sessions$mouse %in% rows$mouse & sessions$outcome == cell$outcome &
                             sessions$stratum == "combined" & sessions$measure == "choice_probability" &
                             sessions$position %in% positions & is.finite(sessions$value), ]
      met <- combine_choice_session_ids(observed$session[observed$label == "criterion-met"])
      unmet <- combine_choice_session_ids(observed$session[observed$label == "criterion-unmet"])
      n_folds <- NA_integer_
    } else {
      portion <- sub("five_fold_", "", cell$comparison, fixed = TRUE)
      observed <- split[split$mouse %in% rows$mouse & split$outcome == cell$outcome &
                          split$contrast == cell$contrast & split$portion == portion, ]
      met <- combine_choice_session_ids(observed$session_ids_met)
      unmet <- combine_choice_session_ids(observed$session_ids_unmet)
      n_folds <- sum(observed$n_paired_folds)
    }
    data.frame(cell, mean_pp = mean_robustness_values(rows$difference_pp), n_paired = nrow(rows),
               mice = combine_choice_session_ids(rows$mouse), paired_mouse_folds = n_folds,
               met_sessions = met, unmet_sessions = unmet)
  })
  result <- do.call(rbind, cells)
  rownames(result) <- NULL
  result
}
