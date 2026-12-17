# Summarize held-out choice counts within folds, mice and the scoped cohort.

.heldout_summary_file <- NULL
.heldout_summary_frame <- NULL
for (.heldout_summary_frame in rev(sys.frames())) {
  if (!is.null(.heldout_summary_frame$ofile)) {
    .heldout_summary_file <- .heldout_summary_frame$ofile
    break
  }
}
.heldout_summary_dir <- dirname(normalizePath(.heldout_summary_file, mustWork = TRUE))
source(file.path(.heldout_summary_dir, "context_switch_heldout_blocks.R"), local = TRUE)
source(file.path(.heldout_summary_dir, "tts_session_classification.R"), local = TRUE)
source(file.path(.heldout_summary_dir, "context_switch_choice_summaries.R"), local = TRUE)
rm(.heldout_summary_file, .heldout_summary_frame, .heldout_summary_dir)

# Inputs: count_split_choices() count rows and one selected split label per
# mouse/session/design/fold, for every session in the nonempty owned roster.
# infer is a logical scalar, designs names complete designs, and rule is one
# exact registry row. Unknown counts require an unavailable_reason string.
# Returns a named list of session_estimates, mouse_fold_means, fold_differences,
# mouse_estimates, cohort_estimates, mouse_differences and inference. Group
# means and SDs are proportions; paired effects, SDs and intervals are pp.
# infer = FALSE skips all tests and returns NULL in the inference field.
summarize_heldout_choices <- function(counts, labels, roster, infer = TRUE,
                                      designs = c("five_fold", "ten_fold", "chronological"),
                                      rule = tts_expanded_session_rules()[1L, ]) {
  rule <- validate_tts_rules(rule)
  if (nrow(rule) != 1L) stop("Summarize one versioned held-out rule.", call. = FALSE)
  minimum <- c(five_fold = 3L, ten_fold = 5L, chronological = 1L)
  plan <- data.frame(design = rep(names(minimum), c(5L, 10L, 1L)), fold = c(1:5, 1:10, 1L))
  if (!is.logical(infer) || length(infer) != 1L || is.na(infer) ||
      !length(designs) || !all(designs %in% names(minimum))) stop("Invalid held-out summary options.")
  plan <- plan[plan$design %in% designs, ]
  validate_heldout_summary_inputs(counts, labels, roster, plan, rule)
  plan <- rbind(transform(plan, portion = "shared"), transform(plan, portion = "heldout"))
  cells <- c("outcome", "stratum", "position", "measure")
  slice_fields <- c("design", "fold", "portion")
  each_slice <- lapply(seq_len(nrow(plan)), function(index) {
    slice <- plan[index, ]
    count_rows <- counts$design == slice$design & counts$fold == slice$fold & counts$portion == slice$portion
    label_rows <- labels$design == slice$design & labels$fold == slice$fold
    summary <- summarize_context_switch_choices(counts[count_rows, setdiff(names(counts), slice_fields)],
                                                 labels[label_rows, ], roster, rule$rule_id, rule$rule_version)
    session <- summary$session_estimates
    missing <- if (is.null(session$unavailable_reason)) rep(FALSE, nrow(session))
               else nzchar(session$unavailable_reason, keepNA = TRUE) %in% TRUE
    session$contribution_status <- ifelse(session$label == "unavailable", "unavailable_label",
      ifelse(is.finite(session$value), "contributing", "no_choice_support"))
    session$contribution_status[missing] <- "unavailable_counts"
    mouse <- summary$mouse_estimates[summary$mouse_estimates$stratum == "combined", ]
    keys <- c("mouse", "label", cells)
    contributing <- session[session$contribution_status == "contributing" & session$stratum == "combined", ]
    mouse$session_ids <- rep("", nrow(mouse))
    if (nrow(contributing)) {
      ids <- stats::aggregate(contributing["session"], contributing[keys], combine_choice_session_ids)
      mouse$session_ids <- ids$session[match(heldout_summary_keys(mouse, keys), heldout_summary_keys(ids, keys))]
      mouse$session_ids[is.na(mouse$session_ids)] <- ""
    }
    mouse$unavailable_session_ids <- rep("", nrow(mouse))
    unknown <- session[missing & session$stratum == "combined" & session$label %in% choice_labels, ]
    if (nrow(unknown)) {
      ids <- stats::aggregate(unknown["session"], unknown[keys], combine_choice_session_ids)
      match_ids <- match(heldout_summary_keys(mouse, keys), heldout_summary_keys(ids, keys))
      mouse$unavailable_session_ids[!is.na(match_ids)] <- ids$session[match_ids[!is.na(match_ids)]]
      known <- session[!missing & session$stratum == "combined" & session$label %in% choice_labels, ]
      unknown_only <- !is.na(match_ids) & !heldout_summary_keys(mouse, keys) %in% heldout_summary_keys(known, keys)
      mouse[unknown_only, c("blocks", "starting_blocks", "remaining_blocks")] <- NA_real_
    }
    mouse$single_session <- mouse$n_sessions == 1L
    mouse$single_block <- ifelse(mouse$measure == "retention", mouse$starting_blocks == 1L, mouse$blocks == 1L)
    session[slice_fields] <- slice
    mouse[slice_fields] <- slice
    list(session = session, mouse = mouse)
  })
  sessions <- do.call(rbind, lapply(each_slice, "[[", "session"))
  fold_means <- do.call(rbind, lapply(each_slice, "[[", "mouse"))
  fold_differences <- pair_heldout_folds(fold_means)
  differences <- average_heldout_folds(fold_differences, minimum)

  plotted <- differences[!is.na(differences$position), ]
  mouse_keys <- c("design", "portion", "mouse", "rule_id", "rule_version", cells,
                  "paired", "n_paired_folds", "minimum_folds", "fold_ids", "reason")
  support <- c("mean", "session_ids", "n_sessions", "blocks", "starting_blocks", "remaining_blocks",
               "unavailable_session_ids")
  mouse <- do.call(rbind, lapply(seq_along(choice_labels), function(index) {
    suffix <- c("_met", "_unmet")[index]
    group <- stats::setNames(plotted[paste0(support, suffix)], support)
    cbind(plotted[mouse_keys], label = choice_labels[index], group)
  }))
  cohort_keys <- c("design", "portion", "label", "rule_id", "rule_version", cells)
  cohort <- choice_group_moments(mouse, cohort_keys, ifelse(mouse$paired, mouse$mean, NA_real_))
  names(cohort)[names(cohort) == "n"] <- "n_mice"

  inference <- if (infer) infer_heldout_designs(differences, unique(plan[c("design", "portion")]), rule)
  rownames(sessions) <- rownames(fold_means) <- rownames(fold_differences) <- NULL
  rownames(mouse) <- rownames(cohort) <- rownames(differences) <- NULL
  list(session_estimates = sessions, mouse_fold_means = fold_means, fold_differences = fold_differences,
       mouse_estimates = mouse, cohort_estimates = cohort, mouse_differences = differences,
       inference = inference)
}

# Inputs: final mouse differences, one planned row per design/portion, and
# one rule definition (legacy identity list or registry row). Returns ten
# inferential rows per design/portion with effects in percentage points.
infer_heldout_designs <- function(differences, plan, rule) {
  keep <- differences$measure == "choice_probability" & differences$stratum == "combined" &
    differences$contrast %in% c(paste0("choice_", 1:4), "average") & differences$paired
  differences <- differences[keep, ]
  inference <- do.call(rbind, lapply(seq_len(nrow(plan)), function(index) {
    slice <- plan[index, ]
    selected <- differences$design == slice$design & differences$portion == slice$portion
    estimates <- infer_choice_differences(differences[selected, ],
      if (is.data.frame(rule)) rule$rule_id else rule$id, if (is.data.frame(rule)) rule$rule_version else rule$version)
    estimates[c("design", "portion")] <- slice
    estimates
  }))
  rownames(inference) <- NULL
  inference
}

# Input: complete met/unmet mouse means within each fold/portion for combined
# sides. Returns one row per paired cell and a four-choice average row for each
# choice outcome. Retains both arms' support and reasons even without pairing.
pair_heldout_folds <- function(fold_means) {
  keys <- c("design", "fold", "portion", "mouse", "rule_id", "rule_version", "outcome", "stratum", "measure")
  support <- c("mean", "n_sessions", "session_ids", "blocks", "starting_blocks", "remaining_blocks",
               "unavailable_session_ids")
  fields <- c(keys, "position", support)
  folds <- merge(fold_means[fold_means$label == choice_labels[1L], fields],
                 fold_means[fold_means$label == choice_labels[2L], fields],
                 by = c(keys, "position"), suffixes = c("_met", "_unmet"))
  met <- is.finite(folds$mean_met)
  unmet <- is.finite(folds$mean_unmet)
  folds$paired <- met & unmet
  folds$difference_pp <- 100 * (folds$mean_met - folds$mean_unmet)
  folds$contrast <- paste0("choice_", folds$position)
  folds$reason <- ifelse(folds$paired, "", ifelse(met, "no_unmet_sessions",
                                                 ifelse(unmet, "no_met_sessions", "no_group_support")))
  probability <- folds[folds$measure == "choice_probability" & folds$position %in% 1:4, ]
  ids <- c("session_ids_met", "session_ids_unmet", "unavailable_session_ids_met", "unavailable_session_ids_unmet")
  averages <- complete_choice_averages(probability, keys, c("mean_met", "mean_unmet", "difference_pp"), ids)
  planned <- probability[probability$position == 1L, keys]
  averages <- merge(planned, averages, by = keys, all.x = TRUE)
  averages$position <- rep(NA_integer_, nrow(averages))
  averages$contrast <- "average"
  averages$paired <- is.finite(averages$difference_pp)
  averages$reason <- ifelse(averages$paired, "", "incomplete_choice_coverage")
  for (side in c("_met", "_unmet")) {
    names_field <- paste0("session_ids", side)
    averages[[names_field]][is.na(averages[[names_field]])] <- ""
    unavailable_field <- paste0("unavailable_session_ids", side)
    averages[[unavailable_field]][is.na(averages[[unavailable_field]])] <- ""
    listed <- strsplit(averages[[names_field]], ";", fixed = TRUE)
    averages[[paste0("n_sessions", side)]] <- lengths(listed)
    for (field in c("blocks", "starting_blocks", "remaining_blocks")) averages[[paste0(field, side)]] <- NA_real_
  }
  rbind(folds, averages[names(folds)])
}

# Inputs: per-fold pairs and named integer coverage minima by design. Returns
# one row per mouse and cell/contrast, with group means from the same supported
# folds. The average effect comes from complete fold averages. Counts attached
# to positions sum fold appearances; session IDs are deduplicated across folds.
average_heldout_folds <- function(folds, minimum) {
  keys <- c("design", "portion", "mouse", "rule_id", "rule_version", "outcome", "stratum", "measure", "contrast")
  groups <- do.call(interaction, c(unname(as.list(folds[keys])), list(drop = TRUE, lex.order = TRUE)))
  do.call(rbind, lapply(split(seq_len(nrow(folds)), groups), function(indices) {
    rows <- folds[indices, ]
    supported <- rows[rows$paired, ]
    row <- rows[1L, c(keys, "position")]
    row$n_paired_folds <- nrow(supported)
    row$minimum_folds <- minimum[[row$design]]
    row$fold_ids <- paste(sort(supported$fold), collapse = ";")
    row$paired <- row$n_paired_folds >= row$minimum_folds
    row$reason <- if (row$paired) "" else if (row$n_paired_folds == 0L) {
      "no_paired_folds"
    } else "insufficient_paired_folds"
    row$difference_pp <- if (row$paired) mean(supported$difference_pp) else NA_real_
    for (side in c("_met", "_unmet")) {
      mean_column <- paste0("mean", side)
      arm <- if (row$paired) supported else rows[is.finite(rows[[mean_column]]), ]
      row[[mean_column]] <- if (nrow(arm)) mean(arm[[mean_column]]) else NA_real_
      ids <- combine_choice_session_ids(arm[[paste0("session_ids", side)]])
      row[[paste0("session_ids", side)]] <- ids
      row[[paste0("n_sessions", side)]] <- length(strsplit(ids, ";", fixed = TRUE)[[1L]])
      unavailable_field <- paste0("unavailable_session_ids", side)
      row[[unavailable_field]] <- combine_choice_session_ids(rows[[unavailable_field]])
      for (field in c("blocks", "starting_blocks", "remaining_blocks")) {
        column <- paste0(field, side)
        known <- !nzchar(row[[unavailable_field]]) || any(!is.na(rows[[column]]))
        row[[column]] <- if (row$contrast == "average" || !known) NA_real_ else sum(arm[[column]], na.rm = TRUE)
      }
    }
    row
  }))
}

# Inputs: count and label frames and owned roster from summarize_heldout_choices,
# planned design/fold pairs and the exact rule registry row. Returns invisible NULL or
# rejects incomplete keys, foreign records or malformed counts before joins.
validate_heldout_summary_inputs <- function(counts, labels, roster, plan, rule) {
  session_fields <- c("mouse", "session")
  scope <- c(session_fields, "design", "fold")
  cells <- c("outcome", "stratum", "position")
  count_fields <- c(scope, "portion", cells)
  validate_tts_cv_roster(roster)
  if (!nrow(roster)) stop("The held-out summary requires a nonempty session roster.", call. = FALSE)
  validate_tts_cv_columns(labels, c(scope, "label", "rule_id", "rule_version"), "held-out labels")
  validate_tts_cv_columns(counts, c(count_fields, "blocks", "successes"), "held-out counts")
  planned <- merge(roster[session_fields], plan, by = NULL)
  expected_keys <- heldout_summary_keys(planned, scope)
  label_keys <- heldout_summary_keys(labels, scope)
  if (anyDuplicated(label_keys) || !setequal(label_keys, expected_keys) ||
      !all(labels$label %in% c(choice_labels, "unavailable") &
           labels$rule_id %in% rule$rule_id & labels$rule_version %in% rule$rule_version)) {
    stop("Held-out labels must cover each scoped session and split for the selected rule.", call. = FALSE)
  }
  grid <- heldout_count_grid()
  if (nrow(counts) != 2L * nrow(grid) * nrow(planned) ||
      anyDuplicated(heldout_summary_keys(counts, count_fields)) ||
      !all(heldout_summary_keys(counts, scope) %in% expected_keys) ||
      !all(counts$portion %in% c("shared", "heldout")) ||
      !all(heldout_summary_keys(counts, cells) %in% heldout_summary_keys(grid, cells))) {
    stop("Held-out counts must cover all scoped sessions, split portions and choice cells.", call. = FALSE)
  }
  unknown <- is.na(counts$blocks) & is.na(counts$successes)
  reason <- counts$unavailable_reason
  if (!is.numeric(counts$blocks) || !is.numeric(counts$successes) ||
      !all(is.finite(counts$blocks[!unknown]) & is.finite(counts$successes[!unknown]) &
           counts$blocks[!unknown] == floor(counts$blocks[!unknown]) &
           counts$successes[!unknown] == floor(counts$successes[!unknown]) &
           counts$successes[!unknown] >= 0 & counts$successes[!unknown] <= counts$blocks[!unknown]) ||
      (any(unknown) && (is.null(reason) || !all(nzchar(reason[unknown], keepNA = TRUE) %in% TRUE)))) {
    stop("Held-out counts require valid integer successes and denominators or a reason for both missing.", call. = FALSE)
  }
  invisible(NULL)
}

# Inputs: data.frame with the supplied key columns and their character names.
# Returns one composite character key per row for matches and coverage checks.
heldout_summary_keys <- function(table, columns) {
  do.call(paste, c(table[columns], sep = "\r"))
}
