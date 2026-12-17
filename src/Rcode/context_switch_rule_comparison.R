# Compare completed rules on their own support and, when different, common support.

for (.rule_comparison_frame in rev(sys.frames())) {
  if (!is.null(.rule_comparison_frame$ofile)) {
    .rule_comparison_dir <- dirname(normalizePath(.rule_comparison_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.rule_comparison_dir, "context_switch_heldout_summaries.R"), local = TRUE)
source(file.path(.rule_comparison_dir, "context_switch_robustness_checks.R"), local = TRUE)
rm(.rule_comparison_dir, .rule_comparison_frame)

.rule_comparison_cells <- c("endpoint", "contrast", "design", "portion", "units")
.rule_comparison_minima <- c(five_fold = 3L, ten_fold = 5L, chronological = 1L)

# Inputs: two lists of completed, rule-specific tables with a one-row registry
# rule; keyed whole-session labels; choice, order and engagement inference and
# mouse tables; and heldout$split inference, mouse and fold tables. An omitted
# stage is allowed when it is omitted for both rules. Returns label_counts,
# label_changes, effect_comparison and matched_support. Effects and pointwise
# intervals are in percentage points, recorded task positions or seconds.
compare_context_switch_rules <- function(reference, alternative) {
  reference_rule <- validate_tts_rules(reference$rule)
  alternative_rule <- validate_tts_rules(alternative$rule)
  if (nrow(reference_rule) != 1L || nrow(alternative_rule) != 1L ||
      identical(as.list(reference_rule[1:2]), as.list(alternative_rule[1:2]))) {
    stop("Compare two distinct versioned rule definitions.", call. = FALSE)
  }
  pair <- data.frame(reference_rule_id = reference_rule$rule_id, reference_rule_version = reference_rule$rule_version,
                     alternative_rule_id = alternative_rule$rule_id,
                     alternative_rule_version = alternative_rule$rule_version)
  membership <- compare_context_switch_rule_labels(reference$labels, alternative$labels, pair)
  first <- collect_rule_comparison_tables(reference)
  second <- collect_rule_comparison_tables(alternative)
  first_keys <- heldout_summary_keys(first$inference, .rule_comparison_cells)
  second_keys <- heldout_summary_keys(second$inference, .rule_comparison_cells)
  if (anyDuplicated(first_keys) || anyDuplicated(second_keys) || !setequal(first_keys, second_keys)) {
    stop("Rule comparison requires the same endpoint, contrast, design, portion and units.", call. = FALSE)
  }
  second$inference <- second$inference[match(first_keys, second_keys), ]
  rows <- lapply(seq_along(first_keys), function(index) {
    key <- first_keys[index]
    first_effect <- first$inference[index, ]
    second_effect <- second$inference[index, ]
    compare_rule_effect_cell(first_effect, second_effect, first$mouse[[key]], second$mouse[[key]],
                             first$fold[[key]], second$fold[[key]], pair)
  })
  effects <- do.call(rbind, lapply(rows, "[[", "effects"))
  support <- do.call(rbind, lapply(rows, "[[", "support"))
  rownames(effects) <- rownames(support) <- NULL
  c(membership, list(effect_comparison = effects, matched_support = support))
}

# Inputs: saved whole-session label tables and the one-row rule pair. Returns
# per-mouse counts by label and the exact owners with a change.
compare_context_switch_rule_labels <- function(first, second, pair) {
  keys <- c("mouse", "session")
  fields <- c(keys, "rule_id", "rule_version", "label")
  validate_tts_cv_columns(first, fields, "reference labels")
  validate_tts_cv_columns(second, fields, "alternative labels")
  validate_tts_cv_roster(first)
  validate_tts_cv_roster(second)
  ids <- heldout_summary_keys(first, keys)
  alternate_ids <- heldout_summary_keys(second, keys)
  labels <- c(choice_labels, "unavailable")
  if (!setequal(ids, alternate_ids) || any(!first$label %in% labels) || any(!second$label %in% labels) ||
      !all(first$rule_id %in% pair$reference_rule_id & first$rule_version %in% pair$reference_rule_version) ||
      !all(second$rule_id %in% pair$alternative_rule_id & second$rule_version %in% pair$alternative_rule_version)) {
    stop("Saved labels must cover the same owners for each exact rule.", call. = FALSE)
  }
  second <- second[match(ids, alternate_ids), ]
  changed <- data.frame(first[keys], reference_label = first$label, alternative_label = second$label)
  changed <- changed[changed$reference_label != changed$alternative_label, ]
  changed <- cbind(pair[rep(1L, nrow(changed)), , drop = FALSE], changed)
  counts <- lapply(list(first, second), function(data) {
    n <- as.data.frame(table(mouse = data$mouse, label = factor(data$label, levels = labels)),
                       stringsAsFactors = FALSE, responseName = "n_sessions")
    data.frame(rule_id = data$rule_id[1L], rule_version = data$rule_version[1L], n)
  })
  list(label_counts = do.call(rbind, counts), label_changes = changed)
}

# Inputs: saved tables for one rule. Returns normalized inference and a list
# of paired mouse/fold effects by endpoint, design, portion and contrast.
collect_rule_comparison_tables <- function(saved) {
  choice <- saved$choice
  order <- saved$order
  timing <- saved$engagement
  heldout <- saved$heldout$split
  stages <- list()
  if (!is.null(choice)) {
    stages$choice <- rule_comparison_stage(choice$inference, choice$mouse_differences, "percentage points",
                                          design = "whole_session", portion = "whole")
  }
  if (!is.null(order)) {
    stages$order <- rule_comparison_stage(order$cohort_comparison, order$mouse_differences,
      "recorded-session positions", design = "whole_session", portion = "whole",
      endpoint = "session_order", contrast = "shift", difference = "difference")
  }
  if (!is.null(timing)) {
    stages$engagement <- rule_comparison_stage(timing$inference, timing$mouse_differences, "seconds",
      design = "whole_session", portion = "whole", contrast = "met_minus_unmet", difference = "difference_s")
  }
  if (!is.null(heldout)) {
    eligible <- function(rows) {
      rows[rows$stratum == "combined" & rows$measure == "choice_probability" &
             rows$contrast %in% c(paste0("choice_", 1:4), "average"), ]
    }
    stages$heldout <- rule_comparison_stage(heldout$inference, eligible(heldout$mouse_differences),
                                           "percentage points", fold = eligible(heldout$fold_differences))
  }
  if (!length(stages)) stop("No completed outcome tables for this rule.", call. = FALSE)
  inference <- do.call(rbind, lapply(stages, "[[", "inference"))
  mouse <- do.call(rbind, lapply(stages, "[[", "mouse"))
  fold <- if (!is.null(stages$heldout)) stages$heldout$fold
  list(inference = inference, mouse = split(mouse, heldout_summary_keys(mouse, .rule_comparison_cells)),
       fold = if (!is.null(fold)) split(fold, heldout_summary_keys(fold, .rule_comparison_cells)) else list())
}

# Inputs: an outcome's saved inference, mouse effects, units and optional
# constants for its keys, effect column name and per-fold pairs. Returns
# canonical rows with finite contributors and a common inference schema.
rule_comparison_stage <- function(inference, mouse, units, design = NULL, portion = NULL, endpoint = NULL,
                                  contrast = NULL, difference = "difference_pp", fold = NULL) {
  keys <- function(data) {
    if (!is.null(endpoint)) data$endpoint <- rep(endpoint, nrow(data))
    if ("outcome" %in% names(data)) data$endpoint <- data$outcome
    if (!is.null(contrast)) data$contrast <- rep(contrast, nrow(data))
    if (!is.null(design)) data$design <- rep(design, nrow(data))
    if (!is.null(portion)) data$portion <- rep(portion, nrow(data))
    data$units <- rep(units, nrow(data))
    data[.rule_comparison_cells]
  }
  spread <- c("mean_difference", "median_difference", "sd_difference", "ci_lower", "ci_upper")
  source_columns <- if (units == "percentage points") {
    c("mean_pp", "median_pp", "sd_pp", "ci_lower_pp", "ci_upper_pp")
  } else if (units == "seconds") paste0(spread, "_s") else spread
  effects <- keys(inference)
  for (i in seq_along(spread)) effects[[spread[i]]] <- inference[[source_columns[i]]]
  fields <- c("n_paired", "d_z", "family_size", "p_t_raw", "p_t_holm", "p_t_bonferroni",
              "p_wilcoxon_raw", "p_wilcoxon_holm", "p_wilcoxon_bonferroni",
              "n_ranked", "n_ties", "t_statistic", "t_df", "wilcoxon_v",
              "t_reason", "wilcoxon_reason", "unavailable_reason")
  for (field in fields) {
    value <- inference[[field]]
    if (field == "family_size" && is.null(value) && !is.null(inference$family)) {
      value <- ifelse(inference$family == "primary", 1L, 6L)
    }
    effects[[field]] <- if (is.null(value)) rep(NA, nrow(effects)) else value
  }
  effects$p_sign_raw <- if (units == "percentage points") inference$p_raw else
    if (units == "recorded-session positions") inference$p_value else rep(NA_real_, nrow(effects))
  effects$p_sign_holm <- if (units == "percentage points") inference$p_holm else effects$p_sign_raw
  source <- data.frame(keys(mouse), mouse = mouse$mouse, difference = mouse[[difference]])
  source <- source[is.finite(source$difference), ]
  if (anyDuplicated(source[c(.rule_comparison_cells, "mouse")])) stop("Duplicate rule comparison mouse effects.")
  folds <- if (!is.null(fold)) {
    data.frame(keys(fold), mouse = fold$mouse, fold = fold$fold, difference_pp = fold$difference_pp)
  }
  if (!is.null(folds)) folds <- folds[is.finite(folds$difference_pp), ]
  list(inference = effects, mouse = source, fold = folds)
}

# Inputs: one normalized saved effect per rule, corresponding finite mouse and
# fold differences, and the exact rule pair. Returns both own-support estimates
# and, when membership changes, matched estimates and per-mouse support.
compare_rule_effect_cell <- function(first, second, first_mouse, second_mouse, first_fold, second_fold, pair) {
  roles <- data.frame(rule_id = c(pair$reference_rule_id, pair$alternative_rule_id),
                      rule_version = c(pair$reference_rule_version, pair$alternative_rule_version))
  mice <- list(as.character(first_mouse$mouse), as.character(second_mouse$mouse))
  own <- cbind(pair[rep(1L, 2L), ], roles, support_basis = "own", rbind(first, second),
               mouse_ids = vapply(mice, combine_choice_session_ids, character(1)))
  if (own$n_paired[1L] != length(mice[[1L]]) || own$n_paired[2L] != length(mice[[2L]])) {
    stop("Saved inference count and paired mouse support disagree.", call. = FALSE)
  }
  empty_folds <- data.frame(mouse = character(), fold = integer(), difference_pp = numeric())
  if (is.null(first_fold)) first_fold <- empty_folds
  if (is.null(second_fold)) second_fold <- empty_folds
  split_design <- first$design %in% names(.rule_comparison_minima)
  # Test membership with owner and fold IDs. Equal counts can hide different mice or folds.
  same_mice <- setequal(mice[[1L]], mice[[2L]])
  same_folds <- !split_design || setequal(
    heldout_summary_keys(first_fold[first_fold$mouse %in% mice[[1L]], , drop = FALSE], c("mouse", "fold")),
    heldout_summary_keys(second_fold[second_fold$mouse %in% mice[[2L]], , drop = FALSE], c("mouse", "fold")))
  support <- data.frame(pair[FALSE, ], first[FALSE, .rule_comparison_cells], mouse = character(),
    reference_supported = logical(), alternative_supported = logical(), matched = logical(), reason = character(),
    reference_fold_ids = character(), alternative_fold_ids = character(), overlapping_fold_ids = character(),
    matched_fold_ids = character(), reference_lost_fold_ids = character(), alternative_lost_fold_ids = character(),
    reference_matched_difference = numeric(), alternative_matched_difference = numeric())
  if (same_mice && same_folds) return(list(effects = own, support = support))

  minimum <- if (split_design) .rule_comparison_minima[[first$design]] else NULL
  union <- sort(union(mice[[1L]], mice[[2L]]))
  rows <- lapply(union, function(mouse) {
    from_first <- mouse %in% mice[[1L]]
    from_second <- mouse %in% mice[[2L]]
    a <- first_fold[first_fold$mouse %in% mouse & from_first, , drop = FALSE]
    b <- second_fold[second_fold$mouse %in% mouse & from_second, , drop = FALSE]
    overlap <- if (split_design) intersect_context_switch_folds(a, b, minimum)
    matched <- from_first && from_second && (!split_design || overlap$supported)
    fold_ids <- if (matched && split_design) overlap$fold_ids else integer()
    reason <- if (matched) "" else if (!from_first || !from_second) "mouse_not_paired_in_both_rules"
              else "insufficient_overlapping_folds"
    first_value <- if (matched) {
      if (split_design) overlap$first else first_mouse$difference[match(mouse, first_mouse$mouse)]
    } else NA_real_
    second_value <- if (matched) {
      if (split_design) overlap$second else second_mouse$difference[match(mouse, second_mouse$mouse)]
    } else NA_real_
    data.frame(pair, first[.rule_comparison_cells], mouse = mouse, reference_supported = from_first,
      alternative_supported = from_second, matched = matched, reason = reason,
      reference_fold_ids = paste(sort(a$fold), collapse = ";"), alternative_fold_ids = paste(sort(b$fold), collapse = ";"),
      overlapping_fold_ids = paste(overlap$fold_ids, collapse = ";"), matched_fold_ids = paste(fold_ids, collapse = ";"),
      reference_lost_fold_ids = paste(sort(setdiff(a$fold, fold_ids)), collapse = ";"),
      alternative_lost_fold_ids = paste(sort(setdiff(b$fold, fold_ids)), collapse = ";"),
      reference_matched_difference = first_value, alternative_matched_difference = second_value)
  })
  support <- do.call(rbind, rows)
  matched <- own
  matched$support_basis <- "matched"
  matched$mouse_ids <- combine_choice_session_ids(support$mouse[support$matched])
  tolerance <- if (first$units == "percentage points") 1e-12 else 0
  estimates <- lapply(support[c("reference_matched_difference", "alternative_matched_difference")], function(values) {
    summarize_paired_inference(values[is.finite(values)], tolerance)
  })
  estimates <- do.call(rbind, estimates)
  descriptive <- c("mean_difference", "median_difference", "sd_difference", "ci_lower", "ci_upper",
                   "n_paired", "d_z", "t_reason", "wilcoxon_reason")
  matched[descriptive] <- estimates[descriptive]
  matched[c("family_size", "n_ranked", "n_ties", "t_statistic", "t_df", "wilcoxon_v",
            grep("^p_", names(matched), value = TRUE))] <- NA
  matched$unavailable_reason <- if (any(support$matched)) NA_character_ else paste(unique(support$reason), collapse = ";")
  list(effects = rbind(own, matched), support = support)
}
